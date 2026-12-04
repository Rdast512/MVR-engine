import types;
import core.binding;
import core.frame;
import lighting.glass;

static const uint kRtxdiTile = 8; // matches src/render/vk_renderer.cpp

// before the RTXDI headers: the firefly test's groupshared arrays are sized by the group
#define RTXDI_ENABLE_BOILING_FILTER
#define RTXDI_BOILING_FILTER_GROUP_SIZE 8 // kRtxdiTile

#include "lighting/rtxdi_bridge.slang"
#include "Rtxdi/GI/SpatialResampling.hlsli"
#include "Rtxdi/Utils/BoilingFilter.hlsli"
#include "Rtxdi/Utils/RandomSamplerPerPassSeeds.hlsli"

// ReSTIR GI spatial resampling and final shading (spec/m4/g5_restir_gi.md), the RTXDI sample's GI/SpatialResampling.hlsl
// and GI/FinalShading.hlsl fused as rtxdi_shade fuses DI's: this pixel's temporal reservoir against this frame's
// neighbors, then indirectRadiance = evalBrdf · Lo(X2) · NdotL · W with a reconnection ray and the glossy MIS against
// the pixel's initial sample. Neighbors are read from the temporal output; the result goes to the spatial output,
// next frame's temporal input. The reference (resampling None) shades the initial sample alone.
// With giDecorrelation (m8 O11), ReSTIR PT's DLSS-RR decorrelation from RTXDI's PT/Decorrelation.hlsli and
// PT/DuplicationMap.hlsli, ported to GI reservoirs: final shading may shade the initial sample instead, the stored
// reservoir keeps its history

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

[vk::constant_id(13)] const uint kGiSpatialReuseSpec = 2u;  // 0 = None, 1 = TemporalAndSpatial, 2 = Dynamic
[vk::constant_id(15)] const uint kGiSpatialBiasSpec = 4u;   // 0 = Off, 1 = Basic, 3 = Raytraced, 4 = Dynamic
[vk::constant_id(17)] const uint kGiDuplicationSpec = 2u;   // 0 = Off, 1 = On, 2 = Dynamic
[vk::constant_id(18)] const uint kGiDecorrelationSpec = 3u; // 0 = Off, 1 = FireflyFullTile, 2 = FireflyStandard, 3 = Dynamic
[vk::constant_id(19)] const uint kGiFinalVisSpec = 2u;      // 0 = Off, 1 = On, 2 = Dynamic
[vk::constant_id(20)] const uint kGiFinalMisSpec = 2u;      // 0 = Off, 1 = On, 2 = Dynamic

// full-tile firefly test (m8 I2 F15): averages weight across all in-bounds lanes of the 8x8 group instead of nonzero
// lanes only
groupshared float gFullTileWeights[2];
groupshared uint gFullTileCounts[2];

bool fullTileBoilingFilter(uint2 localIndex, float filterStrength, float weight, bool isInBounds)
{
    const float multiplier = 10.0 / clamp(filterStrength, 1e-6, 1.0) - 9.0;
    const float waveWeight = WaveActiveSum(isInBounds ? weight : 0.0);
    const uint waveCount = WaveActiveCountBits(isInBounds);
    const uint linearThread = localIndex.x + localIndex.y * kRtxdiTile;
    const uint waveIndex = linearThread / WaveGetLaneCount();
    if (WaveIsFirstLane())
    {
        gFullTileWeights[waveIndex] = waveWeight;
        gFullTileCounts[waveIndex] = waveCount;
    }
    GroupMemoryBarrierWithGroupSync();
    const uint waveCountTotal = (kRtxdiTile * kRtxdiTile + WaveGetLaneCount() - 1) / WaveGetLaneCount();
    if (linearThread < waveCountTotal)
    {
        const float totalWeight = WaveActiveSum(gFullTileWeights[linearThread]);
        const uint totalCount = WaveActiveSum(gFullTileCounts[linearThread]);
        if (linearThread == 0)
        {
            gFullTileWeights[0] = totalCount > 0 ? totalWeight / float(totalCount) : 0.0;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    return isInBounds && weight > gFullTileWeights[0] * multiplier;
}

// the RTXDI sample's FinalShading.hlsl
static const float kMisRoughness = 0.3;
static const float kMaxBrdfValue = 1.0e4;

// RTXDI's per-pass seeds stop at 31; NRC's update pass takes 41 and 42, the indirect pass 43
static const uint kGiDecorrelationSeed = 44;
// RTXDI_PTStoreDuplicationInputs: stagnancy = age / 40
static const float kStagnancyAgeScale = 1.0 / 40.0;
// RTXDI_PT_SMOOTHED_DUPMAP_FILTER_STEP: the 5x5 previous-frame box, dilated
static const int kStagnancyFilterStep = 2;

// RTXDI_PTComputeSmoothedDuplicationMap, with the sample's ComputeSmoothedDuplicationMap.hlsl reprojection: this
// frame's stagnancy blended into last frame's 5x5 dilated average around the reprojected pixel
float smoothStagnancy(GpuFrameRoot root, GpuTargets targets, uint2 pixel, float current, float emaFactor)
{
    if (!hasIndirectHistory(root))
    {
        return current;
    }
    const float3 motion = tex2D(gRtxdiBridge.current.sampled[kGuideMotion]).Load(int3(pixel, 0)).xyz;
    const int2 previousPixel = int2(round(float2(pixel) + motion.xy));
    const int2 size = int2(gRtxdiBridge.renderSize);
    if (any(previousPixel < 0) || any(previousPixel >= size))
    {
        return current;
    }
    const Texture2D previousMap = tex2D(targets.giStagnancyPrevious);
    float sum = 0.0;
    float count = 0.0;
    const int radius = 2 * kStagnancyFilterStep;
    if (all(previousPixel >= radius) && all(previousPixel < size - radius))
    {
        [unroll]
        for (int dy = -2; dy <= 2; ++dy)
        {
            [unroll]
            for (int dx = -2; dx <= 2; ++dx)
            {
                sum += previousMap.Load(int3(previousPixel + int2(dx, dy) * kStagnancyFilterStep, 0)).x;
            }
        }
        count = 25.0;
    }
    else
    {
        [unroll]
        for (int dy = -2; dy <= 2; ++dy)
        {
            [unroll]
            for (int dx = -2; dx <= 2; ++dx)
            {
                const int2 tap = previousPixel + int2(dx, dy) * kStagnancyFilterStep;
                if (all(tap >= 0) && all(tap < size))
                {
                    sum += previousMap.Load(int3(tap, 0)).x;
                    count += 1.0;
                }
            }
        }
    }
    // the center tap is in bounds
    return lerp(sum / count, current, saturate(emaFactor));
}

// RTXDI_PTApplyDecorrelation's probability: Uniform, or Stagnancy-scaled; a detected firefly is always replaced
float decorrelationProbability(RTXDI_PTDecorrelationParameters params, float smoothedStagnancy, bool isFirefly)
{
    float probability = 0.0;
    if (params.decorrelationMode == RTXDI_PT_DECORRELATION_MODE_UNIFORM)
    {
        probability = saturate(params.decorrelationFactor);
    }
    else if (params.decorrelationMode == RTXDI_PT_DECORRELATION_MODE_STAGNANCY)
    {
        // M8.1 BUG-D3: guard pow(0.0, 0.0) UB when exponent == 0
        const float s = saturate(smoothedStagnancy);
        const float exponent = params.decorrelationStagnancyExponent;
        const float stagnancyScale = exponent <= 0.0 ? 1.0 : (s > 0.0 ? pow(s, exponent) : 0.0);
        probability = saturate(4.0 * saturate(params.decorrelationFactor) * stagnancyScale);
    }
    return params.fireflyReplacementFilterEnable != 0 && isFirefly ? 1.0 : probability;
}

// one-shot GI BRDF evaluation toward samplePosition, returning split diffuse/specular * NdotL and distance
struct GiBrdfEval
{
    float3 totalNdotL;
    float3 specNdotL;
    float3 l;
    float distance;
    bool isValid;
};

GiBrdfEval evaluateGiBrdf(RAB_Surface surface, float3 samplePosition)
{
    GiBrdfEval result = {};
    if (!RAB_IsSurfaceValid(surface) || !surface.isLit)
    {
        return result;
    }
    const float3 toSample = samplePosition - surface.position;
    const float distanceSq = dot(toSample, toSample);
    if (!(distanceSq > 0.0))
    {
        return result;
    }
    const float invDist = rsqrt(distanceSq);
    const float3 l = toSample * invDist;
    const float nDotL = dot(surface.normal, l);
    if (nDotL <= 0.0 || dot(surface.geoNormal, l) <= 0.0)
    {
        return result;
    }
    float3 diff;
    float3 spec;
    evalBrdfSplit(surface.normal, surface.diffuseAlbedo, surface.specularF0, surface.roughness, surface.viewDir, l,
                  diff, spec);
    result.totalNdotL = (diff + spec) * nDotL;
    result.specNdotL = spec * nDotL;
    result.l = l;
    result.distance = distanceSq * invDist;
    result.isValid = true;
    return result;
}

// the initial sample's MIS share at a direction: reuses trueBrdfNdotL from evaluateGiBrdf
float glossyMisWeightFromEval(RAB_Surface surface, GiBrdfEval eval)
{
    if (!eval.isValid)
    {
        return 0.0;
    }
    const float rough = max(surface.roughness, kMisRoughness);
    const float3 trueBrdf = clamp(eval.totalNdotL, 0.0, kMaxBrdfValue);
    float3 roughBrdf = trueBrdf;
    if (rough > surface.roughness)
    {
        const float nDotL = dot(surface.normal, eval.l);
        roughBrdf = evalBrdf(surface.normal, surface.diffuseAlbedo, surface.specularF0, rough, surface.viewDir, eval.l) *
                    nDotL;
    }
    roughBrdf = clamp(roughBrdf, 1.0e-4, kMaxBrdfValue);
    const float weight = saturate(luminance(trueBrdf) / luminance(trueBrdf + roughBrdf));
    return weight * weight * weight;
}

// the shadow transmittance's uniform switch: specialized out when inactive
bool isGiShadowTransmitted(GpuFrameRoot root)
{
    return kGlassShadowTransmittanceSpec && (root.glassFlags & kGlassFlagShadowTransmittance) != 0;
}

// single-segment opaque visibility + glass transmittance for a reconnection ray
bool traceReconnection(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin, float3 samplePosition,
                       bool testOpaque, out float3 transmittance)
{
    transmittance = float3(1.0, 1.0, 1.0);
    if (!testOpaque && !isGiShadowTransmitted(root))
    {
        return true;
    }
    const float3 toSample = samplePosition - surface.position;
    if (testOpaque && (dot(toSample, toSample) <= 0.0 || dot(surface.geoNormal, toSample) <= 0.0))
    {
        return false;
    }
    float3 l;
    float tMax;
    if (!visibilitySegment(spawnOrigin, samplePosition, true, l, tMax))
    {
        return true;
    }
    if (testOpaque && !traceVisibility(gRtxdiBridge.rays, spawnOrigin, l, 0.0, tMax))
    {
        return false;
    }
    if (isGiShadowTransmitted(root))
    {
        transmittance = glassTransmittance(root, spawnOrigin, l, tMax);
    }
    return true;
}

float3 shadeFinalReservoir(GpuFrameRoot root, GpuRtxdiConstants constants, RAB_Surface surface, float3 spawnOrigin,
                           uint2 reservoirPosition, bool isInBounds, RTXDI_GIReservoir reservoir, GiBrdfEval resEval,
                           bool isFinalVisEnabled, bool isFinalMisEnabled, bool computeHitDistances,
                           out float reconnectionSpecularDistance, out float reconnectionDiffuseDistance,
                           out float3 outSpecRadiance)
{
    reconnectionSpecularDistance = 0.0;
    reconnectionDiffuseDistance = 0.0;
    outSpecRadiance = float3(0.0, 0.0, 0.0);
    if (!RTXDI_IsValidGIReservoir(reservoir) || !resEval.isValid)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 base = reservoir.radiance * reservoir.weightSum;
    if (any((resEval.totalNdotL * base) > 0.0))
    {
        float3 transmittance;
        if (!traceReconnection(root, surface, spawnOrigin, reservoir.position, isFinalVisEnabled, transmittance))
        {
            base = float3(0.0, 0.0, 0.0);
        }
        else if (isGiShadowTransmitted(root))
        {
            base *= transmittance;
        }
    }
    if (isFinalMisEnabled)
    {
        base *= 1.0 - glossyMisWeightFromEval(surface, resEval);
    }
    const float3 diffNdotL = max(resEval.totalNdotL - resEval.specNdotL, float3(0.0, 0.0, 0.0));
    float3 diffRadiance = diffNdotL * base;
    float3 specRadiance = resEval.specNdotL * base;
    const float3 radiance = diffRadiance + specRadiance;
    // report true X1->X2 hit distance for whichever lobe dominates the resampled reconnection
    if (computeHitDistances && any(radiance > 0.0))
    {
        const float clampedDist = min(resEval.distance, kMaxSpecularHitDistance);
        if (any(surface.specularF0 > 0.0) && 2.0 * luminance(resEval.specNdotL) > luminance(resEval.totalNdotL))
        {
            reconnectionSpecularDistance = clampedDist;
        }
        else
        {
            reconnectionDiffuseDistance = clampedDist;
        }
    }
    if (!isFinalMisEnabled)
    {
        outSpecRadiance = specRadiance;
        return diffRadiance;
    }
    // Defer initial GI reservoir load (48 B) until final MIS actually consumes it
    const RTXDI_GIReservoir initial = isInBounds
        ? RTXDI_LoadGIReservoir(constants.giReservoirBuffer, reservoirPosition, kGiInitialReservoirArray)
        : RTXDI_EmptyGIReservoir();
    // traced from this surface this frame: visible by construction
    if (RTXDI_IsValidGIReservoir(initial))
    {
        const GiBrdfEval initEval = evaluateGiBrdf(surface, initial.position);
        if (initEval.isValid)
        {
            float3 initBase = initial.radiance * initial.weightSum;
            if (isGiShadowTransmitted(root) && any((initEval.totalNdotL * initBase) > 0.0))
            {
                float3 initTrans;
                traceReconnection(root, surface, spawnOrigin, initial.position, false, initTrans);
                initBase *= initTrans;
            }
            initBase *= glossyMisWeightFromEval(surface, initEval);
            const float3 initDiff = max(initEval.totalNdotL - initEval.specNdotL, float3(0.0, 0.0, 0.0)) * initBase;
            const float3 initSpec = initEval.specNdotL * initBase;
            diffRadiance += initDiff;
            specRadiance += initSpec;
            const float3 misInitial = initDiff + initSpec;
            if (computeHitDistances && any(misInitial > 0.0))
            {
                const float clampedInit = min(initEval.distance, kMaxSpecularHitDistance);
                if (reconnectionSpecularDistance <= 0.0 && any(surface.specularF0 > 0.0) &&
                    2.0 * luminance(initEval.specNdotL) > luminance(initEval.totalNdotL))
                {
                    reconnectionSpecularDistance = clampedInit;
                }
                else if (reconnectionDiffuseDistance <= 0.0)
                {
                    reconnectionDiffuseDistance = clampedInit;
                }
            }
        }
    }
    outSpecRadiance = specRadiance;
    return diffRadiance;
}

// lowbias32 integer hash
uint hashUint(uint value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    value ^= value >> 16;
    return value;
}

// RTXDI_PTStoreDuplicationInputs' sample id: a GI sample is its X2, so equal positions are the same sample. 0: none
uint duplicationSampleId(RTXDI_GIReservoir reservoir)
{
    if (reservoir.weightSum == 0.0)
    {
        return 0u;
    }
    const uint3 bits = asuint(reservoir.position);
    return max(hashUint(bits.x ^ hashUint(bits.y ^ hashUint(bits.z))), 1u);
}

// Persist sanitized specular/diffuse hit distances for DLSS-RR (writing 0.0 when untraced so guide_finalize repairs it).
void writeGiHitDistances(GpuTargets targets, uint2 pixel, float specDist, float diffDist)
{
    if (targets.specularHitDistanceStorage != kNoneIndex)
    {
        storageTex2D<float, kImageFormatR16f>(targets.specularHitDistanceStorage)[pixel] =
            isfinite(specDist) ? clamp(specDist, 0.0, kMaxSpecularHitDistance) : 0.0;
    }
    if (targets.diffuseHitDistanceStorage != kNoneIndex)
    {
        storageTex2D<float, kImageFormatR16f>(targets.diffuseHitDistanceStorage)[pixel] =
            isfinite(diffDist) ? clamp(diffDist, 0.0, kMaxSpecularHitDistance) : 0.0;
    }
}

// the initial sample alone: the reference's estimate, and a decorrelated pixel's. The MIS of a sample with itself is
// the identity, and it was traced from this surface this frame, so it needs no visibility ray
float3 shadeInitialSample(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin, RTXDI_GIReservoir initial,
                          bool computeHitDistances, out float outSpecDist, out float outDiffDist,
                          out float3 outSpecRadiance)
{
    outSpecDist = 0.0;
    outDiffDist = 0.0;
    outSpecRadiance = float3(0.0, 0.0, 0.0);
    if (!RTXDI_IsValidGIReservoir(initial))
    {
        return float3(0.0, 0.0, 0.0);
    }
    const GiBrdfEval initEval = evaluateGiBrdf(surface, initial.position);
    if (!initEval.isValid)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 base = initial.radiance * initial.weightSum;
    if (isGiShadowTransmitted(root) && any((initEval.totalNdotL * base) > 0.0))
    {
        float3 trans;
        traceReconnection(root, surface, spawnOrigin, initial.position, false, trans);
        base *= trans;
    }
    const float3 diffRadiance = max(initEval.totalNdotL - initEval.specNdotL, float3(0.0, 0.0, 0.0)) * base;
    outSpecRadiance = initEval.specNdotL * base;
    if (computeHitDistances && any((diffRadiance + outSpecRadiance) > 0.0))
    {
        const float clampedDist = min(initEval.distance, kMaxSpecularHitDistance);
        if (any(surface.specularF0 > 0.0) && 2.0 * luminance(initEval.specNdotL) > luminance(initEval.totalNdotL))
        {
            outSpecDist = clampedDist;
        }
        else
        {
            outDiffDist = clampedDist;
        }
    }
    return diffRadiance;
}

[shader("compute")]
[numthreads(kRtxdiTile, kRtxdiTile, 1)]
void rtxdiGiShadeMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    rtxdiBridgeInit(root);
    const uint2 numGroups = (gRtxdiBridge.renderSize + kRtxdiTile - 1u) / kRtxdiTile;
    const uint2 pixel = swizzleTile2D(groupId.xy, numGroups, localId.xy, kRtxdiTile);
    const bool isInBounds = all(pixel < gRtxdiBridge.renderSize);
    // When decorrelation / firefly replacement is specialized off, no group barrier runs so out-of-bounds lanes exit immediately
    if (kGiDecorrelationSpec == 0u && !isInBounds)
    {
        return;
    }
    const GpuTargets targets = loadTargets(root);
    const GpuRtxdiConstants constants = loadRtxdiConstants(root);
    const RTXDI_PTDecorrelationParameters decorrelation = constants.giDecorrelation;
    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pixel), false);
    const float3 spawnOrigin = RAB_IsSurfaceValid(surface) ? rasterRayOrigin(surface) : float3(0.0, 0.0, 0.0);
    const uint2 reservoirPosition = RTXDI_PixelPosToReservoirPos(pixel, constants.runtime.activeCheckerboardField);
    const bool isReuseEnabled =
        kGiSpatialReuseSpec == 2u ? (constants.giResamplingMode != 0) : (kGiSpatialReuseSpec == 1u);
    const bool isFinalVisEnabled =
        kGiFinalVisSpec == 2u ? (constants.giFinalShading.enableFinalVisibility != 0) : (kGiFinalVisSpec == 1u);
    const bool isFinalMisEnabled =
        kGiFinalMisSpec == 2u ? (constants.giFinalShading.enableFinalMIS != 0) : (kGiFinalMisSpec == 1u);
    const bool isDuplicationEnabled = kGiDuplicationSpec == 2u
        ? ((constants.giFlags & kGiFlagDuplicationHistoryReduction) != 0)
        : (kGiDuplicationSpec == 1u);

    float3 radiance = float3(0.0, 0.0, 0.0);
    float3 specRadiance = float3(0.0, 0.0, 0.0);
    const bool writeSpecDist = targets.specularHitDistanceStorage != kNoneIndex;
    const bool writeDiffDist = targets.diffuseHitDistanceStorage != kNoneIndex;
    const bool computeHitDistances = writeSpecDist || writeDiffDist;
    // uniform
    if (!isReuseEnabled)
    {
        // the unbiased 1-sample estimate the reuse converges to
        const RTXDI_GIReservoir initial = isInBounds
            ? RTXDI_LoadGIReservoir(constants.giReservoirBuffer, reservoirPosition, kGiInitialReservoirArray)
            : RTXDI_EmptyGIReservoir();
        float initSpecDist = 0.0;
        float initDiffDist = 0.0;
        radiance = shadeInitialSample(root, surface, spawnOrigin, initial, computeHitDistances, initSpecDist,
                                      initDiffDist, specRadiance);
        if (isInBounds)
        {
            writeGiHitDistances(targets, pixel, initSpecDist, initDiffDist);
        }
    }
    else
    {
        const uint inputArray = constants.giBufferIndices.spatialResamplingInputBufferIndex;
        RTXDI_GIReservoir reservoir = RTXDI_EmptyGIReservoir();
        if (isInBounds)
        {
            reservoir = RTXDI_LoadGIReservoir(constants.giReservoirBuffer, reservoirPosition, inputArray);
        }
        const bool isSpatialEnabled = kGiSpatialReuseSpec == 1u || (constants.giResamplingMode & 2u) != 0;
        if (isSpatialEnabled && RAB_IsSurfaceValid(surface))
        {
            const float3 temporalPosition = reservoir.position;
            RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex,
                                                                   RTXDI_GI_SPATIAL_RESAMPLING_RANDOM_SEED);
            RTXDI_GISpatialResamplingParameters spatial = constants.giSpatialResampling;
            if (kGiSpatialBiasSpec == 0u)
            {
                spatial.biasCorrectionMode = RTXDI_BIAS_CORRECTION_OFF;
            }
            else if (kGiSpatialBiasSpec == 1u)
            {
                spatial.biasCorrectionMode = RTXDI_BIAS_CORRECTION_BASIC;
            }
            else if (kGiSpatialBiasSpec == 3u)
            {
                spatial.biasCorrectionMode = RTXDI_BIAS_CORRECTION_RAY_TRACED;
            }
            reservoir = RTXDI_GISpatialResampling(pixel, surface, inputArray, reservoir, rng, constants.runtime,
                                                  constants.giReservoirBuffer, spatial);
            // RTXDI_GISpatialResampling does not report which sample won; a neighbor's has another X2
            if ((constants.giFlags & kGiFlagSpatialAgeReset) != 0 && any(reservoir.position != temporalPosition))
            {
                reservoir.age = 0;
            }
        }
        if (isInBounds)
        {
            RTXDI_StoreGIReservoir(reservoir, constants.giReservoirBuffer, reservoirPosition,
                                   constants.giBufferIndices.spatialResamplingOutputBufferIndex);
            // the final reservoirs are next frame's temporal input: passes/rtxdi_gi_duplication.slang counts them
            if (isDuplicationEnabled)
            {
                storageTex2D<uint, kImageFormatR32ui>(targets.giSampleIdsStorage)[pixel] =
                    duplicationSampleId(reservoir);
            }
        }
        // evaluate BRDF once for both the firefly filter and final shading / MIS / specular hit distance
        const GiBrdfEval resEval =
            RTXDI_IsValidGIReservoir(reservoir) ? evaluateGiBrdf(surface, reservoir.position) : (GiBrdfEval)0;
        // uniform: RTXDI_PTApplyDecorrelation's gate. Temporal reuse runs whenever reuse does
        const bool isDecorrelated = kGiDecorrelationSpec != 0u &&
            decorrelation.decorrelationMode != RTXDI_PT_DECORRELATION_MODE_NONE &&
            decorrelation.decorrelationFactor > 0.0 && (constants.giResamplingMode & 1u) != 0;
        bool isFirefly = false;
        if (isDecorrelated && (kGiDecorrelationSpec == 1u || kGiDecorrelationSpec == 2u ||
                               decorrelation.fireflyReplacementFilterEnable != 0))
        {
            const float fireflyWeight =
                resEval.isValid ? luminance(resEval.totalNdotL * reservoir.radiance) * reservoir.weightSum : 0.0;
            const bool useFullTile = kGiDecorrelationSpec == 1u
                ? true
                : (kGiDecorrelationSpec == 2u ? false : ((constants.giFlags & kGiFlagFullTileBoilingFilter) != 0));
            isFirefly = useFullTile
                ? fullTileBoilingFilter(localId.xy, decorrelation.fireflyReplacementFilterStrength, fireflyWeight,
                                        isInBounds)
                : RTXDI_BoilingFilterInternal(localId.xy, decorrelation.fireflyReplacementFilterStrength,
                                              fireflyWeight);
        }
        const float stagnancy =
            reservoir.weightSum > 0.0 ? min(float(reservoir.age) * kStagnancyAgeScale, 1.0) : 0.0;
        float smoothedStagnancy = 0.0;
        if (isDecorrelated && decorrelation.decorrelationMode == RTXDI_PT_DECORRELATION_MODE_STAGNANCY && isInBounds)
        {
            smoothedStagnancy = RAB_IsSurfaceValid(surface)
                ? smoothStagnancy(root, targets, pixel, stagnancy, decorrelation.decorrelationEmaFactor)
                : 0.0;
            storageTex2D<float, kImageFormatR32f>(targets.giStagnancyStorage)[pixel] = smoothedStagnancy;
        }
        const float probability =
            isDecorrelated ? decorrelationProbability(decorrelation, smoothedStagnancy, isFirefly) : 0.0;
        bool isReplaced = false;
        if (probability > 0.0)
        {
            RTXDI_RandomSamplerState rng =
                RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex, kGiDecorrelationSeed);
            isReplaced = RTXDI_GetNextRandom(rng) < probability;
        }
        float outSpecDist = 0.0;
        float outDiffDist = 0.0;
        if (isDecorrelated && isReplaced)
        {
            RTXDI_GIReservoir initial = isInBounds
                ? RTXDI_LoadGIReservoir(constants.giReservoirBuffer, reservoirPosition, kGiInitialReservoirArray)
                : RTXDI_EmptyGIReservoir();
            if (decorrelation.fireflyReplacementBiasReduction != 0 && stagnancy == 0.0 && reservoir.weightSum > 0.0)
            {
                initial.weightSum =
                    min(decorrelation.fireflyReplacementMultiplyBound * reservoir.weightSum, initial.weightSum);
            }
            radiance = shadeInitialSample(root, surface, spawnOrigin, initial, computeHitDistances, outSpecDist,
                                          outDiffDist, specRadiance);
        }
        else
        {
            radiance = shadeFinalReservoir(root, constants, surface, spawnOrigin, reservoirPosition, isInBounds,
                                           reservoir, resEval, isFinalVisEnabled, isFinalMisEnabled,
                                           computeHitDistances, outSpecDist, outDiffDist, specRadiance);
        }
        if (isInBounds)
        {
            writeGiHitDistances(targets, pixel, outSpecDist, outDiffDist);
        }
    }
    if (!isInBounds)
    {
        return;
    }
    if (targets.indirectSpecularStorage != kNoneIndex)
    {
        storageTex2D<float4, kImageFormatRgba16f>(targets.indirectRadianceStorage)[pixel] = float4(radiance, 1.0);
        storageTex2D<float4, kImageFormatRgba16f>(targets.indirectSpecularStorage)[pixel] = float4(specRadiance, 1.0);
    }
    else
    {
        storageTex2D<float4, kImageFormatRgba16f>(targets.indirectRadianceStorage)[pixel] =
            float4(radiance + specRadiance, 1.0);
    }
}
