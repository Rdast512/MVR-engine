import types;
import core.binding;
import core.frame;
import lighting.glass;

static const uint kRtxdiTile = 8; // matches src/render/vk_renderer.cpp

#include "lighting/rtxdi_bridge.slang"
#include "lighting/rtxdi_shading.slang"
#include "Rtxdi/DI/SpatialResampling.hlsli"
#include "Rtxdi/Utils/RandomSamplerPerPassSeeds.hlsli"

// ReSTIR DI spatial resampling and shading (spec/features/done/rtxdi_3_2_update.md §3.1): this pixel's temporal reservoir
// against this frame's neighbors, the final visibility, then directRadiance = evalBrdf · L_i · NdotL · W. Without
// spatial resampling (the reference) it shades the reservoir it loads. Neighbors are read from the temporal output
// and the result is written to the shading buffer, a different one, which is next frame's temporal input. The final
// visibility is stored in the reservoir; with reuseFinalVisibility a young enough stored one replaces the ray, as in
// the RTXDI sample's ShadingHelpers.hlsli

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

[vk::constant_id(10)] const uint kDiInfiniteExactSpec = 2u; // 0 = false, 1 = true, 2 = Dynamic
[vk::constant_id(13)] const uint kDiSpatialSpec = 2u;       // 0 = false, 1 = true, 2 = Dynamic
[vk::constant_id(15)] const uint kDiSpatialBiasSpec = 4u;   // 0 = Off, 1 = Basic, 2 = Pairwise, 3 = Raytraced, 4 = Dynamic
[vk::constant_id(16)] const uint kDiReuseFinalVisSpec = 2u; // 0 = false, 1 = true, 2 = Dynamic
[vk::constant_id(23)] const bool kGameDiDecorrelationSpec = false;

static const uint kDiInitialCopyBufferIndex = 3u;

// M9.1 unbiased DI stagnancy smoothing (3x3 spatial box + temporal EMA; mirrors ReSTIR PT Decorrelation.hlsli)
float smoothDiStagnancy(GpuFrameRoot root, GpuTargets targets, uint2 pixel, float currentStagnancy)
{
    if (targets.diStagnancyStorage == kNoneIndex)
    {
        return 0.0;
    }
    float smoothed = currentStagnancy;
    if (hasHistory(root) && targets.diStagnancyPrevious != kNoneIndex)
    {
        const float2 motion = tex2D(targets.current.sampled[kGuideMotion]).Load(int3(pixel, 0)).xy;
        const int2 center = int2(floor(float2(pixel) + 0.5 + motion));
        float sum = 0.0;
        float weight = 0.0;
        for (int dy = -1; dy <= 1; ++dy)
        {
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int2 p = center + int2(dx * 2, dy * 2);
                if (all(p >= 0) && all(p < int2(targets.renderSize)))
                {
                    const float prevVal = tex2D(targets.diStagnancyPrevious).Load(int3(p, 0)).r;
                    if (isfinite(prevVal))
                    {
                        sum += prevVal;
                        weight += 1.0;
                    }
                }
            }
        }
        if (weight > 0.0)
        {
            smoothed = lerp(sum / weight, currentStagnancy, 0.2);
        }
    }
    storageTex2D<float, kImageFormatR16f>(targets.diStagnancyStorage)[pixel] = smoothed;
    return smoothed;
}

[shader("compute")]
[numthreads(kRtxdiTile, kRtxdiTile, 1)]
void rtxdiShadeMain(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    rtxdiBridgeInit(root);
    const uint2 numGroups = (gRtxdiBridge.renderSize + kRtxdiTile - 1u) / kRtxdiTile;
    const uint2 pixel = swizzleTile2D(groupId.xy, numGroups, threadId.xy, kRtxdiTile);
    const GpuTargets targets = loadTargets(root);
    // RenderTargets::kDirectRadianceFormat
    const uint output = targets.directRadianceStorage;
    // uniform: with no lights the host skips rtxdi_initial, and this pass only clears
    if (gRtxdiBridge.lightCount == 0)
    {
        if (all(pixel < gRtxdiBridge.renderSize))
        {
            storageTex2D<float4, kImageFormatRgba16f>(output)[pixel] = float4(0.0, 0.0, 0.0, 1.0);
            if (targets.directSpecularStorage != kNoneIndex)
            {
                storageTex2D<float4, kImageFormatRgba16f>(targets.directSpecularStorage)[pixel] =
                    float4(0.0, 0.0, 0.0, 1.0);
            }
            if (kGameDiDecorrelationSpec && targets.diStagnancyStorage != kNoneIndex)
            {
                storageTex2D<float, kImageFormatR16f>(targets.diStagnancyStorage)[pixel] = 0.0;
            }
        }
        return;
    }
    if (any(pixel >= gRtxdiBridge.renderSize))
    {
        return;
    }
    const GpuRtxdiConstants constants = loadRtxdiConstants(root);
    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pixel), false);
    const uint2 reservoirPosition = RTXDI_PixelPosToReservoirPos(pixel, constants.runtime.activeCheckerboardField);
    const bool isInfiniteExact =
        kDiInfiniteExactSpec == 2u ? ((constants.diFlags & kDiFlagExactInfiniteLights) != 0) : (kDiInfiniteExactSpec == 1u);
    const bool isSpatialEnabled =
        kDiSpatialSpec == 2u ? ((constants.resamplingMode & 2u) != 0) : (kDiSpatialSpec == 1u);
    const bool reuseFinalVisibility =
        kDiReuseFinalVisSpec == 2u ? (constants.shading.reuseFinalVisibility != 0) : (kDiReuseFinalVisSpec == 1u);
    RTXDI_DIReservoir reservoir = RTXDI_EmptyDIReservoir();
    RAB_LightSample selectedSample = RAB_EmptyLightSample();
    // uniform: without candidates the host skips rtxdi_initial and rtxdi_temporal, so the input is stale
    if (RAB_IsSurfaceValid(surface) && surface.isLit && hasRisLightCandidates(constants, isInfiniteExact))
    {
        reservoir = RTXDI_LoadDIReservoir(constants.reservoirBuffer, reservoirPosition,
                                          constants.bufferIndices.spatialResamplingInputBufferIndex);
        // after a reset too: the neighbors are this frame's
        if (isSpatialEnabled)
        {
            RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex,
                                                                   RTXDI_DI_SPATIAL_RESAMPLING_RANDOM_SEED);
            RTXDI_DISpatialResamplingParameters spatial = constants.spatialResampling;
            if (kDiSpatialBiasSpec == 0u)
            {
                spatial.biasCorrectionMode = RTXDI_BIAS_CORRECTION_OFF;
            }
            else if (kDiSpatialBiasSpec == 1u)
            {
                spatial.biasCorrectionMode = RTXDI_BIAS_CORRECTION_BASIC;
            }
            else if (kDiSpatialBiasSpec == 2u)
            {
                spatial.biasCorrectionMode = RTXDI_BIAS_CORRECTION_PAIRWISE;
            }
            else if (kDiSpatialBiasSpec == 3u)
            {
                spatial.biasCorrectionMode = RTXDI_BIAS_CORRECTION_RAY_TRACED;
            }
            reservoir = RTXDI_DISpatialResampling(pixel, surface, reservoir, rng, constants.runtime,
                                                  constants.reservoirBuffer,
                                                  constants.bufferIndices.spatialResamplingInputBufferIndex,
                                                  spatial, selectedSample);
        }
    }

    float3 directDiffuse = float3(0.0, 0.0, 0.0);
    float3 directSpecular = float3(0.0, 0.0, 0.0);
    const bool isLitSurface = RAB_IsSurfaceValid(surface) && surface.isLit;
    const float3 spawnOrigin = isLitSurface ? rasterRayOrigin(surface) : float3(0.0, 0.0, 0.0);
    // M9.1 unbiased DI stagnancy decorrelation: keep the resampled reservoir in history, but stochastically shade
    // the fresh initial reservoir on stagnant pixels so DLSS-RR sees uncorrelated input instead of slow blotches.
    RTXDI_DIReservoir shadedReservoir = reservoir;
    RAB_LightSample shadedSelectedSample = selectedSample;
    bool isDecorrSwapped = false;
    if (kGameDiDecorrelationSpec)
    {
        if (isLitSurface && hasRisLightCandidates(constants, isInfiniteExact))
        {
            const float maxHist = max(float(constants.temporalResampling.maxHistoryLength), 1.0);
            const float rawStag = RTXDI_IsValidDIReservoir(reservoir) ? saturate(float(reservoir.M) / maxHist) : 0.0;
            const float smoothedStag = smoothDiStagnancy(root, targets, pixel, rawStag);
            const float swapProb = clamp(gameDiDecorrelationFactor(root) * smoothedStag * smoothedStag, 0.0, 0.75);
            float swapU;
            if (kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex)
            {
                swapU = sampleStbn1(gRtxdiBridge.stbnTexture, pixel, constants.runtime.frameIndex, 9u);
            }
            else
            {
                RTXDI_RandomSamplerState decRng =
                    RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex, 55u);
                swapU = RTXDI_GetNextRandom(decRng);
            }
            if (swapU < swapProb)
            {
                shadedReservoir = RTXDI_LoadDIReservoir(constants.reservoirBuffer, reservoirPosition,
                                                        kDiInitialCopyBufferIndex);
                shadedSelectedSample = RAB_EmptyLightSample();
                isDecorrSwapped = true;
            }
        }
        else if (targets.diStagnancyStorage != kNoneIndex)
        {
            // Initialize every in-bounds pixel (sky / unlit / no-RIS) so 3x3 neighbor taps never read uninitialized R16F
            storageTex2D<float, kImageFormatR16f>(targets.diStagnancyStorage)[pixel] = 0.0;
        }
    }
    if (RTXDI_IsValidDIReservoir(shadedReservoir))
    {
        // reuse selectedSample when spatial resampling populated it (neighbor win or pairwise MIS)
        RAB_LightSample sample = shadedSelectedSample;
        if (!(sample.distance > 0.0))
        {
            const RAB_LightInfo lightInfo = RAB_LoadLightInfo(RTXDI_GetDIReservoirLightIndex(shadedReservoir), false);
            const float2 lightUv = RTXDI_GetDIReservoirSampleUV(shadedReservoir);
            sample = RAB_SamplePolymorphicLight(lightInfo, surface, lightUv);
        }
        float3 shadeDiff;
        float3 shadeSpec;
        shadeLightSampleSplit(surface, sample, shadeDiff, shadeSpec);
        if (any((shadeDiff + shadeSpec) > 0.0))
        {
            float3 visibility = float3(0.0, 0.0, 0.0);
            bool isReused = false;
            if (reuseFinalVisibility && !isDecorrSwapped)
            {
                RTXDI_VisibilityReuseParameters reuse;
                reuse.maxAge = constants.shading.finalVisibilityMaxAge;
                reuse.maxDistance = constants.shading.finalVisibilityMaxDistance;
                isReused = RTXDI_GetDIReservoirVisibility(shadedReservoir, reuse, visibility);
            }
            float3 dir;
            float tMax;
            const bool hasSegment = lightVisibilitySegment(spawnOrigin, sample, dir, tMax);
            if (!isReused)
            {
                const bool isVisible = !hasSegment || traceVisibility(gRtxdiBridge.rays, spawnOrigin, dir, 0.0, tMax);
                visibility = isVisible ? float3(1.0, 1.0, 1.0) : float3(0.0, 0.0, 0.0);
                // the visibility shortcut also drops an occluded sample here, keeping M (only for non-swapped history)
                if (!isDecorrSwapped)
                {
                    RTXDI_StoreVisibilityInDIReservoir(reservoir, visibility,
                                                       constants.temporalResampling.enableVisibilityShortcut != 0);
                }
            }
            const bool isSampleVisible = any(visibility > 0.0);
            float3 winSampleRadiance = float3(0.0, 0.0, 0.0);
            if (isSampleVisible)
            {
                const float3 transmittance =
                    hasSegment ? shadowTransmittance(root, spawnOrigin, dir, tMax) : float3(1.0, 1.0, 1.0);
                const float3 scale = visibility * (RTXDI_GetDIReservoirInvPdf(shadedReservoir) * transmittance);
                const float3 radDiff = shadeDiff * scale;
                const float3 radSpec = shadeSpec * scale;
                directDiffuse += radDiff;
                directSpecular += radSpec;
                winSampleRadiance = radDiff + radSpec;
            }
            if (kGameNeeAtSpec)
            {
                const uint winLight = RTXDI_GetDIReservoirLightIndex(shadedReservoir);
                if (winLight < gRtxdiBridge.localLightCount)
                {
                    recordNeeAtFeedback(root, surface.position, pixel, constants.runtime.frameIndex, winLight,
                                        isSampleVisible, isSampleVisible ? luminance(winSampleRadiance) : 0.0);
                }
            }
        }
    }
    if (kGameDominantLightsSpec && isLitSurface && gRtxdiBridge.dominantLightCount > 0u)
    {
        float3 domDiff;
        float3 domSpec;
        shadeDominantLightsDeterministicallySplit(root, surface, spawnOrigin, pixel, constants.runtime.frameIndex,
                                                  domDiff, domSpec);
        directDiffuse += domDiff;
        directSpecular += domSpec;
    }
    if (isInfiniteExact && isLitSurface)
    {
        float3 infDiff;
        float3 infSpec;
        shadeInfiniteLightsExactlySplit(root, surface, spawnOrigin, constants.lightBuffer.infiniteLightBufferRegion,
                                        pixel, constants.runtime.frameIndex, infDiff, infSpec);
        directDiffuse += infDiff;
        directSpecular += infSpec;
    }
    // empty without candidates: the next frame with candidates never reads stale reservoirs
    RTXDI_StoreDIReservoir(reservoir, constants.reservoirBuffer, reservoirPosition,
                           constants.bufferIndices.shadingInputBufferIndex);
    if (targets.directSpecularStorage != kNoneIndex)
    {
        storageTex2D<float4, kImageFormatRgba16f>(output)[pixel] = float4(directDiffuse, 1.0);
        storageTex2D<float4, kImageFormatRgba16f>(targets.directSpecularStorage)[pixel] = float4(directSpecular, 1.0);
    }
    else
    {
        storageTex2D<float4, kImageFormatRgba16f>(output)[pixel] = float4(directDiffuse + directSpecular, 1.0);
    }
}
