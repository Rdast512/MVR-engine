import types;
import core.binding;
import core.frame;
import core.math;
import geometry.hit;
import material.brdf;
import material.pbr;
import lighting.glass;
import raytracing.trace;

// Specialization constants (src/render/vk_shader_objects.cpp); defaults select the dynamic general variant
[vk::constant_id(2)] const uint kIndirectCacheSpec = 3u;           // 0 = Off, 1 = Nrc, 2 = Sharc, 3 = Dynamic
[vk::constant_id(3)] const uint kIndirectModeSpec = 2u;            // 0 = RestirGi, 1 = RawPt, 2 = Dynamic
[vk::constant_id(4)] const bool kIndirectSharcMultiBounceSpec = true;
[vk::constant_id(5)] const bool kIndirectReferenceSpec = true;
[vk::constant_id(6)] const bool kIndirectSecondaryResamplingSpec = true;
#define ENGINE_HOIST_RIS_BRDF (!kIndirectSecondaryResamplingSpec)

#include "lighting/rtxdi_bridge.slang"
#include "lighting/path_shading.slang"
#include "Rtxdi/GI/Reservoir.hlsli"
#include "Rtxdi/Utils/RandomSamplerPerPassSeeds.hlsli"
// NRC_QUERY=1 (CMakeLists.txt); mutually exclusive with SHaRC at runtime and via specialization constants
#include "gi/nrc_bridge.slang"
#include "gi/sharc_bridge.slang"

// indirect pass (spec/m4/g2_indirect_pass.md): one BRDF-sampled ray query per pixel from the primary guide surface,
// shaded at its hit X2 with emission and one RIS-sampled light, written directly to indirectRadiance (RawPt) or packed
// into the initial ReSTIR GI reservoir. M8.5 P3: specialized by cache mode, RawPt/RestirGi, SHaRC bounce count,
// reference path tracer, and secondary DI resampling so active variants strip dead ray loops and unused cache state.

static const uint kIndirectTile = 8; // matches src/render/vk_renderer.cpp kFullscreenTile

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

// RTXDI's per-pass seeds stop at 31; NRC update takes 41..42, SHaRC update takes 44..45
static const uint kReferencePathSeed = 43;
static const uint kSharcQueryPathSeed = 46;

// the primary surface's BRDF ray. isSampled: a lit primary drew a direction; isActive: it is traced (pdf > 0)
struct PrimaryBounce
{
    RayDesc ray;
    float3 weight;
    float pdf;
    float primaryRoughness;
    bool isSampled;
    bool isActive;
    bool isSpecularLobe;
};

PrimaryBounce samplePrimaryBounce(GpuFrameRoot root, uint2 pixel)
{
    PrimaryBounce bounce;
    bounce.weight = float3(0.0, 0.0, 0.0);
    bounce.pdf = 0.0;
    bounce.primaryRoughness = 0.0;
    bounce.ray.Origin = float3(0.0, 0.0, 0.0);
    bounce.ray.Direction = float3(0.0, 0.0, 1.0);
    bounce.ray.TMin = 0.0;
    bounce.ray.TMax = kMissDistance;
    // unlit primaries take no light, as in ReSTIR DI
    const RAB_Surface primary = RAB_GetGBufferSurface(int2(pixel), false);
    bounce.isSampled = RAB_IsSurfaceValid(primary) && primary.isLit;
    bounce.isActive = false;
    bounce.isSpecularLobe = false;
    if (bounce.isSampled)
    {
        const uint frameIndex = bdaPtr<GpuRtxdiConstants>(root.rtxdiConstants)[0].runtime.frameIndex;
        RTXDI_RandomSamplerState rng =
            RTXDI_InitRandomSampler(pixel, frameIndex, RTXDI_GI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);
        const float3 u = float3(RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng));
        const BrdfSample brdf = sampleBrdf(primary.normal, primary.diffuseAlbedo, primary.specularF0,
                                           primary.roughness, primary.viewDir, u);
        bounce.weight = brdf.weight;
        bounce.pdf = brdf.pdf;
        bounce.primaryRoughness = primary.roughness;
        // normal maps can tilt n so a sample lies below the triangle's geometric plane (RTXDI BrdfRayTracing.hlsl)
        bounce.isActive = brdf.pdf > 0.0 && dot(primary.geoNormal, brdf.l) > 0.0;
        // f0 == 0 surfaces write zero SpecAlbedo (envBrdfApprox), so report no specular hit distance
        bounce.isSpecularLobe = brdf.isSpecularLobe && any(primary.specularF0 > 0.0);
        bounce.ray.Origin = rasterRayOrigin(primary);
        bounce.ray.Direction = brdf.l;
    }
    return bounce;
}

// m8 I13 §3: glass transmittance on the primary-to-X2 segment, matching rtxdi_gi_shade.slang
float3 rawReconnectionTransmittance(GpuFrameRoot root, float3 origin, float3 samplePosition)
{
    float3 l;
    float tMax;
    if (!visibilitySegment(origin, samplePosition, true, l, tMax))
    {
        return float3(1.0, 1.0, 1.0);
    }
    return glassTransmittance(root, origin, l, tMax);
}

// RTXDI sample c_MaxIndirectRadiance (10) as displayed luminance: scene luminance times last frame's exposure
static const float kMaxIndirectRadiance = 10.0;
// RTXDI sample minSecondaryRoughness (LightingPasses.cpp)
static const float kMinSecondaryRoughness = 0.5;

// the query sits on the path's first cache vertex: the termination heuristic is off in this pass's copy of the
// constants (one ray per pixel, spec §11.3)
NrcContext nrcQueryContext(GpuFrameRoot root, uint2 pixel)
{
    NrcConstants constants = nrcBridgeInit(root);
    constants.enableTerminationHeuristic = 0;
    const NrcBuffers buffers = {};
    return NrcCreateContext(constants, buffers, pixel);
}

[shader("compute")]
[numthreads(kIndirectTile, kIndirectTile, 1)]
void indirectMain(uint3 id : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    rtxdiBridgeInit(root);
    const uint2 pixel = id.xy;
    if (any(pixel >= gRtxdiBridge.renderSize))
    {
        return;
    }
    const GpuTargets targets = loadTargets(root);
    const GpuRtxdiConstants constants = loadRtxdiConstants(root);
    const bool isRawIndirect =
        kIndirectModeSpec == 2u ? ((root.frameFlags & kFrameFlagRawIndirect) != 0) : (kIndirectModeSpec == 1u);
    const bool isNrcPathCompiled = (kIndirectCacheSpec == 1u) || (kIndirectCacheSpec == 3u);
    const bool isSharcPathCompiled = (kIndirectCacheSpec == 2u) || (kIndirectCacheSpec == 3u);

    // cache view queries vertex 0 directly without tracing bounce-1 rays
    if (kIndirectReferenceSpec && isNrcPathCompiled && (loadNrcConstants(root).flags & kNrcFlagCacheView) != 0)
    {
        NrcContext nrc = nrcQueryContext(root, pixel);
        NrcPathState nrcPath = NrcCreatePathState(nrc.constants, 0.0);
        float3 nrcThroughput = float3(1.0, 1.0, 1.0);
        float3 nrcRadiance = float3(0.0, 0.0, 0.0);
        const RAB_Surface primary = RAB_GetGBufferSurface(int2(pixel), false);
        if (RAB_IsSurfaceValid(primary) && primary.isLit && gNrcBridge.isActive)
        {
            NrcUpdateOnHit(nrc, nrcPath,
                           nrcSurfaceAttributes(nrc.constants, primary.position, primary.normal, primary.viewDir,
                                                primary.roughness, primary.diffuseAlbedo, primary.specularF0),
                           length(primary.position - gRtxdiBridge.cameraPos), 0, nrcThroughput, nrcRadiance);
        }
        else if (gNrcBridge.isActive)
        {
            NrcUpdateOnMiss(nrcPath);
        }
        if (isRawIndirect)
        {
            storageTex2D<float4, kImageFormatRgba16f>(targets.indirectRadianceStorage)[pixel] =
                float4(0.0, 0.0, 0.0, 1.0);
            if (targets.rawIndirectWeightStorage != kNoneIndex)
            {
                storageTex2D<float4, kImageFormatRgba16f>(targets.rawIndirectWeightStorage)[pixel] =
                    float4(0.0, 0.0, 0.0, 0.0);
            }
        }
        else
        {
            RTXDI_StoreGIReservoir(RTXDI_EmptyGIReservoir(), constants.giReservoirBuffer,
                                   RTXDI_PixelPosToReservoirPos(pixel, constants.runtime.activeCheckerboardField),
                                   kGiInitialReservoirArray);
        }
        NrcWriteFinalPathInfo(nrc, nrcPath, nrcThroughput, nrcRadiance);
        if (gRtxdiBridge.specularHitDistanceStorage != kNoneIndex)
        {
            storageTex2D<float, kImageFormatR16f>(gRtxdiBridge.specularHitDistanceStorage)[pixel] = 0.0;
        }
        return;
    }

    const PrimaryBounce bounce = samplePrimaryBounce(root, pixel);
    const RayDesc ray = bounce.ray;
    const float pdf = bounce.pdf;
    const bool isActive = bounce.isActive;

    RayHit hit = {};
    const bool isHit = isActive && traceClosest(root, ray, hit);

    RTXDI_GIReservoir reservoir = RTXDI_EmptyGIReservoir();
    float3 rawRadiance = float3(0.0, 0.0, 0.0);
    float4 rawWeightAndLum = float4(0.0, 0.0, 0.0, 0.0);
    RAB_Surface nrcSurface = {};
    float nrcHitDistance = 0.0;
    bool hasNrcHit = false;
    if (isHit)
    {
        const float primaryDistance = length(ray.Origin - gRtxdiBridge.cameraPos);
        const bool isSharcActive =
            isSharcPathCompiled &&
            (kIndirectCacheSpec == 2u || (root.sharcConstants != 0 && constants.giReferenceBounces == 0));

        float3 radiance = float3(0.0, 0.0, 0.0);
        RAB_Surface secondarySurface = {};
        if (isSharcActive)
        {
            const GpuSharcConstants sharc = loadSharcConstants(root);
            const SharcSdkParams sharcParams = sharcSdkParamsFrom(sharc);
            const float3 hitObjPos =
                hit.objectPos[0] + (hit.objectPos[1] - hit.objectPos[0]) * hit.barycentrics.x +
                (hit.objectPos[2] - hit.objectPos[0]) * hit.barycentrics.y;
            const float3 hitWorldPos = mul(hit.objectToWorld, float4(hitObjPos, 1.0));
            const bool isVoxelEligible = sharcCanQueryVoxel(sharcParams, hitWorldPos, hit.t, bounce.isSpecularLobe,
                                                            bounce.primaryRoughness);
            // SHaRC queries use geoNormal + albedo/f0/emissive: skip normal map/tangents/RNG when cache hits
            PathHit secondary = shadeRayHit(root, hit, ray, primaryDistance, false, !isVoxelEligible);
            bool isSharcCacheHit = false;
            if (isVoxelEligible && secondary.surface.isLit)
            {
                const SharcSdkHit hitData = sharcMakeHitData(sharc, secondary.surface.position,
                                                             secondary.surface.geoNormal,
                                                             secondary.surface.diffuseAlbedo,
                                                             secondary.surface.specularF0, secondary.emissive);
                float3 cachedRadiance = float3(0.0, 0.0, 0.0);
                if (sharcQueryCachedRadiance(sharcParams, hitData, cachedRadiance) &&
                    sharcIsFiniteFloat3(cachedRadiance))
                {
                    // SHaRC stores total outgoing radiance (direct + multi-bounce): skips secondaryDirectLight shadow ray
                    radiance = max(cachedRadiance, 0.0);
                    isSharcCacheHit = true;
                }
            }
            if (!isSharcCacheHit)
            {
                if (isVoxelEligible)
                {
                    secondary = shadeRayHit(root, hit, ray, primaryDistance, false, true);
                }
                RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(
                    pixel, constants.runtime.frameIndex, RTXDI_SECONDARY_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);
                RTXDI_RandomSamplerState coherentRng = initCoherentRandomSampler(
                    constants, pixel, constants.runtime.frameIndex,
                    RTXDI_SECONDARY_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);
                float3 spawnOrigin = safeSpawnPoint(hit, secondary.surface.geoNormal);
                RAB_Surface shadedSecondary = secondary.surface;
                if (!isRawIndirect && (constants.giFlags & kGiFlagSecondaryRoughnessFloor) != 0)
                {
                    shadedSecondary.roughness = max(shadedSecondary.roughness, kMinSecondaryRoughness);
                }
                radiance = secondary.emissive +
                           secondaryDirectLight(root, shadedSecondary, spawnOrigin, constants, rng, coherentRng,
                                                kIndirectSecondaryResamplingSpec);
                if (kIndirectSharcMultiBounceSpec && secondary.surface.isLit && sharc.maxQueryBounces > 1u)
                {
                    RTXDI_RandomSamplerState pathRng =
                        RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex, kSharcQueryPathSeed);
                    RAB_Surface curSurface = shadedSecondary;
                    float curPathLength = primaryDistance + hit.t;
                    float3 throughput = float3(1.0, 1.0, 1.0);
                    RayDesc nextRay;
                    nextRay.Origin = float3(0.0, 0.0, 0.0);
                    nextRay.Direction = float3(0.0, 0.0, 1.0);
                    nextRay.TMin = 0.0;
                    nextRay.TMax = kMissDistance;
                    for (uint bounceIdx = 2u; bounceIdx <= sharc.maxQueryBounces; ++bounceIdx)
                    {
                        if (!curSurface.isLit)
                        {
                            break;
                        }
                        const float3 u = float3(RTXDI_GetNextRandom(pathRng), RTXDI_GetNextRandom(pathRng),
                                                RTXDI_GetNextRandom(pathRng));
                        const BrdfSample brdf =
                            sampleBrdf(curSurface.normal, curSurface.diffuseAlbedo, curSurface.specularF0,
                                       curSurface.roughness, curSurface.viewDir, u);
                        if (brdf.pdf <= 0.0 || dot(curSurface.geoNormal, brdf.l) <= 0.0)
                        {
                            break;
                        }
                        throughput *= brdf.weight;
                        nextRay.Origin = spawnOrigin;
                        nextRay.Direction = brdf.l;
                        RayHit nextHit;
                        if (!traceClosest(root, nextRay, nextHit))
                        {
                            break;
                        }
                        const PathHit nextShaded = shadeRayHit(root, nextHit, nextRay, curPathLength);
                        curPathLength += nextHit.t;
                        const bool isNextSpecular = brdf.isSpecularLobe && any(curSurface.specularF0 > 0.0);
                        if (nextShaded.surface.isLit &&
                            sharcCanQueryVoxel(sharcParams, nextShaded.surface.position, nextHit.t, isNextSpecular,
                                               curSurface.roughness))
                        {
                            const SharcSdkHit nextHitData = sharcMakeHitData(
                                sharc, nextShaded.surface.position, nextShaded.surface.geoNormal,
                                nextShaded.surface.diffuseAlbedo, nextShaded.surface.specularF0, nextShaded.emissive);
                            float3 nextCached = float3(0.0, 0.0, 0.0);
                            if (sharcQueryCachedRadiance(sharcParams, nextHitData, nextCached) &&
                                sharcIsFiniteFloat3(nextCached))
                            {
                                radiance += throughput * max(nextCached, 0.0);
                                break;
                            }
                        }
                        spawnOrigin = safeSpawnPoint(nextHit, nextShaded.surface.geoNormal);
                        radiance += throughput *
                                    (nextShaded.emissive +
                                     directLightAt(root, nextShaded.surface, spawnOrigin, constants, rng, coherentRng));
                        curSurface = nextShaded.surface;
                    }
                }
            }
            secondarySurface = secondary.surface;
        }
        else
        {
            const PathHit secondary = shadeRayHit(root, hit, ray, primaryDistance);
            RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(
                pixel, constants.runtime.frameIndex, RTXDI_SECONDARY_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);
            RTXDI_RandomSamplerState coherentRng = initCoherentRandomSampler(
                constants, pixel, constants.runtime.frameIndex,
                RTXDI_SECONDARY_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);
            const float3 spawnOrigin = safeSpawnPoint(hit, secondary.surface.geoNormal);
            RAB_Surface shadedSecondary = secondary.surface;
            if (!isRawIndirect && (constants.giFlags & kGiFlagSecondaryRoughnessFloor) != 0)
            {
                shadedSecondary.roughness = max(shadedSecondary.roughness, kMinSecondaryRoughness);
            }
            radiance = secondary.emissive +
                       secondaryDirectLight(root, shadedSecondary, spawnOrigin, constants, rng, coherentRng,
                                            kIndirectSecondaryResamplingSpec);
            if (kIndirectReferenceSpec && constants.giReferenceBounces > 0)
            {
                RTXDI_RandomSamplerState pathRng =
                    RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex, kReferencePathSeed);
                radiance += referencePathRadiance(root, shadedSecondary, spawnOrigin, constants.giReferenceBounces,
                                                  primaryDistance + hit.t, constants, pathRng, rng, coherentRng);
            }
            secondarySurface = secondary.surface;
        }
        // scene-unit firefly suppression
        if ((constants.giFlags & kGiFlagFireflyClamp) != 0)
        {
            const float secondaryLuminance = luminance(radiance);
            if (secondaryLuminance > kMaxIndirectRadiance)
            {
                radiance *= kMaxIndirectRadiance / secondaryLuminance;
            }
        }
        // an unlit X2 reflects no light, so the cache has nothing to add
        const bool hasNrcQuery = isNrcPathCompiled && secondarySurface.isLit && root.cacheConstants != 0 &&
                                 bdaPtr<GpuNrcConstants>(root.cacheConstants)->counters != 0;
        if (isRawIndirect)
        {
            float3 primaryWeight = bounce.weight;
            if (kGlassShadowTransmittanceSpec && (root.glassFlags & kGlassFlagShadowTransmittance) != 0 &&
                (any(radiance > 0.0) || hasNrcQuery))
            {
                primaryWeight *= rawReconnectionTransmittance(root, ray.Origin, secondarySurface.position);
            }
            rawRadiance = radiance * primaryWeight;
            if (hasNrcQuery)
            {
                rawWeightAndLum = float4(min(primaryWeight, float3(65504.0, 65504.0, 65504.0)),
                                         min(luminance(radiance), 65504.0));
            }
        }
        else
        {
            const bool isZeroPlaceholder = luminance(radiance) < 1.0e-6 && !hasNrcQuery;
            const float3 samplePos =
                isZeroPlaceholder ? ray.Origin + ray.Direction * kMissDistance : secondarySurface.position;
            const float3 sampleNormal = isZeroPlaceholder ? -ray.Direction : secondarySurface.geoNormal;
            reservoir = RTXDI_MakeGIReservoir(samplePos, sampleNormal, radiance, pdf);
        }
        if (hasNrcQuery)
        {
            nrcSurface = secondarySurface;
            nrcHitDistance = hit.t;
            hasNrcHit = true;
        }
    }
    else if (bounce.isSampled && !isRawIndirect)
    {
        reservoir = RTXDI_MakeGIReservoir(ray.Origin + ray.Direction * kMissDistance, -ray.Direction,
                                          float3(0.0, 0.0, 0.0), pdf);
    }
    if (isRawIndirect)
    {
        storageTex2D<float4, kImageFormatRgba16f>(targets.indirectRadianceStorage)[pixel] = float4(rawRadiance, 1.0);
        if (isNrcPathCompiled && targets.rawIndirectWeightStorage != kNoneIndex)
        {
            storageTex2D<float4, kImageFormatRgba16f>(targets.rawIndirectWeightStorage)[pixel] = rawWeightAndLum;
        }
    }
    else
    {
        RTXDI_StoreGIReservoir(reservoir, constants.giReservoirBuffer,
                               RTXDI_PixelPosToReservoirPos(pixel, constants.runtime.activeCheckerboardField),
                               kGiInitialReservoirArray);
    }
    // deferred past traceClosest and secondaryDirectLight so NrcContext/NrcPathState stay out of live ray registers
    if (isNrcPathCompiled)
    {
        NrcContext nrc = nrcQueryContext(root, pixel);
        NrcPathState nrcPath = NrcCreatePathState(nrc.constants, 0.0);
        float3 nrcThroughput = float3(1.0, 1.0, 1.0);
        float3 nrcRadiance = float3(0.0, 0.0, 0.0);
        if (hasNrcHit && gNrcBridge.isActive)
        {
            NrcUpdateOnHit(nrc, nrcPath,
                           nrcSurfaceAttributes(nrc.constants, nrcSurface.position, nrcSurface.normal,
                                                nrcSurface.viewDir, nrcSurface.roughness, nrcSurface.diffuseAlbedo,
                                                nrcSurface.specularF0),
                           nrcHitDistance, 1, nrcThroughput, nrcRadiance);
        }
        else if (!isHit && bounce.isSampled && isActive)
        {
            NrcUpdateOnMiss(nrcPath);
        }
        NrcWriteFinalPathInfo(nrc, nrcPath, nrcThroughput, nrcRadiance);
    }
    // DLSS-RR's initial specular hit distance (m8 I16 phase 3): clamped to R16F max so hits in (65504, kMissDistance]
    // never overflow to +Inf; rtxdi_gi_shade and glass refine it when reuse or glass reflections take over
    if (gRtxdiBridge.specularHitDistanceStorage != kNoneIndex)
    {
        float specularHitDistance = 0.0;
        if (isActive && bounce.isSpecularLobe)
        {
            specularHitDistance = isHit ? min(hit.t, kMaxSpecularHitDistance) : kMaxSpecularHitDistance;
        }
        storageTex2D<float, kImageFormatR16f>(gRtxdiBridge.specularHitDistanceStorage)[pixel] = specularHitDistance;
    }
}
