import types;
import core.binding;
import core.blue_noise;
import core.dominant_lights;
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
// M9 Game Mode specialization constants (all off/0 on 1.0 presets -> 0 ALU/VGPR overhead)
[vk::constant_id(22)] const bool kGameStbnSpec = false;
[vk::constant_id(25)] const uint kGameIndirectSplitSpec = 0u;      // 0 = SingleLobe, 1 = SplitDiffSpec, 2 = Adaptive2Spp
[vk::constant_id(26)] const bool kGameMultiBounceSpec = false;     // true when RawPt indirectBounces > 1
[vk::constant_id(27)] const bool kGamePathRoughnessRegSpec = false;
[vk::constant_id(28)] const uint kGameSharcOptionsSpec = 0u;       // bit 0: GlossyBounce2, bit 1: AntiLeak
// M9F Phase D C5 / C9 specialization constants (0 overhead on 1.0 presets)
[vk::constant_id(33)] const bool kGameEarlyCacheDiffuseSpec = false;
[vk::constant_id(36)] const bool kGameIndirectCheckerboardSpec = false;
#define ENGINE_HOIST_RIS_BRDF (!kIndirectSecondaryResamplingSpec)

#include "lighting/rtxdi_bridge.slang"
#include "lighting/path_shading.slang"
#include "Rtxdi/GI/Reservoir.hlsli"
#include "Rtxdi/Utils/RandomSamplerPerPassSeeds.hlsli"
// NRC_QUERY=1 (CMakeLists.txt); mutually exclusive with SHaRC at runtime and via specialization constants
#include "gi/nrc_bridge.slang"
#include "gi/sharc_bridge.slang"

// indirect pass (spec/m4/g2_indirect_pass.md, M8.5 P3, M9.1–M9.4): traces bounce-1 (or 1..4 bounce RawPt) BRDF rays
// from the primary guide surface, shades hits with emission + secondary NEE + NRC/SHaRC tail, writes indirectRadiance
// directly (RawPt) or packs initial ReSTIR GI reservoirs, and writes DLSS-RR specular/diffuse hit distances and
// virtual-image reflection motion vectors.

static const uint kIndirectTile = 8; // matches src/render/vk_renderer.cpp kFullscreenTile

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

// RTXDI's per-pass seeds stop at 31; NRC update takes 41..42, SHaRC update takes 44..45
static const uint kReferencePathSeed = 43;
static const uint kSharcQueryPathSeed = 46;
static const uint kGameMultiBounceSeed = 47;
static const uint kGameAdaptiveSecondSeed = 48;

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

PrimaryBounce makeEmptyBounce()
{
    PrimaryBounce bounce;
    bounce.weight = float3(0.0, 0.0, 0.0);
    bounce.pdf = 0.0;
    bounce.primaryRoughness = 0.0;
    bounce.ray.Origin = float3(0.0, 0.0, 0.0);
    bounce.ray.Direction = float3(0.0, 0.0, 1.0);
    bounce.ray.TMin = 0.0;
    bounce.ray.TMax = kMissDistance;
    bounce.isSampled = false;
    bounce.isActive = false;
    bounce.isSpecularLobe = false;
    return bounce;
}

PrimaryBounce samplePrimaryBounceFromSurface(GpuFrameRoot root, RAB_Surface primary, uint2 pixel, uint frameIndex,
                                             uint seed, uint stbnDim)
{
    PrimaryBounce bounce = makeEmptyBounce();
    bounce.isSampled = RAB_IsSurfaceValid(primary) && primary.isLit;
    if (bounce.isSampled)
    {
        float3 u;
        if (kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex)
        {
            u = sampleStbn3(gRtxdiBridge.stbnTexture, pixel, frameIndex, stbnDim);
        }
        else
        {
            RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(pixel, frameIndex, seed);
            u = float3(RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng));
        }
        const BrdfSample brdf = sampleBrdf(primary.normal, primary.diffuseAlbedo, primary.specularF0,
                                           primary.roughness, primary.viewDir, u);
        bounce.weight = brdf.weight;
        bounce.pdf = brdf.pdf;
        bounce.primaryRoughness = primary.roughness;
        bounce.isActive = brdf.pdf > 0.0 && dot(primary.geoNormal, brdf.l) > 0.0;
        bounce.isSpecularLobe = brdf.isSpecularLobe && any(primary.specularF0 > 0.0);
        bounce.ray.Origin = rasterRayOrigin(primary);
        bounce.ray.Direction = brdf.l;
    }
    return bounce;
}

PrimaryBounce sampleSplitLobeBounce(GpuFrameRoot root, RAB_Surface primary, uint2 pixel, uint frameIndex,
                                    bool isSpecular, uint seed, uint stbnDim)
{
    PrimaryBounce bounce = makeEmptyBounce();
    bounce.isSampled = RAB_IsSurfaceValid(primary) && primary.isLit;
    if (bounce.isSampled)
    {
        float2 u2;
        if (kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex)
        {
            u2 = sampleStbn2(gRtxdiBridge.stbnTexture, pixel, frameIndex, stbnDim);
        }
        else
        {
            RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(pixel, frameIndex, seed);
            u2 = float2(RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng));
        }
        const BrdfSample brdf = isSpecular
            ? sampleSpecularBrdf(primary.normal, primary.specularF0, primary.roughness, primary.viewDir, u2)
            : sampleDiffuseBrdf(primary.normal, primary.diffuseAlbedo, primary.specularF0, primary.viewDir, u2);
        bounce.weight = brdf.weight;
        bounce.pdf = brdf.pdf;
        bounce.primaryRoughness = primary.roughness;
        bounce.isActive = brdf.pdf > 0.0 && dot(primary.geoNormal, brdf.l) > 0.0;
        bounce.isSpecularLobe = isSpecular && any(primary.specularF0 > 0.0);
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

NrcContext nrcQueryContext(GpuFrameRoot root, uint2 pixel)
{
    NrcConstants constants = nrcBridgeInit(root);
    constants.enableTerminationHeuristic = 0;
    const NrcBuffers buffers = {};
    return NrcCreateContext(constants, buffers, pixel);
}

// M9.2 / M9F.3 virtual-image reflection motion vector (render pixels from current to previous frame),
// reflecting the moving hit's displacement across the primary normal into virtual-image space.
float2 computeReflectionMotionVector(GpuFrameRoot root, GpuCameraData camera, float2 targetSize, float3 primaryPos,
                                     float3 primaryNormal, float3 viewDir, bool isHit, float hitT, float3 hitWorldPos,
                                     float3 hitPrevPos)
{
    if (!hasHistory(root))
    {
        return float2(0.0, 0.0);
    }
    if (isHit)
    {
        const float3 virtualCur = primaryPos - viewDir * hitT;
        const float3 disp = hitPrevPos - hitWorldPos;
        const float3 reflectedDisp = disp - 2.0 * dot(disp, primaryNormal) * primaryNormal;
        const float3 virtualPrev = virtualCur + reflectedDisp;
        const float4 curClip = mul(camera.viewProj, float4(virtualCur, 1.0));
        const float4 prevClip = mul(camera.prevViewProj, float4(virtualPrev, 1.0));
        if (curClip.w > 0.0 && prevClip.w > 0.0)
        {
            return (prevClip.xy / prevClip.w - curClip.xy / curClip.w) * 0.5 * targetSize;
        }
        return float2(0.0, 0.0);
    }
    // Virtual image of a point at infinity reflected in a static mirror lies along -viewDir at w = 0
    const float4 curClip = mul(camera.viewProj, float4(-viewDir, 0.0));
    const float4 prevClip = mul(camera.prevViewProj, float4(-viewDir, 0.0));
    if (curClip.w > 0.0 && prevClip.w > 0.0)
    {
        return (prevClip.xy / prevClip.w - curClip.xy / curClip.w) * 0.5 * targetSize;
    }
    return float2(0.0, 0.0);
}

struct BounceTraceResult
{
    bool isHit;
    float hitT;
    float3 x2Position;
    float3 x2PrevPosition;
    float3 radiance;
    RAB_Surface terminalSurface;
    float terminalHitDist;
    float3 terminalWeight;
    bool hasTerminalSurface;
};

// Traces and shades one primary indirect bounce (including SHaRC query/continuation, multi-bounce RawPt,
// path-space roughness regularization, and exposure-relative soft-knee firefly guard).
BounceTraceResult traceAndShadeBounce(GpuFrameRoot root, GpuRtxdiConstants constants, PrimaryBounce bounce,
                                      uint2 pixel, bool isRawIndirect, bool isNrcPathCompiled,
                                      bool isSharcPathCompiled, uint seedOffset, float maxIndirectRadiance,
                                      bool needHitPrevPos)
{
    BounceTraceResult res;
    res.isHit = false;
    res.hitT = 0.0;
    res.x2Position = float3(0.0, 0.0, 0.0);
    res.x2PrevPosition = float3(0.0, 0.0, 0.0);
    res.radiance = float3(0.0, 0.0, 0.0);
    res.terminalSurface = {};
    res.terminalHitDist = 0.0;
    res.terminalWeight = float3(1.0, 1.0, 1.0);
    res.hasTerminalSurface = false;

    if (!bounce.isActive)
    {
        return res;
    }
    RayHit hit = {};
    if (!traceClosest(root, bounce.ray, hit))
    {
        return res;
    }
    res.isHit = true;
    res.hitT = hit.t;

    const float3 hitObjPos =
        hit.objectPos[0] + (hit.objectPos[1] - hit.objectPos[0]) * hit.barycentrics.x +
        (hit.objectPos[2] - hit.objectPos[0]) * hit.barycentrics.y;
    const float3 hitWorldPos = mul(hit.objectToWorld, float4(hitObjPos, 1.0));
    if (needHitPrevPos)
    {
        const GpuRayInstance rayInst = bdaPtr<GpuRayInstance>(root.rayInstances)[hit.rayInstance];
        const GpuNodeInstance node = bdaPtr<GpuNodeInstance>(root.nodeInstances)[rayInst.nodeInstanceIndex];
        res.x2PrevPosition = mul(node.prevWorldMatrix, float4(hitObjPos, 1.0)).xyz;
    }

    const float primaryDistance = length(bounce.ray.Origin - gRtxdiBridge.cameraPos);
    const bool isSharcActive =
        isSharcPathCompiled &&
        (kIndirectCacheSpec == 2u || (root.sharcConstants != 0 && constants.giReferenceBounces == 0));
    const float roughFloor = kGamePathRoughnessRegSpec ? gamePathRoughnessFloor(root) : 0.0;

    float3 radiance = float3(0.0, 0.0, 0.0);
    RAB_Surface secondarySurface = {};
    float3 x2Position = float3(0.0, 0.0, 0.0);
    float3 terminalWeight = float3(1.0, 1.0, 1.0);
    float terminalHitDist = hit.t;
    bool hasTerminal = true;

    if (isSharcActive)
    {
        const GpuSharcConstants sharc = loadSharcConstants(root);
        const SharcSdkParams sharcParams = sharcSdkParamsFrom(sharc);
        const bool isAntiLeak = (kGameSharcOptionsSpec & 2u) != 0u;
        // M9F Phase D C5: on matte primary pixels (roughness > 0.65), relax SHaRC distance threshold to 0.25 * voxelSize
        // so matte walls hit the converged SHaRC cache directly and skip bounce-1 NEE shadow rays
        const bool isEarlyMatteCache =
            kGameEarlyCacheDiffuseSpec && !bounce.isSpecularLobe && bounce.primaryRoughness > 0.65;
        const bool isVoxelEligible =
            isEarlyMatteCache
                ? (hit.t > sharcVoxelSizeAt(sharcParams, hitWorldPos) * 0.25)
                : sharcCanQueryVoxel(sharcParams, hitWorldPos, hit.t, bounce.isSpecularLobe, bounce.primaryRoughness);
        PathHit secondary = shadeRayHit(root, hit, bounce.ray, primaryDistance, false, !isVoxelEligible);
        bool isSharcCacheHit = false;
        if (isVoxelEligible && secondary.surface.isLit)
        {
            const float3 queryPos =
                sharcApplyAntiLeakOffset(sharcParams, secondary.surface.position, secondary.surface.geoNormal,
                                         isAntiLeak);
            const SharcSdkHit hitData = sharcMakeHitData(sharc, queryPos, secondary.surface.geoNormal,
                                                         secondary.surface.diffuseAlbedo,
                                                         secondary.surface.specularF0, secondary.emissive);
            float3 cachedRadiance = float3(0.0, 0.0, 0.0);
            if (sharcQueryCachedRadiance(sharcParams, hitData, cachedRadiance) &&
                sharcIsFiniteFloat3(cachedRadiance))
            {
                radiance = max(cachedRadiance, 0.0);
                isSharcCacheHit = true;
            }
        }
        if (!isSharcCacheHit)
        {
            if (isVoxelEligible)
            {
                // M9F SO-15: only decode normal map on miss (skips redundant albedo/MR/emissive/draw loads)
                refineShadingNormalOnMiss(root, hit, bounce.ray, primaryDistance, secondary.surface);
            }
            RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(
                pixel, constants.runtime.frameIndex,
                RTXDI_SECONDARY_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED + seedOffset);
            RTXDI_RandomSamplerState coherentRng = initCoherentRandomSampler(
                constants, pixel, constants.runtime.frameIndex,
                RTXDI_SECONDARY_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED + seedOffset);
            float3 spawnOrigin = safeSpawnPoint(hit, secondary.surface.geoNormal);
            RAB_Surface shadedSecondary = secondary.surface;
            if (!isRawIndirect && (constants.giFlags & kGiFlagSecondaryRoughnessFloor) != 0)
            {
                shadedSecondary.roughness = max(shadedSecondary.roughness, kMinSecondaryRoughness);
            }
            if (kGamePathRoughnessRegSpec)
            {
                shadedSecondary.roughness = max(shadedSecondary.roughness, roughFloor);
            }
            radiance = secondary.emissive +
                       secondaryDirectLight(root, shadedSecondary, spawnOrigin, constants, rng, coherentRng,
                                            kIndirectSecondaryResamplingSpec);
            // M9.4 SHaRC glossy-only bounce-2: skip bounce 2 on diffuse rays (q=1 speed on diffuse, q=2 quality on glossy)
            const bool allowSharcContinue =
                ((kGameSharcOptionsSpec & 1u) == 0u) || bounce.isSpecularLobe || bounce.primaryRoughness < 0.45;
            if (kIndirectSharcMultiBounceSpec && allowSharcContinue && secondary.surface.isLit &&
                sharc.maxQueryBounces > 1u)
            {
                RTXDI_RandomSamplerState pathRng =
                    RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex, kSharcQueryPathSeed + seedOffset);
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
                    if (kGlassShadowTransmittanceSpec && (root.glassFlags & kGlassFlagShadowTransmittance) != 0)
                    {
                        throughput *= rawReconnectionTransmittance(root, nextRay.Origin, nextShaded.surface.position);
                    }
                    const bool isNextSpecular = brdf.isSpecularLobe && any(curSurface.specularF0 > 0.0);
                    if (nextShaded.surface.isLit &&
                        sharcCanQueryVoxel(sharcParams, nextShaded.surface.position, nextHit.t, isNextSpecular,
                                           curSurface.roughness))
                    {
                        const float3 nextQueryPos = sharcApplyAntiLeakOffset(
                            sharcParams, nextShaded.surface.position, nextShaded.surface.geoNormal, isAntiLeak);
                        const SharcSdkHit nextHitData = sharcMakeHitData(
                            sharc, nextQueryPos, nextShaded.surface.geoNormal, nextShaded.surface.diffuseAlbedo,
                            nextShaded.surface.specularF0, nextShaded.emissive);
                        float3 nextCached = float3(0.0, 0.0, 0.0);
                        if (sharcQueryCachedRadiance(sharcParams, nextHitData, nextCached) &&
                            sharcIsFiniteFloat3(nextCached))
                        {
                            radiance += throughput * max(nextCached, 0.0);
                            break;
                        }
                    }
                    spawnOrigin = safeSpawnPoint(nextHit, nextShaded.surface.geoNormal);
                    RAB_Surface nextSurf = nextShaded.surface;
                    if (kGamePathRoughnessRegSpec)
                    {
                        nextSurf.roughness = max(nextSurf.roughness, roughFloor);
                    }
                    radiance += throughput *
                                (nextShaded.emissive +
                                 directLightAt(root, nextSurf, spawnOrigin, constants, rng, coherentRng));
                    curSurface = nextSurf;
                }
            }
        }
        x2Position = secondary.surface.position;
        secondarySurface = secondary.surface;
    }
    else
    {
        const PathHit secondary = shadeRayHit(root, hit, bounce.ray, primaryDistance);
        RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(
            pixel, constants.runtime.frameIndex, RTXDI_SECONDARY_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED + seedOffset);
        RTXDI_RandomSamplerState coherentRng = initCoherentRandomSampler(
            constants, pixel, constants.runtime.frameIndex,
            RTXDI_SECONDARY_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED + seedOffset);
        float3 spawnOrigin = safeSpawnPoint(hit, secondary.surface.geoNormal);
        RAB_Surface shadedSecondary = secondary.surface;
        if (!isRawIndirect && (constants.giFlags & kGiFlagSecondaryRoughnessFloor) != 0)
        {
            shadedSecondary.roughness = max(shadedSecondary.roughness, kMinSecondaryRoughness);
        }
        if (kGamePathRoughnessRegSpec)
        {
            shadedSecondary.roughness = max(shadedSecondary.roughness, roughFloor);
        }
        // M9F Phase D C5: on matte primary pixels (roughness > 0.65), cap bounce-1 NEE candidates to 2 and skip
        // multi-bounce continuation (terminating directly into NRC at bounce 1)
        const bool isEarlyMatteNrc =
            kGameEarlyCacheDiffuseSpec && !bounce.isSpecularLobe && bounce.primaryRoughness > 0.65;
        radiance = secondary.emissive +
                   secondaryDirectLight(root, shadedSecondary, spawnOrigin, constants, rng, coherentRng,
                                        kIndirectSecondaryResamplingSpec, isEarlyMatteNrc ? 2u : 0u);
        x2Position = secondary.surface.position;
        secondarySurface = secondary.surface;

        if (kIndirectReferenceSpec && constants.giReferenceBounces > 0)
        {
            RTXDI_RandomSamplerState pathRng =
                RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex, kReferencePathSeed + seedOffset);
            radiance += referencePathRadiance(root, shadedSecondary, spawnOrigin, constants.giReferenceBounces,
                                              primaryDistance + hit.t, constants, pathRng, rng, coherentRng);
        }
        // M9.4 configurable multi-bounce RawPt (2..4 bounces), terminating into NRC on the final hit when active
        else if (kGameMultiBounceSpec && isRawIndirect && !isEarlyMatteNrc)
        {
            const uint maxBounces = gameIndirectBounces(root);
            if (maxBounces > 1u && shadedSecondary.isLit)
            {
                RTXDI_RandomSamplerState pathRng =
                    RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex, kGameMultiBounceSeed + seedOffset);
                RAB_Surface curSurface = shadedSecondary;
                float curPathLength = primaryDistance + hit.t;
                float3 throughput = float3(1.0, 1.0, 1.0);
                RayDesc nextRay;
                nextRay.TMin = 0.0;
                nextRay.TMax = kMissDistance;
                for (uint b = 2u; b <= maxBounces; ++b)
                {
                    if (!curSurface.isLit)
                    {
                        hasTerminal = false;
                        break;
                    }
                    const float3 u = float3(RTXDI_GetNextRandom(pathRng), RTXDI_GetNextRandom(pathRng),
                                            RTXDI_GetNextRandom(pathRng));
                    const BrdfSample brdf =
                        sampleBrdf(curSurface.normal, curSurface.diffuseAlbedo, curSurface.specularF0,
                                   curSurface.roughness, curSurface.viewDir, u);
                    if (brdf.pdf <= 0.0 || dot(curSurface.geoNormal, brdf.l) <= 0.0)
                    {
                        hasTerminal = false;
                        break;
                    }
                    throughput *= brdf.weight;
                    nextRay.Origin = spawnOrigin;
                    nextRay.Direction = brdf.l;
                    RayHit nextHit;
                    if (!traceClosest(root, nextRay, nextHit))
                    {
                        hasTerminal = false;
                        break;
                    }
                    const PathHit nextShaded = shadeRayHit(root, nextHit, nextRay, curPathLength);
                    curPathLength += nextHit.t;
                    if (kGlassShadowTransmittanceSpec && (root.glassFlags & kGlassFlagShadowTransmittance) != 0)
                    {
                        throughput *= rawReconnectionTransmittance(root, nextRay.Origin, nextShaded.surface.position);
                    }
                    spawnOrigin = safeSpawnPoint(nextHit, nextShaded.surface.geoNormal);
                    RAB_Surface nextSurf = nextShaded.surface;
                    if (kGamePathRoughnessRegSpec)
                    {
                        nextSurf.roughness = max(nextSurf.roughness, roughFloor);
                    }
                    radiance += throughput *
                                (nextShaded.emissive +
                                 directLightAt(root, nextSurf, spawnOrigin, constants, rng, coherentRng));
                    curSurface = nextSurf;
                    // keep un-roughened terminal surface for NRC query (matches 1-bounce path and nrc_update)
                    secondarySurface = nextShaded.surface;
                    terminalHitDist = nextHit.t;
                    terminalWeight = throughput;
                    hasTerminal = nextShaded.surface.isLit;
                }
            }
        }
    }

    if ((constants.giFlags & kGiFlagFireflyClamp) != 0)
    {
        radiance = softKneeClampRadiance(radiance, maxIndirectRadiance);
    }

    res.x2Position = x2Position;
    res.radiance = radiance;
    // M9F SO-6: strip 112 B RAB_Surface live state from BounceTraceResult when neither NRC nor ReSTIR GI needs it
    if (isNrcPathCompiled || !isRawIndirect)
    {
        res.terminalSurface = secondarySurface;
        res.terminalHitDist = terminalHitDist;
        res.terminalWeight = terminalWeight;
        res.hasTerminalSurface = hasTerminal && secondarySurface.isLit;
    }
    return res;
}

// M9.4 adaptive edge/disocclusion check for AdaptiveTwoSpp (zero extra rays: reads disocclusion & 4 cardinal neighbors)
bool isHighVarianceEdgePixel(GpuTargets targets, uint2 pixel, RAB_Surface primary)
{
    if (targets.disocclusionMaskStorage != kNoneIndex)
    {
        if (storageTex2D<float, kImageFormatR16f>(targets.disocclusionMaskStorage)[pixel] > 0.5)
        {
            return true;
        }
    }
    const int2 maxPx = int2(targets.renderSize) - 1;
    const int2 ipx = int2(pixel);
    const float invDepth = 1.0 / max(primary.viewDepth, 1.0e-4);
    const int2 offsets[4] = {int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1)};
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        const int2 nb = clamp(ipx + offsets[i], int2(0, 0), maxPx);
        const uint4 nbPacked = uint4Tex2D(targets.current.sampled[kGuideSurface]).Load(int3(nb, 0));
        if (nbPacked.x == 0u)
        {
            return true;
        }
        const float relD = abs(asfloat(nbPacked.x) - primary.viewDepth) * invDepth;
        const float nDot = dot(unpackOct16(nbPacked.y), primary.normal);
        if (relD > 0.08 || nDot < 0.85)
        {
            return true;
        }
    }
    return false;
}

[shader("compute")]
[numthreads(kIndirectTile, kIndirectTile, 1)]
void indirectMain(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    // uniform exposure read for exposure-relative soft-knee firefly guard (M9F G2)
    const float rawExposure =
        WaveIsFirstLane() ? storageTex2D<float, kImageFormatR32f>(targets.exposureStorage)[uint2(0, 0)] : 0.0;
    const float exposureVal = WaveReadLaneFirst(rawExposure);
    const float maxIndirectRadiance =
        kMaxIndirectRadiance / ((isfinite(exposureVal) && exposureVal > 1.0e-4) ? exposureVal : 1.0);
    rtxdiBridgeInit(root);
    if (kGameSecondaryDominantSpec)
    {
        // Only bounce-1 secondaryDirectLight activates dominant-2 fixtures; bounce-2+ directLightAt stays pure RIS
        gRtxdiBridge.activeDominantCount = 0u;
    }
    const uint2 numGroups = (gRtxdiBridge.renderSize + kIndirectTile - 1u) / kIndirectTile;
    const uint2 pixel = swizzleTile2D(groupId.xy, numGroups, threadId.xy, kIndirectTile);
    if (any(pixel >= gRtxdiBridge.renderSize))
    {
        return;
    }
    const GpuRtxdiConstants constants = loadRtxdiConstants(root);
    const bool isRawIndirect =
        kIndirectModeSpec == 2u ? ((root.frameFlags & kFrameFlagRawIndirect) != 0) : (kIndirectModeSpec == 1u);
    const bool isNrcPathCompiled = (kIndirectCacheSpec == 1u) || (kIndirectCacheSpec == 3u);
    const bool isSharcPathCompiled = (kIndirectCacheSpec == 2u) || (kIndirectCacheSpec == 3u);

    // M9F Phase D C9: checkerboard indirect bounce-1 traces alternating pixels; combine.slang bilateral-fills alpha=0
    if (kGameIndirectCheckerboardSpec && isRawIndirect &&
        (((pixel.x ^ pixel.y ^ (constants.runtime.frameIndex & 1u)) & 1u) != 0u))
    {
        storageTex2D<float4, kImageFormatRgba16f>(targets.indirectRadianceStorage)[pixel] =
            float4(0.0, 0.0, 0.0, 0.0);
        if (targets.indirectSpecularStorage != kNoneIndex)
        {
            storageTex2D<float4, kImageFormatRgba16f>(targets.indirectSpecularStorage)[pixel] =
                float4(0.0, 0.0, 0.0, 0.0);
        }
        if (isNrcPathCompiled)
        {
            if (targets.rawIndirectWeightStorage != kNoneIndex)
            {
                storageTex2D<float4, kImageFormatRgba16f>(targets.rawIndirectWeightStorage)[pixel] =
                    float4(0.0, 0.0, 0.0, 0.0);
            }
            NrcContext nrc = nrcQueryContext(root, pixel);
            NrcPathState nrcPath = NrcCreatePathState(nrc.constants, 0.0);
            NrcWriteFinalPathInfo(nrc, nrcPath, float3(1.0, 1.0, 1.0), float3(0.0, 0.0, 0.0));
        }
        if (gRtxdiBridge.specularHitDistanceStorage != kNoneIndex)
        {
            storageTex2D<float, kImageFormatR16f>(gRtxdiBridge.specularHitDistanceStorage)[pixel] = 0.0;
        }
        if (targets.diffuseHitDistanceStorage != kNoneIndex)
        {
            storageTex2D<float, kImageFormatR16f>(targets.diffuseHitDistanceStorage)[pixel] = 0.0;
        }
        if (targets.reflectionMotionVectorsStorage != kNoneIndex)
        {
            const float2 primaryMv = tex2D(targets.current.sampled[kGuideMotion]).Load(int3(pixel, 0)).xy;
            storageTex2D<float2, kImageFormatRg16f>(targets.reflectionMotionVectorsStorage)[pixel] = primaryMv;
        }
        return;
    }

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
            if (targets.indirectSpecularStorage != kNoneIndex)
            {
                storageTex2D<float4, kImageFormatRgba16f>(targets.indirectSpecularStorage)[pixel] =
                    float4(0.0, 0.0, 0.0, 1.0);
            }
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
        if (targets.diffuseHitDistanceStorage != kNoneIndex)
        {
            storageTex2D<float, kImageFormatR16f>(targets.diffuseHitDistanceStorage)[pixel] = 0.0;
        }
        if (targets.reflectionMotionVectorsStorage != kNoneIndex)
        {
            storageTex2D<float2, kImageFormatRg16f>(targets.reflectionMotionVectorsStorage)[pixel] = float2(0.0, 0.0);
        }
        return;
    }

    const RAB_Surface primary = RAB_GetGBufferSurface(int2(pixel), false);
    const bool isPrimaryLit = RAB_IsSurfaceValid(primary) && primary.isLit;
    const uint frameIndex = constants.runtime.frameIndex;
    const bool hasNrcEngine =
        isNrcPathCompiled && root.cacheConstants != 0 && bdaPtr<GpuNrcConstants>(root.cacheConstants)->counters != 0;

    RTXDI_GIReservoir reservoir = RTXDI_EmptyGIReservoir();
    float3 rawDiffuseRadiance = float3(0.0, 0.0, 0.0);
    float3 rawSpecularRadiance = float3(0.0, 0.0, 0.0);
    float4 rawWeightAndLum = float4(0.0, 0.0, 0.0, 0.0);
    float nrcWeightSum = 0.0;
    float selectedNrcProb = 0.0;
    float3 selectedNrcW = float3(0.0, 0.0, 0.0);
    float selectedNrcLum = 0.0;
    bool selectedNrcIsSpecular = false;
    RAB_Surface nrcSurface = {};
    float nrcHitDistance = 0.0;
    bool hasNrcHit = false;
    bool hasPrimaryMiss = false;

    float specHitDistSum = 0.0;
    float specHitCount = 0.0;
    float diffHitDistSum = 0.0;
    float diffHitCount = 0.0;
    float2 reflMotion = float2(0.0, 0.0);
    bool hasReflMotion = false;
    const bool writeReflMv = targets.reflectionMotionVectorsStorage != kNoneIndex;
    const GpuCameraData camera = writeReflMv ? loadCamera(root) : (GpuCameraData)0;
    const float2 targetSize = float2(targets.renderSize);

    // M9.4 / M9F G2 / C4: Split Diffuse + Specular path (gated by maxSpecTraceRoughness), plus true 2nd independent
    // split sample on high-variance edge & newly disoccluded pixels under AdaptiveTwoSpp (kGameIndirectSplitSpec == 2)
    const float maxSplitRough = min(0.85, gameMaxSpecTraceRoughness(root));
    const bool doSplitLobes = kGameIndirectSplitSpec != 0u && isRawIndirect && isPrimaryLit &&
                              primary.roughness < maxSplitRough && any(primary.specularF0 > 0.0) &&
                              luminance(primary.diffuseAlbedo) > 0.0 &&
                              brdfSpecularProbability(primary.normal, primary.diffuseAlbedo, primary.specularF0,
                                                      primary.viewDir) >= 0.05;
    const bool doAdaptiveExtra = kGameIndirectSplitSpec == 2u && isRawIndirect && isPrimaryLit &&
                                 isHighVarianceEdgePixel(targets, pixel, primary);
    // Single call site to traceAndShadeBounce keeps SPIR-V compile fast and VGPR count low across all specializations.
    // When kGameIndirectSplitSpec == 0 (all 1.0 presets), passCount is compile-time 1 and the loop vanishes.
    const uint sppCount = (kGameIndirectSplitSpec == 2u && doAdaptiveExtra) ? 2u : 1u;
    const uint lobesPerSpp = (kGameIndirectSplitSpec != 0u && doSplitLobes) ? 2u : 1u;
    const uint passCount = kGameIndirectSplitSpec == 0u ? 1u : (sppCount * lobesPerSpp);
    const float sppScale = sppCount == 2u ? 0.5 : 1.0;

    for (uint passIdx = 0u; passIdx < passCount; ++passIdx)
    {
        const uint sppIdx = lobesPerSpp == 2u ? (passIdx >> 1u) : passIdx;
        const bool isSpecPass = doSplitLobes && ((passIdx & 1u) != 0u);
        const uint seedOffset = sppIdx * 37u + (isSpecPass ? 19u : 0u);
        const uint stbnSlot = sppIdx * 2u + (isSpecPass ? 1u : 0u);
        const uint primarySeed = sppIdx == 0u
            ? (RTXDI_GI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED + (isSpecPass ? 19u : 0u))
            : (kGameAdaptiveSecondSeed + (isSpecPass ? 19u : 0u));

        PrimaryBounce bounce;
        if (doSplitLobes)
        {
            bounce = sampleSplitLobeBounce(root, primary, pixel, frameIndex, isSpecPass, primarySeed, stbnSlot);
        }
        else
        {
            bounce = samplePrimaryBounceFromSurface(root, primary, pixel, frameIndex, primarySeed, stbnSlot);
        }

        const bool needHitPrevPos = writeReflMv && bounce.isSpecularLobe && primary.roughness <= 0.35 && !hasReflMotion;
        const BounceTraceResult res = traceAndShadeBounce(
            root, constants, bounce, pixel, isRawIndirect, isNrcPathCompiled, isSharcPathCompiled, seedOffset,
            maxIndirectRadiance, needHitPrevPos);

        if (res.isHit)
        {
            const bool hasNrcQuery = hasNrcEngine && isNrcPathCompiled && res.hasTerminalSurface;
            if (isRawIndirect)
            {
                float3 primaryWeight = bounce.weight;
                if (kGlassShadowTransmittanceSpec && (root.glassFlags & kGlassFlagShadowTransmittance) != 0 &&
                    (any(res.radiance > 0.0) || hasNrcQuery))
                {
                    primaryWeight *= rawReconnectionTransmittance(root, bounce.ray.Origin, res.x2Position);
                }
                const float3 weightedBounce = (res.radiance * primaryWeight) * sppScale;
                if (bounce.isSpecularLobe)
                {
                    rawSpecularRadiance += weightedBounce;
                }
                else
                {
                    rawDiffuseRadiance += weightedBounce;
                }
                if (hasNrcQuery)
                {
                    // Unbiased weighted reservoir sampling for the single per-pixel NRC query across 1..4 passes:
                    // E[candW * (nrcWeightSum / candProb) * NRC(hit)] = sum_p candW_p * NRC(hit_p), channel-bounded
                    const float3 candW = primaryWeight * res.terminalWeight * sppScale;
                    const float candProb = max(max(candW.r, max(candW.g, candW.b)), 1.0e-6);
                    nrcWeightSum += candProb;
                    bool selectCand = !hasNrcHit;
                    if (hasNrcHit)
                    {
                        float uSel;
                        if (kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex)
                        {
                            uSel = sampleStbn4(gRtxdiBridge.stbnTexture, pixel, frameIndex, stbnSlot).w;
                        }
                        else
                        {
                            RTXDI_RandomSamplerState selRng =
                                RTXDI_InitRandomSampler(pixel, frameIndex, kGameAdaptiveSecondSeed + 1u + passIdx);
                            uSel = RTXDI_GetNextRandom(selRng);
                        }
                        selectCand = (uSel * nrcWeightSum) < candProb;
                    }
                    if (selectCand)
                    {
                        selectedNrcW = candW;
                        selectedNrcProb = candProb;
                        selectedNrcLum = min(luminance(res.radiance), 65504.0);
                        selectedNrcIsSpecular = bounce.isSpecularLobe;
                        nrcSurface = res.terminalSurface;
                        nrcHitDistance = res.terminalHitDist;
                        hasNrcHit = true;
                    }
                }
            }
            else
            {
                const bool isZeroPlaceholder = luminance(res.radiance) < 1.0e-6 && !hasNrcQuery;
                const float3 samplePos =
                    isZeroPlaceholder ? bounce.ray.Origin + bounce.ray.Direction * kMissDistance
                                      : res.terminalSurface.position;
                const float3 sampleNormal =
                    isZeroPlaceholder ? -bounce.ray.Direction : res.terminalSurface.geoNormal;
                reservoir = RTXDI_MakeGIReservoir(samplePos, sampleNormal, res.radiance, bounce.pdf);
                if (hasNrcQuery)
                {
                    nrcSurface = res.terminalSurface;
                    nrcHitDistance = res.terminalHitDist;
                    hasNrcHit = true;
                }
            }
        }
        else if (bounce.isSampled)
        {
            if (!isRawIndirect)
            {
                reservoir = RTXDI_MakeGIReservoir(bounce.ray.Origin + bounce.ray.Direction * kMissDistance,
                                                  -bounce.ray.Direction, float3(0.0, 0.0, 0.0), bounce.pdf);
            }
            if (passIdx == 0u)
            {
                hasPrimaryMiss = bounce.isActive;
            }
        }

        if (bounce.isActive)
        {
            // M9F.3 hit-distance stabilization: clamp extreme grazing specular hit.t outliers
            const float maxSpecDist = min(max(primary.viewDepth * 8.0, 32.0), kMaxSpecularHitDistance);
            const float clampedDist =
                res.isHit ? min(res.hitT, bounce.isSpecularLobe ? maxSpecDist : kMaxSpecularHitDistance)
                          : kMaxSpecularHitDistance;
            if (bounce.isSpecularLobe)
            {
                specHitDistSum += clampedDist;
                specHitCount += 1.0;
                if (writeReflMv && !hasReflMotion && primary.roughness <= 0.35)
                {
                    reflMotion = computeReflectionMotionVector(root, camera, targetSize, primary.position,
                                                               primary.normal, primary.viewDir, res.isHit, res.hitT,
                                                               res.x2Position, res.x2PrevPosition);
                    hasReflMotion = true;
                }
            }
            else
            {
                diffHitDistSum += clampedDist;
                diffHitCount += 1.0;
            }
        }
    }

    // M9F.3 / A11: roughness-gated reflection MVs smoothstep-blended to primary surface MV over [0.20, 0.35],
    // falling back to primary surface MV on rough surfaces or diffuse-picked Single Lobe frames (never zero)
    if (writeReflMv)
    {
        const float2 primaryMv = tex2D(targets.current.sampled[kGuideMotion]).Load(int3(pixel, 0)).xy;
        if (!hasReflMotion)
        {
            reflMotion = primaryMv;
        }
        else if (primary.roughness > 0.20)
        {
            const float blend = smoothstep(0.20, 0.35, primary.roughness);
            reflMotion = lerp(reflMotion, primaryMv, blend);
        }
    }

    const float specularHitDistance = specHitCount > 0.0 ? (specHitDistSum / specHitCount) : 0.0;
    const float diffuseHitDistance = diffHitCount > 0.0 ? (diffHitDistSum / diffHitCount) : 0.0;
    const bool splitIndirect = targets.indirectSpecularStorage != kNoneIndex;
    if (hasNrcHit && isRawIndirect)
    {
        const float3 finalNrcW = selectedNrcW * (nrcWeightSum / selectedNrcProb);
        const float encodedLum = selectedNrcIsSpecular ? -max(selectedNrcLum, 1.0e-4) : selectedNrcLum;
        rawWeightAndLum = float4(min(finalNrcW, float3(65504.0, 65504.0, 65504.0)), encodedLum);
    }

    if (isRawIndirect)
    {
        if (splitIndirect)
        {
            storageTex2D<float4, kImageFormatRgba16f>(targets.indirectRadianceStorage)[pixel] =
                float4(rawDiffuseRadiance, 1.0);
            storageTex2D<float4, kImageFormatRgba16f>(targets.indirectSpecularStorage)[pixel] =
                float4(rawSpecularRadiance, 1.0);
        }
        else
        {
            storageTex2D<float4, kImageFormatRgba16f>(targets.indirectRadianceStorage)[pixel] =
                float4(rawDiffuseRadiance + rawSpecularRadiance, 1.0);
        }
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
        else if (hasPrimaryMiss)
        {
            NrcUpdateOnMiss(nrcPath);
        }
        NrcWriteFinalPathInfo(nrc, nrcPath, nrcThroughput, nrcRadiance);
    }

    if (gRtxdiBridge.specularHitDistanceStorage != kNoneIndex)
    {
        storageTex2D<float, kImageFormatR16f>(gRtxdiBridge.specularHitDistanceStorage)[pixel] =
            isfinite(specularHitDistance) ? clamp(specularHitDistance, 0.0, 65504.0) : 0.0;
    }
    if (targets.diffuseHitDistanceStorage != kNoneIndex)
    {
        storageTex2D<float, kImageFormatR16f>(targets.diffuseHitDistanceStorage)[pixel] =
            isfinite(diffuseHitDistance) ? clamp(diffuseHitDistance, 0.0, 65504.0) : 0.0;
    }
    if (writeReflMv)
    {
        const float2 safeReflMv = all(isfinite(reflMotion)) ? reflMotion : float2(0.0, 0.0);
        storageTex2D<float2, kImageFormatRg16f>(targets.reflectionMotionVectorsStorage)[pixel] = safeReflMv;
    }
}
