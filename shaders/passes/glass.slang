import types;
import core.binding;
import core.counters;
import core.frame;
import core.math;
import geometry.hit;
import material.brdf;
import material.pbr;
import lighting.glass;
import raytracing.trace;

[vk::constant_id(6)] const bool kGlassSecondaryResamplingSpec = true;
[vk::constant_id(22)] const bool kGameStbnSpec = false;
// M9F Phase D C7: 0 = Full, 1 = Fast (<=2 layers, Lambert X2), 2 = Minimal (1 layer, Lambert X2, no shadow trans.)
[vk::constant_id(35)] const uint kGameGlassModeSpec = 0u;
#define ENGINE_HOIST_RIS_BRDF (!kGlassSecondaryResamplingSpec || kGameGlassModeSpec != 0u)

#include "lighting/rtxdi_bridge.slang"
#include "lighting/path_shading.slang"
#include "Rtxdi/Utils/RandomSamplerPerPassSeeds.hlsli"

// glass pass (m8 I13 §2, the RTXDI FullSample's GlassPass after its compositing): after combine, before DLSS-RR. Each
// pixel's camera ray walks the glass in front of its vis-buffer surface, front to back, and noisyColor becomes
// sum_i (prod_j<i T_j)(E_i + R_i + D_i) + (prod_i T_i) noisyColor. Glass is not rasterized, so the guides already
// describe the surface behind it (vk_gltf_renderer's primary surface replacement for clear glass)

static const uint kGlassTile = 8; // matches src/render/vk_renderer.cpp kFullscreenTile
// RTXDI's per-pass seeds stop at 31; NRC takes 41 and 42, the GI reference 43, GI decorrelation 44
static const uint kGlassLightSeed = 45;

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

// a layer's mirror ray, shaded as X2 of the indirect pass: emission (including light triangles, since the glass
// surface never samples direct specular reflections) and one sampled light, no indirect light and no sky until M7's
// environment light (C-I13-2). coneDistance: camera to the glass hit
float3 reflectedRadiance(GpuFrameRoot root, GpuRtxdiConstants constants, float3 glassSpawn, GlassLayer layer,
                         float3 direction, float coneDistance, inout RTXDI_RandomSamplerState rng,
                         inout RTXDI_RandomSamplerState coherentRng, out float reflectedDistance,
                         out float3 reflectedWorldPos, out float3 reflectedPrevPos, out bool isReflectedHit)
{
    reflectedDistance = 0.0;
    reflectedWorldPos = layer.position;
    reflectedPrevPos = layer.position;
    isReflectedHit = false;
    RayDesc mirror;
    mirror.Direction = reflect(direction, layer.normal);
    // normal mapping can tilt the mirror direction below the glass plane
    if (dot(mirror.Direction, layer.geoNormal) <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    mirror.Origin = glassSpawn;
    mirror.TMin = 0.0;
    mirror.TMax = kMissDistance;
    RayHit reflected = {};
    if (!traceClosest(root, mirror, reflected))
    {
        reflectedDistance = kMaxSpecularHitDistance;
        return float3(0.0, 0.0, 0.0);
    }
    isReflectedHit = true;
    reflectedDistance = min(reflected.t, kMaxSpecularHitDistance);
    const float3 hitObjPos =
        reflected.objectPos[0] + (reflected.objectPos[1] - reflected.objectPos[0]) * reflected.barycentrics.x +
        (reflected.objectPos[2] - reflected.objectPos[0]) * reflected.barycentrics.y;
    reflectedWorldPos = mul(reflected.objectToWorld, float4(hitObjPos, 1.0));
    const GpuRayInstance rayInst = bdaPtr<GpuRayInstance>(root.rayInstances)[reflected.rayInstance];
    const GpuNodeInstance node = bdaPtr<GpuNodeInstance>(root.nodeInstances)[rayInst.nodeInstanceIndex];
    reflectedPrevPos = mul(node.prevWorldMatrix, float4(hitObjPos, 1.0)).xyz;
    const PathHit x2 = shadeRayHit(root, reflected, mirror, coneDistance, true, kGameGlassModeSpec == 0u);
    const float3 spawnOrigin = safeSpawnPoint(reflected, x2.surface.geoNormal);
    if (kGameGlassModeSpec != 0u)
    {
        // M9F Phase D C7: Fast/Minimal glass evaluates reflected X2 via Lambert NEE without secondary resampling
        return x2.emissive + lambertLightAt(root, x2.surface, spawnOrigin, constants, rng, coherentRng);
    }
    return x2.emissive +
           secondaryDirectLight(root, x2.surface, spawnOrigin, constants, rng, coherentRng,
                                kGlassSecondaryResamplingSpec);
}

// the layer's diffuse share lit by one sampled light, Lambert only
float3 diffuseShare(GpuFrameRoot root, GpuRtxdiConstants constants, float3 glassSpawn, GlassLayer layer,
                    float3 direction, float hitDistance, inout RTXDI_RandomSamplerState rng,
                    inout RTXDI_RandomSamplerState coherentRng)
{
    RAB_Surface surface = RAB_EmptySurface();
    surface.position = layer.position;
    surface.viewDepth = hitDistance;
    surface.normal = layer.normal;
    surface.roughness = 1.0;
    surface.geoNormal = layer.geoNormal;
    surface.viewDir = -direction;
    surface.diffuseAlbedo = layer.diffuseWeight;
    surface.specularF0 = float3(0.0, 0.0, 0.0);
    surface.isLit = true;
    return lambertLightAt(root, surface, glassSpawn, constants, rng, coherentRng);
}

[shader("compute")]
[numthreads(kGlassTile, kGlassTile, 1)]
void glassMain(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    rtxdiBridgeInit(root);
    const uint2 numGroups = (gRtxdiBridge.renderSize + kGlassTile - 1u) / kGlassTile;
    const uint2 pixel = swizzleTile2D(groupId.xy, numGroups, threadId.xy, kGlassTile);
    if (kGameDominantLightsSpec)
    {
        // Only reflected X2 secondaryDirectLight activates dominant-2 fixtures; lambertLightAt stays pure NEE-AT/RIS
        gRtxdiBridge.activeDominantCount = 0u;
    }
    if (any(pixel >= gRtxdiBridge.renderSize))
    {
        return;
    }
    const GpuTargets targets = loadTargets(root);
    const GpuCameraData camera = loadCamera(root);
    const uint flags = root.glassFlags;

    // jittered vis-buffer ray from the precomputed camera basis; only viewDepth is needed from the surface behind
    const float3 rayDirScaled = camera.rayOrigin + float(pixel.x) * camera.rayDx + float(pixel.y) * camera.rayDy;
    const float rayDirLenSq = dot(rayDirScaled, rayDirScaled);
    const float invRayDirLen = rsqrt(rayDirLenSq);
    const float rayDirLen = rayDirLenSq * invRayDirLen;
    const float behindDepth = asfloat(uintTex2D(targets.current.sampled[kGuideSurface]).Load(int3(pixel, 0)).x);
    const float maxDepth = behindDepth > 0.0 ? min(behindDepth, camera.farZ) : camera.farZ;

    RayDesc ray;
    ray.Origin = camera.cameraPos + rayDirScaled * camera.nearZ;
    ray.Direction = rayDirScaled * invRayDirLen;
    ray.TMin = 0.0;
    ray.TMax = max(maxDepth - camera.nearZ, 0.0) * rayDirLen;

    // Defer ray-cone setup until a glass hit actually occurs (skipped on 75-95% of pixels); keep GpuRtxdiConstants
    // read-only inside the hit branch so Slang never materializes the 1.9 KB struct in local memory (C-F1-3)
    float originDistance = 0.0;
    float coneSpread = 0.0;
    float coneWidth = 0.0;
    bool hasGlassSetup = false;

    RTXDI_RandomSamplerState rng = {};
    RTXDI_RandomSamplerState coherentRng = {};
    const RayScene scene = loadRayScene(root);
    float3 throughput = float3(1.0, 1.0, 1.0);
    float3 overlay = float3(0.0, 0.0, 0.0);
    float3 reflection = float3(0.0, 0.0, 0.0);
    // I13 §4 variant b: the layers' albedo seen by DLSS-RR, each behind the throughput of the layers before it
    float3 glassDiffuseAlbedo = float3(0.0, 0.0, 0.0);
    float3 glassSpecAlbedo = float3(0.0, 0.0, 0.0);
    float glassReflectionDistance = 0.0;
    float3 glassReflectionPos = float3(0.0, 0.0, 0.0);
    float3 glassReflectionNormal = float3(0.0, 0.0, 1.0);
    float3 glassReflectedWorldPos = float3(0.0, 0.0, 0.0);
    float3 glassReflectedPrevPos = float3(0.0, 0.0, 0.0);
    float3 glassFirstPos = float3(0.0, 0.0, 0.0);
    float3 glassFirstPrevPos = float3(0.0, 0.0, 0.0);
    float glassFirstHitDistance = 0.0;
    bool glassReflectionIsHit = false;
    bool hasGlassReflection = false;
    float travelled = 0.0;
    uint layers = 0;
    bool isEarlyStop = false;
    // back faces of single-sided glass pass without counting as a layer
    // M9F Phase D C7: cap max layers by glassMode (Full = root.glassMaxLayers, Fast <= 2, Minimal = 1)
    const uint effectiveMaxLayers =
        kGameGlassModeSpec == 2u ? 1u : (kGameGlassModeSpec == 1u ? min(root.glassMaxLayers, 2u) : root.glassMaxLayers);
    for (uint step = 0; step < kGlassHitsPerLayer * effectiveMaxLayers && layers < effectiveMaxLayers; ++step)
    {
        RayHit hit;
        if (ray.TMax <= 0.0 || !traceClosest(scene, ray, kRayMaskGlass, hit))
        {
            break;
        }
        if (!hasGlassSetup)
        {
            originDistance = camera.nearZ * rayDirLen;
            const float cosine = min(invRayDirLen, 1.0);
            coneSpread = pixelSpreadAngle(camera, float2(gRtxdiBridge.renderSize)) * cosine * sqrt(cosine);
            coneWidth = originDistance * coneSpread;
            hasGlassSetup = true;
        }
        RayCone cone;
        cone.spread = coneSpread;
        cone.width = coneWidth + coneSpread * travelled;
        GlassLayer layer;
        if (evaluateGlassLayer(root, hit, ray.Direction, cone, layer))
        {
            const GpuRtxdiConstants constants = loadRtxdiConstants(root);
            if (layers == 0)
            {
                if (kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex)
                {
                    // M9F.4 STBN blue-noise spatial decorrelation on glass sampling seeds
                    const float2 stbn = sampleStbn2(gRtxdiBridge.stbnTexture, pixel, constants.runtime.frameIndex, 6u);
                    const uint stbnSalt = uint(stbn.x * 65535.0) ^ (uint(stbn.y * 65535.0) << 16u);
                    rng = RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex ^ stbnSalt, kGlassLightSeed);
                }
                else
                {
                    rng = RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex, kGlassLightSeed);
                }
                coherentRng = initCoherentRandomSampler(constants, pixel, constants.runtime.frameIndex, kGlassLightSeed);
            }
            ++layers;
            const float hitDistance = originDistance + travelled + hit.t;
            if (layers == 1u && targets.disocclusionMaskStorage != kNoneIndex)
            {
                const GpuRayInstance glassInst = bdaPtr<GpuRayInstance>(root.rayInstances)[hit.rayInstance];
                const GpuNodeInstance glassNode =
                    bdaPtr<GpuNodeInstance>(root.nodeInstances)[glassInst.nodeInstanceIndex];
                const float3 glassObjPos =
                    hit.objectPos[0] + (hit.objectPos[1] - hit.objectPos[0]) * hit.barycentrics.x +
                    (hit.objectPos[2] - hit.objectPos[0]) * hit.barycentrics.y;
                glassFirstPos = layer.position;
                glassFirstPrevPos = mul(glassNode.prevWorldMatrix, float4(glassObjPos, 1.0)).xyz;
                glassFirstHitDistance = hitDistance;
            }
            float3 terms = float3(0.0, 0.0, 0.0);
            if ((flags & kGlassFlagEmission) != 0)
            {
                // primary camera hit: never direct-light sampled, so emissive glass adds its full emission
                terms += layer.emission;
            }
            const bool doReflection = (flags & kGlassFlagReflection) != 0 && any(layer.reflectance > 0.0);
            const bool doDiffuse = (flags & kGlassFlagDiffuseShare) != 0 && any(layer.diffuseWeight > 0.0);
            if (doReflection || doDiffuse)
            {
                const bool mirrorValid = doReflection && dot(reflect(ray.Direction, layer.normal), layer.geoNormal) > 0.0;
                if (mirrorValid || doDiffuse)
                {
                    const float3 glassSpawn = safeSpawnPoint(hit, layer.geoNormal);
                    if (mirrorValid)
                    {
                        float reflectedDistance = 0.0;
                        float3 reflWorldPos = layer.position;
                        float3 reflPrevPos = layer.position;
                        bool reflHit = false;
                        const float3 reflected = layer.reflectance * reflectedRadiance(root, constants, glassSpawn, layer,
                                                                                       ray.Direction, hitDistance, rng,
                                                                                       coherentRng, reflectedDistance,
                                                                                       reflWorldPos, reflPrevPos,
                                                                                       reflHit);
                        if (!hasGlassReflection && reflectedDistance > 0.0)
                        {
                            glassReflectionDistance = reflectedDistance;
                            glassReflectionPos = layer.position;
                            glassReflectionNormal = layer.normal;
                            glassReflectedWorldPos = reflWorldPos;
                            glassReflectedPrevPos = reflPrevPos;
                            glassReflectionIsHit = reflHit;
                            hasGlassReflection = true;
                        }
                        reflection += throughput * reflected;
                        terms += reflected;
                    }
                    if (doDiffuse)
                    {
                        terms += diffuseShare(root, constants, glassSpawn, layer, ray.Direction, hitDistance, rng,
                                              coherentRng);
                    }
                }
            }
            overlay += throughput * terms;
            glassDiffuseAlbedo += throughput * layer.diffuseWeight;
            glassSpecAlbedo += throughput * layer.reflectance;
            throughput *= layer.transmittance;
            if (luminance(throughput) < kGlassMinThroughput)
            {
                isEarlyStop = true;
                break;
            }
        }
        travelled += hit.t;
        advancePastGlass(ray, hit);
    }

    // M8.5 P3: skip all waveCount atomics for waves with zero glass pixels, and cap layer bins at wave max
    const uint maxWaveLayers = WaveActiveMax(layers);
    if (maxWaveLayers > 0)
    {
        GpuGlassCounters* counters = bdaPtr<GpuGlassCounters>(root.glassCounters);
        waveCount(counters.pixels, layers > 0);
        waveCount(counters.earlyStops, isEarlyStop);
        // the cap was reached with throughput left; glass may or may not follow
        waveCount(counters.capped, layers == root.glassMaxLayers && !isEarlyStop);
        [unroll]
        for (uint n = 0; n < kGlassMaxLayersLimit; ++n)
        {
            if (n < maxWaveLayers)
            {
                waveCount(counters.layerPixels[n], layers == n + 1);
            }
        }
    }

    // every pixel: DLSS-RR reads these images in place of the albedo guides (RenderTargets::glassAlbedo)
    if ((flags & kGlassFlagBlendGuides) != 0)
    {
        const float4 diffuseBehind = tex2D(targets.current.sampled[kGuideDiffuseAlbedo]).Load(int3(pixel, 0));
        const float3 specBehind = tex2D(targets.current.sampled[kGuideSpecAlbedo]).Load(int3(pixel, 0)).rgb;
        // formats: RenderTargets kGuideFormats
        storageTex2D<float4, kImageFormatRgba8>(targets.glassDiffuseAlbedoStorage)[pixel] =
            float4(saturate(throughput * diffuseBehind.rgb + glassDiffuseAlbedo), diffuseBehind.a);
        storageTex2D<float3, kImageFormatR11g11b10f>(targets.glassSpecAlbedoStorage)[pixel] =
            saturate(throughput * specBehind + glassSpecAlbedo);
        const bool isGlassSpecDominant =
            hasGlassReflection && luminance(glassSpecAlbedo) >= luminance(throughput * specBehind);
        if (targets.specularHitDistanceStorage != kNoneIndex && hasGlassReflection)
        {
            const float behindDistance =
                storageTex2D<float, kImageFormatR16f>(targets.specularHitDistanceStorage)[pixel];
            if (behindDistance <= 0.0 || isGlassSpecDominant)
            {
                storageTex2D<float, kImageFormatR16f>(targets.specularHitDistanceStorage)[pixel] =
                    glassReflectionDistance;
            }
        }
        // M9F.4: write virtual-image reflection motion vectors for dominant glass reflections (moving objects included)
        if (isGlassSpecDominant)
        {
            const float3 virtualCur = glassReflectionIsHit
                ? (glassReflectionPos + ray.Direction * glassReflectionDistance)
                : float3(0.0, 0.0, 0.0);
            const float4 curClip = glassReflectionIsHit ? mul(camera.viewProj, float4(virtualCur, 1.0))
                                                        : mul(camera.viewProj, float4(ray.Direction, 0.0));
            if (targets.dlssDepthStorage != kNoneIndex && glassReflectionIsHit && curClip.w > 0.0)
            {
                storageTex2D<float, kImageFormatR32f>(targets.dlssDepthStorage)[pixel] =
                    clamp(curClip.z / curClip.w, 0.0, 1.0);
            }
            float2 glassReflMv = float2(0.0, 0.0);
            if (hasHistory(root))
            {
                const float2 targetSize = float2(targets.renderSize);
                if (glassReflectionIsHit)
                {
                    const float3 disp = glassReflectedPrevPos - glassReflectedWorldPos;
                    const float3 reflectedDisp = disp - 2.0 * dot(disp, glassReflectionNormal) * glassReflectionNormal;
                    const float3 virtualPrev = virtualCur + reflectedDisp;
                    const float4 prevClip = mul(camera.prevViewProj, float4(virtualPrev, 1.0));
                    if (curClip.w > 0.0 && prevClip.w > 0.0)
                    {
                        glassReflMv = (prevClip.xy / prevClip.w - curClip.xy / curClip.w) * 0.5 * targetSize;
                    }
                }
                else
                {
                    const float4 prevClip = mul(camera.prevViewProj, float4(ray.Direction, 0.0));
                    if (curClip.w > 0.0 && prevClip.w > 0.0)
                    {
                        glassReflMv = (prevClip.xy / prevClip.w - curClip.xy / curClip.w) * 0.5 * targetSize;
                    }
                }
            }
            const float2 safeGlassMv = all(isfinite(glassReflMv)) ? glassReflMv : float2(0.0, 0.0);
            if (targets.reflectionMotionVectorsStorage != kNoneIndex)
            {
                storageTex2D<float2, kImageFormatRg16f>(targets.reflectionMotionVectorsStorage)[pixel] = safeGlassMv;
            }
            if (targets.disocclusionMaskStorage != kNoneIndex)
            {
                const float2 prevPos = float2(pixel) + safeGlassMv;
                const bool outOfBounds =
                    any(prevPos < float2(0.0, 0.0)) || any(prevPos >= float2(targets.renderSize));
                const float3 glassDelta = glassFirstPos - glassFirstPrevPos;
                const bool movedGlass =
                    dot(glassDelta, glassDelta) > 1.0e-6 * max(glassFirstHitDistance * glassFirstHitDistance, 1.0);
                if (!hasHistory(root) || outOfBounds || movedGlass)
                {
                    storageTex2D<float, kImageFormatR16f>(targets.disocclusionMaskStorage)[pixel] = 1.0;
                }
            }
        }
    }
    if (layers > 0u && targets.disocclusionMaskStorage != kNoneIndex)
    {
        const float3 glassDelta = glassFirstPos - glassFirstPrevPos;
        if (!hasHistory(root) ||
            dot(glassDelta, glassDelta) > 1.0e-6 * max(glassFirstHitDistance * glassFirstHitDistance, 1.0))
        {
            storageTex2D<float, kImageFormatR16f>(targets.disocclusionMaskStorage)[pixel] = 1.0;
        }
    }

    // RenderTargets::kNoisyColorFormat
    const uint color = targets.noisyColorStorage;
    // the Glass debug view shows the pass's own terms in place of the color (DebugView::Glass); alpha: the layer
    // count, for the guide capture's throughput check
    if ((root.debugView & kDebugViewModeMask) == kDebugViewGlass)
    {
        const bool isReflectionShown = (root.debugView & kDebugViewFlagGlassReflection) != 0;
        storageTex2D<float4, kImageFormatRgba16f>(color)[pixel] =
            float4(isReflectionShown ? reflection : throughput, float(layers));
        return;
    }
    if (layers == 0)
    {
        return;
    }
    const float3 behindColor = storageTex2D<float4, kImageFormatRgba16f>(color)[pixel].rgb;
    // M8.2 BUG-E5: match combine.slang's dlssInputScale (root.exposure) on glass overlay when != 1.0
    const float3 scaledOverlay = root.exposure != 1.0 ? overlay * max(root.exposure, 1e-6) : overlay;
    const float3 composited = scaledOverlay + throughput * behindColor;
    float3 clean = float3(isfinite(composited.r) ? max(composited.r, 0.0) : 0.0,
                          isfinite(composited.g) ? max(composited.g, 0.0) : 0.0,
                          isfinite(composited.b) ? max(composited.b, 0.0) : 0.0);
    const float maxChannel = max(clean.r, max(clean.g, clean.b));
    if (maxChannel > kMaxSpecularHitDistance)
    {
        clean *= (kMaxSpecularHitDistance / maxChannel);
    }
    storageTex2D<float4, kImageFormatRgba16f>(color)[pixel] = float4(clean, 1.0);
}
