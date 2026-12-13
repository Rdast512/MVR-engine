#include "types.slang"
#include "core/binding.slang"
#include "core/debug.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "material/brdf.slang"
#include "raytracing/hit.slang"
#include "raytracing/payload.slang"
#include "raytracing/trace.slang"

// M4.1 Full-resolution raw uncorrelated 1-bounce (and multi-bounce ground truth) indirect path tracing.
// Reads G-buffer primary surface X1, traces GGX VNDF / cosine bounce rays via RayQuery, evaluates 1-ray NEE
// + emissive + sky at bounce hits, and writes indirectRadiance, specHitDistance (DLSS-RR), combinedRadiance,
// and optional exposure-normalized NRD demodulated indirect diffuse/specular.

static const uint kPtFlagDirectActive   = 1u << 0;
static const uint kPtFlagWriteNrdDemod  = 1u << 1;
static const uint kPtFlagWriteDebugView = 1u << 2;
static const uint kPtFlagSkyEnabled     = 1u << 3;
static const uint kPtFlagFireflyClamp   = 1u << 4;

struct PathTracePushData
{
    uint64_t frameRoot;
    uint64_t worldLights;
    uint totalLightCount;
    uint maxBounces;
    uint rrStartBounce;
    uint flags;

    uint directRadianceSampled;
    uint indirectRadianceStorage;
    uint specHitDistStorage;
    uint combinedRadianceStorage;

    uint indirectDemodDiffStorage;
    uint indirectDemodSpecStorage;
    float demodExposure;
    float maxBounceRadiance;

    float3 sunToLight;
    float skyIntensity;
    float3 skyZenithColor;
    float pad0;
    float3 skyHorizonColor;
    float pad1;
    float3 sunRadiance;
    float pad2;
};

[[vk::push_constant]] ConstantBuffer<PathTracePushData> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void pathtraceMain(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pix = tid.xy;
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    if (pix.x >= targets.renderWidth || pix.y >= targets.renderHeight)
    {
        return;
    }

    const GpuCameraData camera = loadCamera(root);
    const PtPrimarySurface primary = ptLoadPrimarySurface(camera, targets, int2(pix));
    const bool directActive = (push.flags & kPtFlagDirectActive) != 0u && push.directRadianceSampled != kNoneIndex;
    const bool skyEnabled = (push.flags & kPtFlagSkyEnabled) != 0u && push.skyIntensity > 0.0;
    const bool writeNrd = (push.flags & kPtFlagWriteNrdDemod) != 0u;
    const bool applyClamp = (push.flags & kPtFlagFireflyClamp) != 0u && push.maxBounceRadiance > 0.0;

    // Sky pixel: evaluate primary procedural sky for combinedRadiance; zero indirect and hit distance
    if (!primary.valid)
    {
        float3 combined = float3(0.0, 0.0, 0.0);
        if (primary.unlit)
        {
            combined = (targets.emissiveSampled != kNoneIndex)
                           ? max(tex2D(targets.emissiveSampled).Load(int3(int2(pix), 0)).rgb, float3(0.0, 0.0, 0.0))
                           : float3(0.0, 0.0, 0.0);
        }
        else if (skyEnabled)
        {
            float3 rayOrigin;
            float3 rayDir;
            float tNear;
            float tFar;
            computePrimaryRay(camera, pix, uint2(targets.renderWidth, targets.renderHeight), rayOrigin, rayDir, tNear,
                              tFar);
            combined = ptEvalProceduralSky(rayDir, push.sunToLight, push.skyZenithColor, push.skyHorizonColor,
                                           push.skyIntensity, true, push.sunRadiance);
        }

        rwTex2DFloat4(push.indirectRadianceStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
        rwTex2DFloat(push.specHitDistStorage)[pix] = 0.0;
        rwTex2DFloat4(push.combinedRadianceStorage)[pix] = float4(combined, 0.0);
        if (writeNrd && push.indirectDemodDiffStorage != kNoneIndex && push.indirectDemodSpecStorage != kNoneIndex)
        {
            rwTex2DFloat4(push.indirectDemodDiffStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
            rwTex2DFloat4(push.indirectDemodSpecStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
        }
        if ((push.flags & kPtFlagWriteDebugView) != 0u && targets.resolvedColorStorage != kNoneIndex)
        {
            rwTex2DFloat4(targets.resolvedColorStorage)[pix] = float4(0.0, 0.0, 0.0, 1.0);
        }
        return;
    }

    PtRng rng = ptInitRng(pix, root.frameIndex, 0x9E3779B9u);
    uint rayCounter = 0u;

    // Sample bounce-1 direction from primary surface X1 using exact glTF GGX VNDF + cosine BSDF mixture
    const BrdfSurface primaryBs =
        makeBrdfSurface(primary.worldNormal, primary.diffuseAlbedo, primary.f0, primary.roughness);
    const BrdfSample firstSample = sampleBrdf(primaryBs, primary.viewDir, ptNextFloat3(rng));

    float3 indirectDiff = float3(0.0, 0.0, 0.0);
    float3 indirectSpec = float3(0.0, 0.0, 0.0);
    float bounce1HitDist = 0.0;
    float specHitDist = 0.0;

    if (firstSample.valid && dot(primary.worldGeoNormal, firstSample.direction) > 0.0)
    {
        const bool primaryIsSpecular = (firstSample.lobe != kBrdfLobeDiffuse);
        float3 throughputDiff = firstSample.diffuseWeight;
        float3 throughputSpec = firstSample.specularWeight;
        float3 throughput = firstSample.weight;

        float3 rayOrigin = primary.rayOriginOffset;
        float3 rayDir = firstSample.direction;
        float prevRoughness = primary.roughness;

        const uint bounces = clamp(push.maxBounces, 1u, 8u);
        for (uint bounce = 0u; bounce < bounces; ++bounce)
        {
            ++rayCounter;
            const RayHit hit = traceClosest(root.tlas, rayOrigin, rayDir, 0.0, camera.farZ);
            if (!hit.hit)
            {
                if (skyEnabled)
                {
                    // Omit sun disk on indirect bounces because directional sun is already evaluated via NEE
                    const float3 skyRad = ptEvalProceduralSky(rayDir, push.sunToLight, push.skyZenithColor,
                                                              push.skyHorizonColor, push.skyIntensity, false,
                                                              push.sunRadiance);
                    indirectDiff += throughputDiff * skyRad;
                    indirectSpec += throughputSpec * skyRad;
                }
                if (bounce == 0u)
                {
                    bounce1HitDist = min(camera.farZ, 10000.0);
                    if (primaryIsSpecular)
                    {
                        specHitDist = min(camera.farZ, 10000.0);
                    }
                }
                break;
            }

            if (bounce == 0u)
            {
                bounce1HitDist = clamp(hit.hitT, 0.001, 65504.0);
                if (primaryIsSpecular)
                {
                    specHitDist = bounce1HitDist;
                }
            }

            // Roughness + distance-scaled mip LOD keeps secondary texture fetches cache-coherent and alias-free
            const float coneSpread = hit.hitT * (0.015 + prevRoughness * 0.25);
            const float mipLod = clamp(log2(max(coneSpread, 1.0)), 0.0, 6.0);
            const DecodedHit hitSurf = decodeHit(root, hit, rayDir, mipLod);

            float3 hitEmission = max(hitSurf.material.emissive, float3(0.0, 0.0, 0.0));
            const float3 hitViewDir = -rayDir;
            const float hitRoughness = max(hitSurf.material.roughness, 0.045);

            // Unlit surfaces emit only; lit surfaces evaluate 1-ray NEE + optional subsequent bounces
            float3 hitRadiance = hitEmission;
            const bool hitUnlit = (hitSurf.material.flags & kMaterialFlagUnlit) != 0u;
            if (!hitUnlit)
            {
                const BrdfSurface hitBs = makeBrdfSurface(hitSurf.worldNormal, hitSurf.material.diffuseAlbedo,
                                                          hitSurf.material.f0, hitRoughness);
                hitRadiance += ptEvaluateBounceNee(root.tlas, push.worldLights, push.totalLightCount, hitSurf.worldPos,
                                                   hitSurf.rayOriginOffset, hitSurf.worldNormal, hitSurf.worldGeoNormal,
                                                   hitViewDir, hitBs, rng, rayCounter);

                indirectDiff += throughputDiff * hitRadiance;
                indirectSpec += throughputSpec * hitRadiance;

                if (bounce + 1u >= bounces)
                {
                    // M4.2 (NRC query) and M4.3 (SHaRC inline query) hook into this terminal hit X2
                    break;
                }

                const BrdfSample nextSample = sampleBrdf(hitBs, hitViewDir, ptNextFloat3(rng));
                if (!nextSample.valid || dot(hitSurf.worldGeoNormal, nextSample.direction) <= 0.0)
                {
                    break;
                }

                throughputDiff *= nextSample.weight;
                throughputSpec *= nextSample.weight;
                throughput *= nextSample.weight;

                // Unbiased Russian roulette starting at rrStartBounce (default 2)
                if (bounce + 1u >= push.rrStartBounce)
                {
                    const float pSurvive = clamp(brdfMax3(throughput), 0.05, 0.95);
                    if (ptNextFloat(rng) > pSurvive)
                    {
                        break;
                    }
                    const float invP = 1.0 / pSurvive;
                    throughputDiff *= invP;
                    throughputSpec *= invP;
                    throughput *= invP;
                }

                rayOrigin = hitSurf.rayOriginOffset;
                rayDir = nextSample.direction;
                prevRoughness = hitRoughness;
            }
            else
            {
                indirectDiff += throughputDiff * hitRadiance;
                indirectSpec += throughputSpec * hitRadiance;
                break;
            }
        }
    }

    indirectDiff = all(isfinite(indirectDiff)) ? max(indirectDiff, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
    indirectSpec = all(isfinite(indirectSpec)) ? max(indirectSpec, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);

    if (applyClamp)
    {
        indirectDiff = ptClampRadiance(indirectDiff, push.maxBounceRadiance);
        indirectSpec = ptClampRadiance(indirectSpec, push.maxBounceRadiance);
    }

    const float3 indirectTotal = indirectDiff + indirectSpec;
    rwTex2DFloat4(push.indirectRadianceStorage)[pix] = float4(indirectTotal, bounce1HitDist);
    rwTex2DFloat(push.specHitDistStorage)[pix] = specHitDist;

    // Combine with direct + emissive (directRadiance already includes emissive when direct is active)
    float3 baseHdr = float3(0.0, 0.0, 0.0);
    if (directActive)
    {
        baseHdr = tex2D(push.directRadianceSampled).Load(int3(int2(pix), 0)).rgb;
        baseHdr = all(isfinite(baseHdr)) ? max(baseHdr, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
    }
    else if (targets.emissiveSampled != kNoneIndex)
    {
        baseHdr = max(tex2D(targets.emissiveSampled).Load(int3(int2(pix), 0)).rgb, float3(0.0, 0.0, 0.0));
    }

    rwTex2DFloat4(push.combinedRadianceStorage)[pix] = float4(baseHdr + indirectTotal, bounce1HitDist);

    if (writeNrd && push.indirectDemodDiffStorage != kNoneIndex && push.indirectDemodSpecStorage != kNoneIndex)
    {
        const float3 diffFactor = max(primary.diffuseAlbedo, float3(0.03, 0.03, 0.03));
        const float3 specFactor = max(primary.specGuide, float3(0.03, 0.03, 0.03));
        const float expScale = push.demodExposure;
        const float diffHit = max(bounce1HitDist, 0.001);
        const float specHit = (specHitDist > 0.0) ? specHitDist : diffHit;
        rwTex2DFloat4(push.indirectDemodDiffStorage)[pix] = float4((indirectDiff / diffFactor) * expScale, diffHit);
        rwTex2DFloat4(push.indirectDemodSpecStorage)[pix] = float4((indirectSpec / specFactor) * expScale, specHit);
    }

    if ((push.flags & kPtFlagWriteDebugView) != 0u && targets.resolvedColorStorage != kNoneIndex)
    {
        const uint param = debugParam(root);
        const float scale = debugScale(root);
        const uint channel = debugChannel(root);
        float3 outColor = float3(0.0, 0.0, 0.0);

        if (param == 1u)
        {
            outColor = debugApplyChannel(float4(indirectDiff * scale, 1.0), channel);
        }
        else if (param == 2u)
        {
            outColor = debugApplyChannel(float4(indirectSpec * scale, 1.0), channel);
        }
        else if (param == 3u)
        {
            outColor = debugHeatmap(specHitDist * 0.05 * scale);
        }
        else
        {
            outColor = debugApplyChannel(float4(indirectTotal * scale, 1.0), channel);
        }
        rwTex2DFloat4(targets.resolvedColorStorage)[pix] = float4(outColor, 1.0);
    }
}
