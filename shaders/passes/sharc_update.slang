#define SHARC_UPDATE 1

#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "gi/sharc.slang"
#include "material/brdf.slang"
#include "raytracing/hit.slang"
#include "raytracing/payload.slang"
#include "raytracing/trace.slang"

// M4.3 Sparse screen-space SHaRC 1.8.3 update pass (dispatched at renderExtent / downscaleFactor).
// Traces 3..4 bounce paths with 1-ray Power-RIS NEE + previous-frame SHaRC cache resampling and
// accumulates radiance into the spatial hash grid via 64-bit BDA atomics.

static const uint kSharcFlagSkyEnabled    = 1u << 0;
static const uint kSharcFlagFireflyClamp  = 1u << 1;
static const uint kSharcFlagMaterialDemod = 1u << 2;

struct SharcUpdatePushData
{
    uint64_t frameRoot;
    uint64_t worldLights;
    uint64_t sharcData;
    uint64_t lightPresample;
    uint totalLightCount;
    uint flags;
    float maxBounceRadiance;
    float skyIntensity;
    float3 sunToLight;
    float pad0;
    float3 skyZenithColor;
    float pad1;
    float3 skyHorizonColor;
    float pad2;
    float3 sunRadiance;
    float pad3;
};

[[vk::push_constant]] ConstantBuffer<SharcUpdatePushData> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void sharcUpdateMain(uint3 tid : SV_DispatchThreadID)
{
    if (push.sharcData == 0)
    {
        return;
    }

    const GpuSharcData sd = sharcLoadData(push.sharcData);
    const uint2 updIdx = tid.xy;
    if (updIdx.x >= sd.updateWidth || updIdx.y >= sd.updateHeight || sd.capacity == 0u)
    {
        return;
    }

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    if (targets.renderWidth == 0u || targets.renderHeight == 0u)
    {
        return;
    }

    const GpuCameraData camera = loadCamera(root);
    const bool skyEnabled = (push.flags & kSharcFlagSkyEnabled) != 0u && push.skyIntensity > 0.0;
    const bool applyClamp = (push.flags & kSharcFlagFireflyClamp) != 0u && push.maxBounceRadiance > 0.0;
    const bool useDemod = (push.flags & kSharcFlagMaterialDemod) != 0u;

    PtRng rng = ptInitRng(updIdx, root.frameIndex, 0x51A8C3D7u);
    uint rayCounter = 0u;

    // Stratified jittered pixel selection mapping sparse update grid onto active render resolution
    const float2 tile = float2(targets.renderWidth, targets.renderHeight) /
        max(float2(sd.updateWidth, sd.updateHeight), float2(1.0, 1.0));
    const uint2 gBufferPix =
        min(uint2((float2(updIdx) + ptNextFloat2(rng)) * tile), uint2(targets.renderWidth - 1u, targets.renderHeight - 1u));

    const PtPrimarySurface primary = ptLoadPrimarySurface(camera, targets, int2(gBufferPix));
    if (!primary.valid)
    {
        return;
    }

    const SharcParameters sharcParams = sharcMakeParameters(sd);
    SharcState sharcState;
    SharcInit(sharcState);

    const uint maxBounces = clamp(sd.updateMaxBounces, 2u, 6u);

    // Bounce 0 starts directly at the primary G-buffer surface X1 (zero primary ray cost)
    float3 surfPos = primary.worldPos;
    float3 surfOriginOffset = primary.rayOriginOffset;
    float3 surfNormal = primary.worldNormal;
    float3 surfGeoNormal = primary.worldGeoNormal;
    float3 surfViewDir = primary.viewDir;
    float3 surfDiffuse = primary.diffuseAlbedo;
    float3 surfF0 = primary.f0;
    float surfRoughness = max(primary.roughness, sd.roughnessThreshold);
    float3 surfEmissive = float3(0.0, 0.0, 0.0);
    if (targets.emissiveSampled != kNoneIndex)
    {
        surfEmissive = max(tex2D(targets.emissiveSampled).Load(int3(int2(gBufferPix), 0)).rgb, float3(0.0, 0.0, 0.0));
    }

    float3 rayOrigin = surfOriginOffset;
    float3 rayDir = surfNormal;
    float prevRoughness = surfRoughness;
    float prevBrdfPdf = 0.0;

    for (uint bounce = 0u; bounce < maxBounces; ++bounce)
    {
        if (bounce > 0u)
        {
            ++rayCounter;
            const RayHit hit = traceClosest(root.tlas, rayOrigin, rayDir, 0.0, camera.farZ);
            if (!hit.hit)
            {
                float3 skyRad = float3(0.0, 0.0, 0.0);
                if (skyEnabled)
                {
                    skyRad = ptEvalProceduralSky(rayDir, push.sunToLight, push.skyZenithColor, push.skyHorizonColor,
                                                 push.skyIntensity, false, push.sunRadiance);
                    if (applyClamp)
                    {
                        skyRad = ptClampRadiance(skyRad, push.maxBounceRadiance);
                    }
                }
                SharcUpdateMiss(sharcParams, sharcState, skyRad);
                break;
            }

            const float coneSpread = hit.hitT * (0.015 + prevRoughness * 0.25);
            const float mipLod = clamp(log2(max(coneSpread, 1.0)), 0.0, 6.0);
            const DecodedHit hitSurf = decodeHit(root, hit, rayDir, mipLod);

            surfEmissive = max(hitSurf.material.emissive, float3(0.0, 0.0, 0.0));
            const bool hitUnlit = (hitSurf.material.flags & kMaterialFlagUnlit) != 0u;
            if (!hitUnlit && any(surfEmissive > float3(0.0, 0.0, 0.0)))
            {
                const float cosLight = dot(hitSurf.worldGeoNormal, -rayDir);
                if (cosLight <= 0.0)
                {
                    surfEmissive = float3(0.0, 0.0, 0.0);
                }
                else
                {
                    const bool hitDoubleSided = (hitSurf.material.flags & kMaterialFlagDoubleSided) != 0u;
                    surfEmissive *= ptEmissiveMisWeight(prevBrdfPdf, hit.hitT, hitSurf.worldTriArea, cosLight,
                                                        surfEmissive, hitDoubleSided, push.totalLightCount,
                                                        push.lightPresample);
                }
            }
            if (applyClamp)
            {
                surfEmissive = ptClampRadiance(surfEmissive, push.maxBounceRadiance);
            }
            if (hitUnlit)
            {
                SharcUpdateMiss(sharcParams, sharcState, surfEmissive);
                break;
            }

            surfPos = hitSurf.worldPos;
            surfOriginOffset = hitSurf.rayOriginOffset;
            surfNormal = hitSurf.worldNormal;
            surfGeoNormal = hitSurf.worldGeoNormal;
            surfViewDir = -rayDir;
            surfDiffuse = hitSurf.material.diffuseAlbedo;
            surfF0 = hitSurf.material.f0;
            surfRoughness = max(max(hitSurf.material.roughness, 0.045), sd.roughnessThreshold);
        }

        const BrdfSurface bs = makeBrdfSurface(surfNormal, surfDiffuse, surfF0, surfRoughness);
        float3 directRad = ptEvaluateBounceNee(root.tlas, push.worldLights, push.totalLightCount, push.lightPresample,
                                               surfPos, surfOriginOffset, surfNormal, surfGeoNormal, surfViewDir, bs,
                                               rng, rayCounter);
        if (applyClamp)
        {
            directRad = ptClampRadiance(directRad, push.maxBounceRadiance);
        }

        // SHARC_SEPARATE_EMISSIVE = 1: pass emissive in SharcHitData and direct-only in directRad
        const SharcHitData hitData = sharcMakeHitData(surfPos, surfGeoNormal, surfDiffuse, surfF0, surfEmissive, useDemod);
        if (!SharcUpdateHit(sharcParams, sharcState, hitData, directRad, ptNextFloat(rng)))
        {
            break;
        }

        if (bounce + 1u >= maxBounces)
        {
            break;
        }

        const BrdfSample nextSample = sampleBrdf(bs, surfViewDir, ptNextFloat3(rng));
        if (!nextSample.valid || dot(surfGeoNormal, nextSample.direction) <= 0.0)
        {
            break;
        }

        float3 segmentThroughput = nextSample.weight;
        if (!all(isfinite(segmentThroughput)) || brdfMax3(segmentThroughput) <= 1e-5)
        {
            break;
        }

        if (bounce >= 2u)
        {
            const float pSurvive = clamp(brdfMax3(segmentThroughput), 0.05, 0.95);
            if (ptNextFloat(rng) > pSurvive)
            {
                break;
            }
            segmentThroughput *= (1.0 / pSurvive);
        }

        SharcSetThroughput(sharcState, segmentThroughput);
        rayOrigin = surfOriginOffset;
        rayDir = nextSample.direction;
        prevRoughness = surfRoughness;
        prevBrdfPdf = nextSample.pdf;
    }
}
