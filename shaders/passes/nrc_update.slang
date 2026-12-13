#define ENABLE_NRC 1
#define NRC_UPDATE 1

#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "gi/nrc.slang"
#include "material/brdf.slang"
#include "raytracing/hit.slang"
#include "raytracing/payload.slang"
#include "raytracing/trace.slang"

// M4.2 Sparse screen-space NRC 0.16 training pass (dispatched at usedTrainingExtent).
// Traces multi-bounce paths from stratified G-buffer pixels with 1-ray Power-RIS NEE + emissive + sky
// and applies the M4 §4 zero-radiance sentinel vertex before NrcUpdateOnMiss under includeDirectLighting = false.

static const uint kNrcUpdateFlagSkyEnabled   = 1u << 0;
static const uint kNrcUpdateFlagFireflyClamp = 1u << 1;

struct NrcUpdatePushData
{
    uint64_t frameRoot;
    uint64_t worldLights;
    uint64_t nrcData;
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

[[vk::push_constant]] ConstantBuffer<NrcUpdatePushData> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void nrcUpdateMain(uint3 tid : SV_DispatchThreadID)
{
    if (push.nrcData == 0)
    {
        return;
    }

    const GpuNrcData nrcData = nrcLoadData(push.nrcData);
    const uint2 trainIdx = tid.xy;
    if (trainIdx.x >= nrcData.usedTrainingWidth || trainIdx.y >= nrcData.usedTrainingHeight)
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
    const bool skyEnabled = (push.flags & kNrcUpdateFlagSkyEnabled) != 0u && push.skyIntensity > 0.0;
    const bool applyClamp = (push.flags & kNrcUpdateFlagFireflyClamp) != 0u && push.maxBounceRadiance > 0.0;

    PtRng rng = ptInitRng(trainIdx, root.frameIndex, 0xA511E9B3u);
    uint rayCounter = 0u;

    const NrcBuffers nrcBuffers = nrcMakeBuffers(nrcData);
    const NrcContext nrcCtx = NrcCreateContext(nrcData.constants, nrcBuffers, trainIdx);
    NrcPathState nrcState = NrcCreatePathState(nrcData.constants, ptNextFloat(rng));

    const uint2 gBufferPix = nrcSelectSparsePixel(
        trainIdx, uint2(nrcData.usedTrainingWidth, nrcData.usedTrainingHeight),
        uint2(targets.renderWidth, targets.renderHeight), rng);
    const PtPrimarySurface primary = ptLoadPrimarySurface(camera, targets, int2(gBufferPix));

    float3 throughput = float3(1.0, 1.0, 1.0);
    float3 radiance = float3(0.0, 0.0, 0.0);

    if (!primary.valid)
    {
        NrcUpdateOnMiss(nrcState);
        NrcWriteFinalPathInfo(nrcCtx, nrcState, throughput, radiance);
        return;
    }

    // Reserve slot maxPathVertices - 1 for the M4 §4 sentinel vertex on miss / absorption
    const uint maxRealBounces = max(nrcData.constants.maxPathVertices - 1u, 1u);

    // Vertex 0: primary G-buffer surface X1
    const float primaryDist = max(length(primary.worldPos - camera.cameraPos), 1e-4);
    const bool primaryDelta = (primary.roughness <= 0.046 && brdfMax3(primary.diffuseAlbedo) < 1e-3);
    const NrcSurfaceAttributes primaryAttr =
        nrcMakeSurfaceAttributes(primary.worldPos, primary.worldNormal, primary.viewDir, primary.diffuseAlbedo,
                                 primary.f0, primary.roughness, primaryDelta, nrcData.constants);
    const NrcProgressState primaryProgress =
        NrcUpdateOnHit(nrcCtx, nrcState, primaryAttr, primaryDist, 0u, throughput, radiance);

    if (primaryProgress == NrcProgressState::TerminateImmediately)
    {
        NrcWriteFinalPathInfo(nrcCtx, nrcState, throughput, radiance);
        return;
    }

    const BrdfSurface primaryBs =
        makeBrdfSurface(primary.worldNormal, primary.diffuseAlbedo, primary.f0, primary.roughness);
    float3 primaryEmission = float3(0.0, 0.0, 0.0);
    if (targets.emissiveSampled != kNoneIndex)
    {
        primaryEmission = max(tex2D(targets.emissiveSampled).Load(int3(int2(gBufferPix), 0)).rgb, float3(0.0, 0.0, 0.0));
    }
    float3 primaryLocal = primaryEmission +
        ptEvaluateBounceNee(root.tlas, push.worldLights, push.totalLightCount, push.lightPresample, primary.worldPos,
                            primary.rayOriginOffset, primary.worldNormal, primary.worldGeoNormal, primary.viewDir,
                            primaryBs, rng, rayCounter);
    if (applyClamp)
    {
        primaryLocal = ptClampRadiance(primaryLocal, push.maxBounceRadiance);
    }
    radiance += primaryLocal * throughput;

    if (primaryProgress == NrcProgressState::TerminateAfterDirectLighting || maxRealBounces <= 1u)
    {
        NrcWriteFinalPathInfo(nrcCtx, nrcState, throughput, radiance);
        return;
    }

    const BrdfSample firstSample = sampleBrdf(primaryBs, primary.viewDir, ptNextFloat3(rng));
    if (!firstSample.valid || dot(primary.worldGeoNormal, firstSample.direction) <= 0.0)
    {
        throughput = float3(0.0, 0.0, 0.0);
        nrcEmitMissSentinel(nrcCtx, nrcState, 1u, float3(0.0, 0.0, 0.0), throughput, radiance);
        NrcSetDebugPathTerminationReason(nrcState, NrcDebugPathTerminationReason::BRDFAbsorption);
        NrcWriteFinalPathInfo(nrcCtx, nrcState, throughput, radiance);
        return;
    }

    throughput *= firstSample.weight;
    NrcSetBrdfPdf(nrcState, firstSample.pdf);

    float3 rayOrigin = primary.rayOriginOffset;
    float3 rayDir = firstSample.direction;
    float prevRoughness = primary.roughness;
    float prevBrdfPdf = firstSample.pdf;

    for (uint bounce = 1u; bounce < maxRealBounces; ++bounce)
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
            nrcEmitMissSentinel(nrcCtx, nrcState, bounce, skyRad, throughput, radiance);
            break;
        }

        const float coneSpread = hit.hitT * (0.015 + prevRoughness * 0.25);
        const float mipLod = clamp(log2(max(coneSpread, 1.0)), 0.0, 6.0);
        const DecodedHit hitSurf = decodeHit(root, hit, rayDir, mipLod);

        float3 hitEmission = max(hitSurf.material.emissive, float3(0.0, 0.0, 0.0));
        const bool hitUnlit = (hitSurf.material.flags & kMaterialFlagUnlit) != 0u;
        if (!hitUnlit && any(hitEmission > float3(0.0, 0.0, 0.0)))
        {
            const float cosLight = dot(hitSurf.worldGeoNormal, -rayDir);
            if (cosLight <= 0.0)
            {
                hitEmission = float3(0.0, 0.0, 0.0);
            }
            else
            {
                const bool hitDoubleSided = (hitSurf.material.flags & kMaterialFlagDoubleSided) != 0u;
                hitEmission *= ptEmissiveMisWeight(prevBrdfPdf, hit.hitT, hitSurf.worldTriArea, cosLight, hitEmission,
                                                   hitDoubleSided, push.totalLightCount, push.lightPresample);
            }
        }
        if (applyClamp)
        {
            hitEmission = ptClampRadiance(hitEmission, push.maxBounceRadiance);
        }
        if (hitUnlit)
        {
            nrcEmitMissSentinel(nrcCtx, nrcState, bounce, hitEmission, throughput, radiance);
            break;
        }

        const float3 hitViewDir = -rayDir;
        const float hitRoughness = max(hitSurf.material.roughness, 0.045);
        const bool hitDelta = (hitRoughness <= 0.046 && brdfMax3(hitSurf.material.diffuseAlbedo) < 1e-3);
        const NrcSurfaceAttributes hitAttr = nrcMakeSurfaceAttributes(
            hitSurf.worldPos, hitSurf.worldNormal, hitViewDir, hitSurf.material.diffuseAlbedo, hitSurf.material.f0,
            hitRoughness, hitDelta, nrcData.constants);

        const NrcProgressState progress =
            NrcUpdateOnHit(nrcCtx, nrcState, hitAttr, hit.hitT, bounce, throughput, radiance);
        if (progress == NrcProgressState::TerminateImmediately)
        {
            break;
        }

        const BrdfSurface hitBs = makeBrdfSurface(hitSurf.worldNormal, hitSurf.material.diffuseAlbedo,
                                                  hitSurf.material.f0, hitRoughness);
        float3 localRad = hitEmission +
            ptEvaluateBounceNee(root.tlas, push.worldLights, push.totalLightCount, push.lightPresample,
                                hitSurf.worldPos, hitSurf.rayOriginOffset, hitSurf.worldNormal,
                                hitSurf.worldGeoNormal, hitViewDir, hitBs, rng, rayCounter);
        if (applyClamp)
        {
            localRad = ptClampRadiance(localRad, push.maxBounceRadiance);
        }
        radiance += localRad * throughput;

        // Leave throughput == 1.0 when terminating on a real vertex so NRC self-training bootstraps its tail
        if (progress == NrcProgressState::TerminateAfterDirectLighting || (bounce + 1u) >= maxRealBounces)
        {
            if (progress == NrcProgressState::Continue)
            {
                NrcSetDebugPathTerminationReason(nrcState, NrcDebugPathTerminationReason::MaxPathVertices);
            }
            break;
        }

        const BrdfSample nextSample = sampleBrdf(hitBs, hitViewDir, ptNextFloat3(rng));
        if (!nextSample.valid || dot(hitSurf.worldGeoNormal, nextSample.direction) <= 0.0)
        {
            throughput = float3(0.0, 0.0, 0.0);
            nrcEmitMissSentinel(nrcCtx, nrcState, bounce + 1u, float3(0.0, 0.0, 0.0), throughput, radiance);
            NrcSetDebugPathTerminationReason(nrcState, NrcDebugPathTerminationReason::BRDFAbsorption);
            break;
        }

        throughput *= nextSample.weight;

        // Apply Russian roulette only on non-unbiased training paths after bounce 2
        if (bounce >= 2u && NrcCanUseRussianRoulette(nrcState))
        {
            const float pSurvive = clamp(brdfMax3(throughput), 0.05, 0.95);
            if (ptNextFloat(rng) > pSurvive)
            {
                throughput = float3(0.0, 0.0, 0.0);
                nrcEmitMissSentinel(nrcCtx, nrcState, bounce + 1u, float3(0.0, 0.0, 0.0), throughput, radiance);
                NrcSetDebugPathTerminationReason(nrcState, NrcDebugPathTerminationReason::RussianRoulette);
                break;
            }
            throughput *= (1.0 / pSurvive);
        }

        NrcSetBrdfPdf(nrcState, nextSample.pdf);
        rayOrigin = hitSurf.rayOriginOffset;
        rayDir = nextSample.direction;
        prevRoughness = hitRoughness;
        prevBrdfPdf = nextSample.pdf;
    }

    NrcWriteFinalPathInfo(nrcCtx, nrcState, throughput, radiance);
}
