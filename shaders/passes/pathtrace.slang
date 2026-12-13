#define ENABLE_NRC 1
#define NRC_QUERY 1
#define SHARC_QUERY 1

#include "types.slang"
#include "core/binding.slang"
#include "core/debug.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "gi/nrc.slang"
#include "gi/sharc.slang"
#include "lighting/rtxdi_gi_common.slang"
#include "material/brdf.slang"
#include "raytracing/hit.slang"
#include "raytracing/payload.slang"
#include "raytracing/trace.slang"

// M4.1/M4.2/M4.3/M4.4 Full-resolution bounce-1 indirect path tracing (raw uncorrelated PT or ReSTIR GI initial sample)
// with mutually exclusive NRC 0.16 query creation OR SHaRC 1.8.3 inline hash-grid query & debug views.

static const uint kPtFlagWriteNrdDemod      = 1u << 0;
static const uint kPtFlagWriteDebugView     = 1u << 1;
static const uint kPtFlagSkyEnabled         = 1u << 2;
static const uint kPtFlagFireflyClamp       = 1u << 3;
static const uint kPtFlagNrcActive          = 1u << 4;
static const uint kPtFlagSharcActive        = 1u << 5;
static const uint kPtFlagSharcMaterialDemod = 1u << 6;
static const uint kPtFlagSharcDebugView     = 1u << 7;
static const uint kPtFlagRestirGiActive     = 1u << 8;
static const uint kPtFlagDirectActive       = 1u << 9;

struct GpuPathTraceParams
{
    uint64_t worldLights;
    uint64_t cacheData;      // GpuNrcData* when kPtFlagNrcActive, GpuSharcData* when kPtFlagSharcActive
    uint64_t giConstants;    // RtxdiGiGpuConstants* when kPtFlagRestirGiActive
    uint64_t lightPresample; // GpuLightPresampleParams* (0 when Uniform / inactive)
    uint totalLightCount;
    uint maxBounces;

    uint rrStartBounce;
    uint flags;
    uint indirectRadianceStorage;
    uint specHitDistStorage;

    uint indirectDemodDiffStorage;
    uint indirectDemodSpecStorage;
    uint indirectDiffFracStorage;
    float demodExposure;

    float maxBounceRadiance;
    float skyIntensity;
    uint emissiveLightCount;
    uint pad1;
    uint pad6;
    uint pad7;

    float3 sunToLight;
    float pad2;
    float3 skyZenithColor;
    float pad3;
    float3 skyHorizonColor;
    float pad4;
    float3 sunRadiance;
    float pad5;
};

struct PathTracePushData
{
    uint64_t frameRoot;
    uint64_t ptParams;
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

    const GpuPathTraceParams params = bdaPtr<GpuPathTraceParams>(push.ptParams)[0];
    const GpuCameraData camera = loadCamera(root);
    const PtPrimarySurface primary = ptLoadPrimarySurface(camera, targets, int2(pix));
    const bool skyEnabled = (params.flags & kPtFlagSkyEnabled) != 0u && params.skyIntensity > 0.0;
    const bool writeNrd = (params.flags & kPtFlagWriteNrdDemod) != 0u;
    const bool applyClamp = (params.flags & kPtFlagFireflyClamp) != 0u && params.maxBounceRadiance > 0.0;
    const bool nrcActive = (params.flags & kPtFlagNrcActive) != 0u && params.cacheData != 0;
    const bool sharcActive = !nrcActive && (params.flags & kPtFlagSharcActive) != 0u && params.cacheData != 0;
    const bool sharcDemod = (params.flags & kPtFlagSharcMaterialDemod) != 0u;
    const bool sharcDebugView = sharcActive && (params.flags & kPtFlagSharcDebugView) != 0u;
    const bool restirGiActive = (params.flags & kPtFlagRestirGiActive) != 0u && params.giConstants != 0;
    const bool directActive = (params.flags & kPtFlagDirectActive) != 0u;

    RtxdiGiGpuConstants giConst = (RtxdiGiGpuConstants)0;
    if (restirGiActive)
    {
        giConst = bdaPtr<RtxdiGiGpuConstants>(params.giConstants)[0];
        gRtxdiGiReservoirs = rtxdiGiMakeReservoirView(giConst);
    }

    GpuNrcData nrcData = (GpuNrcData)0;
    NrcContext nrcCtx = (NrcContext)0;
    NrcPathState nrcState = (NrcPathState)0;
    if (nrcActive)
    {
        nrcData = nrcLoadData(params.cacheData);
        const NrcBuffers nrcBuffers = nrcMakeBuffers(nrcData);
        nrcCtx = NrcCreateContext(nrcData.constants, nrcBuffers, pix);
        nrcState = NrcCreatePathState(nrcData.constants, 0.5);
    }

    GpuSharcData sharcData = (GpuSharcData)0;
    SharcParameters sharcParams = (SharcParameters)0;
    if (sharcActive)
    {
        sharcData = sharcLoadData(params.cacheData);
        sharcParams = sharcMakeParameters(sharcData);
    }

    // DebugView::SharcCache inspection (0=Cache Radiance, 1=Voxel Grid, 2=Cascade Level, 3=Collisions, 4=Occupancy)
    if (sharcDebugView && targets.resolvedColorStorage != kNoneIndex)
    {
        const uint param = debugParam(root);
        const float scale = debugScale(root);
        const uint channel = debugChannel(root);
        float3 debugColor = float3(0.0, 0.0, 0.0);

        if (param == 4u)
        {
            debugColor = HashGridDebugOccupancy(pix, uint2(targets.renderWidth, targets.renderHeight),
                                                sharcParams.hashGridData);
        }
        else if (primary.valid)
        {
            if (param == 0u)
            {
                float3 emissive = float3(0.0, 0.0, 0.0);
                if (targets.emissiveSampled != kNoneIndex)
                {
                    emissive = max(tex2D(targets.emissiveSampled).Load(int3(int2(pix), 0)).rgb, float3(0.0, 0.0, 0.0));
                }
                const SharcHitData primaryHit = sharcMakeHitData(primary.worldPos, primary.worldGeoNormal,
                                                                 primary.diffuseAlbedo, primary.f0, emissive, sharcDemod);
                float3 cached = float3(0.0, 0.0, 0.0);
                if (SharcGetCachedRadiance(sharcParams, primaryHit, cached, false))
                {
                    cached = all(isfinite(cached)) ? max(cached, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
                    debugColor = debugApplyChannel(float4(cached * scale, 1.0), channel);
                }
            }
            else if (param == 1u)
            {
                debugColor =
                    HashGridDebugColoredHash(primary.worldPos, primary.worldGeoNormal, sharcParams.hashGridParameters);
            }
            else if (param == 2u)
            {
                const uint level = HashGridGetLevel(primary.worldPos, sharcParams.hashGridParameters);
                debugColor = debugHeatmap(float(level) * 0.1 * scale);
            }
            else if (param == 3u)
            {
                debugColor = HashGridDebugHashCollisions(primary.worldPos, primary.worldGeoNormal,
                                                         sharcParams.hashGridParameters, sharcParams.hashGridData);
            }
        }
        rwTex2DFloat4(targets.resolvedColorStorage)[pix] = float4(debugColor, 1.0);
        if (params.indirectRadianceStorage == kNoneIndex && !restirGiActive)
        {
            return;
        }
    }

    // Sky / unlit primary pixel
    if (!primary.valid)
    {
        if (nrcActive)
        {
            NrcUpdateOnMiss(nrcState);
            NrcWriteFinalPathInfo(nrcCtx, nrcState, float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0));
        }
        if (restirGiActive)
        {
            const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, giConst.runtimeParams.activeCheckerboardField);
            RTXDI_StoreGIReservoir(RTXDI_EmptyGIReservoir(), giConst.reservoirBufferParams, resPos,
                                   giConst.bufferIndices.secondarySurfaceReSTIRDIOutputBufferIndex);
            return;
        }
        if (params.indirectRadianceStorage != kNoneIndex)
        {
            rwTex2DFloat4(params.indirectRadianceStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
            rwTex2DFloat(params.specHitDistStorage)[pix] = 0.0;
            if (writeNrd && params.indirectDemodDiffStorage != kNoneIndex && params.indirectDemodSpecStorage != kNoneIndex)
            {
                rwTex2DFloat4(params.indirectDemodDiffStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
                rwTex2DFloat4(params.indirectDemodSpecStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
                if (params.indirectDiffFracStorage != kNoneIndex)
                {
                    rwTex2DFloat4(params.indirectDiffFracStorage)[pix] = float4(1.0, 1.0, 1.0, 0.0);
                }
            }
        }
        if ((params.flags & kPtFlagWriteDebugView) != 0u && !sharcDebugView && targets.resolvedColorStorage != kNoneIndex)
        {
            rwTex2DFloat4(targets.resolvedColorStorage)[pix] = float4(0.0, 0.0, 0.0, 1.0);
        }
        return;
    }

    // NRC vertex 0 at primary surface X1 (initializes primarySpreadRadius, or queries directly in DirectCacheView)
    if (nrcActive)
    {
        const float primaryDist = max(length(primary.worldPos - camera.cameraPos), 1e-4);
        const bool primaryDelta = (nrcData.constants.enableTerminationHeuristic == 0u) &&
            (primary.roughness <= 0.046 && brdfMax3(primary.diffuseAlbedo) < 1e-3);
        const NrcSurfaceAttributes primaryAttr =
            nrcMakeSurfaceAttributes(primary.worldPos, primary.worldNormal, primary.viewDir, primary.diffuseAlbedo,
                                     primary.f0, primary.roughness, primaryDelta, nrcData.constants);
        float3 nrcTp = float3(1.0, 1.0, 1.0);
        float3 nrcRad = float3(0.0, 0.0, 0.0);
        const NrcProgressState primaryProgress =
            NrcUpdateOnHit(nrcCtx, nrcState, primaryAttr, primaryDist, 0u, nrcTp, nrcRad);

        if (primaryProgress != NrcProgressState::Continue)
        {
            // DirectCacheView (DebugView::NrcCache param == 0 or primary-cache mode): query at X1, skip bounce-1 trace
            NrcWriteFinalPathInfo(nrcCtx, nrcState, nrcTp, nrcRad);
            return;
        }
    }

    PtRng rng = ptInitRng(pix, root.frameIndex, 0x9E3779B9u);
    uint rayCounter = 0u;

    // Sample bounce-1 direction from primary surface X1 using exact glTF GGX VNDF + cosine BSDF mixture
    const BrdfSurface primaryBs =
        makeBrdfSurface(primary.worldNormal, primary.diffuseAlbedo, primary.f0, primary.roughness);
    const BrdfSample firstSample = sampleBrdf(primaryBs, primary.viewDir, ptNextFloat3(rng));

    float3 indirectDiff = float3(0.0, 0.0, 0.0);
    float3 indirectSpec = float3(0.0, 0.0, 0.0);
    float3 diffFrac = float3(1.0, 1.0, 1.0);
    float bounce1HitDist = 0.0;
    float specHitDist = 0.0;

    // Initial 1-sample ReSTIR GI reservoir state (populated only when restirGiActive)
    bool giHaveSample = false;
    float3 giSamplePos = float3(0.0, 0.0, 0.0);
    float3 giSampleNormal = float3(0.0, 1.0, 0.0);
    float3 giSampleRadiance = float3(0.0, 0.0, 0.0);
    float3 giContinuationTp = float3(1.0, 1.0, 1.0);

    if (firstSample.valid && dot(primary.worldGeoNormal, firstSample.direction) > 0.0)
    {
        const bool primaryIsSpecular = (firstSample.lobe != kBrdfLobeDiffuse);
        float3 throughputDiff = firstSample.diffuseWeight;
        float3 throughputSpec = firstSample.specularWeight;
        float3 throughput = firstSample.weight;

        diffFrac = saturate(firstSample.diffuseWeight / max(firstSample.weight, float3(1e-6, 1e-6, 1e-6)));
        if (nrcActive)
        {
            NrcSetBrdfPdf(nrcState, firstSample.pdf);
        }

        float3 rayOrigin = primary.rayOriginOffset;
        float3 rayDir = firstSample.direction;
        uint prevLobe = firstSample.lobe;
        float prevRoughness = primary.roughness;
        float prevBrdfPdf = firstSample.pdf;

        // Under SHaRC, allow 1 fallback continuation bounce when bounce-1 falls inside a corner voxel or glossy mirror
        const uint baseBounces = restirGiActive ? 1u : clamp(params.maxBounces, 1u, 8u);
        const uint bounces = sharcActive ? max(baseBounces, 2u) : baseBounces;
        for (uint bounce = 0u; bounce < bounces; ++bounce)
        {
            ++rayCounter;
            const RayHit hit = traceClosest(root.tlas, rayOrigin, rayDir, 0.0, camera.farZ);
            if (!hit.hit)
            {
                if (skyEnabled)
                {
                    // Omit sun disk on indirect bounces because directional sun is already evaluated via NEE
                    const float3 skyRad = ptEvalProceduralSky(rayDir, params.sunToLight, params.skyZenithColor,
                                                              params.skyHorizonColor, params.skyIntensity, false,
                                                              params.sunRadiance);
                    if (restirGiActive)
                    {
                        if (bounce == 0u)
                        {
                            giHaveSample = true;
                            giSamplePos = primary.worldPos + rayDir * 1000.0;
                            giSampleNormal = -rayDir;
                            giSampleRadiance = skyRad;
                        }
                        else
                        {
                            giSampleRadiance += giContinuationTp * skyRad;
                        }
                    }
                    else
                    {
                        indirectDiff += throughputDiff * skyRad;
                        indirectSpec += throughputSpec * skyRad;
                    }
                }
                if (bounce == 0u)
                {
                    bounce1HitDist = min(camera.farZ, 10000.0);
                    if (primaryIsSpecular)
                    {
                        specHitDist = min(camera.farZ, 10000.0);
                    }
                }
                if (nrcActive)
                {
                    NrcUpdateOnMiss(nrcState);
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

            if (restirGiActive && bounce == 0u)
            {
                giHaveSample = true;
                giSamplePos = hitSurf.worldPos;
                giSampleNormal = hitSurf.worldNormal;
            }

            float3 hitEmission = max(hitSurf.material.emissive, float3(0.0, 0.0, 0.0));
            const float3 hitViewDir = -rayDir;
            const float hitRoughness = max(hitSurf.material.roughness, 0.045);

            const bool hitUnlit = (hitSurf.material.flags & kMaterialFlagUnlit) != 0u;
            if (!hitUnlit && any(hitEmission > float3(0.0, 0.0, 0.0)))
            {
                const float cosLight = dot(hitSurf.worldGeoNormal, hitViewDir);
                if (cosLight <= 0.0)
                {
                    // Single-sided emissive triangle hit from its back face does not emit
                    hitEmission = float3(0.0, 0.0, 0.0);
                }
                else if (bounce == 0u)
                {
                    // Direct emissive lighting at X1 is already integrated with weight 1.0 by rtxdi_direct
                    if (directActive && params.emissiveLightCount > 0u)
                    {
                        hitEmission = float3(0.0, 0.0, 0.0);
                    }
                }
                else
                {
                    // Balance-heuristic MIS against previous bounce's ptEvaluateBounceNee
                    const bool hitDoubleSided = (hitSurf.material.flags & kMaterialFlagDoubleSided) != 0u;
                    hitEmission *= ptEmissiveMisWeight(prevBrdfPdf, hit.hitT, hitSurf.worldTriArea, cosLight,
                                                       hitEmission, hitDoubleSided, params.totalLightCount,
                                                       params.lightPresample);
                }
            }

            if (!hitUnlit)
            {
                // M4.3 SHaRC inline query: full outgoing radiance (direct + emissive + bounces 2..inf), skips NEE ray
                if (sharcActive && sharcCanQuery(sharcParams, hitSurf.worldPos, hit.hitT, prevLobe, prevRoughness))
                {
                    const SharcHitData sharcHit =
                        sharcMakeHitData(hitSurf.worldPos, hitSurf.worldGeoNormal, hitSurf.material.diffuseAlbedo,
                                         hitSurf.material.f0, hitEmission, sharcDemod);
                    float3 cachedRad = float3(0.0, 0.0, 0.0);
                    if (SharcGetCachedRadiance(sharcParams, sharcHit, cachedRad, false))
                    {
                        cachedRad = all(isfinite(cachedRad)) ? max(cachedRad, float3(0.0, 0.0, 0.0))
                                                             : float3(0.0, 0.0, 0.0);
                        if (restirGiActive)
                        {
                            giSampleRadiance += giContinuationTp * cachedRad;
                        }
                        else
                        {
                            indirectDiff += throughputDiff * cachedRad;
                            indirectSpec += throughputSpec * cachedRad;
                        }
                        break;
                    }
                }

                const BrdfSurface hitBs = makeBrdfSurface(hitSurf.worldNormal, hitSurf.material.diffuseAlbedo,
                                                          hitSurf.material.f0, hitRoughness);
                const float3 hitRadiance = hitEmission +
                    ptEvaluateBounceNee(root.tlas, params.worldLights, params.totalLightCount, params.lightPresample,
                                        hitSurf.worldPos, hitSurf.rayOriginOffset, hitSurf.worldNormal,
                                        hitSurf.worldGeoNormal, hitViewDir, hitBs, rng, rayCounter);

                if (restirGiActive)
                {
                    giSampleRadiance += giContinuationTp * hitRadiance;
                }
                else
                {
                    indirectDiff += throughputDiff * hitRadiance;
                    indirectSpec += throughputSpec * hitRadiance;
                }

                // M4.2 NRC query at bounce-1 hit X2 (includeDirectLighting = false: predicts bounces 2..inf)
                if (nrcActive)
                {
                    const bool hitDelta =
                        (hitRoughness <= 0.046 && brdfMax3(hitSurf.material.diffuseAlbedo) < 1e-3);
                    const NrcSurfaceAttributes hitAttr = nrcMakeSurfaceAttributes(
                        hitSurf.worldPos, hitSurf.worldNormal, hitViewDir, hitSurf.material.diffuseAlbedo,
                        hitSurf.material.f0, hitRoughness, hitDelta, nrcData.constants);
                    // Under ReSTIR GI, pass throughput = 1.0 so nrc_resolve unpacks outgoing L_multi(X2 -> X1) directly
                    float3 nrcTp = restirGiActive ? float3(1.0, 1.0, 1.0) : throughput;
                    float3 nrcRad = float3(0.0, 0.0, 0.0);
                    const NrcProgressState progress =
                        NrcUpdateOnHit(nrcCtx, nrcState, hitAttr, hit.hitT, bounce + 1u, nrcTp, nrcRad);
                    if (progress != NrcProgressState::Continue)
                    {
                        break;
                    }
                }

                if (bounce + 1u >= bounces)
                {
                    break;
                }

                const BrdfSample nextSample = sampleBrdf(hitBs, hitViewDir, ptNextFloat3(rng));
                if (!nextSample.valid || dot(hitSurf.worldGeoNormal, nextSample.direction) <= 0.0)
                {
                    break;
                }

                if (restirGiActive)
                {
                    giContinuationTp *= nextSample.weight;
                }
                else
                {
                    throughputDiff *= nextSample.weight;
                    throughputSpec *= nextSample.weight;
                    throughput *= nextSample.weight;
                }
                if (nrcActive)
                {
                    NrcSetBrdfPdf(nrcState, nextSample.pdf);
                }

                // Unbiased Russian roulette starting at rrStartBounce (default 2)
                if (!restirGiActive && bounce + 1u >= params.rrStartBounce)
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
                prevLobe = nextSample.lobe;
                prevRoughness = hitRoughness;
                prevBrdfPdf = nextSample.pdf;
            }
            else
            {
                if (restirGiActive)
                {
                    giSampleRadiance += giContinuationTp * hitEmission;
                }
                else
                {
                    indirectDiff += throughputDiff * hitEmission;
                    indirectSpec += throughputSpec * hitEmission;
                }
                if (nrcActive)
                {
                    NrcUpdateOnMiss(nrcState);
                }
                break;
            }
        }
    }
    else if (nrcActive)
    {
        NrcSetDebugPathTerminationReason(nrcState, NrcDebugPathTerminationReason::BRDFAbsorption);
    }

    if (nrcActive)
    {
        NrcWriteFinalPathInfo(nrcCtx, nrcState, float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0));
    }

    if (restirGiActive)
    {
        RTXDI_GIReservoir initRes = RTXDI_EmptyGIReservoir();
        if (giHaveSample && firstSample.pdf > 1e-6)
        {
            giSampleRadiance = all(isfinite(giSampleRadiance)) ? max(giSampleRadiance, float3(0.0, 0.0, 0.0))
                                                               : float3(0.0, 0.0, 0.0);
            if (applyClamp)
            {
                giSampleRadiance = ptClampRadiance(giSampleRadiance, params.maxBounceRadiance);
            }
            initRes = RTXDI_MakeGIReservoir(giSamplePos, giSampleNormal, giSampleRadiance, firstSample.pdf);
        }
        const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, giConst.runtimeParams.activeCheckerboardField);
        RTXDI_StoreGIReservoir(initRes, giConst.reservoirBufferParams, resPos,
                               giConst.bufferIndices.secondarySurfaceReSTIRDIOutputBufferIndex);
        return;
    }

    if (params.indirectRadianceStorage == kNoneIndex)
    {
        return;
    }

    indirectDiff = all(isfinite(indirectDiff)) ? max(indirectDiff, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
    indirectSpec = all(isfinite(indirectSpec)) ? max(indirectSpec, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);

    if (applyClamp)
    {
        indirectDiff = ptClampRadiance(indirectDiff, params.maxBounceRadiance);
        indirectSpec = ptClampRadiance(indirectSpec, params.maxBounceRadiance);
    }

    const float3 indirectTotal = indirectDiff + indirectSpec;
    rwTex2DFloat4(params.indirectRadianceStorage)[pix] = float4(indirectTotal, bounce1HitDist);
    rwTex2DFloat(params.specHitDistStorage)[pix] = specHitDist;

    if (writeNrd && params.indirectDemodDiffStorage != kNoneIndex && params.indirectDemodSpecStorage != kNoneIndex)
    {
        const float3 diffFactor = max(primary.diffuseAlbedo, float3(0.03, 0.03, 0.03));
        const float3 specFactor = max(primary.specGuide, float3(0.03, 0.03, 0.03));
        const float expScale = params.demodExposure;
        const float diffHit = max(bounce1HitDist, 0.001);
        const float specHit = (specHitDist > 0.0) ? specHitDist : diffHit;
        rwTex2DFloat4(params.indirectDemodDiffStorage)[pix] = float4((indirectDiff / diffFactor) * expScale, diffHit);
        rwTex2DFloat4(params.indirectDemodSpecStorage)[pix] = float4((indirectSpec / specFactor) * expScale, specHit);
        if (params.indirectDiffFracStorage != kNoneIndex)
        {
            rwTex2DFloat4(params.indirectDiffFracStorage)[pix] = float4(diffFrac, 0.0);
        }
    }

    if ((params.flags & kPtFlagWriteDebugView) != 0u && !sharcDebugView && targets.resolvedColorStorage != kNoneIndex)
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
