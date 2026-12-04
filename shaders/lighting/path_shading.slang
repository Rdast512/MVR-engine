#ifndef ENGINE_LIGHTING_PATH_SHADING_SLANG
#define ENGINE_LIGHTING_PATH_SHADING_SLANG

// path vertices of the shaded-ray passes (indirect query, NRC update, glass): a ray hit as an RAB_Surface, and one
// RIS-sampled light at a vertex through the same RTXDI sampling and bridge as ReSTIR DI's initial pass. Textual, after
// lighting/rtxdi_bridge.slang; the including pass imports lighting.glass and material.brdf
#include "Rtxdi/DI/InitialSampling.hlsli"
#include "Rtxdi/DI/SpatialResampling.hlsli"
#include "lighting/nee_at_sampling.slang"

// Path-vertex sampling specialization (src/render/vk_shader_objects.cpp); defaults preserve dynamic behavior
[vk::constant_id(8)] const uint kPathSamplingModeSpec = 3u;  // 0 = Uniform, 1 = PowerRis, 2 = RegirRis, 3 = Dynamic
[vk::constant_id(14)] const uint kPathInfiniteExactSpec = 2u; // 0 = false, 1 = true, 2 = Dynamic
[vk::constant_id(30)] const bool kGameSecondaryDominantSpec = false;
// M9F Phase D C2: pure Lambert NEE on bounce >= 1 (0 overhead when false)
[vk::constant_id(31)] const bool kGameSecondaryDiffuseOnlySpec = false;
// M9F Phase D C6 / SO-5: bounce >= 1 skips tangent/normal-map decode and applies +2.0 mip bias
[vk::constant_id(34)] const bool kGameFastSecondaryHitSpec = false;

bool areInfiniteLightsExactAtPathVertices(GpuRtxdiConstants constants)
{
    return kPathInfiniteExactSpec == 2u ? ((constants.giFlags & kGiFlagExactInfiniteLights) != 0)
                                        : (kPathInfiniteExactSpec == 1u);
}

// directional lights are deltas: a fixed sample, weight 1, shades one exactly without RIS noise
uint exactInfiniteLightCount(GpuRtxdiConstants constants)
{
    return areInfiniteLightsExactAtPathVertices(constants) ? constants.lightBuffer.infiniteLightBufferRegion.numLights
                                                           : 0u;
}

bool hasPathLightCandidates(GpuRtxdiConstants constants)
{
    return hasRisLightCandidates(constants, areInfiniteLightsExactAtPathVertices(constants));
}

RAB_LightSample exactInfiniteLightSample(GpuRtxdiConstants constants, uint index, RAB_Surface surface,
                                         inout RTXDI_RandomSamplerState rng)
{
    const RAB_LightInfo light =
        RAB_LoadLightInfo(constants.lightBuffer.infiniteLightBufferRegion.firstLightIndex + index, false);
    const float2 uv = light.light.tanAngularRadius > 0.0
                          ? float2(RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng))
                          : float2(0.5, 0.5);
    return sampleDirectionalLight(light, uv);
}

// one RIS-sampled light at a lit vertex, without reuse. Light candidates alone reach every light, triangles included;
// a BRDF candidate would spend one more ray per vertex. Local lights are sampled in the primary surface's mode, from
// the same presampled tiles and ReGIR cells, with constants.pathLocalLightSamples candidates (the primary's count
// unless gi.pathLocalLightSamples caps it). maxLocalLightSamples > 0 caps them further (SHaRC update)
RTXDI_DIReservoir sampleLightsAt(RAB_Surface surface, GpuRtxdiConstants constants, inout RTXDI_RandomSamplerState rng,
                                 inout RTXDI_RandomSamplerState coherentRng, out RAB_LightSample lightSample,
                                 uint maxLocalLightSamples = 0u)
{
    if (!hasPathLightCandidates(constants))
    {
        lightSample = RAB_EmptyLightSample();
        return RTXDI_EmptyDIReservoir();
    }
    RTXDI_DIInitialSamplingParameters sampling = constants.initialSampling;
    if (kPathSamplingModeSpec == 0u)
    {
        sampling.localLightSamplingMode = ReSTIRDI_LocalLightSamplingMode_UNIFORM;
    }
    else if (kPathSamplingModeSpec == 1u)
    {
        sampling.localLightSamplingMode = ReSTIRDI_LocalLightSamplingMode_POWER_RIS;
    }
    else if (kPathSamplingModeSpec == 2u)
    {
        sampling.localLightSamplingMode = ReSTIRDI_LocalLightSamplingMode_REGIR_RIS;
    }
    sampling.numBrdfSamples = 0;
    sampling.numLocalLightSamples = maxLocalLightSamples > 0u
                                        ? min(constants.pathLocalLightSamples, maxLocalLightSamples)
                                        : constants.pathLocalLightSamples;
    // shadeVisibleLight traces visibility from spawnOrigin; enableInitialVisibility would trace an extra ray
    sampling.enableInitialVisibility = 0;
    if (areInfiniteLightsExactAtPathVertices(constants))
    {
        sampling.numInfiniteLightSamples = 0;
    }
    beginRisBrdf(surface);
    if (kGameNeeAtSpec && gRtxdiBridge.frameRoot.neeAtCells != 0 &&
        constants.lightBuffer.localLightBufferRegion.numLights > 0u)
    {
        return sampleLightsWithNeeAt(rng, coherentRng, surface, sampling, constants.lightBuffer,
                                     constants.localLightRisBuffer, constants.environmentLightRisBuffer, lightSample);
    }
    return RTXDI_SampleLightsForSurface(rng, coherentRng, surface, sampling, constants.lightBuffer,
                                        constants.localLightRisBuffer, constants.environmentLightRisBuffer,
                                        regirParameters(), lightSample);
}

// a light sample's contribution with one visibility ray and glass shadow transmittance (single segment evaluation)
float3 shadeVisibleLight(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin, RAB_LightSample lightSample)
{
    // M9F Phase D C2: energy-conserving Lambert proxy on bounce >= 1 (folds specularF0 into diffuseAlbedo so metals
    // and glossy surfaces keep 100% hemispherical energy while eliminating GGX specular firefly spikes)
    if (kGameSecondaryDiffuseOnlySpec)
    {
        const float nDotL = dot(surface.normal, lightSample.l);
        if (nDotL <= 0.0 || dot(surface.geoNormal, lightSample.l) <= 0.0)
        {
            return float3(0.0, 0.0, 0.0);
        }
        const float3 shade = (surface.diffuseAlbedo + surface.specularF0) * (nDotL / kPi) * lightSample.radiance;
        if (!any(shade > 0.0))
        {
            return float3(0.0, 0.0, 0.0);
        }
        float3 dir;
        float tMax;
        if (!lightVisibilitySegment(spawnOrigin, lightSample, dir, tMax))
        {
            return shade;
        }
        if (!traceVisibility(gRtxdiBridge.rays, spawnOrigin, dir, 0.0, tMax))
        {
            return float3(0.0, 0.0, 0.0);
        }
        return shade * shadowTransmittance(root, spawnOrigin, dir, tMax);
    }
    const float3 shade = shadeLightSample(surface, lightSample);
    if (!any(shade > 0.0))
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 dir;
    float tMax;
    if (!lightVisibilitySegment(spawnOrigin, lightSample, dir, tMax))
    {
        return shade;
    }
    if (!traceVisibility(gRtxdiBridge.rays, spawnOrigin, dir, 0.0, tMax))
    {
        return float3(0.0, 0.0, 0.0);
    }
    return shade * shadowTransmittance(root, spawnOrigin, dir, tMax);
}

// a sampled light's contribution with one visibility ray and glass shadow transmittance
float3 shadeLightReservoir(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin, RTXDI_DIReservoir reservoir,
                           RAB_LightSample lightSample)
{
    if (!RTXDI_IsValidDIReservoir(reservoir))
    {
        return float3(0.0, 0.0, 0.0);
    }
    return shadeVisibleLight(root, surface, spawnOrigin, lightSample) * RTXDI_GetDIReservoirInvPdf(reservoir);
}

// one RIS-sampled light without reuse and one visibility ray, plus the exact directional lights
float3 directLightAt(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin, GpuRtxdiConstants constants,
                     inout RTXDI_RandomSamplerState rng, inout RTXDI_RandomSamplerState coherentRng,
                     uint maxLocalLightSamples = 0u)
{
    if (gRtxdiBridge.lightCount == 0 || !surface.isLit)
    {
        return float3(0.0, 0.0, 0.0);
    }
    if (kGameSecondaryDiffuseOnlySpec)
    {
        surface.diffuseAlbedo += surface.specularF0;
        surface.specularF0 = float3(0.0, 0.0, 0.0);
        surface.roughness = 1.0;
    }
    RAB_LightSample lightSample;
    const RTXDI_DIReservoir reservoir =
        sampleLightsAt(surface, constants, rng, coherentRng, lightSample, maxLocalLightSamples);
    float3 radiance = shadeLightReservoir(root, surface, spawnOrigin, reservoir, lightSample);
    for (uint i = 0; i < exactInfiniteLightCount(constants); ++i)
    {
        const RAB_LightSample sun = exactInfiniteLightSample(constants, i, surface, rng);
        radiance += shadeVisibleLight(root, surface, spawnOrigin, sun);
    }
    return radiance;
}

// RTXDI sample Ultra preset secondarySurfaceReSTIRDIParams: 2 samples, 4 px, ray-traced
RTXDI_DISpatialResamplingParameters secondaryResamplingParams(GpuRtxdiConstants constants)
{
    RTXDI_DISpatialResamplingParameters params = constants.spatialResampling;
    params.numSamples = 2;
    params.numDisocclusionBoostSamples = 0;
    params.samplingRadius = 4.0;
    params.biasCorrectionMode = RTXDI_BIAS_CORRECTION_RAY_TRACED;
    params.depthThreshold = 0.1;
    params.normalThreshold = 0.9;
    params.enableMaterialSimilarityTest = 0;
    params.discountNaiveSamples = 0;
    params.targetHistoryLength = 0;
    return params;
}

// M9F.1 deterministic top-K dominant physical fixtures at bounce-1 indirect vertices inside the world-space cascade
float3 shadeDominantFixturesAtVertex(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin,
                                     inout RTXDI_RandomSamplerState rng, uint domCount)
{
    if (domCount == 0u || root.dominantLightGrid == 0 || root.lightFixtures == 0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    const uint4 domFixtures = getDominantLightsForSurface(surface.position);
    GpuLightFixture* fixtures = bdaPtr<GpuLightFixture>(root.lightFixtures);
    float3 radiance = float3(0.0, 0.0, 0.0);
    for (uint slot = 0u; slot < domCount; ++slot)
    {
        const uint fixtureId =
            slot == 0u ? domFixtures.x : (slot == 1u ? domFixtures.y : (slot == 2u ? domFixtures.z : domFixtures.w));
        if (fixtureId == kNoneIndex || fixtureId >= root.lightFixtureCount)
        {
            continue;
        }
        const GpuLightFixture fix = fixtures[fixtureId];
        if (!(fix.totalFlux > 0.0) || fix.lightCount == 0u)
        {
            continue;
        }
        if (dot(fix.boundingSphere.xyz - surface.position, surface.geoNormal) + fix.boundingSphere.w <= 0.0)
        {
            continue;
        }
        if (fix.lightCount == 1u)
        {
            const float2 uv = float2(RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng));
            const RAB_LightInfo light = RAB_LoadLightInfo(fix.firstLightIndex, false);
            const RAB_LightSample sample = RAB_SamplePolymorphicLight(light, surface, uv);
            radiance += shadeVisibleLight(root, surface, spawnOrigin, sample);
            continue;
        }
        // 2-candidate zero-ray stratified RIS inside multi-triangle fixtures at bounce 1 (100% unbiased)
        const float uBase = RTXDI_GetNextRandom(rng);
        float weightSum = 0.0;
        float winTargetPdf = 0.0;
        RAB_LightSample winSample = RAB_EmptyLightSample();
        [unroll]
        for (uint c = 0u; c < 2u; ++c)
        {
            const float uTri = (uBase + float(c)) * 0.5;
            uint lightIdx = kNoneIndex;
            float triFlux = 0.0;
            if (!sampleLightInFixture(root, fix, uTri, lightIdx, triFlux))
            {
                continue;
            }
            const float2 uv = float2(RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng));
            const RAB_LightInfo light = RAB_LoadLightInfo(lightIdx, false);
            const RAB_LightSample candSample = RAB_SamplePolymorphicLight(light, surface, uv);
            const float targetPdf = luminance(shadeLightSample(surface, candSample));
            if (!(targetPdf > 0.0))
            {
                continue;
            }
            const float risWeight = targetPdf * (fix.totalFlux / triFlux);
            weightSum += risWeight;
            if (RTXDI_GetNextRandom(rng) * weightSum < risWeight)
            {
                winTargetPdf = targetPdf;
                winSample = candSample;
            }
        }
        if (winTargetPdf > 0.0 && weightSum > 0.0)
        {
            const float invPdf = (weightSum * 0.5) / winTargetPdf;
            radiance += shadeVisibleLight(root, surface, spawnOrigin, winSample) * invPdf;
        }
    }
    return radiance;
}

// X2's direct light (the indirect pass, the glass pass's reflections); with kGiFlagSecondaryResampling the sampled
// light is resampled against this frame's final ReSTIR DI reservoirs around X2's pixel when X2 is on screen
float3 secondaryDirectLight(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin, GpuRtxdiConstants constants,
                            inout RTXDI_RandomSamplerState rng, inout RTXDI_RandomSamplerState coherentRng,
                            bool isSecondaryResamplingAllowed = true, uint maxLocalLightSamples = 0u)
{
    if (gRtxdiBridge.lightCount == 0 || !surface.isLit)
    {
        return float3(0.0, 0.0, 0.0);
    }
    if (kGameSecondaryDiffuseOnlySpec)
    {
        surface.diffuseAlbedo += surface.specularF0;
        surface.specularF0 = float3(0.0, 0.0, 0.0);
        surface.roughness = 1.0;
    }
    const bool useSecondaryResampling =
        isSecondaryResamplingAllowed && (constants.giFlags & kGiFlagSecondaryResampling) != 0 &&
        hasPathLightCandidates(constants);
    uint secDomCount = 0u;
    if (kGameSecondaryDominantSpec && kGameDominantLightsSpec && gRtxdiBridge.dominantLightCount > 0u &&
        root.dominantLightGrid != 0 && root.lightFixtures != 0)
    {
        // Match primary DI's excluded dominant count when secondary resampling reuses primary DI reservoirs
        secDomCount = useSecondaryResampling ? gRtxdiBridge.dominantLightCount
                                             : min(gRtxdiBridge.dominantLightCount, 2u);
        gRtxdiBridge.activeDominantCount = secDomCount;
    }
    RAB_LightSample lightSample;
    RTXDI_DIReservoir reservoir =
        sampleLightsAt(surface, constants, rng, coherentRng, lightSample, maxLocalLightSamples);
    if (useSecondaryResampling)
    {
        GpuCameraData* camera = bdaPtr<GpuCameraData>(root.camera);
        const float4 clip = mul(camera->viewProj, float4(surface.position, 1.0));
        // the guides were rasterized jittered
        const float2 ndc = clip.xy / max(clip.w, 1e-6) + camera->jitterOffset;
        if (clip.w > 0.0 && all(abs(ndc) < 1.0))
        {
            const uint2 pixel = min(uint2((ndc * 0.5 + 0.5) * float2(gRtxdiBridge.renderSize)),
                                    gRtxdiBridge.renderSize - 1);
            // the neighbor tests compare view depths
            RAB_Surface center = surface;
            center.viewDepth = clip.w;
            reservoir = RTXDI_DISpatialResampling(pixel, center, reservoir, rng, constants.runtime,
                                                  constants.reservoirBuffer,
                                                  constants.bufferIndices.shadingInputBufferIndex,
                                                  secondaryResamplingParams(constants), lightSample);
            if (RTXDI_IsValidDIReservoir(reservoir))
            {
                // the resampling may have taken a neighbor's light: evaluate it at X2
                lightSample =
                    RAB_SamplePolymorphicLight(RAB_LoadLightInfo(RTXDI_GetDIReservoirLightIndex(reservoir), false),
                                               surface, RTXDI_GetDIReservoirSampleUV(reservoir));
            }
        }
    }
    float3 radiance = shadeLightReservoir(root, surface, spawnOrigin, reservoir, lightSample);
    if (kGameSecondaryDominantSpec && kGameDominantLightsSpec && secDomCount > 0u)
    {
        radiance += shadeDominantFixturesAtVertex(root, surface, spawnOrigin, rng, secDomCount);
        gRtxdiBridge.activeDominantCount = 0u;
    }
    for (uint i = 0; i < exactInfiniteLightCount(constants); ++i)
    {
        const RAB_LightSample sun = exactInfiniteLightSample(constants, i, surface, rng);
        radiance += shadeVisibleLight(root, surface, spawnOrigin, sun);
    }
    return radiance;
}

// a light sample shaded Lambert with its visibility and shadow transmittance
float3 lambertLight(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin, RAB_LightSample lightSample)
{
    const float nDotL = dot(surface.normal, lightSample.l);
    if (nDotL <= 0.0 || dot(surface.geoNormal, lightSample.l) <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    float3 dir;
    float tMax;
    const bool hasSegment = lightVisibilitySegment(spawnOrigin, lightSample, dir, tMax);
    if (hasSegment && !traceVisibility(gRtxdiBridge.rays, spawnOrigin, dir, 0.0, tMax))
    {
        return float3(0.0, 0.0, 0.0);
    }
    const float3 transmittance =
        hasSegment ? shadowTransmittance(root, spawnOrigin, dir, tMax) : float3(1.0, 1.0, 1.0);
    return surface.diffuseAlbedo * (nDotL / kPi) * lightSample.radiance * transmittance;
}

// the glass's diffuse share: one RIS-sampled light and the exact directional lights, shaded Lambert only
float3 lambertLightAt(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin, GpuRtxdiConstants constants,
                      inout RTXDI_RandomSamplerState rng, inout RTXDI_RandomSamplerState coherentRng)
{
    if (gRtxdiBridge.lightCount == 0 || !surface.isLit)
    {
        return float3(0.0, 0.0, 0.0);
    }
    RAB_LightSample lightSample;
    const RTXDI_DIReservoir reservoir = sampleLightsAt(surface, constants, rng, coherentRng, lightSample);
    float3 radiance = RTXDI_IsValidDIReservoir(reservoir)
                          ? lambertLight(root, surface, spawnOrigin, lightSample) * RTXDI_GetDIReservoirInvPdf(reservoir)
                          : float3(0.0, 0.0, 0.0);
    for (uint i = 0; i < exactInfiniteLightCount(constants); ++i)
    {
        radiance += lambertLight(root, surface, spawnOrigin, exactInfiniteLightSample(constants, i, surface, rng));
    }
    return radiance;
}

struct PathHit
{
    RAB_Surface surface;
    float3 emissive; // after the one emission rule (hitEmission), unless isLightEmissionKept
};

// the one emission rule: a light triangle's light reaches every vertex through light sampling, so its hit adds no
// emission; other emitters (unlit, or baked zero-power triangles) add theirs
float3 hitEmission(GpuFrameRoot root, DrawContext draw, RayHit hit, float3 emissive)
{
    if (!any(emissive > 0.0))
    {
        return float3(0.0, 0.0, 0.0);
    }
    const TriangleLightTable table = loadTriangleLightTable(root);
    const uint lightIndex = hitLightIndexForDraw(table, draw, hit);
    if (lightIndex == kNoneIndex)
    {
        return emissive;
    }
    const GpuTriangleLight light = asTriangleLight(bdaPtr<GpuLight>(root.worldLights)[lightIndex]);
    return any(light.radiance > 0.0) ? float3(0.0, 0.0, 0.0) : emissive;
}

// decode + material at a hit. coneDistance is camera to ray.Origin; decodeHit adds cone.spread * hit.t.
// isLightEmissionKept: delta mirror rays (glass reflection) never sample specular light at the glass surface
PathHit shadeRayHit(GpuFrameRoot root, RayHit hit, RayDesc ray, float coneDistance, bool isLightEmissionKept = false,
                    bool isNormalNeeded = true)
{
    const float proj11 = bdaPtr<GpuCameraData>(root.camera)->proj[1][1];
    RayCone cone;
    cone.spread = 2.0 / (abs(proj11) * float(gRtxdiBridge.renderSize.y));
    cone.width = cone.spread * coneDistance;
    const DrawContext draw = loadRayDrawContext(root, hit.rayInstance, hit.meshletRow, hit.objectToWorld);
    const GpuMaterial materialRowData = loadMaterial(root, materialRow(draw.primitive));
    // M9F Phase D C6 / SO-5: bounce >= 1 skips tangent/normal-map decode and applies +2.0 texture mip bias
    const bool fastHit = kGameFastSecondaryHitSpec && !isLightEmissionKept;
    const bool effectiveNormal = isNormalNeeded && !fastHit;
    const float lodBias = fastHit ? 2.0 : 0.0;
    const bool needsTangents = effectiveNormal && materialNeedsTangents(materialRowData);
    const bool needsUv1 = materialUsesUv1(materialRowData, false, effectiveNormal);
    const DecodedHit decoded =
        decodeHitForDraw(draw, hit, ray.Direction, cone, needsTangents, needsUv1, effectiveNormal);
    const SampledMaterial material =
        sampleMaterial(materialRowData, decoded.surface, lodBias, materialBin(materialRowData.flags) == kMaterialBinUnlit,
                       false, effectiveNormal);
    PathHit result;
    result.surface = rayHitSurface(decoded, material, ray.Direction, hit.t);
    // single-sided back faces do not emit on ray hits (matches triangle_lights.slang)
    const float3 rawEmissive =
        (decoded.surface.isFrontFacing || decoded.draw.isDoubleSided) ? material.emissive : float3(0.0, 0.0, 0.0);
    result.emissive = isLightEmissionKept ? rawEmissive : hitEmission(root, decoded.draw, hit, rawEmissive);
    return result;
}

// M9F SO-15: deferred normal-map refine on SHaRC cache miss (reuses already-sampled albedo/MR/emissive/position;
// skips re-sampling all non-normal textures and avoids any extra work when the material has no normal map)
void refineShadingNormalOnMiss(GpuFrameRoot root, RayHit hit, RayDesc ray, float coneDistance, inout RAB_Surface surface)
{
    const DrawContext draw = loadRayDrawContext(root, hit.rayInstance, hit.meshletRow, hit.objectToWorld);
    const GpuMaterial mat = loadMaterial(root, materialRow(draw.primitive));
    if (materialBin(mat.flags) == kMaterialBinUnlit || !materialNeedsTangents(mat))
    {
        return;
    }
    const float proj11 = bdaPtr<GpuCameraData>(root.camera)->proj[1][1];
    RayCone cone;
    cone.spread = 2.0 / (abs(proj11) * float(gRtxdiBridge.renderSize.y));
    cone.width = cone.spread * coneDistance;
    const bool needsUv1 = mat.normalUv != 0;
    const DecodedHit decoded = decodeHitForDraw(draw, hit, ray.Direction, cone, true, needsUv1, true);
    const SampledMaterial material = sampleMaterial(mat, decoded.surface, 0.0, false, false, true);
    surface.normal = material.n;
}

// the next segment from a lit vertex along a full-BRDF sample; false: absorbed. pdf: the sample's solid-angle pdf
bool scatterBrdf(RAB_Surface surface, float3 spawnOrigin, inout RTXDI_RandomSamplerState rng, inout float3 throughput,
                 inout RayDesc ray, out float pdf)
{
    pdf = 0.0;
    if (!surface.isLit)
    {
        return false;
    }
    const float3 u = float3(RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng));
    const BrdfSample brdf =
        sampleBrdf(surface.normal, surface.diffuseAlbedo, surface.specularF0, surface.roughness, surface.viewDir, u);
    // reject directions tilted below the geometric plane by normal mapping (RTXDI BrdfRayTracing.hlsl)
    if (brdf.pdf <= 0.0 || dot(surface.geoNormal, brdf.l) <= 0.0)
    {
        return false;
    }
    throughput *= brdf.weight;
    pdf = brdf.pdf;
    ray.Origin = spawnOrigin;
    ray.Direction = brdf.l;
    return true;
}

// engine spec §14 ground truth: the radiance leaving vertex toward the previous one from `bounces` further vertices
float3 referencePathRadiance(GpuFrameRoot root, RAB_Surface start, float3 startSpawnOrigin, uint bounces,
                             float startPathLength, GpuRtxdiConstants constants,
                             inout RTXDI_RandomSamplerState pathRng, inout RTXDI_RandomSamplerState lightRng,
                             inout RTXDI_RandomSamplerState coherentRng)
{
    RAB_Surface vertex = start;
    float3 spawnOrigin = startSpawnOrigin;
    float pathLength = startPathLength;
    float3 radiance = float3(0.0, 0.0, 0.0);
    float3 throughput = float3(1.0, 1.0, 1.0);
    RayDesc ray;
    ray.Origin = float3(0.0, 0.0, 0.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.0;
    ray.TMax = kMissDistance;
    for (uint bounce = 0; bounce < bounces; ++bounce)
    {
        float pdf;
        if (!scatterBrdf(vertex, spawnOrigin, pathRng, throughput, ray, pdf))
        {
            break;
        }
        RayHit hit;
        if (!traceClosest(root, ray, hit))
        {
            break;
        }
        const PathHit next = shadeRayHit(root, hit, ray, pathLength);
        pathLength += hit.t;
        spawnOrigin = safeSpawnPoint(hit, next.surface.geoNormal);
        radiance +=
            throughput * (next.emissive + directLightAt(root, next.surface, spawnOrigin, constants, lightRng, coherentRng));
        vertex = next.surface;
    }
    return radiance;
}

#endif
