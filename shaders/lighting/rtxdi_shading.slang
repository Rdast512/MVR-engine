// Shared direct-lighting shading helpers for passes/rtxdi_shade.slang and passes/rtxdi_streaming_ris.slang.
// Included after lighting/rtxdi_bridge.slang (and importing lighting.glass).

// M9.1 STBN specialization (default false: zero overhead on 1.0 presets)
[vk::constant_id(22)] const bool kGameStbnSpec = false;

// light through glass; the reservoir's visibility and the resampling stay glass-free
float3 glassTransmittanceFromOrigin(GpuFrameRoot root, float3 origin, RAB_LightSample sample)
{
    if (!kGlassShadowTransmittanceSpec || (root.glassFlags & kGlassFlagShadowTransmittance) == 0)
    {
        return float3(1.0, 1.0, 1.0);
    }
    float3 dir;
    float tMax;
    return lightVisibilitySegment(origin, sample, dir, tMax) ? shadowTransmittance(root, origin, dir, tMax)
                                                             : float3(1.0, 1.0, 1.0);
}

// single-segment opaque visibility + glass transmittance from a precomputed raster origin
bool traceDirectLightVisibility(GpuFrameRoot root, float3 origin, RAB_LightSample sample, out float3 transmittance)
{
    transmittance = float3(1.0, 1.0, 1.0);
    float3 dir;
    float tMax;
    if (!lightVisibilitySegment(origin, sample, dir, tMax))
    {
        return true;
    }
    if (!traceVisibility(gRtxdiBridge.rays, origin, dir, 0.0, tMax))
    {
        return false;
    }
    if (kGlassShadowTransmittanceSpec && (root.glassFlags & kGlassFlagShadowTransmittance) != 0)
    {
        transmittance = glassTransmittance(root, origin, dir, tMax);
    }
    return true;
}

// true when the entire local light lies on or behind surface's geometric tangent plane (M9F SO-4)
bool isLocalLightBehindSurface(GpuLight light, float3 surfacePos, float3 geoNormal)
{
    if (light.type == LightType.Triangle)
    {
        const GpuTriangleLight tri = asTriangleLight(light);
        const float d0 = dot(tri.v0 - surfacePos, geoNormal);
        const float d1 = d0 + dot(tri.edge1, geoNormal);
        const float d2 = d0 + dot(tri.edge2, geoNormal);
        return max(d0, max(d1, d2)) <= 0.0;
    }
    return dot(light.position - surfacePos, geoNormal) <= 0.0;
}

// directional lights with tanAngularRadius == 0 are deltas (1 exact shadow ray); > 0 jitter on the solar disk
void shadeInfiniteLightsExactlySplit(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin,
                                     RTXDI_LightBufferRegion region, uint2 pixel, uint frameIndex,
                                     out float3 outDiffuse, out float3 outSpecular)
{
    outDiffuse = float3(0.0, 0.0, 0.0);
    outSpecular = float3(0.0, 0.0, 0.0);
    if (region.numLights == 0u)
    {
        return;
    }
    const BrdfView brdfView =
        ENGINE_HOIST_RIS_BRDF ? gRtxdiBridge.risBrdf
                              : prepareBrdfView(surface.normal, surface.diffuseAlbedo, surface.specularF0,
                                                surface.roughness, surface.viewDir);
    RTXDI_RandomSamplerState sunRng = RTXDI_InitRandomSampler(pixel, frameIndex, 59u);
    for (uint i = 0; i < region.numLights; ++i)
    {
        const RAB_LightInfo light = RAB_LoadLightInfo(region.firstLightIndex + i, false);
        const float2 uv = light.light.tanAngularRadius > 0.0
                              ? ((kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex)
                                     ? sampleStbn2(gRtxdiBridge.stbnTexture, pixel, frameIndex, 10u + i)
                                     : float2(RTXDI_GetNextRandom(sunRng), RTXDI_GetNextRandom(sunRng)))
                              : float2(0.5, 0.5);
        const RAB_LightSample sample = sampleDirectionalLight(light, uv);
        float3 diffShade;
        float3 specShade;
        shadeLightSamplePreparedSplit(surface, brdfView, sample, diffShade, specShade);
        if (any((diffShade + specShade) > 0.0))
        {
            float3 transmittance;
            if (traceDirectLightVisibility(root, spawnOrigin, sample, transmittance))
            {
                outDiffuse += diffShade * transmittance;
                outSpecular += specShade * transmittance;
            }
        }
    }
}

float3 shadeInfiniteLightsExactly(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin,
                                  RTXDI_LightBufferRegion region, uint2 pixel = uint2(0, 0), uint frameIndex = 0u)
{
    float3 diffuse;
    float3 specular;
    shadeInfiniteLightsExactlySplit(root, surface, spawnOrigin, region, pixel, frameIndex, diffuse, specular);
    return diffuse + specular;
}

// M9F.1 evaluates the world-space cascade cell's deterministic top-K physical light fixtures (1 shadow ray each,
// 3D STBN draw for fixture-CDF triangle selection + area UV when enabled).
// Unbiased: RAB_GetLightSampleTargetPdfForSurface excludes these same fixture IDs from RIS / ReSTIR DI / BRDF MIS,
// and each drawn triangle inside a multi-triangle fixture is scaled by fixture.totalFlux / triFlux.
void shadeDominantLightsDeterministicallySplit(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin,
                                                uint2 pixel, uint frameIndex, out float3 outDiffuse,
                                                out float3 outSpecular)
{
    outDiffuse = float3(0.0, 0.0, 0.0);
    outSpecular = float3(0.0, 0.0, 0.0);
    const uint domCount = min(gameDominantLightCount(root), 4u);
    if (domCount == 0u || root.dominantLightGrid == 0 || root.lightFixtures == 0)
    {
        return;
    }
    // M9F SO-4 / SO-10: reuse per-surface dominant cache and hoisted BrdfView
    const uint4 domFixtures = getDominantLightsForSurface(surface.position);
    const BrdfView brdfView =
        ENGINE_HOIST_RIS_BRDF ? gRtxdiBridge.risBrdf
                              : prepareBrdfView(surface.normal, surface.diffuseAlbedo, surface.specularF0,
                                                surface.roughness, surface.viewDir);
    GpuLightFixture* fixtures = bdaPtr<GpuLightFixture>(root.lightFixtures);
    RTXDI_RandomSamplerState domRng = RTXDI_InitRandomSampler(pixel, frameIndex, 53u);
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
        // Conservative geometric backface cull against the fixture's bounding sphere
        if (dot(fix.boundingSphere.xyz - surface.position, surface.geoNormal) + fix.boundingSphere.w <= 0.0)
        {
            continue;
        }
        // Single-light fixture (punctual or 1-triangle emitter): exact direct evaluation
        if (fix.lightCount == 1u)
        {
            const RAB_LightInfo light = RAB_LoadLightInfo(fix.firstLightIndex, false);
            if (isLocalLightBehindSurface(light.light, surface.position, surface.geoNormal))
            {
                continue;
            }
            const float2 uv = (kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex)
                                  ? sampleStbn2(gRtxdiBridge.stbnTexture, pixel, frameIndex, 4u + slot)
                                  : float2(RTXDI_GetNextRandom(domRng), RTXDI_GetNextRandom(domRng));
            const RAB_LightSample sample = RAB_SamplePolymorphicLight(light, surface, uv);
            float3 diffShade;
            float3 specShade;
            shadeLightSamplePreparedSplit(surface, brdfView, sample, diffShade, specShade);
            if (any((diffShade + specShade) > 0.0))
            {
                float3 transmittance;
                if (traceDirectLightVisibility(root, spawnOrigin, sample, transmittance))
                {
                    outDiffuse += diffShade * transmittance;
                    outSpecular += specShade * transmittance;
                }
            }
            continue;
        }
        // Multi-triangle physical fixture: 4-candidate zero-ray stratified RIS selects a front-facing triangle
        // before tracing 1 shadow ray, eliminating 50/50 front/back Bernoulli flicker on bulbs/lanterns (100% unbiased)
        const uint kFixtureRisCandidates = 4u;
        const float4 stbnBase = (kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex)
                                    ? sampleStbn4(gRtxdiBridge.stbnTexture, pixel, frameIndex, 4u + slot)
                                    : float4(RTXDI_GetNextRandom(domRng), RTXDI_GetNextRandom(domRng),
                                             RTXDI_GetNextRandom(domRng), RTXDI_GetNextRandom(domRng));
        float weightSum = 0.0;
        float winTargetPdf = 0.0;
        float3 winDiff = float3(0.0, 0.0, 0.0);
        float3 winSpec = float3(0.0, 0.0, 0.0);
        RAB_LightSample winSample = RAB_EmptyLightSample();
        [unroll]
        for (uint c = 0u; c < kFixtureRisCandidates; ++c)
        {
            const float uTri = (stbnBase.x + float(c)) * (1.0 / float(kFixtureRisCandidates));
            uint lightIdx = kNoneIndex;
            float triFlux = 0.0;
            if (!sampleLightInFixture(root, fix, uTri, lightIdx, triFlux))
            {
                continue;
            }
            const RAB_LightInfo light = RAB_LoadLightInfo(lightIdx, false);
            if (isLocalLightBehindSurface(light.light, surface.position, surface.geoNormal))
            {
                continue;
            }
            const float2 uv = c == 0u ? stbnBase.yz
                                      : float2(RTXDI_GetNextRandom(domRng), RTXDI_GetNextRandom(domRng));
            const RAB_LightSample candSample = RAB_SamplePolymorphicLight(light, surface, uv);
            float3 candDiff;
            float3 candSpec;
            shadeLightSamplePreparedSplit(surface, brdfView, candSample, candDiff, candSpec);
            const float targetPdf = luminance(candDiff + candSpec);
            if (!(targetPdf > 0.0))
            {
                continue;
            }
            const float risWeight = targetPdf * (fix.totalFlux / triFlux);
            weightSum += risWeight;
            const float uSel = c == 0u ? stbnBase.w : RTXDI_GetNextRandom(domRng);
            if (uSel * weightSum < risWeight)
            {
                winTargetPdf = targetPdf;
                winDiff = candDiff;
                winSpec = candSpec;
                winSample = candSample;
            }
        }
        if (winTargetPdf > 0.0 && weightSum > 0.0)
        {
            float3 transmittance;
            if (traceDirectLightVisibility(root, spawnOrigin, winSample, transmittance))
            {
                const float invPdf = (weightSum * (1.0 / float(kFixtureRisCandidates))) / winTargetPdf;
                outDiffuse += winDiff * (invPdf * transmittance);
                outSpecular += winSpec * (invPdf * transmittance);
            }
        }
    }
}

float3 shadeDominantLightsDeterministically(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin, uint2 pixel,
                                            uint frameIndex)
{
    float3 diffuse;
    float3 specular;
    shadeDominantLightsDeterministicallySplit(root, surface, spawnOrigin, pixel, frameIndex, diffuse, specular);
    return diffuse + specular;
}
