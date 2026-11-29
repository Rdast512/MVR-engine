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
    transmittance = shadowTransmittance(root, origin, dir, tMax);
    return true;
}

// directional lights are deltas: one shadow ray each shades them exactly, without RIS noise
float3 shadeInfiniteLightsExactly(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin,
                                  RTXDI_LightBufferRegion region)
{
    float3 radiance = float3(0.0, 0.0, 0.0);
    for (uint i = 0; i < region.numLights; ++i)
    {
        const RAB_LightInfo light = RAB_LoadLightInfo(region.firstLightIndex + i, false);
        const RAB_LightSample sample = sampleDirectionalLight(light);
        const float3 shade = shadeLightSample(surface, sample);
        if (any(shade > 0.0))
        {
            float3 transmittance;
            if (traceDirectLightVisibility(root, spawnOrigin, sample, transmittance))
            {
                radiance += shade * transmittance;
            }
        }
    }
    return radiance;
}

// M9.3 evaluates the cluster's deterministic top-K local lights (1 shadow ray each, STBN area UV jitter when enabled).
// Unbiased: RAB_GetLightSampleTargetPdfForSurface excludes these same light indices from RIS / ReSTIR DI.
float3 shadeDominantLightsDeterministically(GpuFrameRoot root, RAB_Surface surface, float3 spawnOrigin, uint2 pixel,
                                            uint frameIndex)
{
    const uint domCount = min(gameDominantLightCount(root), 4u);
    if (domCount == 0u || root.dominantLightGrid == 0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    const uint4 domLights = loadDominantLightsForWorldPos(root, gRtxdiBridge.camera, surface.position);
    RTXDI_RandomSamplerState domRng = RTXDI_InitRandomSampler(pixel, frameIndex, 53u);
    float3 radiance = float3(0.0, 0.0, 0.0);
    for (uint slot = 0u; slot < domCount; ++slot)
    {
        const uint lightIdx = slot == 0u ? domLights.x : (slot == 1u ? domLights.y : (slot == 2u ? domLights.z : domLights.w));
        if (lightIdx == kNoneIndex || lightIdx >= gRtxdiBridge.localLightCount)
        {
            continue;
        }
        const RAB_LightInfo light = RAB_LoadLightInfo(lightIdx, false);
        const float2 uv = (kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex)
                              ? sampleStbn2(gRtxdiBridge.stbnTexture, pixel, frameIndex, 4u + slot)
                              : float2(RTXDI_GetNextRandom(domRng), RTXDI_GetNextRandom(domRng));
        const RAB_LightSample sample = RAB_SamplePolymorphicLight(light, surface, uv);
        const float3 shade = shadeLightSample(surface, sample);
        if (any(shade > 0.0))
        {
            float3 transmittance;
            if (traceDirectLightVisibility(root, spawnOrigin, sample, transmittance))
            {
                radiance += shade * transmittance;
            }
        }
    }
    return radiance;
}
