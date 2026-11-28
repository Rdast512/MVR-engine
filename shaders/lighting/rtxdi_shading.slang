// Shared direct-lighting shading helpers for passes/rtxdi_shade.slang and passes/rtxdi_streaming_ris.slang.
// Included after lighting/rtxdi_bridge.slang (and importing lighting.glass).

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
        const RAB_LightSample sample = RAB_SamplePolymorphicLight(light, surface, float2(0.0, 0.0));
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
