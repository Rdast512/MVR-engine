#ifndef ENGINE_LIGHTING_RAB_LIGHT_SAMPLING_SLANG
#define ENGINE_LIGHTING_RAB_LIGHT_SAMPLING_SLANG

#include "material/brdf.slang"
#include "lighting/lights.slang"
#include "lighting/rtxdi_bridge/rab_buffers.slang"
#include "lighting/rtxdi_bridge/rab_light_info.slang"
#include "lighting/rtxdi_bridge/rab_light_sample.slang"
#include "lighting/rtxdi_bridge/rab_surface.slang"

float2 RAB_GetEnvironmentMapRandXYFromDir(float3 worldDirection)
{
    return float2(0.0, 0.0);
}

float RAB_EvaluateEnvironmentMapSamplingPdf(float3 L)
{
    return 0.0;
}

float RAB_EvaluateLocalLightSourcePdf(uint lightIndex)
{
    const uint n = gRtxdi.lightBufferParams.localLightBufferRegion.numLights;
    return (n > 0u) ? (1.0 / float(n)) : 0.0;
}

void rabEvaluateDirectBrdf(RAB_Surface surface, float3 L, out float3 diffuse, out float3 specular)
{
    diffuse = float3(0.0, 0.0, 0.0);
    specular = float3(0.0, 0.0, 0.0);

    if (!surface.valid)
    {
        return;
    }
    const float NdotL = dot(surface.worldNormal, L);
    if (NdotL <= 0.0 || dot(surface.worldGeoNormal, L) <= 0.0)
    {
        return;
    }

    const BrdfEval ev = evalBrdfSplit(
        surface.worldNormal, surface.material.diffuseAlbedo, surface.material.f0, surface.material.roughness,
        surface.viewDir, L);
    diffuse = ev.diffuse * NdotL;
    specular = ev.specular * NdotL;
}

float RAB_GetLightSampleTargetPdfForSurface(RAB_LightSample lightSample, RAB_Surface surface)
{
    if (lightSample.solidAnglePdf <= 0.0 || !surface.valid)
    {
        return 0.0;
    }
    float3 diffuse;
    float3 specular;
    rabEvaluateDirectBrdf(surface, lightSample.direction, diffuse, specular);
    return brdfLuminance((diffuse + specular) * lightSample.radiance) / lightSample.solidAnglePdf;
}

void RAB_GetLightDirDistance(RAB_Surface surface, RAB_LightSample lightSample, out float3 lightDir, out float lightDistance)
{
    lightDir = lightSample.direction;
    lightDistance = lightSample.distance;
}

RAB_LightSample RAB_SamplePolymorphicLight(RAB_LightInfo lightInfo, RAB_Surface surface, float2 uv)
{
    if (!surface.valid)
    {
        return RAB_EmptyLightSample();
    }
    const EvaluatedLight ev = evalWorldLight(lightInfo, surface.worldPos, uv);
    if (!ev.valid)
    {
        return RAB_EmptyLightSample();
    }

    RAB_LightSample outSample;
    outSample.position = ev.isInfinite ? (surface.worldPos + ev.direction * ev.distance) : lightInfo.position;
    outSample.direction = ev.direction;
    outSample.radiance = ev.radiance;
    outSample.distance = ev.distance;
    outSample.solidAnglePdf = 1.0;
    outSample.isInfinite = ev.isInfinite;
    return outSample;
}

// Punctual-only in M3.2 (M6 adds emissive triangle hit lookup); uses stashed offset origin per M3 spec §4.
bool RAB_TraceRayForLocalLight(float3 origin, float3 direction, float tMin, float tMax,
                               out uint lightIndex, out float2 randomXY)
{
    lightIndex = RTXDI_InvalidLightIndex;
    randomXY = float2(0.0, 0.0);
    ++gPixelRayCount;
    const float3 safeOrigin = (dot(gStashedRayOriginOffset, gStashedRayOriginOffset) > 0.0)
                                  ? gStashedRayOriginOffset
                                  : origin;
    return !traceVisibility(gRoot.tlas, safeOrigin, direction, tMin, tMax);
}

#endif
