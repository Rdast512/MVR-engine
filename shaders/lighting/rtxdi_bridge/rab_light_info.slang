#ifndef ENGINE_LIGHTING_RAB_LIGHT_INFO_SLANG
#define ENGINE_LIGHTING_RAB_LIGHT_INFO_SLANG

#include "types.slang"
#include "lighting/rtxdi_bridge/rab_buffers.slang"

#define RAB_LightInfo GpuWorldLight

RAB_LightInfo RAB_EmptyLightInfo()
{
    RAB_LightInfo empty;
    empty.position = float3(0.0, 0.0, 0.0);
    empty.range = 0.0;
    empty.direction = float3(0.0, -1.0, 0.0);
    empty.intensity = 0.0;
    empty.color = float3(0.0, 0.0, 0.0);
    empty.type = kLightTypePoint;
    empty.cosInner = 1.0;
    empty.cosOuter = 0.70710678;
    empty.flags = 0u;
    empty.flux = 0.0;
    empty.edge2 = float3(0.0, 0.0, 0.0);
    empty.emissiveTex = kNoneIndex;
    empty.uv0 = float2(0.0, 0.0);
    empty.uv1 = float2(0.0, 0.0);
    empty.uv2 = float2(0.0, 0.0);
    empty.emissiveSamp = kNoneIndex;
    empty.pad0 = 0u;
    return empty;
}

// Explicit bounds guard required because RTXDI may probe light 0 even when totalLightCount == 0 (M3 spec §4).
RAB_LightInfo RAB_LoadLightInfo(uint index, bool prevFrame)
{
    const uint count = prevFrame ? gRtxdi.prevTotalLightCount : gRtxdi.currTotalLightCount;
    const uint64_t addr = prevFrame ? gRtxdi.worldLightsPrev : gRtxdi.worldLightsCurr;
    if (addr == 0 || index >= count)
    {
        return RAB_EmptyLightInfo();
    }
    return bdaPtr<GpuWorldLight>(addr)[index];
}

int RAB_TranslateLightIndex(uint lightIndex, bool currentToPrevious)
{
    if ((gRtxdi.flags & kRtxdiFlagHistoryValid) == 0u)
    {
        return -1;
    }
    const uint dstCount = currentToPrevious ? gRtxdi.prevTotalLightCount : gRtxdi.currTotalLightCount;
    return (lightIndex < dstCount) ? int(lightIndex) : -1;
}

RAB_LightInfo RAB_LoadCompactLightInfo(uint linearIndex)
{
    return RAB_EmptyLightInfo();
}

bool RAB_StoreCompactLightInfo(uint linearIndex, RAB_LightInfo lightInfo)
{
    return false;
}

float RAB_GetLightTargetPdfForVolume(RAB_LightInfo light, float3 volumeCenter, float volumeRadius)
{
    if ((light.flags & kWorldLightFlagActive) == 0u || light.flux <= 0.0 || !isfinite(light.flux))
    {
        return 0.0;
    }

    float3 lightPos = light.position;
    float lightRadius = 0.0;
    if (light.type == kLightTypeTriangle)
    {
        const float3 w1 = light.position + light.direction;
        const float3 w2 = light.position + light.edge2;
        lightPos = (light.position + w1 + w2) * (1.0 / 3.0);
        lightRadius = max(length(light.position - lightPos), max(length(w1 - lightPos), length(w2 - lightPos)));
    }

    const float distCenter = length(volumeCenter - lightPos);
    if (light.type != kLightTypeTriangle && light.range > 0.0 && (distCenter - volumeRadius) > light.range)
    {
        return 0.0;
    }

    const float minDist = max(distCenter - volumeRadius - lightRadius, max(volumeRadius * 0.25, 0.1));
    return light.flux / (minDist * minDist);
}

#endif
