#include "types.slang"
#include "core/binding.slang"

// Async-compute RTXDI 3.2 light presampling passes (M6.3):
//   - rtxdiPresampleLocalMain : flux-weighted Power_RIS local light tiles from PDF mip hierarchy
//   - rtxdiPresampleRegirMain : world-space ReGIR Onion cell light slots from Power_RIS tiles or Uniform

#define RTXDI_ENABLE_PRESAMPLING 1
#define RTXDI_REGIR_MODE RTXDI_REGIR_ONION

#include <Rtxdi/RtxdiParameters.h>
#include "lighting/rtxdi_bridge/regir_view.slang"

struct RtxdiPresamplePushData
{
    uint64_t worldLights; // GpuWorldLight[totalLightCount]
    uint64_t risBuffer;   // uint2[risBufferCapacity]
    uint64_t regirParams; // ReGIR_Parameters* (0 when ReGIR inactive)
    uint totalLightCount;
    uint risBufferCapacity;
    uint firstLocalLight;
    uint localLightCount;
    uint pdfTextureSampled; // sampled heap index (kNoneIndex guards zero-light scenes, M6 §4)
    uint pdfWidth;
    uint pdfHeight;
    uint tileSize;
    uint tileCount;
    uint risBufferOffset;
    uint regirLightSlotCount;
    uint frameIndex;
};

[[vk::push_constant]] ConstantBuffer<RtxdiPresamplePushData> push;

static RtxdiRisBufferView gPresampleRisBuffer;
#define RTXDI_RIS_BUFFER gPresampleRisBuffer

// Minimal RAB_* callbacks required by RTXDI_PresampleLocalLights & RTXDI_PresampleLocalLightsForReGIR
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

RAB_LightInfo RAB_LoadLightInfo(uint index, bool prevFrame)
{
    if (push.worldLights == 0 || index >= push.totalLightCount)
    {
        return RAB_EmptyLightInfo();
    }
    return bdaPtr<GpuWorldLight>(push.worldLights)[index];
}

RAB_LightInfo RAB_LoadCompactLightInfo(uint linearIndex)
{
    return RAB_EmptyLightInfo();
}

bool RAB_StoreCompactLightInfo(uint linearIndex, RAB_LightInfo lightInfo)
{
    return false;
}

// Conservative volume importance for ReGIR Onion cell building (Point, Spot, single/double-sided Triangle).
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

        if ((light.flags & kWorldLightFlagDoubleSided) == 0u)
        {
            const float3 rawN = cross(light.direction, light.edge2);
            const float nLen = length(rawN);
            if (nLen <= 1e-10)
            {
                return 0.0;
            }
            const float3 nL = rawN / nLen;
            if (dot(volumeCenter - light.position, nL) + volumeRadius <= 0.0)
            {
                return 0.0;
            }
        }
    }

    const float3 toCell = volumeCenter - lightPos;
    const float distCenter = length(toCell);

    if (light.type != kLightTypeTriangle && light.range > 0.0 && (distCenter - volumeRadius) > light.range)
    {
        return 0.0;
    }

    if (light.type == kLightTypeSpot && distCenter > volumeRadius && distCenter > 1e-4)
    {
        const float cosAxis = dot(light.direction, toCell / distCenter);
        const float sinCell = saturate(volumeRadius / distCenter);
        const float cosCell = sqrt(max(1.0 - sinCell * sinCell, 0.0));
        const float sinOuter = sqrt(max(1.0 - light.cosOuter * light.cosOuter, 0.0));
        const float cosExpanded = light.cosOuter * cosCell - sinOuter * sinCell;
        if (cosAxis < cosExpanded)
        {
            return 0.0;
        }
    }

    const float minDist = max(distCenter - volumeRadius - lightRadius, max(volumeRadius * 0.25, 0.1));
    return light.flux / (minDist * minDist);
}

#define ReGIR_Parameters RegirParametersView
#include <Rtxdi/Utils/RandomSamplerPerPassSeeds.hlsli>
#include <Rtxdi/Utils/RandomSamplerState.hlsli>
#include <Rtxdi/LightSampling/PresamplingFunctions.hlsli>

[shader("compute")]
[numthreads(256, 1, 1)]
void rtxdiPresampleLocalMain(uint3 tid : SV_DispatchThreadID)
{
    // M6 §4 zero local-light guard: never sample kNoneIndex PDF texture on sun-only scenes
    if (push.localLightCount == 0u || push.pdfTextureSampled == kNoneIndex || push.risBuffer == 0 ||
        push.tileSize == 0u || push.tileCount == 0u)
    {
        return;
    }

    const uint linearThread = tid.x;
    const uint totalSamples = push.tileSize * push.tileCount;
    if (linearThread >= totalSamples)
    {
        return;
    }

    gPresampleRisBuffer.ptr = bdaPtr<uint2>(push.risBuffer);
    gPresampleRisBuffer.capacity = push.risBufferCapacity;

    const uint tileIndex = linearThread / push.tileSize;
    const uint sampleInTile = linearThread % push.tileSize;

    RTXDI_RandomSamplerState rng =
        RTXDI_InitRandomSampler(uint2(sampleInTile, tileIndex), push.frameIndex, 17u);

    RTXDI_LightBufferRegion localRegion;
    localRegion.firstLightIndex = push.firstLocalLight;
    localRegion.numLights = push.localLightCount;
    localRegion.pad1 = 0u;
    localRegion.pad2 = 0u;

    RTXDI_RISBufferSegmentParameters seg;
    seg.bufferOffset = push.risBufferOffset;
    seg.tileSize = push.tileSize;
    seg.tileCount = push.tileCount;
    seg.pad1 = 0u;

    RTXDI_PresampleLocalLights(rng, tex2D(push.pdfTextureSampled), uint2(push.pdfWidth, push.pdfHeight), tileIndex,
                               sampleInTile, localRegion, seg);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void rtxdiPresampleRegirMain(uint3 tid : SV_DispatchThreadID)
{
    if (push.localLightCount == 0u || push.risBuffer == 0 || push.regirParams == 0)
    {
        return;
    }

    const uint lightSlot = tid.x;
    if (lightSlot >= push.regirLightSlotCount)
    {
        return;
    }

    gPresampleRisBuffer.ptr = bdaPtr<uint2>(push.risBuffer);
    gPresampleRisBuffer.capacity = push.risBufferCapacity;

    const RegirParametersView regirView = makeRegirParametersView(push.regirParams);
    const uint lightsPerCell = max(regirView.commonParams.lightsPerCell, 1u);
    const uint cellIndex = lightSlot / lightsPerCell;
    const uint slotInCell = lightSlot % lightsPerCell;

    RTXDI_RandomSamplerState rng =
        RTXDI_InitRandomSampler(uint2(slotInCell, cellIndex), push.frameIndex, 19u);
    RTXDI_RandomSamplerState coherentRng =
        RTXDI_InitRandomSampler(uint2(cellIndex, 0u), push.frameIndex, 19u);

    RTXDI_LightBufferRegion localRegion;
    localRegion.firstLightIndex = push.firstLocalLight;
    localRegion.numLights = push.localLightCount;
    localRegion.pad1 = 0u;
    localRegion.pad2 = 0u;

    RTXDI_RISBufferSegmentParameters seg;
    seg.bufferOffset = push.risBufferOffset;
    seg.tileSize = push.tileSize;
    seg.tileCount = push.tileCount;
    seg.pad1 = 0u;

    RTXDI_PresampleLocalLightsForReGIR(rng, coherentRng, lightSlot, localRegion, seg, regirView);
}
