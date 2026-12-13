#include "types.slang"
#include "core/binding.slang"

// Async-compute world-space light preparation (64 threads):
// Transforms model-space GpuLight[] through host-written GpuObjectUB[] (zero race with graphics scene_update)
// into contiguous [localLights..., infiniteLights..., optionalFallbackSun] DeviceOnly GpuWorldLight[].

struct LightWorldPushData
{
    uint64_t frameRoot;
    uint64_t sourceIndexMap; // uint[sceneLightCount]: maps output slot -> index in GpuFrameRoot.lights
    uint64_t outWorldLights; // GpuWorldLight[totalLightCount]
    uint sceneLightCount;
    uint totalLightCount;    // sceneLightCount + (hasFallbackSun ? 1 : 0)
    uint hasFallbackSun;
    uint pad0;
    // Fallback sun directional light authored in world space (used when enabled or scene has 0 lights)
    float3 sunDirection;     // unit direction light rays travel (toward ground)
    float sunIntensity;
    float3 sunColor;
    float sunAngularRadius;  // radians (0 = sharp shadows, ~0.00465 = sun disk)
};

[[vk::push_constant]] ConstantBuffer<LightWorldPushData> push;

static const uint kEntityFlagActive = 1u << 0;

[shader("compute")]
[numthreads(64, 1, 1)]
void lightWorldMain(uint3 tid : SV_DispatchThreadID)
{
    const uint outIdx = tid.x;
    if (outIdx >= push.totalLightCount)
    {
        return;
    }

    GpuWorldLight* dst = bdaPtr<GpuWorldLight>(push.outWorldLights);

    // Optional fallback sun lives at the tail of infiniteLightBufferRegion
    if (push.hasFallbackSun != 0u && outIdx == push.sceneLightCount)
    {
        GpuWorldLight sun;
        sun.position = float3(0.0, 0.0, 0.0);
        sun.range = 0.0;
        const float dirLen = length(push.sunDirection);
        sun.direction = (dirLen > 1e-6) ? (push.sunDirection / dirLen) : float3(0.0, -1.0, 0.0);
        sun.intensity = max(push.sunIntensity, 0.0);
        sun.color = max(push.sunColor, float3(0.0, 0.0, 0.0));
        sun.type = kLightTypeDirectional;
        sun.cosInner = max(push.sunAngularRadius, 0.0);
        sun.cosOuter = 0.0;
        sun.flags = (sun.intensity > 0.0) ? kWorldLightFlagActive : 0u;
        sun.pad0 = 0.0;
        dst[outIdx] = sun;
        return;
    }

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const uint srcIdx = bdaPtr<uint>(push.sourceIndexMap)[outIdx];
    if (srcIdx >= root.lightCount)
    {
        GpuWorldLight empty;
        empty.position = float3(0.0, 0.0, 0.0);
        empty.range = 0.0;
        empty.direction = float3(0.0, -1.0, 0.0);
        empty.intensity = 0.0;
        empty.color = float3(0.0, 0.0, 0.0);
        empty.type = kLightTypePoint;
        empty.cosInner = 1.0;
        empty.cosOuter = 0.70710678;
        empty.flags = 0u;
        empty.pad0 = 0.0;
        dst[outIdx] = empty;
        return;
    }

    const GpuLight src = bdaPtr<GpuLight>(root.lights)[srcIdx];

    float4x4 modelMat = float4x4(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0);
    bool entityActive = true;
    if (src.instanceIndex < root.instanceCount)
    {
        const GpuObjectUB inst = bdaPtr<GpuObjectUB>(root.instances)[src.instanceIndex];
        modelMat = inst.modelMatrix;
        entityActive = (inst.instanceFlags & kEntityFlagActive) != 0u;
    }

    const float3 worldPos = mul(modelMat, float4(src.position, 1.0)).xyz;
    const float3 rawDir = mul(float3x3(modelMat), src.direction);
    const float dirLen = length(rawDir);
    const float3 worldDir = (dirLen > 1e-6) ? (rawDir / dirLen) : float3(0.0, -1.0, 0.0);

    // Scale point/spot range by max axis scale so scaled glTF scenes keep consistent light reach
    const float sx = length(float3(modelMat[0][0], modelMat[1][0], modelMat[2][0]));
    const float sy = length(float3(modelMat[0][1], modelMat[1][1], modelMat[2][1]));
    const float sz = length(float3(modelMat[0][2], modelMat[1][2], modelMat[2][2]));
    const float maxScale = max(sx, max(sy, sz));

    GpuWorldLight outLight;
    outLight.position = worldPos;
    outLight.range = (src.range > 0.0) ? (src.range * maxScale) : 0.0;
    outLight.direction = worldDir;
    outLight.intensity = max(src.intensity, 0.0);
    outLight.color = max(src.color, float3(0.0, 0.0, 0.0));
    outLight.type = src.type;
    if (src.type == kLightTypeSpot)
    {
        outLight.cosInner = cos(src.innerCone);
        outLight.cosOuter = cos(src.outerCone);
    }
    else
    {
        outLight.cosInner = 0.0;
        outLight.cosOuter = 0.0;
    }
    outLight.flags = (entityActive && outLight.intensity > 0.0) ? kWorldLightFlagActive : 0u;
    outLight.pad0 = 0.0;

    dst[outIdx] = outLight;
}
