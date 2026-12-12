#ifndef ENGINE_CORE_FRAME_SLANG
#define ENGINE_CORE_FRAME_SLANG

#include "types.slang"
#include "core/binding.slang"

GpuCameraData loadCamera(GpuFrameRoot root)
{
    return bdaPtr<GpuCameraData>(root.camera)[0];
}

GpuTargets loadTargets(GpuFrameRoot root)
{
    return bdaPtr<GpuTargets>(root.targets)[0];
}

// sparse extension row pointer; caller checks extensionIndex != kNoneIndex before calling
GpuMaterialExtension* materialExtensionPtr(GpuFrameRoot root, uint extensionIndex)
{
    return bdaPtr<GpuMaterialExtension>(root.pbrExtensions) + extensionIndex;
}

// lights are stored in model space; the owning instance places them in the world
GpuLight loadWorldLight(GpuFrameRoot root, uint lightIndex)
{
    GpuLight light = bdaPtr<GpuLight>(root.lights)[lightIndex];
    const float4x4 model = bdaPtr<GpuObjectUB>(root.instances)[light.instanceIndex].modelMatrix;
    light.position = mul(model, float4(light.position, 1.0)).xyz;
    light.direction = normalize(mul(model, float4(light.direction, 0.0)).xyz);
    return light;
}

#endif
