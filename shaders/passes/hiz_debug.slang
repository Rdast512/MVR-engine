#include "types.slang"
#include "core/binding.slang"
#include "core/debug.slang"
#include "core/frame.slang"

// Fullscreen visualization for DebugView::HiZPyramid (respects debugParam mip and debugScale).
// Matches HiZDebugPushData in src/render/vk_hiz.hpp (24 B).
struct HiZDebugPushData
{
    uint64_t frameRoot;
    uint hizHeapIndex;
    uint samplerHeapIndex;
    uint maxMip;
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<HiZDebugPushData> push;

struct FullscreenOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD;
};

[shader("vertex")]
FullscreenOut hizDebugVertMain(uint vertexId : SV_VertexID)
{
    FullscreenOut output;
    const float2 uv = float2((vertexId << 1u) & 2u, vertexId & 2u);
    output.uv = uv;
    output.pos = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return output;
}

[shader("fragment")]
float4 hizDebugFragMain(FullscreenOut input) : SV_TARGET
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuCameraData cam = loadCamera(root);
    const uint mip = min(debugParam(root), push.maxMip);

    const float z = tex2DFloat(push.hizHeapIndex).SampleLevel(samplerOf(push.samplerHeapIndex), input.uv, float(mip));
    if (z <= 0.0)
    {
        return float4(0.02, 0.02, 0.04, 1.0);
    }

    // reverse-Z linear depth: near -> cam.nearZ, far -> cam.farZ
    const float linearZ = (cam.nearZ * cam.farZ) / max(cam.nearZ + z * (cam.farZ - cam.nearZ), 1e-6);
    const float normalized = 1.0 / (1.0 + (linearZ / max(cam.nearZ, 1e-4)) * 0.015 * max(debugScale(root), 1e-4));
    const float shade = saturate(normalized);
    return float4(shade, shade, shade, 1.0);
}
