#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"

// Fullscreen composite pass copying compute-resolved color to the swapchain image.
struct VisCompositePushData
{
    uint64_t frameRoot;
};

[[vk::push_constant]] ConstantBuffer<VisCompositePushData> push;

struct FullscreenVertOut
{
    float4 pos : SV_Position;
};

[shader("vertex")]
FullscreenVertOut visCompositeVertMain(uint vertexId : SV_VertexID)
{
    const float2 uv = float2((vertexId << 1u) & 2u, vertexId & 2u);
    FullscreenVertOut outVert;
    outVert.pos = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return outVert;
}

[shader("fragment")]
float4 visCompositeFragMain(FullscreenVertOut vertIn) : SV_TARGET
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    const int2 pix = clamp(int2(vertIn.pos.xy), int2(0, 0),
                           int2(max(int(targets.renderWidth) - 1, 0), max(int(targets.renderHeight) - 1, 0)));
    return tex2D(targets.resolvedColorSampled).Load(int3(pix, 0));
}
