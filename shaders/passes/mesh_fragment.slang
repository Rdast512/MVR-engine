#include "types.slang"
#include "core/frame.slang"
#include "material/pbr.slang"

[[vk::push_constant]] ConstantBuffer<MeshPushData> push;

[shader("fragment")]
float4 fragMain(MeshVertexOut vertIn, MeshPrimitiveOut primIn) : SV_TARGET
{
    DrawContext draw = loadDrawContext(push.frameRoot, primIn.drawIndex);
    return sampleBaseColor(draw.root, loadMaterial(draw), vertIn.fragTexCoord, vertIn.fragColor);
}
