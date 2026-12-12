#include "types.slang"
#include "core/binding.slang"

// Expands static GpuNodeInstanceLink[] + per-entity GpuObjectUB[] + GpuNode[] into DeviceOnly GpuNodeInstance[] on GPU.
struct SceneUpdatePushData
{
    uint64_t frameRoot;
    uint64_t nodeInstanceLinks;
};

[[vk::push_constant]] ConstantBuffer<SceneUpdatePushData> push;

float4x4 affineToMat4(float4 rows[3])
{
    return float4x4(
        rows[0],
        rows[1],
        rows[2],
        float4(0.0, 0.0, 0.0, 1.0));
}

float4 transformSphere(float4x4 m, float4 sphere)
{
    const float3 center = mul(m, float4(sphere.xyz, 1.0)).xyz;
    const float3 c0 = float3(m[0].x, m[1].x, m[2].x);
    const float3 c1 = float3(m[0].y, m[1].y, m[2].y);
    const float3 c2 = float3(m[0].z, m[1].z, m[2].z);
    const float maxScale = sqrt(max(dot(c0, c0), max(dot(c1, c1), dot(c2, c2))));
    return float4(center, sphere.w * maxScale);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sceneUpdateMain(uint3 tid : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const uint idx = tid.x;
    if (idx >= root.nodeInstanceCount)
    {
        return;
    }

    const GpuNodeInstanceLink link = bdaPtr<GpuNodeInstanceLink>(push.nodeInstanceLinks)[idx];
    const GpuObjectUB entity = bdaPtr<GpuObjectUB>(root.instances)[link.entityIndex];
    const GpuModel model = bdaPtr<GpuModel>(root.models)[link.modelIndex];
    const GpuNode node = bdaPtr<GpuNode>(model.nodes)[link.nodeIndex];

    const float4x4 localToModel = affineToMat4(node.localToModel);
    const float4x4 world = mul(entity.modelMatrix, localToModel);
    const float4x4 prevWorld = mul(entity.prevModelMatrix, localToModel);
    const bool isMirrored = determinant(float3x3(world)) < 0.0;

    GpuNodeInstance outRow;
    outRow.worldMatrix = world;
    outRow.prevWorldMatrix = prevWorld;
    outRow.boundingSphere = transformSphere(entity.modelMatrix, node.boundingSphere);
    outRow.entityIndex = link.entityIndex;
    outRow.modelIndex = link.modelIndex;
    outRow.nodeIndex = link.nodeIndex;
    // preserve active entity visibility bit in high flag bit so cull_instances skips inactive entities
    const uint entityActive = ((entity.instanceFlags & 1u) != 0u) ? (1u << 1u) : 0u;
    outRow.flags = (node.flags & ~kNodeFlagFlipWinding) | (isMirrored ? kNodeFlagFlipWinding : 0u) | entityActive;

    bdaPtr<GpuNodeInstance>(root.nodeInstances)[idx] = outRow;
}
