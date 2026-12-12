#include "types.slang"
#include "core/binding.slang"
#include "core/culling.slang"
#include "core/debug.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "geometry/mesh.slang"
#include "material/pbr.slang"

// Two-phase GPU-culled mesh raster + geometry debug shaders reading GpuFrameRoot.visibleMeshlets[].

[[vk::push_constant]] ConstantBuffer<MeshCulledPushData> push;

static const uint kTriangleIdBits = 7;

struct MeshDebugVertexOut
{
    float4 pos     : SV_Position;
    float3 viewPos : VIEW_POS;
};

struct MeshDebugPrimitiveOut
{
    nointerpolation uint primitiveId : PRIM_ID;
    nointerpolation uint drawIndex   : DRAW_INDEX;
};

uint resolveCulledVisibleIndex(uint gid, out uint maxCount)
{
    const GpuCullDispatchArgs args = bdaPtr<GpuCullDispatchArgs>(push.dispatchArgs)[0];
    const uint base = (push.phase == 0u) ? 0u : args.phase2VisibleOffset;
    maxCount = (push.phase == 0u) ? args.phase1DrawX : args.phase2DrawX;
    return base + gid;
}

uint3 loadModelFrontFacingTriangle(GpuModel model, uint nodeFlags, GpuMeshletDesc meshlet, uint ti)
{
    uint8_t* corners = bdaPtr<uint8_t>(model.meshletTriangles);
    const uint base = meshlet.triangleOffset + ti * 3u;
    const uint3 tri = uint3(uint(corners[base + 0u]), uint(corners[base + 1u]), uint(corners[base + 2u]));
    return ((nodeFlags & kNodeFlagFlipWinding) != 0u) ? tri.xzy : tri;
}

[shader("mesh")]
[numthreads(kGroupSize, 1, 1)]
[outputtopology("triangle")]
void meshCulledMain(
    uint gtid : SV_GroupThreadID,
    uint gid  : SV_GroupID,
    out vertices MeshVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives MeshPrimitiveOut prims[kMaxMeshletTriangles])
{
    uint maxCount = 0u;
    const uint visIdx = resolveCulledVisibleIndex(gid, maxCount);
    if (gid >= maxCount)
    {
        SetMeshOutputCounts(0, 0);
        return;
    }

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuVisibleMeshlet vm = bdaPtr<GpuVisibleMeshlet>(root.visibleMeshlets)[visIdx];
    const GpuNodeInstance ni = bdaPtr<GpuNodeInstance>(root.nodeInstances)[vm.nodeInstanceIndex];
    const GpuModel model = bdaPtr<GpuModel>(root.models)[ni.modelIndex];
    const GpuMeshletDesc meshlet = bdaPtr<GpuMeshletDesc>(model.meshlets)[vm.meshletRow];

    const uint vertCount = min(meshlet.vertexCount, kMaxMeshletVertices);
    const uint primCount = min(meshlet.triangleCount, kMaxMeshletTriangles);
    SetMeshOutputCounts(vertCount, primCount);
    if (vertCount == 0u)
    {
        return;
    }

    const GpuMeshletBounds bounds = loadMeshletBounds(model, vm.meshletRow);
    const uint primAbsoluteIndex = model.firstPrimitive + bounds.primitiveLocalIndex;
    const float4x4 mvp = objectToClip(loadCamera(root), ni.worldMatrix);

    for (uint vi = gtid; vi < vertCount; vi += kGroupSize)
    {
        const uint vertexIndex = bdaPtr<uint>(model.meshletVertices)[meshlet.vertexOffset + vi];
        verts[vi].pos = mul(mvp, float4(loadPosition(model, vertexIndex), 1.0));
        verts[vi].fragColor = loadColor(model, vertexIndex).rgb;
        verts[vi].fragTexCoord = loadUv0(model, vertexIndex);
    }

    for (uint ti = gtid; ti < primCount; ti += kGroupSize)
    {
        tris[ti] = loadModelFrontFacingTriangle(model, ni.flags, meshlet, ti);
        prims[ti].drawIndex = primAbsoluteIndex;
    }
}

[shader("fragment")]
float4 fragCulledMain(MeshVertexOut vertIn, MeshPrimitiveOut primIn) : SV_TARGET
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[primIn.drawIndex];
    const uint matRow = (prim.materialId == kNoneIndex) ? 0u : prim.materialId;
    const GpuMaterial mat = bdaPtr<GpuMaterial>(root.materials)[matRow];
    return sampleBaseColor(root, mat, vertIn.fragTexCoord, vertIn.fragColor);
}

[shader("mesh")]
[numthreads(kGroupSize, 1, 1)]
[outputtopology("triangle")]
void meshDebugCulledMain(
    uint gtid : SV_GroupThreadID,
    uint gid  : SV_GroupID,
    out vertices MeshDebugVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives MeshDebugPrimitiveOut prims[kMaxMeshletTriangles])
{
    uint maxCount = 0u;
    const uint visIdx = resolveCulledVisibleIndex(gid, maxCount);
    if (gid >= maxCount)
    {
        SetMeshOutputCounts(0, 0);
        return;
    }

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuVisibleMeshlet vm = bdaPtr<GpuVisibleMeshlet>(root.visibleMeshlets)[visIdx];
    const GpuNodeInstance ni = bdaPtr<GpuNodeInstance>(root.nodeInstances)[vm.nodeInstanceIndex];
    const GpuModel model = bdaPtr<GpuModel>(root.models)[ni.modelIndex];
    const GpuMeshletDesc meshlet = bdaPtr<GpuMeshletDesc>(model.meshlets)[vm.meshletRow];

    const uint vertCount = min(meshlet.vertexCount, kMaxMeshletVertices);
    const uint primCount = min(meshlet.triangleCount, kMaxMeshletTriangles);
    SetMeshOutputCounts(vertCount, primCount);
    if (vertCount == 0u)
    {
        return;
    }

    const GpuCameraData camera = loadCamera(root);
    const float4x4 modelView = mul(camera.view, ni.worldMatrix);

    for (uint vi = gtid; vi < vertCount; vi += kGroupSize)
    {
        const uint vertexIndex = bdaPtr<uint>(model.meshletVertices)[meshlet.vertexOffset + vi];
        const float4 viewPos = mul(modelView, float4(loadPosition(model, vertexIndex), 1.0));
        verts[vi].pos = mul(camera.proj, viewPos);
        verts[vi].viewPos = viewPos.xyz;
    }

    for (uint ti = gtid; ti < primCount; ti += kGroupSize)
    {
        tris[ti] = loadModelFrontFacingTriangle(model, ni.flags, meshlet, ti);
        prims[ti].primitiveId = (vm.meshletRow << kTriangleIdBits) | ti;
        prims[ti].drawIndex = visIdx;
    }
}

uint culledDebugId(GpuFrameRoot root, uint mode, uint primitiveId, uint visIdx)
{
    switch (mode)
    {
    case kDebugViewMeshlets:
        return primitiveId >> kTriangleIdBits;
    case kDebugViewPrimitives:
    {
        const GpuVisibleMeshlet vm = bdaPtr<GpuVisibleMeshlet>(root.visibleMeshlets)[visIdx];
        const GpuNodeInstance ni = bdaPtr<GpuNodeInstance>(root.nodeInstances)[vm.nodeInstanceIndex];
        const GpuModel model = bdaPtr<GpuModel>(root.models)[ni.modelIndex];
        const GpuMeshletBounds bounds = loadMeshletBounds(model, vm.meshletRow);
        return model.firstPrimitive + bounds.primitiveLocalIndex;
    }
    case kDebugViewNodeInstances:
        return bdaPtr<GpuVisibleMeshlet>(root.visibleMeshlets)[visIdx].nodeInstanceIndex;
    default:
        return primitiveId;
    }
}

[shader("fragment")]
float4 fragDebugCulledMain(MeshDebugVertexOut vertIn, MeshDebugPrimitiveOut primIn,
                           float3 barycentrics : SV_Barycentrics) : SV_TARGET
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    float3 color = debugIdColor(culledDebugId(root, debugMode(root), primIn.primitiveId, primIn.drawIndex));

    const float3 faceNormal = normalize(cross(ddx(vertIn.viewPos), ddy(vertIn.viewPos)));
    const float headlight = abs(dot(faceNormal, normalize(vertIn.viewPos)));
    color *= 0.35 + 0.65 * headlight;

    if (debugHasFlag(root, kDebugFlagEdges))
    {
        color = lerp(color, float3(0.0, 0.0, 0.0), debugWireframeEdge(barycentrics));
    }
    return float4(color, 1.0);
}
