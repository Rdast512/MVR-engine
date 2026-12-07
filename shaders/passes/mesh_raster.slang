#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "geometry/mesh.slang"

[[vk::push_constant]] ConstantBuffer<MeshPushData> push;

void rasterMeshlet(
    uint gtid,
    uint gid,
    MeshPushData drawPush,
    out vertices MeshVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives MeshPrimitiveOut prims[kMaxMeshletTriangles])
{
    DrawContext draw = loadDrawContext(drawPush);
    const uint meshletIndex = draw.record.meshletOffset + gid;
    if (gid >= drawPush.meshletCount || meshletIndex >= draw.primitive.meshletCount)
    {
        SetMeshOutputCounts(0, 0);
        return;
    }

    GpuMeshletDesc meshlet = loadMeshlet(draw, meshletIndex);
    const uint vertCount = min(meshlet.vertexCount, kMaxMeshletVertices);
    const uint primCount = min(meshlet.triangleCount, kMaxMeshletTriangles);
    SetMeshOutputCounts(vertCount, primCount);

    if (vertCount == 0)
    {
        return;
    }

    float4x4 mvp = objectToClip(loadCamera(draw.root), draw.nodeInstance.worldMatrix);

    for (uint vi = gtid; vi < vertCount; vi += kGroupSize)
    {
        const GpuVertex v = loadMeshletCorner(draw, meshlet, vi);
        verts[vi].pos = mul(mvp, float4(v.pos, 1.0));
        verts[vi].fragColor = v.color;
        verts[vi].fragTexCoord = v.texCoord;
    }

    for (uint ti = gtid; ti < primCount; ti += kGroupSize)
    {
        tris[ti] = loadFrontFacingTriangle(draw, meshlet, ti);
        prims[ti].drawIndex = drawPush.drawIndex;
    }
}

[shader("mesh")]
[numthreads(kGroupSize, 1, 1)]
[outputtopology("triangle")]
void meshMain(
    uint gtid : SV_GroupThreadID,
    uint gid  : SV_GroupID,
    out vertices MeshVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives MeshPrimitiveOut prims[kMaxMeshletTriangles])
{
    rasterMeshlet(gtid, gid, push, verts, tris, prims);
}

[shader("mesh")]
[numthreads(kGroupSize, 1, 1)]
[outputtopology("triangle")]
void meshIndirectMain(
    uint gtid      : SV_GroupThreadID,
    uint gid       : SV_GroupID,
    uint drawIndex : SV_DrawIndex,
    out vertices MeshVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives MeshPrimitiveOut prims[kMaxMeshletTriangles])
{
    MeshPushData indirectPush;
    indirectPush.frameRoot = push.frameRoot;
    indirectPush.drawIndex = push.drawIndex + drawIndex;
    indirectPush.meshletCount = 0xffffffffu;
    rasterMeshlet(gtid, gid, indirectPush, verts, tris, prims);
}
