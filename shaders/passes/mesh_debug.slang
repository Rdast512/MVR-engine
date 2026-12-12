#include "types.slang"
#include "core/binding.slang"
#include "core/debug.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "geometry/mesh.slang"

// geometry debug views: same meshlet path as mesh_raster, colored by id instead of material

[[vk::push_constant]] ConstantBuffer<MeshPushData> push;

// meshlets hold at most kMaxMeshletTriangles (< 128) triangles
static const uint kTriangleIdBits = 7;

struct MeshDebugVertexOut
{
    float4 pos     : SV_Position;
    float3 viewPos : VIEW_POS;
};

struct MeshDebugPrimitiveOut
{
    // (model-relative meshlet << kTriangleIdBits) | triangle; user attribute avoids OpCapability Geometry
    nointerpolation uint primitiveId : PRIM_ID;
    nointerpolation uint drawIndex   : DRAW_INDEX;
};

void rasterDebugMeshlet(
    uint gtid,
    uint gid,
    MeshPushData drawPush,
    out vertices MeshDebugVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives MeshDebugPrimitiveOut prims[kMaxMeshletTriangles])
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

    const GpuCameraData camera = loadCamera(draw.root);
    const float4x4 modelView = mul(camera.view, draw.nodeInstance.worldMatrix);

    for (uint vi = gtid; vi < vertCount; vi += kGroupSize)
    {
        const uint vertexIndex = loadMeshletVertexIndex(draw, meshlet, vi);
        const float4 viewPos = mul(modelView, float4(loadPosition(draw.model, vertexIndex), 1.0));
        verts[vi].pos = mul(camera.proj, viewPos);
        verts[vi].viewPos = viewPos.xyz;
    }

    // model-relative: instances of one model show the same meshlet colors
    const uint meshletId = draw.primitive.firstMeshlet + meshletIndex;
    for (uint ti = gtid; ti < primCount; ti += kGroupSize)
    {
        tris[ti] = loadFrontFacingTriangle(draw, meshlet, ti);
        prims[ti].primitiveId = (meshletId << kTriangleIdBits) | ti;
        prims[ti].drawIndex = drawPush.drawIndex;
    }
}

[shader("mesh")]
[numthreads(kGroupSize, 1, 1)]
[outputtopology("triangle")]
void meshDebugMain(
    uint gtid : SV_GroupThreadID,
    uint gid  : SV_GroupID,
    out vertices MeshDebugVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives MeshDebugPrimitiveOut prims[kMaxMeshletTriangles])
{
    rasterDebugMeshlet(gtid, gid, push, verts, tris, prims);
}

[shader("mesh")]
[numthreads(kGroupSize, 1, 1)]
[outputtopology("triangle")]
void meshDebugIndirectMain(
    uint gtid      : SV_GroupThreadID,
    uint gid       : SV_GroupID,
    uint drawIndex : SV_DrawIndex,
    out vertices MeshDebugVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives MeshDebugPrimitiveOut prims[kMaxMeshletTriangles])
{
    MeshPushData indirectPush;
    indirectPush.frameRoot = push.frameRoot;
    indirectPush.drawIndex = push.drawIndex + drawIndex;
    indirectPush.meshletCount = 0xffffffffu;
    rasterDebugMeshlet(gtid, gid, indirectPush, verts, tris, prims);
}

uint debugId(uint mode, uint primitiveId, uint drawIndex)
{
    switch (mode)
    {
    case kDebugViewMeshlets:
        return primitiveId >> kTriangleIdBits;
    case kDebugViewPrimitives:
        return loadDrawContext(push.frameRoot, drawIndex).record.primitiveIndex;
    case kDebugViewNodeInstances:
        return loadDrawContext(push.frameRoot, drawIndex).record.nodeInstanceIndex;
    default:
        return primitiveId;
    }
}

[shader("fragment")]
float4 fragDebugMain(MeshDebugVertexOut vertIn, MeshDebugPrimitiveOut primIn,
                     float3 barycentrics : SV_Barycentrics) : SV_TARGET
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    float3 color = debugIdColor(debugId(debugMode(root), primIn.primitiveId, primIn.drawIndex));

    // flat headlight from the face normal keeps the shape readable under flat colors
    const float3 faceNormal = normalize(cross(ddx(vertIn.viewPos), ddy(vertIn.viewPos)));
    const float headlight = abs(dot(faceNormal, normalize(vertIn.viewPos)));
    color *= 0.35 + 0.65 * headlight;

    if (debugHasFlag(root, kDebugFlagEdges))
    {
        color = lerp(color, float3(0.0, 0.0, 0.0), debugWireframeEdge(barycentrics));
    }
    return float4(color, 1.0);
}
