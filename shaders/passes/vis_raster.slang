#include "types.slang"
#include "core/binding.slang"
#include "core/culling.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "geometry/mesh.slang"

// R32_UINT visibility-buffer mesh + fragment rasterizer.
// Emits (visibleRow << 7) | triIdx with homogeneous backface/double-sided/small-primitive culling via SV_CullPrimitive.

[[vk::push_constant]] ConstantBuffer<VisRasterPushData> push;

static const uint kVisTriangleBits = 7u;

struct VisVertexOut
{
    float4 pos : SV_Position;
};

struct VisMeshPrimitiveOut
{
    nointerpolation uint visPayload : VIS_PAYLOAD;
    bool cull                       : SV_CullPrimitive;
};

struct VisFragPrimitiveIn
{
    nointerpolation uint visPayload : VIS_PAYLOAD;
};

groupshared float4 sClipPos[kMaxMeshletVertices];
groupshared uint sIsDoubleSided;

uint3 loadVisTriangle(GpuModel model, uint nodeFlags, GpuMeshletDesc meshlet, uint ti)
{
    uint8_t* corners = bdaPtr<uint8_t>(model.meshletTriangles);
    const uint base = meshlet.triangleOffset + ti * 3u;
    const uint3 tri = uint3(uint(corners[base + 0u]), uint(corners[base + 1u]), uint(corners[base + 2u]));
    return ((nodeFlags & kNodeFlagFlipWinding) != 0u) ? tri.xzy : tri;
}

void rasterVisMeshlet(
    uint gtid,
    uint visIdx,
    bool isValid,
    out vertices VisVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives VisMeshPrimitiveOut prims[kMaxMeshletTriangles])
{
    if (!isValid)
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
    if (vertCount == 0u || primCount == 0u)
    {
        return;
    }

    if (gtid == 0u)
    {
        const GpuMeshletBounds bounds = loadMeshletBounds(model, vm.meshletRow);
        const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[model.firstPrimitive + bounds.primitiveLocalIndex];
        const uint matRow = (prim.materialId == kNoneIndex) ? 0u : prim.materialId;
        const GpuMaterial mat = bdaPtr<GpuMaterial>(root.materials)[matRow];
        sIsDoubleSided = ((mat.flags & kMaterialFlagDoubleSided) != 0u) ? 1u : 0u;
    }

    const GpuCameraData camera = loadCamera(root);
    const float4x4 mvp = objectToClipJittered(camera, ni.worldMatrix);

    for (uint vi = gtid; vi < vertCount; vi += kGroupSize)
    {
        const uint vertexIndex = bdaPtr<uint>(model.meshletVertices)[meshlet.vertexOffset + vi];
        const float4 clipPos = mul(mvp, float4(loadPosition(model, vertexIndex), 1.0));
        verts[vi].pos = clipPos;
        sClipPos[vi] = clipPos;
    }

    GroupMemoryBarrierWithGroupSync();

    const bool isDoubleSided = (sIsDoubleSided != 0u);
    const float2 renderSize = camera.renderTargetSize;

    for (uint ti = gtid; ti < primCount; ti += kGroupSize)
    {
        uint3 tri = loadVisTriangle(model, ni.flags, meshlet, ti);
        const float4 p0 = sClipPos[tri.x];
        const float4 p1 = sClipPos[tri.y];
        const float4 p2 = sClipPos[tri.z];

        bool cull = (p0.w <= 0.0 && p1.w <= 0.0 && p2.w <= 0.0);

        // Vulkan Y-flipped clip space (proj[1][1] < 0) + FrontFace::eCounterClockwise:
        // front-facing CCW triangles have det < 0, back-facing CW have det > 0.
        const float det = determinant(float3x3(p0.xyw, p1.xyw, p2.xyw));
        if (isDoubleSided)
        {
            if (det > 0.0)
            {
                tri = tri.xzy;
            }
            if (det == 0.0)
            {
                cull = true;
            }
        }
        else if (det >= 0.0)
        {
            cull = true;
        }

        // Conservative frustum-clip and lossless sub-pixel triangle cull when all 3 vertices are in front of the eye.
        if (!cull && p0.w > 0.0 && p1.w > 0.0 && p2.w > 0.0)
        {
            if ((p0.z < 0.0 && p1.z < 0.0 && p2.z < 0.0) ||
                (p0.z > p0.w && p1.z > p1.w && p2.z > p2.w))
            {
                cull = true;
            }
            else
            {
                const float2 s0 = (p0.xy / p0.w * 0.5 + 0.5) * renderSize;
                const float2 s1 = (p1.xy / p1.w * 0.5 + 0.5) * renderSize;
                const float2 s2 = (p2.xy / p2.w * 0.5 + 0.5) * renderSize;
                const float2 bMin = min(s0, min(s1, s2));
                const float2 bMax = max(s0, max(s1, s2));
                if (bMax.x < 0.0 || bMin.x > renderSize.x || bMax.y < 0.0 || bMin.y > renderSize.y)
                {
                    cull = true;
                }
                else
                {
                    const float eps = 1.0 / 256.0;
                    if (any(round(bMin - eps) == round(bMax + eps)))
                    {
                        cull = true;
                    }
                }
            }
        }

        tris[ti] = tri;
        prims[ti].visPayload = (visIdx << kVisTriangleBits) | ti;
        prims[ti].cull = cull;
    }
}

[shader("mesh")]
[numthreads(kGroupSize, 1, 1)]
[outputtopology("triangle")]
void visMeshIndirectMain(
    uint gtid      : SV_GroupThreadID,
    uint gid       : SV_GroupID,
    uint drawIndex : SV_DrawIndex,
    out vertices VisVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives VisMeshPrimitiveOut prims[kMaxMeshletTriangles])
{
    const GpuCullDispatchArgs args = bdaPtr<GpuCullDispatchArgs>(push.dispatchArgs)[0];
    const uint base = (push.param0 == 0u) ? 0u : args.phase2VisibleOffset;
    const uint phaseTotal = (push.param0 == 0u) ? args.phase1DrawX : args.phase2DrawX;
    const uint localIdx = drawIndex * push.param1 + gid;
    rasterVisMeshlet(gtid, base + localIdx, localIdx < phaseTotal, verts, tris, prims);
}

[shader("mesh")]
[numthreads(kGroupSize, 1, 1)]
[outputtopology("triangle")]
void visMeshDgcMain(
    uint gtid : SV_GroupThreadID,
    uint gid  : SV_GroupID,
    out vertices VisVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives VisMeshPrimitiveOut prims[kMaxMeshletTriangles])
{
    rasterVisMeshlet(gtid, push.param0 + gid, gid < push.param1, verts, tris, prims);
}

[shader("fragment")]
uint visFragMain(VisFragPrimitiveIn primIn) : SV_TARGET
{
    return primIn.visPayload;
}
