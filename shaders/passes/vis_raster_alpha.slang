#include "types.slang"
#include "core/binding.slang"
#include "core/culling.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "geometry/mesh.slang"

// Alpha-tested R32_UINT visibility-buffer mesh + fragment rasterizer (Bin::AlphaTested = 1).
// Evaluates the exact same baseColorFactor.a * sampleBaseColorAlpha(uv) < cutoff test as OMM baking and vis_resolve.

[[vk::push_constant]] ConstantBuffer<VisRasterPushData> push;

static const uint kVisTriangleBits = 7u;

struct VisAlphaVertexOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

struct VisAlphaVertexIn
{
    float2 uv : TEXCOORD0;
};

struct VisAlphaMeshPrimitiveOut
{
    nointerpolation uint visPayload : VIS_PAYLOAD;
    nointerpolation uint materialId : MATERIAL_ID;
    bool cull                       : SV_CullPrimitive;
};

struct VisAlphaFragPrimitiveIn
{
    nointerpolation uint visPayload : VIS_PAYLOAD;
    nointerpolation uint materialId : MATERIAL_ID;
};

groupshared float4 sClipPos[kMaxMeshletVertices];
groupshared uint sIsDoubleSided;
groupshared uint sMaterialId;
groupshared uint sBaseColorUvSet;
groupshared uint sHasUvTransform;
groupshared float3 sUvRow0;
groupshared float3 sUvRow1;

uint3 loadVisAlphaTriangle(GpuModel model, uint nodeFlags, GpuMeshletDesc meshlet, uint ti)
{
    uint8_t* corners = bdaPtr<uint8_t>(model.meshletTriangles);
    const uint base = meshlet.triangleOffset + ti * 3u;
    const uint3 tri = uint3(uint(corners[base + 0u]), uint(corners[base + 1u]), uint(corners[base + 2u]));
    return ((nodeFlags & kNodeFlagFlipWinding) != 0u) ? tri.xzy : tri;
}

void rasterVisAlphaMeshlet(
    uint gtid,
    uint visIdx,
    bool isValid,
    out vertices VisAlphaVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives VisAlphaMeshPrimitiveOut prims[kMaxMeshletTriangles])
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
        const GpuPrimitive prim =
            bdaPtr<GpuPrimitive>(root.primitives)[model.firstPrimitive + meshletPrimitiveLocalIndex(bounds)];
        const uint matRow = (prim.materialId == kNoneIndex) ? 0u : prim.materialId;
        const GpuMaterial mat = bdaPtr<GpuMaterial>(root.materials)[matRow];
        sIsDoubleSided = ((mat.flags & kMaterialFlagDoubleSided) != 0u) ? 1u : 0u;
        sMaterialId = matRow;
        sBaseColorUvSet = uint(mat.baseColorUv);
        sHasUvTransform = 0u;
        sUvRow0 = float3(1.0, 0.0, 0.0);
        sUvRow1 = float3(0.0, 1.0, 0.0);
        if (mat.extensionIndex != kNoneIndex && root.pbrExtensions != 0)
        {
            const GpuMaterialExtension ext = bdaPtr<GpuMaterialExtension>(root.pbrExtensions)[mat.extensionIndex];
            if ((ext.flags & kMaterialExtFlagUvTransformBaseColor) != 0u)
            {
                sHasUvTransform = 1u;
                sUvRow0 = ext.uvMatrices[0].row0;
                sUvRow1 = ext.uvMatrices[0].row1;
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const GpuCameraData camera = loadCamera(root);
    const float4x4 mvp = objectToClipJittered(camera, ni.worldMatrix);
    const bool useUv1 = (sBaseColorUvSet == 1u) && (model.uv1 != 0);
    const bool hasUvTransform = (sHasUvTransform != 0u);
    const float3 uvRow0 = sUvRow0;
    const float3 uvRow1 = sUvRow1;

    for (uint vi = gtid; vi < vertCount; vi += kGroupSize)
    {
        const uint vertexIndex = bdaPtr<uint>(model.meshletVertices)[meshlet.vertexOffset + vi];
        const float4 clipPos = mul(mvp, float4(loadPosition(model, vertexIndex), 1.0));
        float2 uv = useUv1 ? loadUv1(model, vertexIndex) : loadUv0(model, vertexIndex);
        if (hasUvTransform)
        {
            uv = float2(dot(uvRow0, float3(uv, 1.0)), dot(uvRow1, float3(uv, 1.0)));
        }
        verts[vi].pos = clipPos;
        verts[vi].uv = uv;
        sClipPos[vi] = clipPos;
    }

    GroupMemoryBarrierWithGroupSync();

    const bool isDoubleSided = (sIsDoubleSided != 0u);
    const uint materialId = sMaterialId;
    const float2 renderSize = camera.renderTargetSize;

    for (uint ti = gtid; ti < primCount; ti += kGroupSize)
    {
        uint3 tri = loadVisAlphaTriangle(model, ni.flags, meshlet, ti);
        const float4 p0 = sClipPos[tri.x];
        const float4 p1 = sClipPos[tri.y];
        const float4 p2 = sClipPos[tri.z];

        bool cull = (p0.w <= 0.0 && p1.w <= 0.0 && p2.w <= 0.0);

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
        prims[ti].materialId = materialId;
        prims[ti].cull = cull;
    }
}

[shader("mesh")]
[numthreads(kGroupSize, 1, 1)]
[outputtopology("triangle")]
void visAlphaMeshIndirectMain(
    uint gtid      : SV_GroupThreadID,
    uint gid       : SV_GroupID,
    uint drawIndex : SV_DrawIndex,
    out vertices VisAlphaVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives VisAlphaMeshPrimitiveOut prims[kMaxMeshletTriangles])
{
    const GpuCullDispatchArgs args = bdaPtr<GpuCullDispatchArgs>(push.dispatchArgs)[0];
    // param0 = phase * 2 + bin (1 = P1 AlphaTested, 3 = P2 AlphaTested)
    const uint base = (push.param0 == 1u) ? args.alphaVisibleBase : args.phase2AlphaVisibleOffset;
    const uint phaseTotal = (push.param0 == 1u) ? args.phase1AlphaDrawX : args.phase2AlphaDrawX;
    const uint localIdx = drawIndex * push.param1 + gid;
    rasterVisAlphaMeshlet(gtid, base + localIdx, localIdx < phaseTotal, verts, tris, prims);
}

[shader("mesh")]
[numthreads(kGroupSize, 1, 1)]
[outputtopology("triangle")]
void visAlphaMeshDgcMain(
    uint gtid : SV_GroupThreadID,
    uint gid  : SV_GroupID,
    out vertices VisAlphaVertexOut verts[kMaxMeshletVertices],
    out indices uint3 tris[kMaxMeshletTriangles],
    out primitives VisAlphaMeshPrimitiveOut prims[kMaxMeshletTriangles])
{
    rasterVisAlphaMeshlet(gtid, push.param0 + gid, gid < push.param1, verts, tris, prims);
}

[shader("fragment")]
uint visAlphaFragMain(VisAlphaVertexIn vertIn, VisAlphaFragPrimitiveIn primIn) : SV_TARGET
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuMaterial mat = bdaPtr<GpuMaterial>(root.materials)[primIn.materialId];
    const uint alphaMode = mat.flags & kMaterialFlagAlphaModeMask;
    const float cutoff = (alphaMode == kMaterialFlagAlphaBlend) ? 0.5 : mat.alphaCutoff;

    float alpha = mat.baseColorFactor.a;
    if (mat.baseColorTex != kNoneIndex && mat.baseColorSamp != kNoneIndex)
    {
        alpha *= tex2D(mat.baseColorTex).Sample(samplerOf(mat.baseColorSamp), vertIn.uv).a;
    }

    if (alpha < cutoff)
    {
        discard;
    }
    return primIn.visPayload;
}
