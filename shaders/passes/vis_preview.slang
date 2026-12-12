#include "types.slang"
#include "core/binding.slang"
#include "core/debug.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "geometry/barycentrics.slang"
#include "geometry/mesh.slang"
#include "material/pbr.slang"

// M1.4 visibility-buffer preview composite (replaced by full PBR vis_resolve + guide targets in M1.5).
// Decodes R32_UINT visBuffer + D32_SFLOAT depth for Lit albedo preview and all GeometryDebug views.

struct VisPreviewPushData
{
    uint64_t frameRoot;
    uint visHeapIndex;
    uint depthHeapIndex;
    uint width;
    uint height;
};

[[vk::push_constant]] ConstantBuffer<VisPreviewPushData> push;

static const uint kVisTriangleBits = 7u;
static const uint kVisTriangleMask = (1u << kVisTriangleBits) - 1u;

struct FullscreenVertOut
{
    float4 pos : SV_Position;
};

[shader("vertex")]
FullscreenVertOut visPreviewVertMain(uint vertexId : SV_VertexID)
{
    const float2 uv = float2((vertexId << 1u) & 2u, vertexId & 2u);
    FullscreenVertOut outVert;
    outVert.pos = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return outVert;
}

uint3 loadDecodedTriangle(GpuModel model, uint nodeFlags, GpuMeshletDesc meshlet, uint ti)
{
    uint8_t* corners = bdaPtr<uint8_t>(model.meshletTriangles);
    const uint base = meshlet.triangleOffset + ti * 3u;
    const uint3 tri = uint3(uint(corners[base + 0u]), uint(corners[base + 1u]), uint(corners[base + 2u]));
    return ((nodeFlags & kNodeFlagFlipWinding) != 0u) ? tri.xzy : tri;
}

[shader("fragment")]
float4 visPreviewFragMain(FullscreenVertOut vertIn) : SV_TARGET
{
    const int2 pix = int2(vertIn.pos.xy);
    if (pix.x < 0 || pix.y < 0 || uint(pix.x) >= push.width || uint(pix.y) >= push.height)
    {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    // Reverse-Z depth == 0.0 marks empty background pixels (visBuffer needs no clear).
    const float depth = tex2DFloat(push.depthHeapIndex).Load(int3(pix, 0));
    if (depth == 0.0)
    {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    const uint visPayload = tex2DUint(push.visHeapIndex).Load(int3(pix, 0));
    const uint visIdx = visPayload >> kVisTriangleBits;
    const uint triIdx = visPayload & kVisTriangleMask;

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuVisibleMeshlet vm = bdaPtr<GpuVisibleMeshlet>(root.visibleMeshlets)[visIdx];
    const GpuNodeInstance ni = bdaPtr<GpuNodeInstance>(root.nodeInstances)[vm.nodeInstanceIndex];
    const GpuModel model = bdaPtr<GpuModel>(root.models)[ni.modelIndex];
    const GpuMeshletDesc meshlet = bdaPtr<GpuMeshletDesc>(model.meshlets)[vm.meshletRow];
    const GpuMeshletBounds bounds = loadMeshletBounds(model, vm.meshletRow);

    const uint3 tri = loadDecodedTriangle(model, ni.flags, meshlet, triIdx);
    const uint v0 = bdaPtr<uint>(model.meshletVertices)[meshlet.vertexOffset + tri.x];
    const uint v1 = bdaPtr<uint>(model.meshletVertices)[meshlet.vertexOffset + tri.y];
    const uint v2 = bdaPtr<uint>(model.meshletVertices)[meshlet.vertexOffset + tri.z];

    const float3 p0 = loadPosition(model, v0);
    const float3 p1 = loadPosition(model, v1);
    const float3 p2 = loadPosition(model, v2);

    const GpuCameraData camera = loadCamera(root);
    const float4x4 modelView = mul(camera.view, ni.worldMatrix);
    const float4 vp0 = mul(modelView, float4(p0, 1.0));
    const float4 vp1 = mul(modelView, float4(p1, 1.0));
    const float4 vp2 = mul(modelView, float4(p2, 1.0));
    const float4 c0 = mul(camera.proj, vp0);
    const float4 c1 = mul(camera.proj, vp1);
    const float4 c2 = mul(camera.proj, vp2);

    const TriangleBarycentrics bary =
        computeTriangleBarycentrics(c0, c1, c2, vertIn.pos.xy, camera.invRenderTargetSize);

    const uint mode = debugMode(root);
    if (mode == kDebugViewMeshlets || mode == kDebugViewTriangles || mode == kDebugViewPrimitives ||
        mode == kDebugViewNodeInstances)
    {
        uint id = (vm.meshletRow << kVisTriangleBits) | triIdx;
        if (mode == kDebugViewMeshlets)
        {
            id = vm.meshletRow;
        }
        else if (mode == kDebugViewPrimitives)
        {
            id = model.firstPrimitive + bounds.primitiveLocalIndex;
        }
        else if (mode == kDebugViewNodeInstances)
        {
            id = vm.nodeInstanceIndex;
        }

        float3 color = debugIdColor(id);
        const float3 viewPos = interpolateFloat3(vp0.xyz, vp1.xyz, vp2.xyz, bary.lambda);
        const float3 faceNormal = normalize(cross(vp1.xyz - vp0.xyz, vp2.xyz - vp0.xyz));
        const float headlight = abs(dot(faceNormal, normalize(viewPos)));
        color *= 0.35 + 0.65 * headlight;

        if (debugHasFlag(root, kDebugFlagEdges))
        {
            // Analytic barycentric edge factor without quad-helper discontinuities.
            const float3 bw = max(abs(bary.ddx) + abs(bary.ddy), float3(1e-6, 1e-6, 1e-6));
            const float3 edge = smoothstep(float3(0.0, 0.0, 0.0), bw * 1.25, bary.lambda);
            const float wire = 1.0 - min(edge.x, min(edge.y, edge.z));
            color = lerp(color, float3(0.0, 0.0, 0.0), wire);
        }
        return float4(color, 1.0);
    }

    const uint primIndex = model.firstPrimitive + bounds.primitiveLocalIndex;
    const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[primIndex];
    const uint matRow = (prim.materialId == kNoneIndex) ? 0u : prim.materialId;
    const GpuMaterial mat = bdaPtr<GpuMaterial>(root.materials)[matRow];

    const float2 uv0 = loadUv0(model, v0);
    const float2 uv1 = loadUv0(model, v1);
    const float2 uv2 = loadUv0(model, v2);
    const float2 uv = interpolateFloat2(uv0, uv1, uv2, bary.lambda);
    const float2 uvDx = interpolateFloat2(uv0, uv1, uv2, bary.ddx);
    const float2 uvDy = interpolateFloat2(uv0, uv1, uv2, bary.ddy);

    const float3 col0 = loadColor(model, v0).rgb;
    const float3 col1 = loadColor(model, v1).rgb;
    const float3 col2 = loadColor(model, v2).rgb;
    const float3 vertexColor = interpolateFloat3(col0, col1, col2, bary.lambda);

    return sampleBaseColorGrad(root, mat, uv, uvDx, uvDy, vertexColor);
}
