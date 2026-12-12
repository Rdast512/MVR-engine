#ifndef ENGINE_GEOMETRY_MESH_SLANG
#define ENGINE_GEOMETRY_MESH_SLANG

#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"

// meshlet data is model-relative: every table is indexed from the model's slice
GpuMeshletDesc loadMeshlet(DrawContext draw, uint meshletIndex)
{
    return bdaPtr<GpuMeshletDesc>(draw.model.meshlets)[draw.primitive.firstMeshlet + meshletIndex];
}

GpuMeshletBounds loadMeshletBounds(GpuModel model, uint meshletRow)
{
    return bdaPtr<GpuMeshletBounds>(model.meshletBounds)[meshletRow];
}

GpuMeshletGroup loadMeshletGroup(GpuModel model, uint groupRow)
{
    return bdaPtr<GpuMeshletGroup>(model.meshletGroups)[groupRow];
}

// model-relative vertex id of a meshlet corner
uint loadMeshletVertexIndex(DrawContext draw, GpuMeshletDesc meshlet, uint vi)
{
    return bdaPtr<uint>(draw.model.meshletVertices)[meshlet.vertexOffset + vi];
}

float3 loadPosition(GpuModel model, uint vertexIndex)
{
    return bdaPtr<float3>(model.positions)[vertexIndex];
}

float3 loadNormal(GpuModel model, uint vertexIndex)
{
    if (model.normals == 0)
    {
        return float3(0.0, 0.0, 1.0);
    }
    return unpackOct16Normal(bdaPtr<uint>(model.normals)[vertexIndex]);
}

float4 loadTangent(GpuModel model, uint vertexIndex)
{
    if (model.tangents == 0)
    {
        return float4(1.0, 0.0, 0.0, 1.0);
    }
    return unpackOct16Tangent(bdaPtr<uint>(model.tangents)[vertexIndex]);
}

float2 loadUv0(GpuModel model, uint vertexIndex)
{
    if (model.uv0 == 0)
    {
        return float2(0.0, 0.0);
    }
    if ((model.attributeMask & kModelAttrUv0Float32) != 0u)
    {
        return bdaPtr<float2>(model.uv0)[vertexIndex];
    }
    return unpackHalf2(bdaPtr<uint>(model.uv0)[vertexIndex]);
}

float2 loadUv1(GpuModel model, uint vertexIndex)
{
    if (model.uv1 == 0)
    {
        return float2(0.0, 0.0);
    }
    if ((model.attributeMask & kModelAttrUv1Float32) != 0u)
    {
        return bdaPtr<float2>(model.uv1)[vertexIndex];
    }
    return unpackHalf2(bdaPtr<uint>(model.uv1)[vertexIndex]);
}

float4 loadColor(GpuModel model, uint vertexIndex)
{
    if (model.colors == 0)
    {
        return float4(1.0, 1.0, 1.0, 1.0);
    }
    return unpackUnorm8x4(bdaPtr<uint>(model.colors)[vertexIndex]);
}

uint3 loadMeshletTriangle(DrawContext draw, GpuMeshletDesc meshlet, uint ti)
{
    uint8_t* corners = bdaPtr<uint8_t>(draw.model.meshletTriangles);
    uint base = meshlet.triangleOffset + ti * 3;
    return uint3(uint(corners[base + 0]), uint(corners[base + 1]), uint(corners[base + 2]));
}

// a mirrored placement reverses winding; swapping two corners restores the front face
uint3 loadFrontFacingTriangle(DrawContext draw, GpuMeshletDesc meshlet, uint ti)
{
    const uint3 tri = loadMeshletTriangle(draw, meshlet, ti);
    return (draw.nodeInstance.flags & kNodeFlagFlipWinding) != 0 ? tri.xzy : tri;
}

#endif
