#ifndef ENGINE_GEOMETRY_MESH_SLANG
#define ENGINE_GEOMETRY_MESH_SLANG

#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"

// meshlet data is model-relative: every table is indexed from the model's slice
GpuMeshletDesc loadMeshlet(GpuModel model, uint meshletRow)
{
    return bdaPtr<GpuMeshletDesc>(model.meshlets)[meshletRow];
}

GpuMeshletBounds loadMeshletBounds(GpuModel model, uint meshletRow)
{
    return bdaPtr<GpuMeshletBounds>(model.meshletBounds)[meshletRow];
}

uint meshletPrimitiveLocalIndex(GpuMeshletBounds b)
{
    return b.primitiveLocalIndex & kMeshletBoundPrimMask;
}

bool meshletIsDoubleSided(GpuMeshletBounds b)
{
    return (b.primitiveLocalIndex & kMeshletBoundFlagDoubleSided) != 0u;
}

bool meshletIsAlphaTested(GpuMeshletBounds b)
{
    return (b.primitiveLocalIndex & kMeshletBoundFlagAlphaTested) != 0u;
}

GpuMeshletGroup loadMeshletGroup(GpuModel model, uint groupRow)
{
    return bdaPtr<GpuMeshletGroup>(model.meshletGroups)[groupRow];
}

// model-relative vertex id of a meshlet corner
uint loadMeshletVertexIndex(GpuModel model, GpuMeshletDesc meshlet, uint vi)
{
    return bdaPtr<uint>(model.meshletVertices)[meshlet.vertexOffset + vi];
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

uint3 loadMeshletTriangle(GpuModel model, GpuMeshletDesc meshlet, uint ti)
{
    uint8_t* corners = bdaPtr<uint8_t>(model.meshletTriangles);
    const uint base = meshlet.triangleOffset + ti * 3u;
    return uint3(uint(corners[base + 0u]), uint(corners[base + 1u]), uint(corners[base + 2u]));
}

// a mirrored placement reverses winding; swapping two corners restores the front face
uint3 loadFrontFacingTriangle(GpuModel model, uint nodeFlags, GpuMeshletDesc meshlet, uint ti)
{
    const uint3 tri = loadMeshletTriangle(model, meshlet, ti);
    return (nodeFlags & kNodeFlagFlipWinding) != 0u ? tri.xzy : tri;
}

#endif
