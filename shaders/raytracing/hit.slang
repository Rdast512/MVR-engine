#ifndef ENGINE_RAYTRACING_HIT_SLANG
#define ENGINE_RAYTRACING_HIT_SLANG

#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "geometry/barycentrics.slang"
#include "geometry/mesh.slang"
#include "material/pbr.slang"
#include "raytracing/trace.slang"

// Unified ray-hit surface decoding: maps (nodeInstanceIndex, clusterId, triIdx, barycentrics) into the exact
// same vertex-attribute interpolation and sampleMaterialLod path used by vis_resolve.slang, using
// VK_KHR_ray_tracing_position_fetch positions for world position, geometric normal, and offset ray origins.

struct DecodedHitGeometry
{
    float3 worldPos;
    float3 rayOriginOffset;
    float3 worldGeoNormal;
    float3 worldNormal;
    float4 worldTangent;
    float3 baryLambda;
    float worldTriArea;
    uint nodeInstanceIndex;
    uint modelIndex;
    uint primitiveIndex; // absolute row in GpuFrameRoot.primitives
    uint materialRow;    // absolute row in GpuFrameRoot.materials
    uint clusterId;      // model-relative meshlet row
    uint triangleIndex;  // triangle index inside meshlet
    uint v0;
    uint v1;
    uint v2;
    GpuModel model;
    GpuMaterial material;
};

struct DecodedHit
{
    float3 worldPos;
    float3 rayOriginOffset;
    float3 worldGeoNormal;
    float3 worldNormal;
    float3 baryLambda;
    float worldTriArea;
    uint nodeInstanceIndex;
    uint modelIndex;
    uint primitiveIndex;
    uint materialRow;
    uint clusterId;
    uint triangleIndex;
    MaterialSample material;
};

DecodedHitGeometry decodeHitGeometry(GpuFrameRoot root, RayHit hit, float3 rayDir)
{
    const GpuNodeInstance ni = bdaPtr<GpuNodeInstance>(root.nodeInstances)[hit.nodeInstanceIndex];
    const GpuModel model = bdaPtr<GpuModel>(root.models)[ni.modelIndex];
    const GpuMeshletDesc meshlet = loadMeshlet(model, hit.clusterId);
    const GpuMeshletBounds bounds = loadMeshletBounds(model, hit.clusterId);

    // Hardware RayQuery intersects the un-swapped CLAS triangle; barycentrics align directly with (c0, c1, c2).
    const uint3 tri = loadMeshletTriangle(model, meshlet, hit.primitiveIndex);
    const uint v0 = loadMeshletVertexIndex(model, meshlet, tri.x);
    const uint v1 = loadMeshletVertexIndex(model, meshlet, tri.y);
    const uint v2 = loadMeshletVertexIndex(model, meshlet, tri.z);

    const float3 lambda = float3(1.0 - hit.barycentrics.x - hit.barycentrics.y, hit.barycentrics.x, hit.barycentrics.y);

    // Hardware-fetched object-space positions (VK_KHR_ray_tracing_position_fetch) avoid 3 dependent BDA position loads.
    const float3 localPos = interpolateFloat3(hit.pos0, hit.pos1, hit.pos2, lambda);
    const float3 worldPos = mul(ni.worldMatrix, float4(localPos, 1.0)).xyz;
    const float3 viewDir = -rayDir;

    const float3x3 world3x3 = float3x3(ni.worldMatrix);
    const bool isMirrored = (ni.flags & kNodeFlagFlipWinding) != 0u;
    const float windingSign = isMirrored ? -1.0 : 1.0;

    // Multiply un-swapped world cross product by windingSign so mirrored transforms yield outward normals matching vis_resolve.
    float3 worldGeoN = cross(mul(world3x3, hit.pos1 - hit.pos0), mul(world3x3, hit.pos2 - hit.pos0)) * windingSign;
    const float geoLen = length(worldGeoN);
    worldGeoN = (geoLen > 1e-12) ? (worldGeoN / geoLen) : viewDir;

    const float3x3 normalMat = cofactor3x3(world3x3) * windingSign;
    const float3 ln = interpolateFloat3(loadNormal(model, v0), loadNormal(model, v1), loadNormal(model, v2), lambda);
    float3 worldN = mul(normalMat, ln);
    const float nLen = length(worldN);
    worldN = (nLen > 1e-8) ? (worldN / nLen) : worldGeoN;

    const float4 t0 = loadTangent(model, v0);
    const float4 t1 = loadTangent(model, v1);
    const float4 t2 = loadTangent(model, v2);
    const float3 lt = interpolateFloat3(t0.xyz, t1.xyz, t2.xyz, lambda);
    const float3 worldT = mul(world3x3, lt);
    float tangentHandedness = t0.w * windingSign;

    const uint primIndex = model.firstPrimitive + meshletPrimitiveLocalIndex(bounds);
    const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[primIndex];
    const uint matRow = (prim.materialId == kNoneIndex) ? 0u : prim.materialId;
    const GpuMaterial mat = bdaPtr<GpuMaterial>(root.materials)[matRow];

    if ((mat.flags & kMaterialFlagDoubleSided) != 0u && dot(worldGeoN, viewDir) < 0.0)
    {
        worldGeoN = -worldGeoN;
        worldN = -worldN;
        tangentHandedness = -tangentHandedness;
    }

    DecodedHitGeometry outGeo;
    outGeo.worldPos = worldPos;
    outGeo.rayOriginOffset = offsetRayOrigin(worldPos, worldGeoN);
    outGeo.worldGeoNormal = worldGeoN;
    outGeo.worldNormal = worldN;
    outGeo.worldTangent = float4(worldT, tangentHandedness);
    outGeo.baryLambda = lambda;
    outGeo.worldTriArea = 0.5 * geoLen;
    outGeo.nodeInstanceIndex = hit.nodeInstanceIndex;
    outGeo.modelIndex = ni.modelIndex;
    outGeo.primitiveIndex = primIndex;
    outGeo.materialRow = matRow;
    outGeo.clusterId = hit.clusterId;
    outGeo.triangleIndex = hit.primitiveIndex;
    outGeo.v0 = v0;
    outGeo.v1 = v1;
    outGeo.v2 = v2;
    outGeo.model = model;
    outGeo.material = mat;
    return outGeo;
}

DecodedHit decodeHit(GpuFrameRoot root, RayHit hit, float3 rayDir, float explicitLod = 0.0)
{
    const DecodedHitGeometry geo = decodeHitGeometry(root, hit, rayDir);

    MaterialSurfaceInput surfIn;
    surfIn.uv0 = interpolateFloat2(loadUv0(geo.model, geo.v0), loadUv0(geo.model, geo.v1), loadUv0(geo.model, geo.v2),
                                   geo.baryLambda);
    surfIn.uv0Dx = float2(0.0, 0.0);
    surfIn.uv0Dy = float2(0.0, 0.0);
    surfIn.uv1 = interpolateFloat2(loadUv1(geo.model, geo.v0), loadUv1(geo.model, geo.v1), loadUv1(geo.model, geo.v2),
                                   geo.baryLambda);
    surfIn.uv1Dx = float2(0.0, 0.0);
    surfIn.uv1Dy = float2(0.0, 0.0);
    surfIn.vertexColor = interpolateFloat4(loadColor(geo.model, geo.v0), loadColor(geo.model, geo.v1),
                                           loadColor(geo.model, geo.v2), geo.baryLambda);
    surfIn.worldNormal = geo.worldNormal;
    surfIn.worldGeoNormal = geo.worldGeoNormal;
    surfIn.worldTangent = geo.worldTangent;
    surfIn.viewDir = -rayDir;
    surfIn.mipLodBias = 0.0;
    surfIn.explicitLod = explicitLod;

    const MaterialSample matSample = sampleMaterialLod(root, geo.material, surfIn);

    DecodedHit outHit;
    outHit.worldPos = geo.worldPos;
    outHit.rayOriginOffset = geo.rayOriginOffset;
    outHit.worldGeoNormal = geo.worldGeoNormal;
    outHit.worldNormal = matSample.worldNormal;
    outHit.baryLambda = geo.baryLambda;
    outHit.worldTriArea = geo.worldTriArea;
    outHit.nodeInstanceIndex = geo.nodeInstanceIndex;
    outHit.modelIndex = geo.modelIndex;
    outHit.primitiveIndex = geo.primitiveIndex;
    outHit.materialRow = geo.materialRow;
    outHit.clusterId = geo.clusterId;
    outHit.triangleIndex = geo.triangleIndex;
    outHit.material = matSample;
    return outHit;
}

#endif
