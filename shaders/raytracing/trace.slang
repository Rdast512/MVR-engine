#ifndef ENGINE_RAYTRACING_TRACE_SLANG
#define ENGINE_RAYTRACING_TRACE_SLANG

#include "types.slang"

// Thin RayQuery helpers for Vulkan 1.4 compute ray tracing (PTLAS + CLAS + Position Fetch + OMM 2-state).

// RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE (0x400): required by PTLAS (no per-instance 2-state OMM flag).
static const uint kRayFlagForceOmm2State = 0x400u;

// Workaround for slang#13438 (slangc 2026.22.1 emits RAY_FLAG_FORCE_OMM_2_STATE without declaring the capability).
void requireOmm2StateRayFlag()
{
    spirv_asm
    {
        OpExtension "SPV_EXT_opacity_micromap";
        OpCapability RayTracingOpacityMicromapEXT;
    };
}

RaytracingAccelerationStructure loadTlas(uint64_t tlasAddress)
{
    return spirv_asm
    {
        result:$$RaytracingAccelerationStructure = OpConvertUToAccelerationStructureKHR $tlasAddress;
    };
}

// Ray Tracing Gems Ch. 6 (Wachter & Binder): adaptive integer-ULP offset along geometric normal.
float3 offsetRayOrigin(float3 p, float3 n)
{
    static const float kOrigin = 1.0 / 32.0;
    static const float kFloatScale = 1.0 / 65536.0;
    static const float kIntScale = 256.0;

    const int3 ofI = int3(n * kIntScale);
    const float3 pI = float3(
        asfloat(asint(p.x) + ((p.x < 0.0) ? -ofI.x : ofI.x)),
        asfloat(asint(p.y) + ((p.y < 0.0) ? -ofI.y : ofI.y)),
        asfloat(asint(p.z) + ((p.z < 0.0) ? -ofI.z : ofI.z)));

    return float3(
        abs(p.x) < kOrigin ? p.x + kFloatScale * n.x : pI.x,
        abs(p.y) < kOrigin ? p.y + kFloatScale * n.y : pI.y,
        abs(p.z) < kOrigin ? p.z + kFloatScale * n.z : pI.z);
}

// Exact inverse of Camera::updateProjection() (reverse-Z RH [0, 1], Vulkan Y-flip) for primary rays.
void computePrimaryRay(GpuCameraData camera, uint2 pix, uint2 renderSize,
                       out float3 rayOrigin, out float3 rayDir, out float tNear, out float tFar)
{
    const float2 uv = (float2(pix) + float2(0.5, 0.5)) / float2(renderSize);
    const float2 ndc = uv * 2.0 - 1.0;
    // Reverse-Z near plane is z_ndc = 1.0 (matches jittered raster depth)
    const float4 viewNear = mul(camera.jitteredInvProj, float4(ndc, 1.0, 1.0));
    const float3 viewDir = normalize(viewNear.xyz / viewNear.w);
    const float negViewZ = max(-viewDir.z, 1e-6);

    rayOrigin = camera.cameraPos;
    rayDir = normalize(mul(float3x3(camera.invView), viewDir));
    tNear = camera.nearZ / negViewZ;
    tFar = camera.farZ / negViewZ;
}

struct RayHit
{
    bool hit;
    uint nodeInstanceIndex; // CommittedInstanceID() (custom index = GpuNodeInstance row)
    uint rayInstanceIndex;  // CommittedInstanceIndex() (row in GpuFrameRoot.rayInstances)
    uint clusterId;         // CommittedClusterIDNV (model-relative meshlet row)
    uint primitiveIndex;    // CommittedPrimitiveIndex() (triangle index inside meshlet)
    float2 barycentrics;    // CommittedTriangleBarycentrics() (weights for v1, v2)
    float hitT;             // CommittedRayT()
    bool frontFace;         // CommittedTriangleFrontFace()
    float3 pos0;            // Object-space vertex positions via VK_KHR_ray_tracing_position_fetch
    float3 pos1;
    float3 pos2;
};

RayHit traceClosest(uint64_t tlasAddress, float3 rayOrigin, float3 rayDir, float tMin, float tMax, uint rayFlags = 0u)
{
    requireOmm2StateRayFlag();

    RayHit outHit;
    outHit.hit = false;
    outHit.nodeInstanceIndex = kNoneIndex;
    outHit.rayInstanceIndex = kNoneIndex;
    outHit.clusterId = kNoneIndex;
    outHit.primitiveIndex = 0u;
    outHit.barycentrics = float2(0.0, 0.0);
    outHit.hitT = tMax;
    outHit.frontFace = true;
    outHit.pos0 = float3(0.0, 0.0, 0.0);
    outHit.pos1 = float3(0.0, 0.0, 0.0);
    outHit.pos2 = float3(0.0, 0.0, 0.0);

    if (tlasAddress == 0)
    {
        return outHit;
    }

    RayDesc ray;
    ray.Origin = rayOrigin;
    ray.Direction = rayDir;
    ray.TMin = tMin;
    ray.TMax = tMax;

    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> rq;
    rq.TraceRayInline(loadTlas(tlasAddress), rayFlags | kRayFlagForceOmm2State, 0xFFu, ray);
    while (rq.Proceed())
    {
        if (rq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            // Hardware 2-state OMM resolves all OMM-attached alpha clusters without entering here;
            // only reached when OMMs are explicitly disabled (ENGINE_OMM_ENABLE=0)
            rq.CommitNonOpaqueTriangleHit();
        }
    }

    if (rq.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
    {
        return outHit;
    }

    outHit.hit = true;
    outHit.nodeInstanceIndex = rq.CommittedInstanceID();
    outHit.rayInstanceIndex = rq.CommittedInstanceIndex();
    outHit.primitiveIndex = rq.CommittedPrimitiveIndex();
    outHit.barycentrics = rq.CommittedTriangleBarycentrics();
    outHit.hitT = rq.CommittedRayT();
    outHit.frontFace = rq.CommittedTriangleFrontFace();

    // Fetch hardware CLAS cluster ID (VK_NV_cluster_acceleration_structure) and object-space triangle vertices
    // (VK_KHR_ray_tracing_position_fetch) directly from the committed RayQuery intersection (type = 1).
    const uint committed = 1u;
    int clusterIdSigned = -1;
    float3 triPos[3];
    spirv_asm
    {
        OpExtension "SPV_NV_cluster_acceleration_structure";
        OpCapability RayTracingClusterAccelerationStructureNV;
        %cid:$$int = OpRayQueryGetClusterIdNV &rq $committed;
        OpStore &clusterIdSigned %cid;
    };
    spirv_asm
    {
        OpExtension "SPV_KHR_ray_tracing_position_fetch";
        OpCapability RayQueryPositionFetchKHR;
        %tpos:$$float3[3] = OpRayQueryGetIntersectionTriangleVertexPositionsKHR &rq $committed;
        OpStore &triPos %tpos;
    };

    outHit.clusterId = uint(clusterIdSigned);
    outHit.pos0 = triPos[0];
    outHit.pos1 = triPos[1];
    outHit.pos2 = triPos[2];
    return outHit;
}

bool traceVisibility(uint64_t tlasAddress, float3 rayOrigin, float3 rayDir, float tMin, float tMax, uint rayFlags = 0u)
{
    requireOmm2StateRayFlag();

    if (tlasAddress == 0)
    {
        return true;
    }

    RayDesc ray;
    ray.Origin = rayOrigin;
    ray.Direction = rayDir;
    ray.TMin = tMin;
    ray.TMax = tMax;

    const uint visFlags = rayFlags | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
                          RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | kRayFlagForceOmm2State;

    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> rq;
    rq.TraceRayInline(loadTlas(tlasAddress), visFlags, 0xFFu, ray);
    while (rq.Proceed())
    {
        if (rq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            // Only reached when OMMs are explicitly disabled (ENGINE_OMM_ENABLE=0)
            rq.CommitNonOpaqueTriangleHit();
        }
    }

    return rq.CommittedStatus() == COMMITTED_NOTHING;
}

#endif
