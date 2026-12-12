#include "types.slang"
#include "core/binding.slang"

// Builds GPU-side VkPartitionedAccelerationStructureWriteInstanceDataNV ops + GpuRayInstance[] on async compute.
// Reads host-written GpuObjectUB[] + static GpuNode[] / GpuPrimitive[] directly so it overlaps graphics Pre-RT
// (scene_update + culling + vis raster + vis resolve) with zero cross-queue dependency.

static const uint kPtlasFlagCullDisable = 0x00000001u;
static const uint kPtlasFlagFlipFacing  = 0x00000002u;
static const uint kPtlasFlagForceOpaque = 0x00000004u;

// Static CPU-built mapping for one (entity, node, primitive) ray-tracing instance (32 B).
struct PtlasInstanceDesc
{
    uint entityIndex;
    uint modelIndex;
    uint nodeIndex;         // model-relative
    uint nodeInstanceIndex; // row in GpuFrameRoot.nodeInstances
    uint primitiveIndex;    // absolute row in GpuFrameRoot.primitives
    uint partitionIndex;    // PTLAS partition (0..partitionCount-1 or ~0u global)
    uint pad0;
    uint pad1;
};

// DeviceOnly per-instance state cache for zero-op fast path on unchanged instances (64 B).
struct PtlasCachedState
{
    float4 row0;
    float4 row1;
    float4 row2;
    uint rayFlags;
    uint partitionIndex;
    uint64_t blasAddress;
};

// Exact binary mirror of VkBuildPartitionedAccelerationStructureIndirectCommandNV (24 B).
struct PtlasIndirectOp
{
    uint opType;
    uint argCount;
    uint64_t startAddress;
    uint64_t strideInBytes;
};

// Exact binary mirror of VkPartitionedAccelerationStructureWriteInstanceDataNV (104 B).
struct PtlasWriteInstanceData
{
    float4 transformRow0;
    float4 transformRow1;
    float4 transformRow2;
    float explicitAabb[6];
    uint instanceID;
    uint instanceMask;
    uint instanceContributionToHitGroupIndex;
    uint instanceFlags;
    uint instanceIndex;
    uint partitionIndex;
    uint64_t accelerationStructure;
};

struct PtlasBuildOpsPushData
{
    uint64_t frameRoot;
    uint64_t instanceDescs;
    uint64_t cachedState;
    uint64_t writeInstances;
    uint64_t indirectOp;
    uint64_t indirectOpCount;
    uint rayInstanceCount;
    uint forceFullBuild;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<PtlasBuildOpsPushData> push;

float4x4 affineToMat4(float4 rows[3])
{
    return float4x4(
        rows[0],
        rows[1],
        rows[2],
        float4(0.0, 0.0, 0.0, 1.0));
}

bool vec4BitsDiffer(float4 a, float4 b)
{
    return any(asuint(a) != asuint(b));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ptlasBuildOpsMain(uint3 tid : SV_DispatchThreadID)
{
    const uint idx = tid.x;
    if (idx >= push.rayInstanceCount)
    {
        return;
    }

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const PtlasInstanceDesc desc = bdaPtr<PtlasInstanceDesc>(push.instanceDescs)[idx];
    const GpuObjectUB entity = bdaPtr<GpuObjectUB>(root.instances)[desc.entityIndex];
    const GpuModel model = bdaPtr<GpuModel>(root.models)[desc.modelIndex];
    const GpuNode node = bdaPtr<GpuNode>(model.nodes)[desc.nodeIndex];
    const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[desc.primitiveIndex];

    const float4x4 world = mul(entity.modelMatrix, affineToMat4(node.localToModel));
    const float4 row0 = world[0];
    const float4 row1 = world[1];
    const float4 row2 = world[2];

    const bool isActive = (entity.instanceFlags & 1u) != 0u;
    const bool isOpaque = (prim.blasFlags & kPrimBlasFlagOpaque) != 0u;
    const bool isAlphaMask = (prim.blasFlags & kPrimBlasFlagAlphaMask) != 0u;
    const bool isDoubleSided = (prim.blasFlags & kPrimBlasFlagDoubleSided) != 0u;
    const bool isMirrored = determinant(float3x3(world)) < 0.0;

    uint rayFlags = 0u;
    if (isActive)      rayFlags |= kRayInstanceFlagActive;
    if (isOpaque)      rayFlags |= kRayInstanceFlagOpaque;
    if (isAlphaMask)   rayFlags |= kRayInstanceFlagAlphaMask;
    if (isDoubleSided) rayFlags |= kRayInstanceFlagDoubleSided;
    if (isMirrored)    rayFlags |= kRayInstanceFlagFlipWinding;

    PtlasCachedState* stateBuf = bdaPtr<PtlasCachedState>(push.cachedState);
    bool changed = (push.forceFullBuild != 0u);
    if (!changed)
    {
        const PtlasCachedState prev = stateBuf[idx];
        changed = vec4BitsDiffer(row0, prev.row0) ||
                  vec4BitsDiffer(row1, prev.row1) ||
                  vec4BitsDiffer(row2, prev.row2) ||
                  (rayFlags != prev.rayFlags) ||
                  (desc.partitionIndex != prev.partitionIndex) ||
                  (prim.blasDeviceAddress != prev.blasAddress);
    }

    if (!changed)
    {
        return;
    }

    PtlasCachedState nextState;
    nextState.row0 = row0;
    nextState.row1 = row1;
    nextState.row2 = row2;
    nextState.rayFlags = rayFlags;
    nextState.partitionIndex = desc.partitionIndex;
    nextState.blasAddress = prim.blasDeviceAddress;
    stateBuf[idx] = nextState;

    GpuRayInstance rayInst;
    rayInst.nodeInstanceIndex = desc.nodeInstanceIndex;
    rayInst.primitiveIndex = desc.primitiveIndex;
    rayInst.partitionIndex = desc.partitionIndex;
    rayInst.flags = rayFlags;
    bdaPtr<GpuRayInstance>(root.rayInstances)[idx] = rayInst;

    // Vulkan RT default is RH CCW front-facing; negative-det transforms invert facing, so flip back on mirrored
    // instances to match vis_raster's kNodeFlagFlipWinding winding swap.
    uint instFlags = 0u;
    if (isMirrored)    instFlags |= kPtlasFlagFlipFacing;
    if (isDoubleSided) instFlags |= kPtlasFlagCullDisable;
    if (isOpaque)      instFlags |= kPtlasFlagForceOpaque;

    PtlasWriteInstanceData writeData;
    writeData.transformRow0 = row0;
    writeData.transformRow1 = row1;
    writeData.transformRow2 = row2;
    writeData.explicitAabb[0] = 0.0;
    writeData.explicitAabb[1] = 0.0;
    writeData.explicitAabb[2] = 0.0;
    writeData.explicitAabb[3] = 0.0;
    writeData.explicitAabb[4] = 0.0;
    writeData.explicitAabb[5] = 0.0;
    writeData.instanceID = desc.nodeInstanceIndex;
    writeData.instanceMask = isActive ? 0xFFu : 0x00u;
    writeData.instanceContributionToHitGroupIndex = 0u;
    writeData.instanceFlags = instFlags;
    writeData.instanceIndex = idx;
    writeData.partitionIndex = desc.partitionIndex;
    writeData.accelerationStructure = prim.blasDeviceAddress;

    PtlasIndirectOp* op = bdaPtr<PtlasIndirectOp>(push.indirectOp);
    uint slot = 0u;
    InterlockedAdd(op->argCount, 1u, slot);
    if (slot == 0u)
    {
        bdaPtr<uint>(push.indirectOpCount)[0] = 1u;
    }
    bdaPtr<PtlasWriteInstanceData>(push.writeInstances)[slot] = writeData;
}
