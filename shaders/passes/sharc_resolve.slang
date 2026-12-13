#include "types.slang"
#include "core/binding.slang"
#include "gi/sharc.slang"

// M4.3 SHaRC 1.8.3 temporal resolve + stale-cell eviction + occupied-cell telemetry + BDA clear.

struct SharcResolvePushData
{
    uint64_t sharcData;
    uint frameIndex;
    uint flags; // bit 0: updateCache active
};

[[vk::push_constant]] ConstantBuffer<SharcResolvePushData> push;

[shader("compute")]
[numthreads(256, 1, 1)]
void sharcClearMain(uint3 tid : SV_DispatchThreadID)
{
    if (push.sharcData == 0)
    {
        return;
    }
    const GpuSharcData sd = sharcLoadData(push.sharcData);
    const uint entryIndex = tid.x;
    if (entryIndex >= sd.capacity)
    {
        return;
    }

    bdaPtr<HashGridKey>(sd.hashEntriesAddress)[entryIndex] = HASH_GRID_INVALID_HASH_KEY;
    bdaPtr<SharcAccumulationData>(sd.accumulationAddress)[entryIndex] = SharcZeroAccumulationData();
    bdaPtr<SharcPackedData>(sd.resolvedAddress)[entryIndex] = SharcZeroPackedData();
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sharcResolveMain(uint3 tid : SV_DispatchThreadID)
{
    if (push.sharcData == 0)
    {
        return;
    }
    const GpuSharcData sd = sharcLoadData(push.sharcData);
    const uint entryIndex = tid.x;
    if (entryIndex >= sd.capacity)
    {
        return;
    }

    const SharcParameters sharcParams = sharcMakeParameters(sd);
    if ((push.flags & 1u) != 0u)
    {
        SharcResolveParameters resolveParams = (SharcResolveParameters)0;
        resolveParams.cameraPositionPrev = sd.cameraPositionPrev;
        resolveParams.accumulationFrameNum = sd.accumulationFrameNum;
        resolveParams.responsiveFrameNum = sd.accumulationFrameNum;
        resolveParams.staleFrameNumMax = sd.staleFrameNumMax;
        resolveParams.frameIndex = push.frameIndex;

        SharcResolveEntry(entryIndex, sharcParams, resolveParams);
    }

    // Wave-compacted occupied-cell telemetry for Tracy GI/SharcOccupiedCells & ImGui
    const bool occupied = (bdaPtr<HashGridKey>(sd.hashEntriesAddress)[entryIndex] != HASH_GRID_INVALID_HASH_KEY);
    const uint laneCount = WaveActiveCountBits(occupied);
    if (laneCount > 0u && WaveIsFirstLane() && sd.occupiedCounterAddress != 0)
    {
        uint unusedPrev;
        InterlockedAdd(bdaPtr<uint>(sd.occupiedCounterAddress)[0], laneCount, unusedPrev);
    }
}
