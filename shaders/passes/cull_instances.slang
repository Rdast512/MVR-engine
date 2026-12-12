#include "types.slang"
#include "core/binding.slang"
#include "core/culling.slang"

[[vk::push_constant]] ConstantBuffer<CullPushData> push;

static const uint kNodeInstanceActiveFlag = 1u << 1u;

bool testInstanceHiZ(GpuCullParams params, float4x4 viewProj, float4 sphere, bool useFrustum)
{
    const float3 aabbMin = sphere.xyz - sphere.www;
    const float3 aabbMax = sphere.xyz + sphere.www;
    float4 clipMin, clipMax;
    bool clipValid;
    if (!intersectFrustumAabb(viewProj, aabbMin, aabbMax, clipMin, clipMax, clipValid))
    {
        return !useFrustum;
    }
    if (!clipValid)
    {
        return true;
    }
    return intersectHiZ(clipMin, clipMax, params.viewportAndHiZ.zw, params.hizHeapIndex, params.hizSamplerIndex,
                        params.hizMipCount);
}

void appendInstanceGroupsPhase1(GpuCullParams params, GpuFrameRoot root, uint nodeInstanceIndex, GpuNodeInstance ni)
{
    const GpuModel model = bdaPtr<GpuModel>(root.models)[ni.modelIndex];
    const GpuNode node = bdaPtr<GpuNode>(model.nodes)[ni.nodeIndex];
    GpuCullCounters* counters = bdaPtr<GpuCullCounters>(params.counters);
    GpuGroupWork* outGroups = bdaPtr<GpuGroupWork>(params.phase1Groups);

    uint totalGroups = 0u;
    for (uint p = 0u; p < node.primitiveCount; ++p)
    {
        const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[model.firstPrimitive + node.firstPrimitive + p];
        totalGroups += prim.groupCount;
    }
    if (totalGroups == 0u)
    {
        return;
    }

    uint base = 0u;
    InterlockedAdd(counters->phase1Groups, totalGroups, base);
    uint cursor = base;
    for (uint p = 0u; p < node.primitiveCount; ++p)
    {
        const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[model.firstPrimitive + node.firstPrimitive + p];
        for (uint g = 0u; g < prim.groupCount; ++g)
        {
            if (cursor < params.maxPhase1Groups)
            {
                GpuGroupWork work;
                work.nodeInstanceIndex = nodeInstanceIndex;
                work.groupRow = prim.firstGroup + g;
                outGroups[cursor] = work;
            }
            else
            {
                InterlockedAdd(counters->overflowCount, 1u);
            }
            ++cursor;
        }
    }
}

void appendInstanceGroupsPhase2(GpuCullParams params, GpuFrameRoot root, uint nodeInstanceIndex, GpuNodeInstance ni)
{
    const GpuModel model = bdaPtr<GpuModel>(root.models)[ni.modelIndex];
    const GpuNode node = bdaPtr<GpuNode>(model.nodes)[ni.nodeIndex];
    GpuCullCounters* counters = bdaPtr<GpuCullCounters>(params.counters);
    GpuGroupReject* outRejects = bdaPtr<GpuGroupReject>(params.phase2GroupRejects);

    uint totalGroups = 0u;
    for (uint p = 0u; p < node.primitiveCount; ++p)
    {
        const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[model.firstPrimitive + node.firstPrimitive + p];
        totalGroups += prim.groupCount;
    }
    if (totalGroups == 0u)
    {
        return;
    }

    uint base = 0u;
    InterlockedAdd(counters->phase2GroupRejects, totalGroups, base);
    uint cursor = base;
    for (uint p = 0u; p < node.primitiveCount; ++p)
    {
        const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[model.firstPrimitive + node.firstPrimitive + p];
        for (uint g = 0u; g < prim.groupCount; ++g)
        {
            if (cursor < params.maxPhase2Rejects)
            {
                const uint groupRow = prim.firstGroup + g;
                const GpuMeshletGroup grp = bdaPtr<GpuMeshletGroup>(model.meshletGroups)[groupRow];
                const uint fullMask = (grp.meshletCount >= 32u) ? 0xffffffffu : ((1u << grp.meshletCount) - 1u);
                GpuGroupReject rej;
                rej.nodeInstanceIndex = nodeInstanceIndex;
                rej.groupRow = groupRow;
                rej.clusterMask = fullMask;
                rej.pad0 = 0u;
                outRejects[cursor] = rej;
            }
            else
            {
                InterlockedAdd(counters->overflowCount, 1u);
            }
            ++cursor;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cullInstancesPhase1Main(uint3 tid : SV_DispatchThreadID)
{
    const GpuCullParams params = bdaPtr<GpuCullParams>(push.cullParams)[0];
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(params.frameRoot)[0];
    const uint idx = tid.x;
    if (idx >= root.nodeInstanceCount)
    {
        return;
    }

    const GpuNodeInstance ni = bdaPtr<GpuNodeInstance>(root.nodeInstances)[idx];
    if ((ni.flags & kNodeInstanceActiveFlag) == 0u)
    {
        return;
    }

    GpuCullCounters* counters = bdaPtr<GpuCullCounters>(params.counters);
    const bool useFrustum = (params.flags & kCullFlagFrustum) != 0u;
    const bool usePrevHiZ =
        ((params.flags & kCullFlagOcclusion) != 0u) && ((params.flags & kCullFlagHistoryValid) != 0u);

    const bool inCurr = !useFrustum || intersectFrustumSphere(params.cullViewProj, ni.boundingSphere);
    const bool inPrev = !useFrustum || intersectFrustumSphere(params.prevCullViewProj, ni.boundingSphere);

    // outside both prev (Phase 1) and curr (Phase 2) frustums: drop completely
    if (!inCurr && !inPrev)
    {
        InterlockedAdd(counters->culledInstances, 1u);
        return;
    }

    if (usePrevHiZ)
    {
        const bool visiblePrev = inPrev && testInstanceHiZ(params, params.prevCullViewProj, ni.boundingSphere, useFrustum);
        if (!visiblePrev)
        {
            if (inCurr)
            {
                uint slot = 0u;
                InterlockedAdd(counters->phase2Instances, 1u, slot);
                if (slot < params.maxPhase2Instances)
                {
                    bdaPtr<uint>(params.phase2Instances)[slot] = idx;
                }
                else
                {
                    InterlockedAdd(counters->overflowCount, 1u);
                }
            }
            else
            {
                InterlockedAdd(counters->culledInstances, 1u);
            }
            return;
        }
    }
    else if (!inCurr)
    {
        InterlockedAdd(counters->culledInstances, 1u);
        return;
    }

    appendInstanceGroupsPhase1(params, root, idx, ni);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void preparePhase1GroupDispatchMain()
{
    const GpuCullParams params = bdaPtr<GpuCullParams>(push.cullParams)[0];
    const GpuCullCounters counters = bdaPtr<GpuCullCounters>(params.counters)[0];
    GpuCullDispatchArgs* args = bdaPtr<GpuCullDispatchArgs>(params.dispatchArgs);

    args->phase1GroupX = min(counters.phase1Groups, params.maxPhase1Groups);
    args->phase1GroupY = 1u;
    args->phase1GroupZ = 1u;

    const uint p2Inst = min(counters.phase2Instances, params.maxPhase2Instances);
    args->phase2InstX = (p2Inst + 63u) / 64u;
    args->phase2InstY = 1u;
    args->phase2InstZ = 1u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cullInstancesPhase2Main(uint3 tid : SV_DispatchThreadID)
{
    const GpuCullParams params = bdaPtr<GpuCullParams>(push.cullParams)[0];
    const GpuCullCounters counters = bdaPtr<GpuCullCounters>(params.counters)[0];
    const uint candidateCount = min(counters.phase2Instances, params.maxPhase2Instances);
    if (tid.x >= candidateCount)
    {
        return;
    }

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(params.frameRoot)[0];
    const uint nodeInstanceIndex = bdaPtr<uint>(params.phase2Instances)[tid.x];
    const GpuNodeInstance ni = bdaPtr<GpuNodeInstance>(root.nodeInstances)[nodeInstanceIndex];

    const bool useFrustum = (params.flags & kCullFlagFrustum) != 0u;
    const bool useOcclusion = (params.flags & kCullFlagOcclusion) != 0u;
    if (useOcclusion && !testInstanceHiZ(params, params.cullViewProj, ni.boundingSphere, useFrustum))
    {
        InterlockedAdd(bdaPtr<GpuCullCounters>(params.counters)->culledInstances, 1u);
        return;
    }

    appendInstanceGroupsPhase2(params, root, nodeInstanceIndex, ni);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void preparePhase2GroupDispatchMain()
{
    const GpuCullParams params = bdaPtr<GpuCullParams>(push.cullParams)[0];
    const GpuCullCounters counters = bdaPtr<GpuCullCounters>(params.counters)[0];
    GpuCullDispatchArgs* args = bdaPtr<GpuCullDispatchArgs>(params.dispatchArgs);

    args->phase2GroupX = min(counters.phase2GroupRejects, params.maxPhase2Rejects);
    args->phase2GroupY = 1u;
    args->phase2GroupZ = 1u;
}
