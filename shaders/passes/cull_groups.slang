#include "types.slang"
#include "core/binding.slang"
#include "core/culling.slang"
#include "geometry/mesh.slang"

[[vk::push_constant]] ConstantBuffer<CullPushData> push;

groupshared uint sGroupSurvives;

[shader("compute")]
[numthreads(32, 1, 1)]
void cullGroupsPhase1Main(uint3 wgId : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    const GpuCullParams params = bdaPtr<GpuCullParams>(push.cullParams)[0];
    const GpuCullCounters counterSnap = bdaPtr<GpuCullCounters>(params.counters)[0];
    const uint groupWorkCount = min(counterSnap.phase1Groups, params.maxPhase1Groups);
    if (wgId.x >= groupWorkCount)
    {
        return;
    }

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(params.frameRoot)[0];
    const GpuGroupWork work = bdaPtr<GpuGroupWork>(params.phase1Groups)[wgId.x];
    const GpuNodeInstance ni = bdaPtr<GpuNodeInstance>(root.nodeInstances)[work.nodeInstanceIndex];
    const GpuModel model = bdaPtr<GpuModel>(root.models)[ni.modelIndex];
    const GpuMeshletGroup group = loadMeshletGroup(model, work.groupRow);

    GpuCullCounters* counters = bdaPtr<GpuCullCounters>(params.counters);
    const bool useFrustum = (params.flags & kCullFlagFrustum) != 0u;
    const bool useNormalCone = (params.flags & kCullFlagNormalCone) != 0u;
    const bool useSubPixel = (params.flags & kCullFlagSubPixel) != 0u;
    const bool usePrevHiZ =
        ((params.flags & kCullFlagOcclusion) != 0u) && ((params.flags & kCullFlagHistoryValid) != 0u);

    const float4x4 currWvp = mul(params.cullViewProj, ni.worldMatrix);
    const float4x4 prevWvp = mul(params.prevCullViewProj, ni.prevWorldMatrix);

    // Lane 0 tests the group's tight AABB against frustum + previous Hi-Z
    if (lid.x == 0u)
    {
        uint survives = 1u;
        float4 gClipMin, gClipMax;
        bool gClipValid = false;
        const bool inCurr = !useFrustum || intersectFrustumOnly(currWvp, group.aabbMin, group.aabbMax);

        if (usePrevHiZ)
        {
            const bool inPrev = intersectFrustumAabb(prevWvp, group.aabbMin, group.aabbMax, gClipMin, gClipMax, gClipValid);
            const bool hiZVis = inPrev &&
                (!gClipValid || intersectHiZ(gClipMin, gClipMax, params.viewportAndHiZ.zw, params.hizHeapIndex,
                                             params.hizSamplerIndex, params.hizMipCount));
            if (!hiZVis)
            {
                survives = 0u;
                if (inCurr)
                {
                    uint rSlot = 0u;
                    InterlockedAdd(counters->phase2GroupRejects, 1u, rSlot);
                    if (rSlot < params.maxPhase2Rejects)
                    {
                        const uint fullMask = (group.meshletCount >= 32u) ? 0xffffffffu : ((1u << group.meshletCount) - 1u);
                        GpuGroupReject rej;
                        rej.nodeInstanceIndex = work.nodeInstanceIndex;
                        rej.groupRow = work.groupRow;
                        rej.clusterMask = fullMask;
                        rej.pad0 = 0u;
                        bdaPtr<GpuGroupReject>(params.phase2GroupRejects)[rSlot] = rej;
                    }
                    else
                    {
                        InterlockedAdd(counters->overflowCount, 1u);
                    }
                }
                else
                {
                    InterlockedAdd(counters->culledGroups, 1u);
                }
            }
        }
        else if (!inCurr)
        {
            survives = 0u;
            InterlockedAdd(counters->culledGroups, 1u);
        }
        sGroupSurvives = survives;
    }

    GroupMemoryBarrierWithGroupSync();
    if (sGroupSurvives == 0u)
    {
        return;
    }

    // 1 thread per cluster (group.meshletCount <= 32)
    const uint lane = lid.x;
    bool visible = false;
    bool isAlphaTested = false;
    bool hiZRejected = false;
    bool frustumCulled = false;
    bool coneCulled = false;
    bool subPixelCulled = false;
    uint meshletRow = 0u;

    if (lane < group.meshletCount)
    {
        meshletRow = group.firstMeshlet + lane;
        const GpuMeshletDesc desc = bdaPtr<GpuMeshletDesc>(model.meshlets)[meshletRow];
        const GpuMeshletBounds b = loadMeshletBounds(model, meshletRow);
        isAlphaTested = meshletIsAlphaTested(b);

        float4 clipMin, clipMax;
        bool clipValid = false;
        const bool frustumHit = intersectFrustumAabb(currWvp, b.aabbMin, b.aabbMax, clipMin, clipMax, clipValid);
        const bool inCurr = !useFrustum || frustumHit;
        clipValid = clipValid && frustumHit;

        if (!inCurr)
        {
            frustumCulled = true;
        }
        else
        {
            bool keep = true;

            if (useSubPixel && clipValid &&
                !intersectSubPixel(clipMin, clipMax, params.viewportAndHiZ.xy, params.subPixelBits))
            {
                keep = false;
                subPixelCulled = true;
            }

            if (keep && useNormalCone && !meshletIsDoubleSided(b) &&
                !intersectNormalCone(ni.worldMatrix, ni.flags, desc.boundingSphere, b.coneAxisCutoff,
                                     params.cullCameraPos.xyz))
            {
                keep = false;
                coneCulled = true;
            }

            if (keep)
            {
                if (usePrevHiZ)
                {
                    float4 pClipMin, pClipMax;
                    bool pClipValid = false;
                    const bool inPrev =
                        intersectFrustumAabb(prevWvp, b.aabbMin, b.aabbMax, pClipMin, pClipMax, pClipValid);
                    const bool prevVis = inPrev &&
                        (!pClipValid || intersectHiZ(pClipMin, pClipMax, params.viewportAndHiZ.zw, params.hizHeapIndex,
                                                     params.hizSamplerIndex, params.hizMipCount));
                    if (prevVis)
                    {
                        visible = true;
                    }
                    else
                    {
                        hiZRejected = true;
                    }
                }
                else
                {
                    visible = true;
                }
            }
        }
    }

    // Dual-bin wave-ballot compaction: Opaque -> [0, alphaBase), AlphaTested -> [alphaBase, maxVisibleMeshlets)
    const uint alphaBase = params.maxVisibleMeshlets >> 1u;
    const bool visOpaque = visible && !isAlphaTested;
    const bool visAlpha = visible && isAlphaTested;

    const uint opqCount = WaveActiveCountBits(visOpaque);
    uint opqBase = 0u;
    if (WaveIsFirstLane() && opqCount > 0u)
    {
        InterlockedAdd(counters->phase1Visible, opqCount, opqBase);
        InterlockedAdd(counters->totalVisible, opqCount);
    }
    opqBase = WaveReadLaneFirst(opqBase);
    if (visOpaque)
    {
        const uint dstIdx = opqBase + WavePrefixCountBits(visOpaque);
        if (dstIdx < alphaBase)
        {
            GpuVisibleMeshlet vm;
            vm.nodeInstanceIndex = work.nodeInstanceIndex;
            vm.meshletRow = meshletRow;
            bdaPtr<GpuVisibleMeshlet>(params.visibleMeshlets)[dstIdx] = vm;
        }
        else
        {
            InterlockedAdd(counters->overflowCount, 1u);
        }
    }

    const uint alpCount = WaveActiveCountBits(visAlpha);
    uint alpBase = 0u;
    if (WaveIsFirstLane() && alpCount > 0u)
    {
        InterlockedAdd(counters->phase1AlphaVisible, alpCount, alpBase);
        InterlockedAdd(counters->totalAlphaVisible, alpCount);
        InterlockedAdd(counters->totalVisible, alpCount);
    }
    alpBase = WaveReadLaneFirst(alpBase);
    if (visAlpha)
    {
        const uint dstIdx = alphaBase + alpBase + WavePrefixCountBits(visAlpha);
        if (dstIdx < params.maxVisibleMeshlets)
        {
            GpuVisibleMeshlet vm;
            vm.nodeInstanceIndex = work.nodeInstanceIndex;
            vm.meshletRow = meshletRow;
            bdaPtr<GpuVisibleMeshlet>(params.visibleMeshlets)[dstIdx] = vm;
        }
        else
        {
            InterlockedAdd(counters->overflowCount, 1u);
        }
    }

    // Record Phase 2 reject bitmask for clusters occluded in Phase 1
    const uint rejectMask = WaveActiveBallot(hiZRejected).x;
    if (WaveIsFirstLane() && rejectMask != 0u)
    {
        uint rSlot = 0u;
        InterlockedAdd(counters->phase2GroupRejects, 1u, rSlot);
        if (rSlot < params.maxPhase2Rejects)
        {
            GpuGroupReject rej;
            rej.nodeInstanceIndex = work.nodeInstanceIndex;
            rej.groupRow = work.groupRow;
            rej.clusterMask = rejectMask;
            rej.pad0 = 0u;
            bdaPtr<GpuGroupReject>(params.phase2GroupRejects)[rSlot] = rej;
        }
        else
        {
            InterlockedAdd(counters->overflowCount, 1u);
        }
    }

    // Aggregate per-wave culled stats (1 atomic per wave per non-zero category)
    const uint nFrustum = WaveActiveCountBits(frustumCulled);
    const uint nCone = WaveActiveCountBits(coneCulled);
    const uint nSubPx = WaveActiveCountBits(subPixelCulled);
    if (WaveIsFirstLane())
    {
        if (nFrustum > 0u) { InterlockedAdd(counters->culledClustersFrustum, nFrustum); }
        if (nCone > 0u)    { InterlockedAdd(counters->culledClustersCone, nCone); }
        if (nSubPx > 0u)   { InterlockedAdd(counters->culledClustersSubPixel, nSubPx); }
    }
}
