#include "types.slang"
#include "core/binding.slang"
#include "core/culling.slang"
#include "geometry/mesh.slang"

[[vk::push_constant]] ConstantBuffer<CullPushData> push;

[shader("compute")]
[numthreads(32, 1, 1)]
void cullClustersPhase2Main(uint3 wgId : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    const GpuCullParams params = bdaPtr<GpuCullParams>(push.cullParams)[0];
    const GpuCullCounters counterSnap = bdaPtr<GpuCullCounters>(params.counters)[0];
    const uint rejectCount = min(counterSnap.phase2GroupRejects, params.maxPhase2Rejects);
    if (wgId.x >= rejectCount)
    {
        return;
    }

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(params.frameRoot)[0];
    const GpuGroupReject rej = bdaPtr<GpuGroupReject>(params.phase2GroupRejects)[wgId.x];
    const GpuNodeInstance ni = bdaPtr<GpuNodeInstance>(root.nodeInstances)[rej.nodeInstanceIndex];
    const GpuModel model = bdaPtr<GpuModel>(root.models)[ni.modelIndex];
    const GpuMeshletGroup group = loadMeshletGroup(model, rej.groupRow);

    GpuCullCounters* counters = bdaPtr<GpuCullCounters>(params.counters);
    const bool useFrustum = (params.flags & kCullFlagFrustum) != 0u;
    const bool useOcclusion = (params.flags & kCullFlagOcclusion) != 0u;
    const bool useNormalCone = (params.flags & kCullFlagNormalCone) != 0u;
    const bool useSubPixel = (params.flags & kCullFlagSubPixel) != 0u;

    const float4x4 currWvp = mul(params.cullViewProj, ni.worldMatrix);

    const uint lane = lid.x;
    bool visible = false;
    bool isAlphaTested = false;
    bool frustumCulled = false;
    bool coneCulled = false;
    bool subPixelCulled = false;
    bool hiZCulled = false;
    uint meshletRow = 0u;

    if (lane < group.meshletCount && ((rej.clusterMask >> lane) & 1u) != 0u)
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

            if (keep && useOcclusion && clipValid &&
                !intersectHiZ(clipMin, clipMax, params.viewportAndHiZ.zw, params.hizHeapIndex, params.hizSamplerIndex,
                              params.hizMipCount))
            {
                keep = false;
                hiZCulled = true;
            }

            visible = keep;
        }
    }

    // Append Phase 2 newly visible clusters after Phase 1 inside each bin so nothing is ever drawn twice
    const GpuCullDispatchArgs argsSnap = bdaPtr<GpuCullDispatchArgs>(params.dispatchArgs)[0];
    const uint alphaBase = params.maxVisibleMeshlets >> 1u;
    const bool visOpaque = visible && !isAlphaTested;
    const bool visAlpha = visible && isAlphaTested;

    const uint opqCount = WaveActiveCountBits(visOpaque);
    uint p2OpqBase = 0u;
    if (WaveIsFirstLane() && opqCount > 0u)
    {
        InterlockedAdd(counters->phase2Visible, opqCount, p2OpqBase);
        InterlockedAdd(counters->totalVisible, opqCount);
    }
    p2OpqBase = WaveReadLaneFirst(p2OpqBase);
    if (visOpaque)
    {
        const uint dstIdx = argsSnap.phase2VisibleOffset + p2OpqBase + WavePrefixCountBits(visOpaque);
        if (dstIdx < alphaBase)
        {
            GpuVisibleMeshlet vm;
            vm.nodeInstanceIndex = rej.nodeInstanceIndex;
            vm.meshletRow = meshletRow;
            bdaPtr<GpuVisibleMeshlet>(params.visibleMeshlets)[dstIdx] = vm;
        }
        else
        {
            InterlockedAdd(counters->overflowCount, 1u);
        }
    }

    const uint alpCount = WaveActiveCountBits(visAlpha);
    uint p2AlpBase = 0u;
    if (WaveIsFirstLane() && alpCount > 0u)
    {
        InterlockedAdd(counters->phase2AlphaVisible, alpCount, p2AlpBase);
        InterlockedAdd(counters->totalAlphaVisible, alpCount);
        InterlockedAdd(counters->totalVisible, alpCount);
    }
    p2AlpBase = WaveReadLaneFirst(p2AlpBase);
    if (visAlpha)
    {
        const uint dstIdx = argsSnap.phase2AlphaVisibleOffset + p2AlpBase + WavePrefixCountBits(visAlpha);
        if (dstIdx < params.maxVisibleMeshlets)
        {
            GpuVisibleMeshlet vm;
            vm.nodeInstanceIndex = rej.nodeInstanceIndex;
            vm.meshletRow = meshletRow;
            bdaPtr<GpuVisibleMeshlet>(params.visibleMeshlets)[dstIdx] = vm;
        }
        else
        {
            InterlockedAdd(counters->overflowCount, 1u);
        }
    }

    const uint nFrustum = WaveActiveCountBits(frustumCulled);
    const uint nCone = WaveActiveCountBits(coneCulled);
    const uint nSubPx = WaveActiveCountBits(subPixelCulled);
    const uint nHiZ = WaveActiveCountBits(hiZCulled);
    if (WaveIsFirstLane())
    {
        if (nFrustum > 0u) { InterlockedAdd(counters->culledClustersFrustum, nFrustum); }
        if (nCone > 0u)    { InterlockedAdd(counters->culledClustersCone, nCone); }
        if (nSubPx > 0u)   { InterlockedAdd(counters->culledClustersSubPixel, nSubPx); }
        if (nHiZ > 0u)     { InterlockedAdd(counters->culledClustersHiZ, nHiZ); }
    }
}
