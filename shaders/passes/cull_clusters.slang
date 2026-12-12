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

            if (keep && useNormalCone)
            {
                const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[model.firstPrimitive + b.primitiveLocalIndex];
                const uint matRow = (prim.materialId == kNoneIndex) ? 0u : prim.materialId;
                const GpuMaterial mat = bdaPtr<GpuMaterial>(root.materials)[matRow];
                if ((mat.flags & kMaterialFlagDoubleSided) == 0u &&
                    !intersectNormalCone(ni.worldMatrix, ni.flags, desc.boundingSphere, b.coneAxisCutoff,
                                         params.cullCameraPos.xyz))
                {
                    keep = false;
                    coneCulled = true;
                }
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

    // Append Phase 2 newly visible clusters after Phase 1 so nothing is ever drawn twice
    const uint visCount = WaveActiveCountBits(visible);
    const uint p1Offset = bdaPtr<GpuCullDispatchArgs>(params.dispatchArgs)->phase2VisibleOffset;
    uint p2LocalBase = 0u;
    if (WaveIsFirstLane() && visCount > 0u)
    {
        InterlockedAdd(counters->phase2Visible, visCount, p2LocalBase);
        InterlockedAdd(counters->totalVisible, visCount);
    }
    p2LocalBase = WaveReadLaneFirst(p2LocalBase);
    if (visible)
    {
        const uint dstIdx = p1Offset + p2LocalBase + WavePrefixCountBits(visible);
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

[shader("compute")]
[numthreads(1, 1, 1)]
void preparePhase2DrawMain()
{
    const GpuCullParams params = bdaPtr<GpuCullParams>(push.cullParams)[0];
    const GpuCullCounters counters = bdaPtr<GpuCullCounters>(params.counters)[0];
    GpuCullDispatchArgs* args = bdaPtr<GpuCullDispatchArgs>(params.dispatchArgs);

    const uint remaining = (params.maxVisibleMeshlets > args->phase2VisibleOffset)
        ? (params.maxVisibleMeshlets - args->phase2VisibleOffset)
        : 0u;
    const uint drawCount = min(counters.phase2Visible, min(remaining, params.maxMeshWorkgroupsX));
    args->phase2DrawX = drawCount;
    args->phase2DrawY = 1u;
    args->phase2DrawZ = 1u;
}
