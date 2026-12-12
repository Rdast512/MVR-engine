#include "types.slang"
#include "core/binding.slang"
#include "core/culling.slang"

// 1-workgroup GPU draw-argument builder writing both IndirectCount and DGC sequence buffers for a culling phase.
[[vk::push_constant]] ConstantBuffer<CullPushData> push;

void buildPhaseDraws(uint lid, uint phase)
{
    const GpuCullParams params = bdaPtr<GpuCullParams>(push.cullParams)[0];
    const GpuCullCounters counters = bdaPtr<GpuCullCounters>(params.counters)[0];
    GpuCullDispatchArgs* args = bdaPtr<GpuCullDispatchArgs>(params.dispatchArgs);

    uint phaseOffset = 0u;
    uint visCount = 0u;
    if (phase == 0u)
    {
        phaseOffset = 0u;
        visCount = min(counters.phase1Visible, params.maxVisibleMeshlets);
    }
    else
    {
        phaseOffset = args->phase2VisibleOffset;
        const uint remaining = (params.maxVisibleMeshlets > phaseOffset) ? (params.maxVisibleMeshlets - phaseOffset) : 0u;
        visCount = min(counters.phase2Visible, remaining);
    }

    const uint chunkSize = max(min(params.maxMeshWorkgroupsX, params.maxVisibleMeshlets), 1u);
    const uint rawChunks = (visCount > 0u) ? ((visCount + chunkSize - 1u) / chunkSize) : 0u;
    const uint chunkCount = min(rawChunks, kMaxDrawChunks);
    const uint clampedVis = min(visCount, chunkCount * chunkSize);

    GpuDrawPhaseBuffer* outBuf = bdaPtr<GpuDrawPhaseBuffer>((phase == 0u) ? params.phase1Draws : params.phase2Draws);

    if (lid == 0u)
    {
        if (phase == 0u)
        {
            args->phase1DrawX = clampedVis;
            args->phase1DrawY = 1u;
            args->phase1DrawZ = 1u;
            args->phase2VisibleOffset = clampedVis;
        }
        else
        {
            args->phase2DrawX = clampedVis;
            args->phase2DrawY = 1u;
            args->phase2DrawZ = 1u;
        }
        outBuf->indirectCount = chunkCount;
        outBuf->dgcSequenceCount = chunkCount;
        outBuf->pad0 = 0u;
        outBuf->pad1 = 0u;
    }

    if (lid < chunkCount)
    {
        const uint localStart = lid * chunkSize;
        const uint count = min(clampedVis - localStart, chunkSize);

        GpuDrawMeshTasksCommand cmd;
        cmd.groupCountX = count;
        cmd.groupCountY = 1u;
        cmd.groupCountZ = 1u;
        outBuf->indirectCommands[lid] = cmd;

        VisDgcSequence seq;
        seq.pushData.frameRoot = params.frameRoot;
        seq.pushData.dispatchArgs = 0;
        seq.pushData.param0 = phaseOffset + localStart;
        seq.pushData.param1 = count;
        seq.draw = cmd;
        seq.pad0 = 0u;
        seq.pad1 = 0u;
        seq.pad2 = 0u;
        outBuf->dgcSequences[lid] = seq;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void buildPhase1DrawsMain(uint3 lid : SV_GroupThreadID)
{
    buildPhaseDraws(lid.x, 0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void buildPhase2DrawsMain(uint3 lid : SV_GroupThreadID)
{
    buildPhaseDraws(lid.x, 1u);
}
