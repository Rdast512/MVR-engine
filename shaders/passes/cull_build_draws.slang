#include "types.slang"
#include "core/binding.slang"
#include "core/culling.slang"

// 1-workgroup GPU draw-argument builder writing both IndirectCount and DGC sequence buffers for a culling phase.
[[vk::push_constant]] ConstantBuffer<CullPushData> push;

void writeBinDraws(
    uint lid,
    const GpuCullParams params,
    uint binOffset,
    uint visCount,
    uint chunkSize,
    uint64_t drawBufAddress,
    out uint outClampedVis)
{
    const uint rawChunks = (visCount > 0u) ? ((visCount + chunkSize - 1u) / chunkSize) : 0u;
    const uint chunkCount = min(rawChunks, kMaxDrawChunks);
    outClampedVis = min(visCount, chunkCount * chunkSize);

    GpuDrawPhaseBuffer* outBuf = bdaPtr<GpuDrawPhaseBuffer>(drawBufAddress);
    if (lid == 0u)
    {
        outBuf->indirectCount = chunkCount;
        outBuf->dgcSequenceCount = chunkCount;
        outBuf->pad0 = 0u;
        outBuf->pad1 = 0u;
    }

    if (lid < chunkCount)
    {
        const uint localStart = lid * chunkSize;
        const uint count = min(outClampedVis - localStart, chunkSize);

        GpuDrawMeshTasksCommand cmd;
        cmd.groupCountX = count;
        cmd.groupCountY = 1u;
        cmd.groupCountZ = 1u;
        outBuf->indirectCommands[lid] = cmd;

        VisDgcSequence seq;
        seq.pushData.frameRoot = params.frameRoot;
        seq.pushData.dispatchArgs = 0;
        seq.pushData.param0 = binOffset + localStart;
        seq.pushData.param1 = count;
        seq.draw = cmd;
        seq.pad0 = 0u;
        seq.pad1 = 0u;
        seq.pad2 = 0u;
        outBuf->dgcSequences[lid] = seq;
    }
}

void buildPhaseDraws(uint lid, uint phase)
{
    const GpuCullParams params = bdaPtr<GpuCullParams>(push.cullParams)[0];
    const GpuCullCounters counters = bdaPtr<GpuCullCounters>(params.counters)[0];
    GpuCullDispatchArgs* args = bdaPtr<GpuCullDispatchArgs>(params.dispatchArgs);

    const uint alphaBase = params.maxVisibleMeshlets >> 1u;
    const uint chunkSize = max(min(params.maxMeshWorkgroupsX, alphaBase), 1u);

    uint opqOffset = 0u;
    uint opqVis = 0u;
    uint alpOffset = alphaBase;
    uint alpVis = 0u;
    if (phase == 0u)
    {
        opqOffset = 0u;
        opqVis = min(counters.phase1Visible, alphaBase);
        alpOffset = alphaBase;
        alpVis = min(counters.phase1AlphaVisible, params.maxVisibleMeshlets - alphaBase);
    }
    else
    {
        opqOffset = args->phase2VisibleOffset;
        const uint opqRem = (alphaBase > opqOffset) ? (alphaBase - opqOffset) : 0u;
        opqVis = min(counters.phase2Visible, opqRem);

        alpOffset = args->phase2AlphaVisibleOffset;
        const uint alpRem = (params.maxVisibleMeshlets > alpOffset) ? (params.maxVisibleMeshlets - alpOffset) : 0u;
        alpVis = min(counters.phase2AlphaVisible, alpRem);
    }

    uint clampedOpq = 0u;
    uint clampedAlp = 0u;
    writeBinDraws(lid, params, opqOffset, opqVis, chunkSize,
                  (phase == 0u) ? params.phase1Draws : params.phase2Draws, clampedOpq);
    writeBinDraws(lid, params, alpOffset, alpVis, chunkSize,
                  (phase == 0u) ? params.phase1AlphaDraws : params.phase2AlphaDraws, clampedAlp);

    if (lid == 0u)
    {
        if (phase == 0u)
        {
            args->phase1DrawX = clampedOpq;
            args->phase1DrawY = 1u;
            args->phase1DrawZ = 1u;
            args->phase2VisibleOffset = clampedOpq;

            args->phase1AlphaDrawX = clampedAlp;
            args->phase1AlphaDrawY = 1u;
            args->phase1AlphaDrawZ = 1u;
            args->phase2AlphaVisibleOffset = alphaBase + clampedAlp;
            args->alphaVisibleBase = alphaBase;
        }
        else
        {
            args->phase2DrawX = clampedOpq;
            args->phase2DrawY = 1u;
            args->phase2DrawZ = 1u;

            args->phase2AlphaDrawX = clampedAlp;
            args->phase2AlphaDrawY = 1u;
            args->phase2AlphaDrawZ = 1u;
        }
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
