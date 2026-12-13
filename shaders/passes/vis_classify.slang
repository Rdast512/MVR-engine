#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/material_bins.slang"
#include "geometry/mesh.slang"

// M6.1: 8x8 tile material classifier + GPU DispatchIndirect / DGC execution-set argument builder.

[[vk::push_constant]] ConstantBuffer<ClassifyPushData> push;

static const uint kVisTriangleBits = 7u;

groupshared uint sTileBinMask;

[shader("compute")]
[numthreads(8, 8, 1)]
void visClassifyMain(uint3 wgId : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    const GpuMaterialBinParams params = bdaPtr<GpuMaterialBinParams>(push.binParams)[0];
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(params.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);

    if (lid.x == 0u && lid.y == 0u)
    {
        sTileBinMask = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint2 pix = wgId.xy * 8u + lid.xy;
    uint pixelMask = 0u;

    if (pix.x < targets.renderWidth && pix.y < targets.renderHeight)
    {
        const float depth = tex2DFloat(targets.depthSampled).Load(int3(int2(pix), 0));
        uint binId = kResolveBinBackground;

        if (depth != 0.0)
        {
            const uint visPayload = tex2DUint(targets.visBufferSampled).Load(int3(int2(pix), 0));
            const uint visIdx = visPayload >> kVisTriangleBits;
            const GpuVisibleMeshlet vm = bdaPtr<GpuVisibleMeshlet>(root.visibleMeshlets)[visIdx];
            const GpuNodeInstance ni = bdaPtr<GpuNodeInstance>(root.nodeInstances)[vm.nodeInstanceIndex];
            const GpuModel model = bdaPtr<GpuModel>(root.models)[ni.modelIndex];
            const GpuMeshletBounds bounds = loadMeshletBounds(model, vm.meshletRow);
            const GpuPrimitive prim =
                bdaPtr<GpuPrimitive>(root.primitives)[model.firstPrimitive + meshletPrimitiveLocalIndex(bounds)];
            const uint matRow = (prim.materialId == kNoneIndex) ? 0u : prim.materialId;
            const GpuMaterial mat = bdaPtr<GpuMaterial>(root.materials)[matRow];

            if ((mat.flags & kMaterialFlagUnlit) != 0u)
            {
                binId = kResolveBinUnlit;
            }
            else if (mat.extensionIndex != kNoneIndex || (mat.flags & kMaterialFlagSpecularGlossiness) != 0u)
            {
                binId = kResolveBinPbrExtended;
            }
            else
            {
                binId = kResolveBinStandard;
            }
        }

        rwTex2DUint(params.binIdStorage)[pix] = binId;
        pixelMask = 1u << binId;
    }

    const uint waveMask = WaveActiveBitOr(pixelMask);
    if (WaveIsFirstLane() && waveMask != 0u)
    {
        InterlockedOr(sTileBinMask, waveMask);
    }
    GroupMemoryBarrierWithGroupSync();

    if (lid.x == 0u && lid.y == 0u)
    {
        const uint tileMask = sTileBinMask;
        const uint packedTile = (wgId.y << 16u) | wgId.x;
        GpuMaterialBinCounters* counters = bdaPtr<GpuMaterialBinCounters>(params.counters);
        uint* tileLists = bdaPtr<uint>(params.tileLists);

        [unroll]
        for (uint b = 0u; b < kResolveBinCount; ++b)
        {
            if ((tileMask & (1u << b)) != 0u)
            {
                uint slot = 0u;
                InterlockedAdd(counters->binTileCounts[b], 1u, slot);
                if (slot < params.maxTilesPerBin)
                {
                    tileLists[b * params.maxTilesPerBin + slot] = packedTile;
                }
                else
                {
                    InterlockedAdd(counters->overflowCount, 1u);
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(4, 1, 1)]
void visBuildResolveArgsMain(uint3 lid : SV_GroupThreadID)
{
    const uint b = lid.x;
    if (b >= kResolveBinCount)
    {
        return;
    }

    const GpuMaterialBinParams params = bdaPtr<GpuMaterialBinParams>(push.binParams)[0];
    GpuMaterialBinCounters* counters = bdaPtr<GpuMaterialBinCounters>(params.counters);
    const uint tileCount = min(counters->binTileCounts[b], params.maxTilesPerBin);

    // 1. DispatchIndirect command for bin b (groupCountX == 0 cleanly skips empty bins)
    GpuBinDispatchCommand cmd;
    cmd.groupCountX = tileCount;
    cmd.groupCountY = 1u;
    cmd.groupCountZ = 1u;
    cmd.pad0 = 0u;
    bdaPtr<GpuBinDispatchCommand>(params.dispatchArgs)[b] = cmd;

    // 2. Compact DGC compute execution-set sequences (only non-empty bins emitted)
    const bool active = (tileCount > 0u);
    const uint totalActive = WaveActiveCountBits(active);
    if (b == 0u)
    {
        counters->dgcSequenceCount = totalActive;
    }
    if (active)
    {
        const uint seqSlot = WavePrefixCountBits(active);
        ResolveDgcSequence seq;
        seq.shaderIndex = b;
        seq.pad0 = 0u;
        seq.pushData.frameRoot = params.frameRoot;
        seq.pushData.binParams = push.binParams;
        seq.pushData.binId = b;
        seq.pushData.pad0 = 0u;
        seq.groupCountX = tileCount;
        seq.groupCountY = 1u;
        seq.groupCountZ = 1u;
        seq.pad1 = 0u;
        bdaPtr<ResolveDgcSequence>(params.dgcSequences)[seqSlot] = seq;
    }
}
