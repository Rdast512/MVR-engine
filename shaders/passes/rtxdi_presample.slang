import types;
import core.binding;
import core.frame;

#include "lighting/rtxdi_bridge.slang"
#include "Rtxdi/LightSampling/PresamplingFunctions.hlsli"

// local light presampling (spec/m7/f1_light_presampling.md), async compute after the PDF mips: the Power_RIS tiles,
// then ReGIR's cells from them. Ports PresampleLights.hlsl and PresampleReGIR.hlsl of the RTXDI sample
// (reference/RTXDI/Samples/FullSample/Shaders/LightingPasses/Presampling; NVIDIA RTX SDKs license), seeds included

// match src/render/vk_rtxdi.cpp: RTXDI_PRESAMPLING_GROUP_SIZE and the ReGIR build group of the sample
static const uint kPresampleGroupSize = 256;
static const uint kRegirBuildGroupSize = 256;

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

// one thread per tile entry: x the entry, y the tile
[shader("compute")]
[numthreads(kPresampleGroupSize, 1, 1)]
void rtxdiPresampleMain(uint3 id : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    rtxdiBridgeInit(root);
    GpuRtxdiConstants* constants = bdaPtr<GpuRtxdiConstants>(root.rtxdiConstants);
    const RTXDI_RISBufferSegmentParameters tiles = constants[0].localLightRisBuffer;
    if (id.x >= tiles.tileSize)
    {
        return;
    }
    RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(id.xy, constants[0].runtime.frameIndex, 0);
    RTXDI_PresampleLocalLights(rng, lightPdfTexture(), uint2(gRtxdiBridge.lightPdfSide, gRtxdiBridge.lightPdfSide),
                               id.y, id.x, constants[0].lightBuffer.localLightBufferRegion, tiles);
}

// M9F N1 / SO-12: deterministic workgroup reduction into per-(cell, workgroup) partial sums (zero atomics, zero fillBuffer).
// Size 32 accommodates subgroup sizes as narrow as 8 lanes across 256 threads (kRegirBuildGroupSize / 8).
groupshared float sRegirWaveSums[32];

// one thread per light slot of every cell
[shader("compute")]
[numthreads(kRegirBuildGroupSize, 1, 1)]
void rtxdiPresampleRegirMain(uint3 id : SV_DispatchThreadID, uint3 groupId : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    rtxdiBridgeInit(root);
    GpuRtxdiConstants* constants = bdaPtr<GpuRtxdiConstants>(root.rtxdiConstants);
    const uint frameIndex = constants[0].runtime.frameIndex;
    const uint slot = id.x;
    RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(uint2(slot & 0xfff, slot >> 12), frameIndex, 1);
    // each 256 slots share one Power_RIS tile
    RTXDI_RandomSamplerState coherentRng = RTXDI_InitRandomSampler(uint2(slot >> 8, 0), frameIndex, 1);
    RTXDI_PresampleLocalLightsForReGIR(rng, coherentRng, slot, constants[0].lightBuffer.localLightBufferRegion,
                                       constants[0].localLightRisBuffer, regirParameters());

    // M9.3 C-F1-4 / M9F N1: deterministic per-workgroup partial sum of weight * targetPdf (0 when !RegirBiasFix)
    const uint lightsPerCell = constants[0].regir.commonParams.lightsPerCell;
    if (constants[0].regirCellWeightSums != 0 && lightsPerCell >= kRegirBuildGroupSize)
    {
        const uint cellIndex = slot / lightsPerCell;
        float slotWeightSum = 0.0;
        if (cellIndex < constants[0].regirCellCount)
        {
            const uint risBufferPtr = constants[0].regir.commonParams.risBufferOffset + slot;
            const uint2 entry = gRtxdiBridge.risBuffer[risBufferPtr];
            const float weight = asfloat(entry.y);
            float3 cellCenter;
            float cellRadius;
            if (weight > 0.0 && RTXDI_ReGIR_CellIndexToWorldPos(regirParameters(), int(cellIndex), cellCenter, cellRadius))
            {
                cellRadius *= (constants[0].regir.commonParams.samplingJitter + 1.0);
                const RAB_LightInfo light = RAB_LoadLightInfo(entry.x & 0x7fffffffu, false);
                const float targetPdf = RAB_GetLightTargetPdfForVolume(light, cellCenter, cellRadius);
                const float contrib = weight * targetPdf;
                slotWeightSum = (contrib > 0.0 && isfinite(contrib)) ? contrib : 0.0;
            }
        }
        const uint laneCount = WaveGetLaneCount();
        const uint waveIdx = groupIndex / laneCount;
        const float waveSum = WaveActiveSum(slotWeightSum);
        if (WaveIsFirstLane())
        {
            sRegirWaveSums[waveIdx] = waveSum;
        }
        GroupMemoryBarrierWithGroupSync();
        if (groupIndex == 0u)
        {
            const uint partialsPerCell = max(lightsPerCell / kRegirBuildGroupSize, 1u);
            if (groupId.x < constants[0].regirCellCount * partialsPerCell)
            {
                const uint waveCount = kRegirBuildGroupSize / laneCount;
                float groupTotal = 0.0;
                for (uint w = 0u; w < waveCount; ++w)
                {
                    groupTotal += sRegirWaveSums[w];
                }
                bdaPtr<float>(constants[0].regirCellWeightSums)[groupId.x] = groupTotal;
            }
        }
    }
}
