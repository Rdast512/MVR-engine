#include "lighting/rtxdi_gi_bridge.slang"

#include <Rtxdi/GI/BoilingFilter.hlsli>
#include <Rtxdi/GI/SpatialResampling.hlsli>
#include <Rtxdi/GI/TemporalResampling.hlsli>

// M4.4 ReSTIR GI Temporal Resampling + Boiling Filter ([16, 16, 1] required by RTXDI_BOILING_FILTER_GROUP_SIZE)
[shader("compute")]
[numthreads(16, 16, 1)]
void rtxdiGiTemporalMain(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
{
    rabGiInitThreadState();

    const uint2 pix = tid.xy;
    const bool inBounds = (pix.x < gGiTargets.renderWidth && pix.y < gGiTargets.renderHeight);

    RTXDI_GIReservoir reservoir = RTXDI_EmptyGIReservoir();
    if (inBounds)
    {
        const RAB_Surface surface = RAB_GetGBufferSurface(int2(pix), false);
        if (RAB_IsSurfaceValid(surface))
        {
            RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(pix, gRtxdiGi.runtimeParams.frameIndex, 10u);
            const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, gRtxdiGi.runtimeParams.activeCheckerboardField);
            const RTXDI_GIReservoir initialRes = RTXDI_LoadGIReservoir(
                gRtxdiGi.reservoirBufferParams, resPos, gRtxdiGi.bufferIndices.secondarySurfaceReSTIRDIOutputBufferIndex);
            const float3 motion = tex2D(gGiTargets.motionSampled).Load(int3(int2(pix), 0)).xyz;
            reservoir = RTXDI_GITemporalResampling(
                pix, surface, motion, gRtxdiGi.bufferIndices.temporalResamplingInputBufferIndex, initialRes, rng,
                gRtxdiGi.runtimeParams, gRtxdiGi.reservoirBufferParams, gRtxdiGi.temporalResamplingParams);
        }
    }

    // Uniform workgroup control flow for GroupMemoryBarrierWithGroupSync inside RTXDI_GIBoilingFilter
    if (gRtxdiGi.boilingFilterParams.enableBoilingFilter != 0u)
    {
        RTXDI_GIBoilingFilter(gtid.xy, gRtxdiGi.boilingFilterParams.boilingFilterStrength, reservoir);
    }

    if (inBounds)
    {
        const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, gRtxdiGi.runtimeParams.activeCheckerboardField);
        RTXDI_StoreGIReservoir(reservoir, gRtxdiGi.reservoirBufferParams, resPos,
                               gRtxdiGi.bufferIndices.temporalResamplingOutputBufferIndex);
    }
}

// M4.4 ReSTIR GI Spatial Resampling
[shader("compute")]
[numthreads(8, 8, 1)]
void rtxdiGiSpatialMain(uint3 tid : SV_DispatchThreadID)
{
    rabGiInitThreadState();

    const uint2 pix = tid.xy;
    if (pix.x >= gGiTargets.renderWidth || pix.y >= gGiTargets.renderHeight)
    {
        return;
    }

    const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, gRtxdiGi.runtimeParams.activeCheckerboardField);
    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pix), false);
    RTXDI_GIReservoir reservoir = RTXDI_EmptyGIReservoir();

    if (RAB_IsSurfaceValid(surface))
    {
        RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(pix, gRtxdiGi.runtimeParams.frameIndex, 11u);
        const RTXDI_GIReservoir inputRes = RTXDI_LoadGIReservoir(
            gRtxdiGi.reservoirBufferParams, resPos, gRtxdiGi.bufferIndices.spatialResamplingInputBufferIndex);
        reservoir = RTXDI_GISpatialResampling(
            pix, surface, gRtxdiGi.bufferIndices.spatialResamplingInputBufferIndex, inputRes, rng,
            gRtxdiGi.runtimeParams, gRtxdiGi.reservoirBufferParams, gRtxdiGi.spatialResamplingParams);
    }

    RTXDI_StoreGIReservoir(reservoir, gRtxdiGi.reservoirBufferParams, resPos,
                           gRtxdiGi.bufferIndices.spatialResamplingOutputBufferIndex);
}
