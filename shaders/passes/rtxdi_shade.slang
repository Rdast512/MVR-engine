import types;
import core.binding;
import core.frame;
import lighting.glass;

static const uint kRtxdiTile = 8; // matches src/render/vk_renderer.cpp

#include "lighting/rtxdi_bridge.slang"
#include "lighting/rtxdi_shading.slang"
#include "Rtxdi/DI/SpatialResampling.hlsli"
#include "Rtxdi/Utils/RandomSamplerPerPassSeeds.hlsli"

// ReSTIR DI spatial resampling and shading (spec/features/done/rtxdi_3_2_update.md §3.1): this pixel's temporal reservoir
// against this frame's neighbors, the final visibility, then directRadiance = evalBrdf · L_i · NdotL · W. Without
// spatial resampling (the reference) it shades the reservoir it loads. Neighbors are read from the temporal output
// and the result is written to the shading buffer, a different one, which is next frame's temporal input. The final
// visibility is stored in the reservoir; with reuseFinalVisibility a young enough stored one replaces the ray, as in
// the RTXDI sample's ShadingHelpers.hlsli

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

[vk::constant_id(10)] const uint kDiInfiniteExactSpec = 2u; // 0 = false, 1 = true, 2 = Dynamic
[vk::constant_id(13)] const uint kDiSpatialSpec = 2u;       // 0 = false, 1 = true, 2 = Dynamic
[vk::constant_id(15)] const uint kDiSpatialBiasSpec = 4u;   // 0 = Off, 1 = Basic, 2 = Pairwise, 3 = Raytraced, 4 = Dynamic
[vk::constant_id(16)] const uint kDiReuseFinalVisSpec = 2u; // 0 = false, 1 = true, 2 = Dynamic

[shader("compute")]
[numthreads(kRtxdiTile, kRtxdiTile, 1)]
void rtxdiShadeMain(uint3 id : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    rtxdiBridgeInit(root);
    const uint2 pixel = id.xy;
    // RenderTargets::kDirectRadianceFormat
    const uint output = bdaPtr<GpuTargets>(root.targets)[0].directRadianceStorage;
    // uniform: with no lights the host skips rtxdi_initial, and this pass only clears
    if (gRtxdiBridge.lightCount == 0)
    {
        if (all(pixel < gRtxdiBridge.renderSize))
        {
            storageTex2D<float4, kImageFormatRgba16f>(output)[pixel] = float4(0.0, 0.0, 0.0, 1.0);
        }
        return;
    }
    if (any(pixel >= gRtxdiBridge.renderSize))
    {
        return;
    }
    const GpuRtxdiConstants constants = loadRtxdiConstants(root);
    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pixel), false);
    const uint2 reservoirPosition = RTXDI_PixelPosToReservoirPos(pixel, constants.runtime.activeCheckerboardField);
    const bool isInfiniteExact =
        kDiInfiniteExactSpec == 2u ? ((constants.diFlags & kDiFlagExactInfiniteLights) != 0) : (kDiInfiniteExactSpec == 1u);
    const bool isSpatialEnabled =
        kDiSpatialSpec == 2u ? ((constants.resamplingMode & 2u) != 0) : (kDiSpatialSpec == 1u);
    const bool reuseFinalVisibility =
        kDiReuseFinalVisSpec == 2u ? (constants.shading.reuseFinalVisibility != 0) : (kDiReuseFinalVisSpec == 1u);
    RTXDI_DIReservoir reservoir = RTXDI_EmptyDIReservoir();
    RAB_LightSample selectedSample = RAB_EmptyLightSample();
    // uniform: without candidates the host skips rtxdi_initial and rtxdi_temporal, so the input is stale
    if (RAB_IsSurfaceValid(surface) && surface.isLit && hasRisLightCandidates(constants, isInfiniteExact))
    {
        reservoir = RTXDI_LoadDIReservoir(constants.reservoirBuffer, reservoirPosition,
                                          constants.bufferIndices.spatialResamplingInputBufferIndex);
        // after a reset too: the neighbors are this frame's
        if (isSpatialEnabled)
        {
            RTXDI_RandomSamplerState rng = RTXDI_InitRandomSampler(pixel, constants.runtime.frameIndex,
                                                                   RTXDI_DI_SPATIAL_RESAMPLING_RANDOM_SEED);
            RTXDI_DISpatialResamplingParameters spatial = constants.spatialResampling;
            if (kDiSpatialBiasSpec == 0u)
            {
                spatial.biasCorrectionMode = RTXDI_BIAS_CORRECTION_OFF;
            }
            else if (kDiSpatialBiasSpec == 1u)
            {
                spatial.biasCorrectionMode = RTXDI_BIAS_CORRECTION_BASIC;
            }
            else if (kDiSpatialBiasSpec == 2u)
            {
                spatial.biasCorrectionMode = RTXDI_BIAS_CORRECTION_PAIRWISE;
            }
            else if (kDiSpatialBiasSpec == 3u)
            {
                spatial.biasCorrectionMode = RTXDI_BIAS_CORRECTION_RAY_TRACED;
            }
            reservoir = RTXDI_DISpatialResampling(pixel, surface, reservoir, rng, constants.runtime,
                                                  constants.reservoirBuffer,
                                                  constants.bufferIndices.spatialResamplingInputBufferIndex,
                                                  spatial, selectedSample);
        }
    }

    float3 radiance = float3(0.0, 0.0, 0.0);
    const bool isLitSurface = RAB_IsSurfaceValid(surface) && surface.isLit;
    const float3 spawnOrigin = isLitSurface ? rasterRayOrigin(surface) : float3(0.0, 0.0, 0.0);
    if (RTXDI_IsValidDIReservoir(reservoir))
    {
        // reuse selectedSample when spatial resampling populated it (neighbor win or pairwise MIS)
        RAB_LightSample sample = selectedSample;
        if (!(sample.distance > 0.0))
        {
            const RAB_LightInfo lightInfo = RAB_LoadLightInfo(RTXDI_GetDIReservoirLightIndex(reservoir), false);
            const float2 lightUv = RTXDI_GetDIReservoirSampleUV(reservoir);
            sample = RAB_SamplePolymorphicLight(lightInfo, surface, lightUv);
        }
        const float3 shade = shadeLightSample(surface, sample);
        if (any(shade > 0.0))
        {
            float3 visibility = float3(0.0, 0.0, 0.0);
            bool isReused = false;
            if (reuseFinalVisibility)
            {
                RTXDI_VisibilityReuseParameters reuse;
                reuse.maxAge = constants.shading.finalVisibilityMaxAge;
                reuse.maxDistance = constants.shading.finalVisibilityMaxDistance;
                isReused = RTXDI_GetDIReservoirVisibility(reservoir, reuse, visibility);
            }
            float3 dir;
            float tMax;
            const bool hasSegment = lightVisibilitySegment(spawnOrigin, sample, dir, tMax);
            if (!isReused)
            {
                const bool isVisible = !hasSegment || traceVisibility(gRtxdiBridge.rays, spawnOrigin, dir, 0.0, tMax);
                visibility = isVisible ? float3(1.0, 1.0, 1.0) : float3(0.0, 0.0, 0.0);
                // the visibility shortcut also drops an occluded sample here, keeping M
                RTXDI_StoreVisibilityInDIReservoir(reservoir, visibility,
                                                   constants.temporalResampling.enableVisibilityShortcut != 0);
            }
            if (any(visibility > 0.0))
            {
                const float3 transmittance =
                    hasSegment ? shadowTransmittance(root, spawnOrigin, dir, tMax) : float3(1.0, 1.0, 1.0);
                radiance = shade * visibility * (RTXDI_GetDIReservoirInvPdf(reservoir) * transmittance);
            }
        }
    }
    if (isInfiniteExact && isLitSurface)
    {
        radiance += shadeInfiniteLightsExactly(root, surface, spawnOrigin, constants.lightBuffer.infiniteLightBufferRegion);
    }
    // empty without candidates: the next frame with candidates never reads stale reservoirs
    RTXDI_StoreDIReservoir(reservoir, constants.reservoirBuffer, reservoirPosition,
                           constants.bufferIndices.shadingInputBufferIndex);
    storageTex2D<float4, kImageFormatRgba16f>(output)[pixel] = float4(radiance, 1.0);
}
