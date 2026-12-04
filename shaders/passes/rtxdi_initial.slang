import types;
import core.binding;
import core.blue_noise;
import core.frame;

#define ENGINE_HOIST_RIS_BRDF true
#include "lighting/rtxdi_bridge.slang"
#include "Rtxdi/DI/InitialSampling.hlsli"
#include "lighting/nee_at_sampling.slang"
#include "Rtxdi/DI/ReservoirStorage.hlsli"
#include "Rtxdi/Utils/RandomSamplerPerPassSeeds.hlsli"

// ReSTIR DI initial sampling (PBR plan F3): RIS over local, infinite and BRDF light candidates for this frame's
// surface, one visibility ray on the chosen sample, then the reservoir rtxdi_shade reads at the same pixel. Local
// candidates come from the presampled tiles of the configured mode (spec/m7/f1_light_presampling.md)

static const uint kRtxdiTile = 8; // matches src/render/vk_renderer.cpp

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

[vk::constant_id(8)] const uint kDiSamplingModeSpec = 3u;   // 0 = Uniform, 1 = PowerRis, 2 = RegirRis, 3 = Dynamic
[vk::constant_id(9)] const bool kDiBrdfSamplesSpec = true;
[vk::constant_id(10)] const uint kDiInfiniteExactSpec = 2u; // 0 = false, 1 = true, 2 = Dynamic
[vk::constant_id(22)] const bool kGameStbnSpec = false;
[vk::constant_id(23)] const bool kGameDiDecorrelationSpec = false;

// 4th DI reservoir slot (after rtxdi::c_NumReSTIRDIReservoirBuffers == 3) preserving fresh initial samples
// for unbiased stagnancy decorrelation in rtxdi_shade.slang (M9.1)
static const uint kDiInitialCopyBufferIndex = 3u;

[shader("compute")]
[numthreads(kRtxdiTile, kRtxdiTile, 1)]
void rtxdiInitialMain(uint3 id : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    rtxdiBridgeInit(root);
    const uint2 pixel = id.xy;
    if (any(pixel >= gRtxdiBridge.renderSize))
    {
        return;
    }
    const GpuRtxdiConstants constants = loadRtxdiConstants(root);
    const uint frameIndex = constants.runtime.frameIndex;
    RTXDI_RandomSamplerState rng =
        RTXDI_InitRandomSampler(pixel, frameIndex, RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);
    // its RIS tile (Power_RIS) and its ReGIR cell jitter, shared by a 16x16 tile unless kDiFlagPerPixelLightTiles
    RTXDI_RandomSamplerState coherentRng =
        initCoherentRandomSampler(constants, pixel, frameIndex, RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);

    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pixel), false);
    RTXDI_DIReservoir reservoir = RTXDI_EmptyDIReservoir();
    // skip DI candidate sampling on unlit surfaces
    if (RAB_IsSurfaceValid(surface) && surface.isLit)
    {
        RTXDI_DIInitialSamplingParameters sampling = constants.initialSampling;
        if (kDiSamplingModeSpec == 0u)
        {
            sampling.localLightSamplingMode = ReSTIRDI_LocalLightSamplingMode_UNIFORM;
        }
        else if (kDiSamplingModeSpec == 1u)
        {
            sampling.localLightSamplingMode = ReSTIRDI_LocalLightSamplingMode_POWER_RIS;
        }
        else if (kDiSamplingModeSpec == 2u)
        {
            sampling.localLightSamplingMode = ReSTIRDI_LocalLightSamplingMode_REGIR_RIS;
        }
        // without emissive triangles or an environment light no BRDF ray can hit a light
        // M9.3: when kGameFlagRegirBiasFix is set, RAB_EvaluateLocalLightSourcePdf computes the true ReGIR cell source
        // PDF (C-F1-4) so BRDF candidates stay active and unbiased under ReGIR_RIS.
        if (!kDiBrdfSamplesSpec ||
            (gRtxdiBridge.triangleLights.lightCount == 0 &&
             constants.lightBuffer.environmentLightParams.lightPresent == 0))
        {
            sampling.numBrdfSamples = 0;
        }
        const bool isInfiniteExact =
            kDiInfiniteExactSpec == 2u ? ((constants.diFlags & kDiFlagExactInfiniteLights) != 0) : (kDiInfiniteExactSpec == 1u);
        if (isInfiniteExact)
        {
            sampling.numInfiniteLightSamples = 0;
        }
        RAB_LightSample lightSample;
        beginRisBrdf(surface);
        // Capture exact jittered ReGIR cell before RTXDI_SampleLightsForSurface advances coherentRng
        captureRegirActiveCell(constants, coherentRng, surface, sampling.localLightSamplingMode,
                               sampling.numLocalLightSamples);
        const float4 stbnShift = (kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex)
            ? sampleStbn4(gRtxdiBridge.stbnTexture, pixel, frameIndex, 7u)
            : float4(-1.0, 0.0, 0.0, 0.0);
        // RTXDI_SampleLightsForSurface already traces initial visibility when enableInitialVisibility is set
        reservoir =
            (kGameNeeAtSpec && root.neeAtCells != 0 && constants.lightBuffer.localLightBufferRegion.numLights > 0u)
                ? sampleLightsWithNeeAt(rng, coherentRng, surface, sampling, constants.lightBuffer,
                                        constants.localLightRisBuffer, constants.environmentLightRisBuffer,
                                        lightSample, stbnShift)
                : RTXDI_SampleLightsForSurface(rng, coherentRng, surface, sampling, constants.lightBuffer,
                                               constants.localLightRisBuffer, constants.environmentLightRisBuffer,
                                               regirParameters(), lightSample);
    }
    const uint2 reservoirPos = RTXDI_PixelPosToReservoirPos(pixel, constants.runtime.activeCheckerboardField);
    // empty pixels too: rtxdi_shade loads every pixel's reservoir
    RTXDI_StoreDIReservoir(reservoir, constants.reservoirBuffer, reservoirPos,
                           constants.bufferIndices.initialSamplingOutputBufferIndex);
    if (kGameDiDecorrelationSpec)
    {
        RTXDI_StoreDIReservoir(reservoir, constants.reservoirBuffer, reservoirPos, kDiInitialCopyBufferIndex);
    }
}
