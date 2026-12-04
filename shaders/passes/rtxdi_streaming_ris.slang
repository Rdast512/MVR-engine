import types;
import core.binding;
import core.blue_noise;
import core.frame;
import lighting.glass;

static const uint kRtxdiTile = 8; // matches src/render/vk_renderer.cpp

#define ENGINE_HOIST_RIS_BRDF true
#include "lighting/rtxdi_bridge.slang"
#include "lighting/rtxdi_shading.slang"
#include "Rtxdi/DI/InitialSampling.hlsli"
#include "lighting/nee_at_sampling.slang"
#include "Rtxdi/Utils/RandomSamplerPerPassSeeds.hlsli"

// Fused single-pass Streaming RIS direct lighting (spec/m8/m8_3_pipeline_toggles.md §3.2, M8.1 PERF-C1, modeled on
// reference/RTXPT-main/Rtxpt/Shaders/IntroSample/RTXDIStreamingRISLightingPass.hlsl): draws candidates with the user's
// RtxdiContext::Settings (decoupled from Reference overrides), evaluates the winning sample directly in registers with
// one final visibility ray and glass transmittance, adds exact directional lights when enabled, and writes
// directRadiance with zero DI reservoir traffic.

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

// Specialization constants (src/render/vk_shader_objects.cpp); defaults preserve dynamic runtime behavior
[vk::constant_id(8)] const uint kDiSamplingModeSpec = 3u;   // 0 = Uniform, 1 = PowerRis, 2 = RegirRis, 3 = Dynamic
[vk::constant_id(9)] const bool kDiBrdfSamplesSpec = true;
[vk::constant_id(10)] const uint kDiInfiniteExactSpec = 2u; // 0 = false, 1 = true, 2 = Dynamic

[shader("compute")]
[numthreads(kRtxdiTile, kRtxdiTile, 1)]
void rtxdiStreamingRisMain(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    rtxdiBridgeInit(root);
    const uint2 numGroups = (gRtxdiBridge.renderSize + kRtxdiTile - 1u) / kRtxdiTile;
    const uint2 pixel = swizzleTile2D(groupId.xy, numGroups, threadId.xy, kRtxdiTile);
    const GpuTargets targets = loadTargets(root);
    // RenderTargets::kDirectRadianceFormat
    const uint output = targets.directRadianceStorage;
    if (gRtxdiBridge.lightCount == 0)
    {
        if (all(pixel < gRtxdiBridge.renderSize))
        {
            storageTex2D<float4, kImageFormatRgba16f>(output)[pixel] = float4(0.0, 0.0, 0.0, 1.0);
            if (targets.directSpecularStorage != kNoneIndex)
            {
                storageTex2D<float4, kImageFormatRgba16f>(targets.directSpecularStorage)[pixel] =
                    float4(0.0, 0.0, 0.0, 1.0);
            }
        }
        return;
    }
    if (any(pixel >= gRtxdiBridge.renderSize))
    {
        return;
    }
    const GpuRtxdiConstants constants = loadRtxdiConstants(root);
    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pixel), false);
    const bool isInfiniteExact =
        kDiInfiniteExactSpec == 2u ? ((constants.diFlags & kDiFlagExactInfiniteLights) != 0) : (kDiInfiniteExactSpec == 1u);

    float3 directDiffuse = float3(0.0, 0.0, 0.0);
    float3 directSpecular = float3(0.0, 0.0, 0.0);
    if (RAB_IsSurfaceValid(surface) && surface.isLit)
    {
        const float3 spawnOrigin = rasterRayOrigin(surface);
        // Hoist per-surface BRDF view and dominant-light lookup once across RIS, winning shade, dominant & infinite
        beginRisBrdf(surface);
        if (hasRisLightCandidates(constants, isInfiniteExact))
        {
            const uint frameIndex = constants.runtime.frameIndex;
            RTXDI_RandomSamplerState rng =
                RTXDI_InitRandomSampler(pixel, frameIndex, RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);
            RTXDI_RandomSamplerState coherentRng =
                initCoherentRandomSampler(constants, pixel, frameIndex, RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);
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
            // Streaming RIS traces its single final visibility ray below instead of an initial candidate shadow ray
            sampling.enableInitialVisibility = 0;
            // without emissive triangles or an environment light no BRDF ray can hit a light
            // M9.3: when kGameFlagRegirBiasFix is set, RAB_EvaluateLocalLightSourcePdf computes the true ReGIR cell
            // source PDF (C-F1-4) so BRDF candidates stay active and unbiased under ReGIR_RIS.
            if (!kDiBrdfSamplesSpec ||
                (gRtxdiBridge.triangleLights.lightCount == 0 &&
                 constants.lightBuffer.environmentLightParams.lightPresent == 0))
            {
                sampling.numBrdfSamples = 0;
            }
            if (isInfiniteExact)
            {
                sampling.numInfiniteLightSamples = 0;
            }
            const bool localOnly = sampling.numBrdfSamples == 0u && sampling.numInfiniteLightSamples == 0u &&
                                   sampling.numEnvironmentSamples == 0u;
            const bool mixedEven = ((sampling.numLocalLightSamples | sampling.numBrdfSamples |
                                     sampling.numInfiniteLightSamples | sampling.numEnvironmentSamples) &
                                    1u) == 0u;
            const bool useTwoStrata = kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex &&
                constants.lightBuffer.localLightBufferRegion.numLights > 0u && sampling.numLocalLightSamples >= 2u &&
                (localOnly || (mixedEven && (sampling.numBrdfSamples == 0u || sampling.numBrdfSamples >= 2u) &&
                               (sampling.numInfiniteLightSamples == 0u || sampling.numInfiniteLightSamples >= 2u)));
            const uint strataCount = useTwoStrata ? 2u : 1u;
            const RTXDI_DIInitialSamplingParameters baseSampling = sampling;
            for (uint stratum = 0u; stratum < strataCount; ++stratum)
            {
                RTXDI_DIInitialSamplingParameters stratumSampling = baseSampling;
                float strataScale = 1.0;
                if (useTwoStrata)
                {
                    if (localOnly)
                    {
                        stratumSampling.numLocalLightSamples = (stratum == 0u)
                            ? ((baseSampling.numLocalLightSamples + 1u) / 2u)
                            : (baseSampling.numLocalLightSamples / 2u);
                        strataScale = float(stratumSampling.numLocalLightSamples) /
                                      float(baseSampling.numLocalLightSamples);
                    }
                    else
                    {
                        stratumSampling.numLocalLightSamples /= 2u;
                        stratumSampling.numBrdfSamples /= 2u;
                        stratumSampling.numInfiniteLightSamples /= 2u;
                        stratumSampling.numEnvironmentSamples /= 2u;
                        strataScale = 0.5;
                    }
                }
                RTXDI_RandomSamplerState stratumRng = stratum == 0u
                    ? rng
                    : RTXDI_InitRandomSampler(pixel, frameIndex, RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED + 17u);
                RTXDI_RandomSamplerState stratumCoherentRng = stratum == 0u
                    ? coherentRng
                    : initCoherentRandomSampler(constants, pixel, frameIndex,
                                                RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED + 17u);
                const float4 stbnShift = (kGameStbnSpec && gRtxdiBridge.stbnTexture != kNoneIndex)
                    ? sampleStbn4(gRtxdiBridge.stbnTexture, pixel, frameIndex, 7u + stratum)
                    : float4(-1.0, 0.0, 0.0, 0.0);
                // Reset and capture exact jittered ReGIR cell per stratum before RTXDI advances stratumCoherentRng
                captureRegirActiveCell(constants, stratumCoherentRng, surface, stratumSampling.localLightSamplingMode,
                                       stratumSampling.numLocalLightSamples);
                RAB_LightSample lightSample = RAB_EmptyLightSample();
                const RTXDI_DIReservoir reservoir =
                    (kGameNeeAtSpec && root.neeAtCells != 0 && constants.lightBuffer.localLightBufferRegion.numLights > 0u)
                        ? sampleLightsWithNeeAt(stratumRng, stratumCoherentRng, surface, stratumSampling,
                                                constants.lightBuffer, constants.localLightRisBuffer,
                                                constants.environmentLightRisBuffer, lightSample, stbnShift)
                        : RTXDI_SampleLightsForSurface(stratumRng, stratumCoherentRng, surface, stratumSampling,
                                                       constants.lightBuffer, constants.localLightRisBuffer,
                                                       constants.environmentLightRisBuffer, regirParameters(),
                                                       lightSample);
                if (RTXDI_IsValidDIReservoir(reservoir))
                {
                    const float invPdf = RTXDI_GetDIReservoirInvPdf(reservoir);
                    if (invPdf > 0.0)
                    {
                        float3 shadeDiff;
                        float3 shadeSpec;
                        shadeLightSamplePreparedSplit(surface, gRtxdiBridge.risBrdf, lightSample, shadeDiff, shadeSpec);
                        if (any((shadeDiff + shadeSpec) > 0.0))
                        {
                            float3 transmittance;
                            const bool isVisible =
                                traceDirectLightVisibility(root, spawnOrigin, lightSample, transmittance);
                            float3 stratumRadiance = float3(0.0, 0.0, 0.0);
                            if (isVisible)
                            {
                                const float3 scale = invPdf * transmittance;
                                const float3 stratumDiff = shadeDiff * scale;
                                const float3 stratumSpec = shadeSpec * scale;
                                stratumRadiance = stratumDiff + stratumSpec;
                                directDiffuse += stratumDiff * strataScale;
                                directSpecular += stratumSpec * strataScale;
                            }
                            if (kGameNeeAtSpec && lightSample.lightIndex < gRtxdiBridge.localLightCount)
                            {
                                recordNeeAtFeedback(root, surface.position, pixel, frameIndex, lightSample.lightIndex,
                                                    isVisible, isVisible ? luminance(stratumRadiance) : 0.0);
                            }
                        }
                    }
                }
            }
        }
        if (kGameDominantLightsSpec && gRtxdiBridge.dominantLightCount > 0u)
        {
            float3 domDiff;
            float3 domSpec;
            shadeDominantLightsDeterministicallySplit(root, surface, spawnOrigin, pixel,
                                                      constants.runtime.frameIndex, domDiff, domSpec);
            directDiffuse += domDiff;
            directSpecular += domSpec;
        }
        if (isInfiniteExact)
        {
            float3 infDiff;
            float3 infSpec;
            shadeInfiniteLightsExactlySplit(root, surface, spawnOrigin,
                                            constants.lightBuffer.infiniteLightBufferRegion, pixel,
                                            constants.runtime.frameIndex, infDiff, infSpec);
            directDiffuse += infDiff;
            directSpecular += infSpec;
        }
    }
    if (targets.directSpecularStorage != kNoneIndex)
    {
        storageTex2D<float4, kImageFormatRgba16f>(output)[pixel] = float4(directDiffuse, 1.0);
        storageTex2D<float4, kImageFormatRgba16f>(targets.directSpecularStorage)[pixel] = float4(directSpecular, 1.0);
    }
    else
    {
        storageTex2D<float4, kImageFormatRgba16f>(output)[pixel] = float4(directDiffuse + directSpecular, 1.0);
    }
}
