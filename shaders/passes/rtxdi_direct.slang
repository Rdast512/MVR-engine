#include "core/debug.slang"
#include "lighting/rtxdi_bridge/rtxdi_bridge.slang"

// RTXDI 3.2 direct-lighting compute passes sharing one modular RAB_* bridge:
//   - rtxdiStreamingRisMain   : single-pass initial RIS + visibility + shade (zero reservoir traffic)
//   - rtxdiInitialSampleMain  : initial candidate sampling -> reservoir buffer
//   - rtxdiTemporalMain       : temporal resampling + optional boiling filter (16x16 workgroup)
//   - rtxdiSpatialMain        : spatial resampling (Basic / Pairwise / Raytraced bias correction)
//   - rtxdiShadeMain          : final visibility (with optional reuse) + shade + output packing
//   - rtxdiReferenceMain      : unbiased reference direct lighting (exact sum when <= 32 lights)

float3 previewAces(float3 x)
{
    const float3 c = max(x, float3(0.0, 0.0, 0.0));
    return saturate((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14));
}

bool shadeWithReservoir(
    inout RTXDI_DIReservoir reservoir,
    RAB_Surface surface,
    RAB_LightSample lightSample,
    bool allowVisibilityReuse,
    out float3 diffuse,
    out float3 specular,
    out float hitDistance,
    out bool visibilityReused)
{
    diffuse = float3(0.0, 0.0, 0.0);
    specular = float3(0.0, 0.0, 0.0);
    hitDistance = 0.0;
    visibilityReused = false;

    if (!surface.valid || !RTXDI_IsValidDIReservoir(reservoir) || lightSample.solidAnglePdf <= 0.0)
    {
        return false;
    }

    const float invPdf = RTXDI_GetDIReservoirInvPdf(reservoir);
    if (invPdf <= 0.0 || !isfinite(invPdf))
    {
        return false;
    }

    bool needStore = false;
    float3 visibility = float3(1.0, 1.0, 1.0);
    if (gRtxdi.shadingParams.enableFinalVisibility != 0u)
    {
        if (allowVisibilityReuse && gRtxdi.shadingParams.reuseFinalVisibility != 0u)
        {
            RTXDI_VisibilityReuseParameters visReuse;
            visReuse.maxAge = gRtxdi.shadingParams.finalVisibilityMaxAge;
            visReuse.maxDistance = gRtxdi.shadingParams.finalVisibilityMaxDistance;
            visibilityReused = RTXDI_GetDIReservoirVisibility(reservoir, visReuse, visibility);
        }

        if (!visibilityReused)
        {
            const bool vis = RAB_GetConservativeVisibility(surface, lightSample);
            visibility = vis ? float3(1.0, 1.0, 1.0) : float3(0.0, 0.0, 0.0);
            RTXDI_StoreVisibilityInDIReservoir(
                reservoir, visibility, gRtxdi.temporalResamplingParams.enableVisibilityShortcut != 0u);
            needStore = true;
        }
    }

    const float3 weightedRadiance = lightSample.radiance * visibility * (invPdf / lightSample.solidAnglePdf);
    if (any(weightedRadiance > float3(0.0, 0.0, 0.0)))
    {
        float3 brdfDiff;
        float3 brdfSpec;
        rabEvaluateDirectBrdf(surface, lightSample.direction, brdfDiff, brdfSpec);
        diffuse = brdfDiff * weightedRadiance;
        specular = brdfSpec * weightedRadiance;
        hitDistance = lightSample.distance;
    }

    return needStore;
}

void writeDirectOutputs(
    uint2 pix,
    RAB_Surface surface,
    float3 diffuse,
    float3 specular,
    float hitDistance,
    bool visibilityReused,
    uint totalRays)
{
    const float3 safeDiff = all(isfinite(diffuse)) ? max(diffuse, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
    const float3 safeSpec = all(isfinite(specular)) ? max(specular, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
    const float3 direct = safeDiff + safeSpec;
    const float3 emissive = (gTargets.emissiveSampled != kNoneIndex)
                                ? tex2D(gTargets.emissiveSampled).Load(int3(int2(pix), 0)).rgb
                                : float3(0.0, 0.0, 0.0);

    // Linear HDR noisyColor (direct + emissive for lit surfaces, emissive for unlit, black for background)
    float3 noisyHdr = float3(0.0, 0.0, 0.0);
    if (surface.valid)
    {
        noisyHdr = direct + emissive;
    }
    else
    {
        const uint4 surfWord = tex2DUint4(gTargets.surfaceSampled).Load(int3(int2(pix), 0));
        if ((unpackSurfaceFlags(surfWord.w) & kSurfaceFlagUnlit) != 0u)
        {
            noisyHdr = emissive;
        }
    }

    if (gRtxdi.directRadianceStorage != kNoneIndex)
    {
        rwTex2DFloat4(gRtxdi.directRadianceStorage)[pix] = float4(noisyHdr, hitDistance);
    }

    if (gRtxdi.outputMode == kRtxdiOutputDemodulatedNrd)
    {
        const float3 diffFactor = max(surface.material.diffuseAlbedo, float3(0.03, 0.03, 0.03));
        const float3 specGuide = (gTargets.specAlbedoSampled != kNoneIndex)
                                     ? tex2D(gTargets.specAlbedoSampled).Load(int3(int2(pix), 0)).rgb
                                     : float3(0.03, 0.03, 0.03);
        const float3 specFactor = max(specGuide, float3(0.03, 0.03, 0.03));
        const float expScale = gRtxdi.demodExposure;
        const float clampedHit = surface.valid ? max(hitDistance, 0.001) : 0.0;

        if (gRtxdi.diffuseHitDistStorage != kNoneIndex)
        {
            rwTex2DFloat4(gRtxdi.diffuseHitDistStorage)[pix] = float4((safeDiff / diffFactor) * expScale, clampedHit);
        }
        if (gRtxdi.specularHitDistStorage != kNoneIndex)
        {
            rwTex2DFloat4(gRtxdi.specularHitDistStorage)[pix] = float4((safeSpec / specFactor) * expScale, clampedHit);
        }
        if ((gRtxdi.flags & kRtxdiFlagWriteConfidence) != 0u && gRtxdi.luminanceStorage != kNoneIndex)
        {
            const float2 lum = visibilityReused
                                   ? float2(0.0, 0.0)
                                   : float2(brdfLuminance(safeDiff), brdfLuminance(safeSpec)) * expScale;
            rwTex2DFloat2(gRtxdi.luminanceStorage)[pix] = lum;
        }
    }

    if ((gRtxdi.flags & kRtxdiFlagWriteResolvedColor) != 0u && gTargets.resolvedColorStorage != kNoneIndex)
    {
        const uint mode = debugMode(gRoot);
        float3 outColor = float3(0.0, 0.0, 0.0);

        if (mode == kDebugViewRtDirect)
        {
            outColor = debugApplyChannel(float4(direct * debugScale(gRoot), 1.0), debugChannel(gRoot));
        }
        else if (mode == kDebugViewRtRayHeatmap)
        {
            outColor = debugHeatmap(float(totalRays) * 0.125 * debugScale(gRoot));
        }
        else
        {
            outColor = surface.valid ? previewAces(noisyHdr * gRtxdi.previewExposure) : noisyHdr;
        }

        rwTex2DFloat4(gTargets.resolvedColorStorage)[pix] = float4(outColor, 1.0);
    }
}

// -----------------------------------------------------------------------------
// 1. Streaming RIS (single-pass initial sampling + visibility + shade, 0 reservoir traffic)
// -----------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void rtxdiStreamingRisMain(uint3 tid : SV_DispatchThreadID)
{
    rabInitThreadState();
    const uint2 pix = tid.xy;
    if (pix.x >= gTargets.renderWidth || pix.y >= gTargets.renderHeight)
    {
        return;
    }

    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pix), false);
    float3 diffuse = float3(0.0, 0.0, 0.0);
    float3 specular = float3(0.0, 0.0, 0.0);
    float hitDistance = 0.0;
    bool visReused = false;

    if (surface.valid && gRtxdi.currTotalLightCount > 0u)
    {
        RTXDI_RandomSamplerState rng =
            RTXDI_InitRandomSampler(pix, gRtxdi.runtimeParams.frameIndex, RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);
        RTXDI_RandomSamplerState tileRng =
            RTXDI_InitRandomSampler(pix / RTXDI_TILE_SIZE_IN_PIXELS, gRtxdi.runtimeParams.frameIndex,
                                    RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);

        RAB_LightSample lightSample;
        RTXDI_DIReservoir reservoir = RTXDI_SampleLightsForSurface(
            rng, tileRng, surface, gRtxdi.initialSamplingParams, gRtxdi.lightBufferParams,
            gRtxdi.localLightRisSegment, gRtxdi.envLightRisSegment, makeRegirParametersView(gRtxdi.regirParams),
            lightSample);

        (void)shadeWithReservoir(reservoir, surface, lightSample, false, diffuse, specular, hitDistance, visReused);
    }

    if ((gRtxdi.flags & kRtxdiFlagWriteRayCount) != 0u && gRtxdi.rayCountStorage != kNoneIndex)
    {
        rwTex2DUint(gRtxdi.rayCountStorage)[pix] = gPixelRayCount;
    }
    writeDirectOutputs(pix, surface, diffuse, specular, hitDistance, false, gPixelRayCount);
}

// -----------------------------------------------------------------------------
// 2. ReSTIR DI: Initial Sampling -> Reservoir Buffer
// -----------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void rtxdiInitialSampleMain(uint3 tid : SV_DispatchThreadID)
{
    rabInitThreadState();
    rabInitBufferViews();
    const uint2 pix = tid.xy;
    if (pix.x >= gTargets.renderWidth || pix.y >= gTargets.renderHeight)
    {
        return;
    }

    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pix), false);
    RTXDI_DIReservoir reservoir = RTXDI_EmptyDIReservoir();

    if (surface.valid && gRtxdi.currTotalLightCount > 0u)
    {
        RTXDI_RandomSamplerState rng =
            RTXDI_InitRandomSampler(pix, gRtxdi.runtimeParams.frameIndex, RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);
        RTXDI_RandomSamplerState tileRng =
            RTXDI_InitRandomSampler(pix / RTXDI_TILE_SIZE_IN_PIXELS, gRtxdi.runtimeParams.frameIndex,
                                    RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);

        RAB_LightSample lightSample;
        reservoir = RTXDI_SampleLightsForSurface(
            rng, tileRng, surface, gRtxdi.initialSamplingParams, gRtxdi.lightBufferParams,
            gRtxdi.localLightRisSegment, gRtxdi.envLightRisSegment, makeRegirParametersView(gRtxdi.regirParams),
            lightSample);

        if (gRtxdi.initialSamplingParams.enableInitialVisibility != 0u && RTXDI_IsValidDIReservoir(reservoir))
        {
            if (!RAB_GetConservativeVisibility(surface, lightSample))
            {
                RTXDI_StoreVisibilityInDIReservoir(reservoir, float3(0.0, 0.0, 0.0), true);
            }
        }
    }

    const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, gRtxdi.runtimeParams.activeCheckerboardField);
    RTXDI_StoreDIReservoir(reservoir, gRtxdi.reservoirBufferParams, resPos,
                           gRtxdi.bufferIndices.initialSamplingOutputBufferIndex);

    if ((gRtxdi.flags & kRtxdiFlagWriteRayCount) != 0u && gRtxdi.rayCountStorage != kNoneIndex)
    {
        rwTex2DUint(gRtxdi.rayCountStorage)[pix] = gPixelRayCount;
    }
}

// -----------------------------------------------------------------------------
// 3. ReSTIR DI: Temporal Resampling + Optional Boiling Filter (16x16 uniform barrier)
// -----------------------------------------------------------------------------
[shader("compute")]
[numthreads(16, 16, 1)]
void rtxdiTemporalMain(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
{
    rabInitThreadState();
    rabInitBufferViews();
    const uint2 pix = tid.xy;
    const bool inBounds = (pix.x < gTargets.renderWidth && pix.y < gTargets.renderHeight);

    RTXDI_DIReservoir reservoir = RTXDI_EmptyDIReservoir();
    int2 temporalSamplePixel = int2(-1, -1);

    if (inBounds)
    {
        const RAB_Surface surface = RAB_GetGBufferSurface(int2(pix), false);
        if (surface.valid && gRtxdi.currTotalLightCount > 0u)
        {
            RTXDI_RandomSamplerState rng =
                RTXDI_InitRandomSampler(pix, gRtxdi.runtimeParams.frameIndex, RTXDI_DI_TEMPORAL_RESAMPLING_RANDOM_SEED);
            const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, gRtxdi.runtimeParams.activeCheckerboardField);
            const RTXDI_DIReservoir initialRes =
                RTXDI_LoadDIReservoir(gRtxdi.reservoirBufferParams, resPos,
                                      gRtxdi.bufferIndices.initialSamplingOutputBufferIndex);

            // Motion texture stores (prevPx - currPx, prevViewDepth - viewDepth, valid) matching RTXDI's sign
            const float3 motion = tex2D(gTargets.motionSampled).Load(int3(int2(pix), 0)).xyz;
            RAB_LightSample selectedSample = RAB_EmptyLightSample();
            reservoir = RTXDI_DITemporalResampling(
                pix, surface, initialRes, rng, gRtxdi.runtimeParams, gRtxdi.reservoirBufferParams, motion,
                gRtxdi.bufferIndices.temporalResamplingInputBufferIndex, gRtxdi.temporalResamplingParams,
                temporalSamplePixel, selectedSample);
        }
    }

    // Uniform workgroup control flow for GroupMemoryBarrierWithGroupSync inside RTXDI_BoilingFilter
    if (gRtxdi.boilingFilterParams.enableBoilingFilter != 0u)
    {
        RTXDI_BoilingFilter(gtid.xy, gRtxdi.boilingFilterParams.boilingFilterStrength, reservoir);
    }

    if (inBounds)
    {
        const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, gRtxdi.runtimeParams.activeCheckerboardField);
        RTXDI_StoreDIReservoir(reservoir, gRtxdi.reservoirBufferParams, resPos,
                               gRtxdi.bufferIndices.temporalResamplingOutputBufferIndex);

        if ((gRtxdi.flags & kRtxdiFlagWriteConfidence) != 0u && gRtxdi.temporalSamplePosStorage != kNoneIndex)
        {
            rwTex2DInt2(gRtxdi.temporalSamplePosStorage)[pix] = temporalSamplePixel;
        }
        if ((gRtxdi.flags & kRtxdiFlagWriteRayCount) != 0u && gRtxdi.rayCountStorage != kNoneIndex && gPixelRayCount > 0u)
        {
            rwTex2DUint(gRtxdi.rayCountStorage)[pix] += gPixelRayCount;
        }
    }
}

// -----------------------------------------------------------------------------
// 4. ReSTIR DI: Spatial Resampling (Basic / Pairwise / Raytraced)
// -----------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void rtxdiSpatialMain(uint3 tid : SV_DispatchThreadID)
{
    rabInitThreadState();
    rabInitBufferViews();
    const uint2 pix = tid.xy;
    if (pix.x >= gTargets.renderWidth || pix.y >= gTargets.renderHeight)
    {
        return;
    }

    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pix), false);
    RTXDI_DIReservoir reservoir = RTXDI_EmptyDIReservoir();
    const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, gRtxdi.runtimeParams.activeCheckerboardField);

    if (surface.valid && gRtxdi.currTotalLightCount > 0u)
    {
        RTXDI_RandomSamplerState rng =
            RTXDI_InitRandomSampler(pix, gRtxdi.runtimeParams.frameIndex, RTXDI_DI_SPATIAL_RESAMPLING_RANDOM_SEED);
        const RTXDI_DIReservoir centerRes =
            RTXDI_LoadDIReservoir(gRtxdi.reservoirBufferParams, resPos,
                                  gRtxdi.bufferIndices.spatialResamplingInputBufferIndex);

        RAB_LightSample selectedSample = RAB_EmptyLightSample();
        reservoir = RTXDI_DISpatialResampling(
            pix, surface, centerRes, rng, gRtxdi.runtimeParams, gRtxdi.reservoirBufferParams,
            gRtxdi.bufferIndices.spatialResamplingInputBufferIndex, gRtxdi.spatialResamplingParams, selectedSample);
    }

    RTXDI_StoreDIReservoir(reservoir, gRtxdi.reservoirBufferParams, resPos,
                           gRtxdi.bufferIndices.spatialResamplingOutputBufferIndex);

    if ((gRtxdi.flags & kRtxdiFlagWriteRayCount) != 0u && gRtxdi.rayCountStorage != kNoneIndex && gPixelRayCount > 0u)
    {
        rwTex2DUint(gRtxdi.rayCountStorage)[pix] += gPixelRayCount;
    }
}

// -----------------------------------------------------------------------------
// 5. ReSTIR DI: Final Visibility & Shading
// -----------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void rtxdiShadeMain(uint3 tid : SV_DispatchThreadID)
{
    rabInitThreadState();
    rabInitBufferViews();
    const uint2 pix = tid.xy;
    if (pix.x >= gTargets.renderWidth || pix.y >= gTargets.renderHeight)
    {
        return;
    }

    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pix), false);
    const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, gRtxdi.runtimeParams.activeCheckerboardField);
    RTXDI_DIReservoir reservoir =
        RTXDI_LoadDIReservoir(gRtxdi.reservoirBufferParams, resPos, gRtxdi.bufferIndices.shadingInputBufferIndex);

    float3 diffuse = float3(0.0, 0.0, 0.0);
    float3 specular = float3(0.0, 0.0, 0.0);
    float hitDistance = 0.0;
    bool visReused = false;

    if (surface.valid && RTXDI_IsValidDIReservoir(reservoir) && gRtxdi.currTotalLightCount > 0u)
    {
        const RAB_LightInfo lightInfo = RAB_LoadLightInfo(RTXDI_GetDIReservoirLightIndex(reservoir), false);
        const RAB_LightSample lightSample =
            RAB_SamplePolymorphicLight(lightInfo, surface, RTXDI_GetDIReservoirSampleUV(reservoir));

        const bool needStore = shadeWithReservoir(
            reservoir, surface, lightSample, true, diffuse, specular, hitDistance, visReused);
        if (needStore)
        {
            RTXDI_StoreDIReservoir(reservoir, gRtxdi.reservoirBufferParams, resPos,
                                   gRtxdi.bufferIndices.shadingInputBufferIndex);
        }
    }

    uint totalRays = gPixelRayCount;
    if ((gRtxdi.flags & kRtxdiFlagWriteRayCount) != 0u && gRtxdi.rayCountStorage != kNoneIndex)
    {
        totalRays += rwTex2DUint(gRtxdi.rayCountStorage)[pix];
        rwTex2DUint(gRtxdi.rayCountStorage)[pix] = totalRays;
    }
    writeDirectOutputs(pix, surface, diffuse, specular, hitDistance, visReused, totalRays);
}

// -----------------------------------------------------------------------------
// 6. Unbiased Reference Direct Lighting (exact punctual sum for <= 32 lights)
// -----------------------------------------------------------------------------
[shader("compute")]
[numthreads(8, 8, 1)]
void rtxdiReferenceMain(uint3 tid : SV_DispatchThreadID)
{
    rabInitThreadState();
    const uint2 pix = tid.xy;
    if (pix.x >= gTargets.renderWidth || pix.y >= gTargets.renderHeight)
    {
        return;
    }

    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pix), false);
    float3 diffuse = float3(0.0, 0.0, 0.0);
    float3 specular = float3(0.0, 0.0, 0.0);
    float hitDistance = 0.0;

    if (surface.valid && gRtxdi.currTotalLightCount > 0u)
    {
        RTXDI_RandomSamplerState rng =
            RTXDI_InitRandomSampler(pix, gRtxdi.runtimeParams.frameIndex, RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);

        if (gRtxdi.currTotalLightCount <= 32u)
        {
            // Exact noise-free ground truth for all punctual lights (soft directional cone still sampled per frame)
            float maxContrib = 0.0;
            for (uint i = 0u; i < gRtxdi.currTotalLightCount; ++i)
            {
                const float2 uv = float2(RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng));
                const RAB_LightInfo lightInfo = RAB_LoadLightInfo(i, false);
                const RAB_LightSample lightSample = RAB_SamplePolymorphicLight(lightInfo, surface, uv);
                if (lightSample.solidAnglePdf <= 0.0)
                {
                    continue;
                }

                float3 brdfDiff;
                float3 brdfSpec;
                rabEvaluateDirectBrdf(surface, lightSample.direction, brdfDiff, brdfSpec);
                const float3 weightedLe = lightSample.radiance / lightSample.solidAnglePdf;
                const float3 d = brdfDiff * weightedLe;
                const float3 s = brdfSpec * weightedLe;
                if (!any((d + s) > float3(0.0, 0.0, 0.0)))
                {
                    continue;
                }

                if (RAB_GetConservativeVisibility(surface, lightSample))
                {
                    diffuse += d;
                    specular += s;
                    const float lum = brdfLuminance(d + s);
                    if (lum > maxContrib)
                    {
                        maxContrib = lum;
                        hitDistance = lightSample.distance;
                    }
                }
            }
        }
        else
        {
            // Large light counts: unbiased single-pass Streaming RIS (no biased temporal/spatial reuse)
            RTXDI_RandomSamplerState tileRng =
                RTXDI_InitRandomSampler(pix / RTXDI_TILE_SIZE_IN_PIXELS, gRtxdi.runtimeParams.frameIndex,
                                        RTXDI_DI_GENERATE_INITIAL_SAMPLES_RANDOM_SEED);
            RAB_LightSample lightSample;
            RTXDI_DIReservoir reservoir = RTXDI_SampleLightsForSurface(
                rng, tileRng, surface, gRtxdi.initialSamplingParams, gRtxdi.lightBufferParams,
                gRtxdi.localLightRisSegment, gRtxdi.envLightRisSegment, makeRegirParametersView(gRtxdi.regirParams),
                lightSample);
            bool visReused = false;
            (void)shadeWithReservoir(reservoir, surface, lightSample, false, diffuse, specular, hitDistance, visReused);
        }
    }

    if ((gRtxdi.flags & kRtxdiFlagWriteRayCount) != 0u && gRtxdi.rayCountStorage != kNoneIndex)
    {
        rwTex2DUint(gRtxdi.rayCountStorage)[pix] = gPixelRayCount;
    }
    writeDirectOutputs(pix, surface, diffuse, specular, hitDistance, false, gPixelRayCount);
}
