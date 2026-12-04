#ifndef ENGINE_LIGHTING_NEE_AT_SAMPLING_SLANG
#define ENGINE_LIGHTING_NEE_AT_SAMPLING_SLANG

// M9F.2 NEE-AT Visibility-Guided Tail Sampling (included after Rtxdi/DI/InitialSampling.hlsli).
// Uses an exact 80% visibility-guided per-cell fixture cache + 20% global Power_RIS exploration mixture
// with matching exact mixture PDF in RAB_EvaluateLocalLightSourcePdf (100% unbiased with BRDF MIS).

static const float kNeeAtGuidedMix = 0.80;
static const float kNeeAtExploreMix = 0.20;
// M9F Phase D C3: 0 = Full, 1 = FixtureProxy (skip per-triangle CDF search on distant fixtures > 8m), 2 = CullFaint
[vk::constant_id(32)] const uint kGameEmissiveTailModeSpec = 0u;

RTXDI_DIReservoir sampleLocalLightsNeeAt(inout RTXDI_RandomSamplerState rng, inout RTXDI_RandomSamplerState coherentRng,
                                         RAB_Surface surface, RTXDI_DIInitialSamplingParameters sampleParams,
                                         RTXDI_InitialSamplingMisData misData,
                                         RTXDI_LightBufferRegion localLightBufferRegion,
                                         RTXDI_RISBufferSegmentParameters localLightRISBufferSegmentParams,
                                         out RAB_LightSample o_selectedSample,
                                         float4 stbnShift = float4(-1.0, 0.0, 0.0, 0.0))
{
    o_selectedSample = RAB_EmptyLightSample();
    if (localLightBufferRegion.numLights == 0u || sampleParams.numLocalLightSamples == 0u)
    {
        return RTXDI_EmptyDIReservoir();
    }

    const GpuFrameRoot root = gRtxdiBridge.frameRoot;
    const uint cellIdx =
        (root.neeAtCells != 0 && root.lightFixtures != 0 && gRtxdiBridge.totalLocalPower > 0.0)
            ? dominantCascadeCellForWorldPos(root, surface.position)
            : kNoneIndex;
    if (cellIdx == kNoneIndex)
    {
        return RTXDI_SampleLocalLights(rng, coherentRng, surface, sampleParams, misData,
                                       ReSTIRDI_LocalLightSamplingMode_POWER_RIS, localLightBufferRegion,
                                       localLightRISBufferSegmentParams, regirParameters(), o_selectedSample);
    }

    const GpuNeeAtCell cell = bdaPtr<GpuNeeAtCell>(root.neeAtCells)[cellIdx];
    const float totalCellWeight = cell.cdf[kNeeAtSlotsPerCell - 1u];
    if (!(totalCellWeight > 0.0))
    {
        return RTXDI_SampleLocalLights(rng, coherentRng, surface, sampleParams, misData,
                                       ReSTIRDI_LocalLightSamplingMode_POWER_RIS, localLightBufferRegion,
                                       localLightRISBufferSegmentParams, regirParameters(), o_selectedSample);
    }

    GpuLightFixture* fixtures = bdaPtr<GpuLightFixture>(root.lightFixtures);
    const float invTotalPower = 1.0 / gRtxdiBridge.totalLocalPower;
    const float invTotalCellWeight = 1.0 / totalCellWeight;

    RTXDI_LocalLightSelectionContext powerCtx =
        RTXDI_InitializeLocalLightSelectionContextRIS(coherentRng, localLightRISBufferSegmentParams);
    RTXDI_DIReservoir state = RTXDI_EmptyDIReservoir();

    const uint numSamples = sampleParams.numLocalLightSamples;
    const float invNumSamples = 1.0 / float(numSamples);

    const bool hasStbn = stbnShift.x >= 0.0;
    for (uint i = 0u; i < numSamples; ++i)
    {
        const float u0 = hasStbn ? frac(stbnShift.z + float(i) * 0.6180339887) : RTXDI_GetNextRandom(rng);
        const float uMix = (u0 + float(i)) * invNumSamples;
        uint lightIndex = RTXDI_InvalidLightIndex;
        RAB_LightInfo lightInfo = RAB_EmptyLightInfo();
        float invSourcePdf = 0.0;

        if (uMix < kNeeAtGuidedMix)
        {
            const float uSlot = clamp(uMix * (1.0 / kNeeAtGuidedMix), 0.0, 0.99999994);
            const float target = uSlot * totalCellWeight;
            uint low = 0u;
            uint high = kNeeAtSlotsPerCell - 1u;
            while (low < high)
            {
                const uint mid = (low + high) >> 1u;
                if (cell.cdf[mid] <= target)
                {
                    low = mid + 1u;
                }
                else
                {
                    high = mid;
                }
            }
            const uint fixId = cell.fixtureIds[low];
            const float curCdf = cell.cdf[low];
            const float prevCdf = low > 0u ? cell.cdf[low - 1u] : 0.0;
            const float slotWeight = curCdf - prevCdf;
            if (fixId < root.lightFixtureCount && slotWeight > 0.0)
            {
                const GpuLightFixture fix = fixtures[fixId];
                float triFlux = 0.0;
                const float3 toFix = fix.boundingSphere.xyz - surface.position;
                // M9F Phase D C3: distant multi-triangle fixtures (> 8m) skip per-triangle CDF binary search
                const bool useProxyPick =
                    kGameEmissiveTailModeSpec != 0u && fix.lightCount > 4u && dot(toFix, toFix) > 64.0;
                bool picked = false;
                if (useProxyPick)
                {
                    const uint pick = min(uint(RTXDI_GetNextRandom(rng) * float(fix.lightCount)), fix.lightCount - 1u);
                    lightIndex = fix.firstLightIndex + pick;
                    triFlux = fix.totalFlux / float(fix.lightCount);
                    picked = true;
                }
                else
                {
                    picked = sampleLightInFixture(root, fix, RTXDI_GetNextRandom(rng), lightIndex, triFlux);
                }
                if (picked)
                {
                    const float pGuided = (slotWeight * invTotalCellWeight) * (triFlux / fix.totalFlux);
                    const float pPower = triFlux * invTotalPower;
                    const float mixPdf = kNeeAtGuidedMix * pGuided + kNeeAtExploreMix * pPower;
                    if (mixPdf > 0.0)
                    {
                        invSourcePdf = 1.0 / mixPdf;
                        lightInfo = RAB_LoadLightInfo(lightIndex, false);
                    }
                }
            }
        }
        else
        {
            const float uPow = clamp((uMix - kNeeAtGuidedMix) * (1.0 / kNeeAtExploreMix), 0.0, 0.99999994);
            float invPowerPdf = 0.0;
            RTXDI_SelectNextLocalLight(powerCtx, uPow, lightInfo, lightIndex, invPowerPdf);
            if (invPowerPdf > 0.0 && lightIndex < gRtxdiBridge.localLightCount)
            {
                const float pPower = 1.0 / invPowerPdf;
                float pGuided = 0.0;
                const uint fixId = loadLightFixtureId(root, lightIndex);
                if (fixId < root.lightFixtureCount)
                {
                    for (uint s = 0u; s < kNeeAtSlotsPerCell; ++s)
                    {
                        if (cell.fixtureIds[s] == fixId)
                        {
                            const float slotW = cell.cdf[s] - (s > 0u ? cell.cdf[s - 1u] : 0.0);
                            const float fixFlux = fixtures[fixId].totalFlux;
                            if (slotW > 0.0 && fixFlux > 0.0)
                            {
                                const float triFlux = gRtxdiBridge.totalLocalPower * pPower;
                                pGuided = (slotW * invTotalCellWeight) * (triFlux / fixFlux);
                            }
                            break;
                        }
                    }
                }
                const float mixPdf = kNeeAtGuidedMix * pGuided + kNeeAtExploreMix * pPower;
                if (mixPdf > 0.0)
                {
                    invSourcePdf = 1.0 / mixPdf;
                }
            }
        }

        const float2 uv = hasStbn
            ? frac(stbnShift.xy + float(i) * float2(0.754877666, 0.569840291))
            : RTXDI_RandomlySelectLocalLightUV(rng);
        if (invSourcePdf > 0.0)
        {
            RTXDI_StreamLocalLightAtUVIntoReservoir(rng, misData, surface, sampleParams.brdfCutoff,
                                                    misData.localLightMisWeight, lightIndex, uv, invSourcePdf,
                                                    lightInfo, state, o_selectedSample);
        }
    }

    RTXDI_FinalizeResampling(state, 1.0, misData.numMisSamples);
    state.M = 1;
    return state;
}

RTXDI_DIReservoir sampleLightsWithNeeAt(inout RTXDI_RandomSamplerState rng, inout RTXDI_RandomSamplerState coherentRng,
                                        RAB_Surface surface, RTXDI_DIInitialSamplingParameters sampleParams,
                                        RTXDI_LightBufferParameters lightBufferParams,
                                        RTXDI_RISBufferSegmentParameters localLightRISBufferSegmentParams,
                                        RTXDI_RISBufferSegmentParameters environmentLightRISBufferSegmentParams,
                                        out RAB_LightSample o_lightSample,
                                        float4 stbnShift = float4(-1.0, 0.0, 0.0, 0.0))
{
    o_lightSample = RAB_EmptyLightSample();
    const RTXDI_InitialSamplingMisData misData = RTXDI_ComputeInitialSamplingMisData(sampleParams);

    RAB_LightSample localSample = RAB_EmptyLightSample();
    const RTXDI_DIReservoir localReservoir = sampleLocalLightsNeeAt(
        rng, coherentRng, surface, sampleParams, misData, lightBufferParams.localLightBufferRegion,
        localLightRISBufferSegmentParams, localSample, stbnShift);

    RAB_LightSample infiniteSample = RAB_EmptyLightSample();
    const RTXDI_DIReservoir infiniteReservoir = RTXDI_SampleInfiniteLights(
        rng, surface, sampleParams.numInfiniteLightSamples, lightBufferParams.infiniteLightBufferRegion, infiniteSample);

    RAB_LightSample environmentSample = RAB_EmptyLightSample();
    const RTXDI_DIReservoir environmentReservoir = RTXDI_SampleEnvironmentMap(
        rng, coherentRng, surface, sampleParams, misData, lightBufferParams.environmentLightParams,
        environmentLightRISBufferSegmentParams, environmentSample);

    RAB_LightSample brdfSample = RAB_EmptyLightSample();
    const RTXDI_DIReservoir brdfReservoir = RTXDI_SampleBrdf(
        rng, surface, sampleParams.numBrdfSamples, sampleParams.brdfCutoff, sampleParams.brdfRayMinT, misData,
        coherentRng, lightBufferParams, brdfSample);

    RTXDI_DIReservoir state = RTXDI_EmptyDIReservoir();
    RTXDI_CombineDIReservoirs(state, localReservoir, 0.5, localReservoir.targetPdf);
    const bool selectInfinite =
        RTXDI_CombineDIReservoirs(state, infiniteReservoir, RTXDI_GetNextRandom(rng), infiniteReservoir.targetPdf);
    const bool selectEnvironment = RTXDI_CombineDIReservoirs(
        state, environmentReservoir, RTXDI_GetNextRandom(rng), environmentReservoir.targetPdf);
    const bool selectBrdf =
        RTXDI_CombineDIReservoirs(state, brdfReservoir, RTXDI_GetNextRandom(rng), brdfReservoir.targetPdf);

    RTXDI_FinalizeResampling(state, 1.0, 1.0);
    state.M = 1;

    if (selectBrdf)
    {
        o_lightSample = brdfSample;
    }
    else if (selectEnvironment)
    {
        o_lightSample = environmentSample;
    }
    else if (selectInfinite)
    {
        o_lightSample = infiniteSample;
    }
    else
    {
        o_lightSample = localSample;
    }

    if (sampleParams.enableInitialVisibility && RTXDI_IsValidDIReservoir(state))
    {
        if (!RAB_GetConservativeVisibility(surface, o_lightSample))
        {
            RTXDI_StoreVisibilityInDIReservoir(state, 0, true);
        }
    }
    return state;
}

#endif
