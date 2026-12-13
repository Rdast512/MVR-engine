#include "types.slang"
#include "core/binding.slang"

// M3.4 Compute Auto Exposure:
//   1. exposureHistogramMain (16x16): 256-bin log2 luminance histogram in groupshared memory -> 1 global atomic/bin/group.
//   2. exposureAdaptMain     (256x1): percentile-trimmed weighted log-luminance average + temporal eye adaptation -> GpuExposure.
static const uint kHistogramBins = 256u;

struct AutoExposurePushData
{
    uint64_t histogramBuffer; // uint[256] in DeviceOnly memory
    uint64_t exposureBuffer;  // GpuExposure in DeviceOnly memory
    uint hdrInputSampled;     // display-resolution linear HDR image
    uint width;
    uint height;
    uint flags;               // bit 0 = manualMode, bit 1 = resetAdaptation
    float minLogLum;
    float invLogLumRange;
    float lowPercentile;
    float highPercentile;
    float keyValue;
    float evBias;
    float manualEv;
    float deltaTime;
    float speedUp;
    float speedDown;
    float minExposure;
    float maxExposure;
};

static const uint kExposureFlagManual = 1u << 0;
static const uint kExposureFlagReset  = 1u << 1;

[[vk::push_constant]] ConstantBuffer<AutoExposurePushData> push;

groupshared uint sHistogram[kHistogramBins];
groupshared uint sPrefix[kHistogramBins];
groupshared float sWeightedLog[kHistogramBins];
groupshared float sWeightSum[kHistogramBins];

float rec709Luminance(float3 rgb)
{
    return dot(rgb, float3(0.2126, 0.7152, 0.0722));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void exposureHistogramMain(uint3 tid : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex)
{
    sHistogram[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (tid.x < push.width && tid.y < push.height && push.hdrInputSampled != kNoneIndex)
    {
        const float3 hdr = tex2D(push.hdrInputSampled).Load(int3(int2(tid.xy), 0)).rgb;
        const float lum = all(isfinite(hdr)) ? rec709Luminance(max(hdr, float3(0.0, 0.0, 0.0))) : 0.0;
        const float minLum = exp2(push.minLogLum);

        uint bin = 0u;
        if (lum > minLum)
        {
            const float normLog = saturate((log2(lum) - push.minLogLum) * push.invLogLumRange);
            bin = clamp(uint(normLog * 254.0 + 1.0), 1u, kHistogramBins - 1u);
        }
        InterlockedAdd(sHistogram[bin], 1u);
    }

    GroupMemoryBarrierWithGroupSync();

    const uint binCount = sHistogram[groupIndex];
    if (binCount > 0u)
    {
        uint* globalHist = bdaPtr<uint>(push.histogramBuffer);
        InterlockedAdd(globalHist[groupIndex], binCount);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void exposureAdaptMain(uint groupIndex : SV_GroupIndex)
{
    uint* globalHist = bdaPtr<uint>(push.histogramBuffer);
    const uint count = globalHist[groupIndex];
    // Self-clear histogram bin for next frame (avoids a separate vkCmdFillBuffer pass)
    globalHist[groupIndex] = 0u;

    // Exclude bin 0 (black / sky / unlit shadows) so dark backgrounds do not blow out lit regions
    const uint activeCount = (groupIndex == 0u) ? 0u : count;
    sHistogram[groupIndex] = activeCount;
    sPrefix[groupIndex] = activeCount;
    GroupMemoryBarrierWithGroupSync();

    // Inclusive prefix sum over 256 bins (8 steps)
    [unroll]
    for (uint offset = 1u; offset < kHistogramBins; offset <<= 1u)
    {
        const uint val = (groupIndex >= offset) ? sPrefix[groupIndex - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        sPrefix[groupIndex] += val;
        GroupMemoryBarrierWithGroupSync();
    }

    const uint totalValid = sPrefix[kHistogramBins - 1u];
    const uint binEnd = sPrefix[groupIndex];
    const uint binStart = binEnd - activeCount;

    float weight = 0.0;
    float weightedLog = 0.0;
    if (groupIndex > 0u && totalValid > 0u && activeCount > 0u)
    {
        const float lowCut = float(totalValid) * saturate(push.lowPercentile);
        const float highCut = max(float(totalValid) * saturate(push.highPercentile), lowCut + 1.0);
        const float clippedStart = max(float(binStart), lowCut);
        const float clippedEnd = min(float(binEnd), highCut);
        weight = max(clippedEnd - clippedStart, 0.0);

        const float logLumRange = 1.0 / max(push.invLogLumRange, 1e-6);
        const float binCenterNorm = (float(groupIndex) - 0.5) / 254.0;
        const float binLogLum = push.minLogLum + binCenterNorm * logLumRange;
        weightedLog = binLogLum * weight;
    }

    sWeightedLog[groupIndex] = weightedLog;
    sWeightSum[groupIndex] = weight;
    GroupMemoryBarrierWithGroupSync();

    // Parallel reduction to index 0
    [unroll]
    for (uint stride = kHistogramBins >> 1u; stride > 0u; stride >>= 1u)
    {
        if (groupIndex < stride)
        {
            sWeightedLog[groupIndex] += sWeightedLog[groupIndex + stride];
            sWeightSum[groupIndex] += sWeightSum[groupIndex + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (groupIndex == 0u)
    {
        GpuExposure* outExp = bdaPtr<GpuExposure>(push.exposureBuffer);
        const GpuExposure prev = outExp[0];

        const float fallbackLogLum = log2(max(push.keyValue, 1e-4));
        const float avgLogLum = (sWeightSum[0] > 0.0) ? (sWeightedLog[0] / sWeightSum[0]) : fallbackLogLum;
        const float instAvgLum = exp2(avgLogLum);
        const float biasScale = exp2(push.evBias);
        const float targetExposure =
            clamp((push.keyValue / max(instAvgLum, 1e-4)) * biasScale, push.minExposure, push.maxExposure);

        const bool manualMode = (push.flags & kExposureFlagManual) != 0u;
        const bool resetAdapt = (push.flags & kExposureFlagReset) != 0u || !isfinite(prev.adaptedLogLum);

        float adaptedLogLum = avgLogLum;
        float finalExposure = targetExposure;
        if (manualMode)
        {
            finalExposure = clamp(exp2(push.manualEv), push.minExposure, push.maxExposure);
        }
        else if (!resetAdapt)
        {
            const float rate = (avgLogLum > prev.adaptedLogLum) ? push.speedUp : push.speedDown;
            const float alpha = 1.0 - exp(-max(push.deltaTime, 0.0) * max(rate, 0.0));
            adaptedLogLum = lerp(prev.adaptedLogLum, avgLogLum, saturate(alpha));
            const float adaptedLum = exp2(adaptedLogLum);
            finalExposure =
                clamp((push.keyValue / max(adaptedLum, 1e-4)) * biasScale, push.minExposure, push.maxExposure);
        }

        GpuExposure nextExp;
        nextExp.exposure = finalExposure;
        nextExp.avgLuminance = exp2(adaptedLogLum);
        nextExp.targetExposure = targetExposure;
        nextExp.adaptedLogLum = adaptedLogLum;
        nextExp.validPixelCount = totalValid;
        nextExp.pad0 = 0u;
        nextExp.pad1 = 0u;
        nextExp.pad2 = 0u;
        outExp[0] = nextExp;
    }
}
