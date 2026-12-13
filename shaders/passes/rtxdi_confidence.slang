#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"

// RTXDI 1/3-res temporal luminance gradients + 4-pass A-trous filter -> NRD ReLAX IN_DIFF/SPEC_CONFIDENCE.
// Reference: NVIDIA RTXDI FullSample & D:\Solis\Engine\shaders\rtxdi\confidence\.
static const uint kGradientFactor = 3u;
static const float kGradientStorageScale = 256.0;
static const float kGradientMaxValue = 65504.0;

struct ConfidencePushData
{
    uint64_t frameRoot;
    uint currLuminanceSampled;
    uint prevLuminanceSampled;
    uint temporalSamplePosSampled;
    uint gradInputSampled;
    uint gradOutputStorage;
    uint prevDiffConfSampled;
    uint prevSpecConfSampled;
    uint outDiffConfStorage;
    uint outSpecConfStorage;
    uint gradWidth;
    uint gradHeight;
    uint passIndex;
    uint historyValid;
    float darknessBias;
    float sensitivity;
    float blendFactor;
};

[[vk::push_constant]] ConstantBuffer<ConfidencePushData> push;

// 1. 1/3-res temporal luminance gradients (discards visibility-reused pixels where luminance == 0).
[shader("compute")]
[numthreads(8, 8, 1)]
void rtxdiGradientsMain(uint3 tid : SV_DispatchThreadID)
{
    const uint2 stratum = tid.xy;
    if (stratum.x >= push.gradWidth || stratum.y >= push.gradHeight)
    {
        return;
    }

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    const int2 renderSize = int2(int(targets.renderWidth), int(targets.renderHeight));

    float2 maxDiff = float2(0.0, 0.0);
    float2 maxLum = float2(0.0, 0.0);
    float bestScore = 0.0;

    if (push.historyValid != 0u)
    {
        for (uint dy = 0u; dy < kGradientFactor; ++dy)
        {
            for (uint dx = 0u; dx < kGradientFactor; ++dx)
            {
                const int2 pix = int2(stratum * kGradientFactor + uint2(dx, dy));
                if (pix.x >= renderSize.x || pix.y >= renderSize.y)
                {
                    continue;
                }

                const int2 prevPix = tex2DInt2(push.temporalSamplePosSampled).Load(int3(pix, 0));
                if (prevPix.x < 0 || prevPix.y < 0 || prevPix.x >= renderSize.x || prevPix.y >= renderSize.y)
                {
                    continue;
                }

                const float2 currLum = max(tex2D(push.currLuminanceSampled).Load(int3(pix, 0)).rg, float2(0.0, 0.0));
                const float2 prevLum = max(tex2D(push.prevLuminanceSampled).Load(int3(prevPix, 0)).rg, float2(0.0, 0.0));

                // Visibility-reused pixels store (0, 0) in luminance and are skipped to prevent false gradients
                const float score = max(max(currLum.x, currLum.y), max(prevLum.x, prevLum.y));
                if (score > bestScore)
                {
                    bestScore = score;
                    maxDiff = abs(currLum - prevLum);
                    maxLum = max(currLum, prevLum);
                }
            }
        }
    }

    const float4 grad = min(float4(maxDiff, maxLum) * kGradientStorageScale, float4(kGradientMaxValue, kGradientMaxValue, kGradientMaxValue, kGradientMaxValue));
    rwTex2DFloat4(push.gradOutputStorage)[stratum] = grad;
}

// 2. 4-pass A-trous 3x3 triangular filter over the 1/3-res gradient buffer.
[shader("compute")]
[numthreads(8, 8, 1)]
void rtxdiGradientsFilterMain(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pix = tid.xy;
    if (pix.x >= push.gradWidth || pix.y >= push.gradHeight)
    {
        return;
    }

    const int2 gradSize = int2(int(push.gradWidth), int(push.gradHeight));
    const int step = 1 << int(push.passIndex);

    float4 sum = float4(0.0, 0.0, 0.0, 0.0);
    float weightSum = 0.0;

    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            const int2 pos = int2(pix) + int2(x, y) * step;
            if (pos.x >= 0 && pos.y >= 0 && pos.x < gradSize.x && pos.y < gradSize.y)
            {
                const float w = (x == 0 ? 1.0 : 0.5) * (y == 0 ? 1.0 : 0.5);
                sum += tex2D(push.gradInputSampled).Load(int3(pos, 0)) * w;
                weightSum += w;
            }
        }
    }

    rwTex2DFloat4(push.gradOutputStorage)[pix] = (weightSum > 0.0) ? (sum / weightSum) : float4(0.0, 0.0, 0.0, 0.0);
}

// 3. Full-res confidence generation + non-linear temporal blend -> IN_DIFF_CONFIDENCE / IN_SPEC_CONFIDENCE (R8_UNORM).
[shader("compute")]
[numthreads(8, 8, 1)]
void rtxdiConfidenceMain(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pix = tid.xy;
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    if (pix.x >= targets.renderWidth || pix.y >= targets.renderHeight)
    {
        return;
    }

    // Manual bilinear sample of 1/3-res filtered gradients (avoids relying on a specific linear-clamp sampler slot)
    const float2 gradPos = (float2(pix) + float2(0.5, 0.5)) / float(kGradientFactor) - float2(0.5, 0.5);
    const int2 gradMax = int2(max(int(push.gradWidth) - 1, 0), max(int(push.gradHeight) - 1, 0));
    const int2 g00 = clamp(int2(floor(gradPos)), int2(0, 0), gradMax);
    const int2 g11 = clamp(g00 + int2(1, 1), int2(0, 0), gradMax);
    const float2 f = saturate(gradPos - float2(g00));

    const float4 v00 = tex2D(push.gradInputSampled).Load(int3(g00, 0));
    const float4 v10 = tex2D(push.gradInputSampled).Load(int3(int2(g11.x, g00.y), 0));
    const float4 v01 = tex2D(push.gradInputSampled).Load(int3(int2(g00.x, g11.y), 0));
    const float4 v11 = tex2D(push.gradInputSampled).Load(int3(g11, 0));
    float4 gradient = max(lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y), float4(0.0, 0.0, 0.0, 0.0));

    gradient.zw += push.darknessBias * kGradientStorageScale;

    float diffConf = saturate(1.0 - gradient.x / max(gradient.z, 1e-4));
    float specConf = saturate(1.0 - gradient.y / max(gradient.w, 1e-4));
    diffConf = saturate(pow(diffConf, push.sensitivity));
    specConf = saturate(pow(specConf, push.sensitivity));

    if (push.historyValid != 0u && push.blendFactor < 1.0 && push.prevDiffConfSampled != kNoneIndex &&
        push.prevSpecConfSampled != kNoneIndex)
    {
        const float2 mvPx = tex2D(targets.motionSampled).Load(int3(int2(pix), 0)).xy;
        const int2 prevPix = int2(float2(pix) + float2(0.5, 0.5) + mvPx);
        if (prevPix.x >= 0 && prevPix.y >= 0 && prevPix.x < int(targets.renderWidth) &&
            prevPix.y < int(targets.renderHeight))
        {
            const float power = 0.25;
            const float prevDiff = tex2D(push.prevDiffConfSampled).Load(int3(prevPix, 0)).r;
            const float prevSpec = tex2D(push.prevSpecConfSampled).Load(int3(prevPix, 0)).r;

            const float bd = lerp(pow(saturate(prevDiff), power), pow(diffConf, power), push.blendFactor);
            const float bs = lerp(pow(saturate(prevSpec), power), pow(specConf, power), push.blendFactor);
            diffConf = pow(saturate(bd), 1.0 / power);
            specConf = pow(saturate(bs), 1.0 / power);
        }
    }

    rwTex2DFloat(push.outDiffConfStorage)[pix] = diffConf;
    rwTex2DFloat(push.outSpecConfStorage)[pix] = specConf;
}
