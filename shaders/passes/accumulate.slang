#include "types.slang"
#include "core/binding.slang"

// Progressive running-average linear HDR accumulation (Off - Accumulation ground-truth reference).
struct AccumulatePushData
{
    uint noisyColorSampled;
    uint accumStorage;
    uint outputStorage;
    uint sampleIndex; // 0 resets accumulation buffer
    uint width;
    uint height;
};

[[vk::push_constant]] ConstantBuffer<AccumulatePushData> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void accumulateMain(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pix = tid.xy;
    if (pix.x >= push.width || pix.y >= push.height)
    {
        return;
    }

    const float3 sampleHdr = max(tex2D(push.noisyColorSampled).Load(int3(int2(pix), 0)).rgb, float3(0.0, 0.0, 0.0));
    const float3 safeSample = all(isfinite(sampleHdr)) ? sampleHdr : float3(0.0, 0.0, 0.0);

    float3 accum = safeSample;
    if (push.sampleIndex > 0u)
    {
        const float3 prev = rwTex2DFloat4(push.accumStorage)[pix].rgb;
        const float invN = 1.0 / float(push.sampleIndex + 1u);
        accum = prev + (safeSample - prev) * invN;
    }

    rwTex2DFloat4(push.accumStorage)[pix] = float4(accum, 1.0);
    rwTex2DFloat4(push.outputStorage)[pix] = float4(accum, 1.0);
}
