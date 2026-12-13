#include "types.slang"
#include "core/binding.slang"
#include <Rtxdi/Utils/Math.hlsli>

// Async-compute local light PDF mip hierarchy builder (M6.3):
//   - lightPdfInitMain      : writes mip 0 in RTXDI Z-curve (Morton) layout from GpuWorldLight[].flux
//   - lightPdfDownsampleMain: reduces 2x2 average flux into mip 1 .. topMip (R32_SFLOAT)
// Top mip (1x1) stores avgFlux so totalLocalFlux = topMipVal * (pdfWidth * pdfHeight).

struct LightPdfInitPushData
{
    uint64_t worldLights; // GpuWorldLight[firstLightIndex + localLightCount]
    uint firstLightIndex;
    uint localLightCount;
    uint pdfWidth;
    uint pdfHeight;
    uint dstMipStorage; // R32_SFLOAT storage view of mip 0
    uint pad0;
};

struct LightPdfDownsamplePushData
{
    uint srcMipSampled; // full-chain sampled view of PDF texture
    uint dstMipStorage; // R32_SFLOAT storage view of dstMip
    uint srcMipLevel;
    uint srcWidth;
    uint srcHeight;
    uint dstWidth;
    uint dstHeight;
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<LightPdfInitPushData> initPush;
[[vk::push_constant]] ConstantBuffer<LightPdfDownsamplePushData> downPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void lightPdfInitMain(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pix = tid.xy;
    if (pix.x >= initPush.pdfWidth || pix.y >= initPush.pdfHeight || initPush.dstMipStorage == kNoneIndex)
    {
        return;
    }

    float flux = 0.0;
    const uint linearIdx = RTXDI_ZCurveToLinearIndex(pix);
    if (linearIdx < initPush.localLightCount && initPush.worldLights != 0)
    {
        const GpuWorldLight light = bdaPtr<GpuWorldLight>(initPush.worldLights)[initPush.firstLightIndex + linearIdx];
        if ((light.flags & kWorldLightFlagActive) != 0u && isfinite(light.flux) && light.flux > 0.0)
        {
            flux = light.flux;
        }
    }

    rwTex2DFloat(initPush.dstMipStorage)[pix] = flux;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void lightPdfDownsampleMain(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pix = tid.xy;
    if (pix.x >= downPush.dstWidth || pix.y >= downPush.dstHeight || downPush.dstMipStorage == kNoneIndex ||
        downPush.srcMipSampled == kNoneIndex)
    {
        return;
    }

    const int2 basePos = int2(pix * 2u);
    const int2 maxPos = int2(max(int(downPush.srcWidth) - 1, 0), max(int(downPush.srcHeight) - 1, 0));
    const int mip = int(downPush.srcMipLevel);

    const float s00 = max(tex2D(downPush.srcMipSampled).Load(int3(min(basePos + int2(0, 0), maxPos), mip)).x, 0.0);
    const float s10 = max(tex2D(downPush.srcMipSampled).Load(int3(min(basePos + int2(1, 0), maxPos), mip)).x, 0.0);
    const float s01 = max(tex2D(downPush.srcMipSampled).Load(int3(min(basePos + int2(0, 1), maxPos), mip)).x, 0.0);
    const float s11 = max(tex2D(downPush.srcMipSampled).Load(int3(min(basePos + int2(1, 1), maxPos), mip)).x, 0.0);

    // Handle non-square 2:1 -> 1:1 tail transitions without double-counting clamped coordinates
    float avg;
    if (downPush.srcWidth == downPush.dstWidth)
    {
        avg = 0.5 * (s00 + s01);
    }
    else if (downPush.srcHeight == downPush.dstHeight)
    {
        avg = 0.5 * (s00 + s10);
    }
    else
    {
        avg = 0.25 * (s00 + s10 + s01 + s11);
    }

    rwTex2DFloat(downPush.dstMipStorage)[pix] = avg;
}
