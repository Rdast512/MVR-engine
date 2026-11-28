import types;
import core.binding;

// local light PDF mips (spec/m7/f1_light_presampling.md): reduces up to 4 power-of-two square mip levels per dispatch
// via groupshared memory (same pattern as passes/hiz_build.slang). Each texel is the mean of its 2x2 footprint, so the
// top mip is the mean power RAB_EvaluateLocalLightSourcePdf divides by

static const uint kLightPdfMipsTile = 8; // matches src/render/vk_rtxdi.cpp

[[vk::push_constant]] ConstantBuffer<LightPdfMipsPushData> push;

groupshared float level0[kLightPdfMipsTile][kLightPdfMipsTile];
groupshared float level1[kLightPdfMipsTile / 2][kLightPdfMipsTile / 2];
groupshared float level2[kLightPdfMipsTile / 4][kLightPdfMipsTile / 4];

[shader("compute")]
[numthreads(kLightPdfMipsTile, kLightPdfMipsTile, 1)]
void lightPdfMipsMain(uint3 groupId : SV_GroupID, uint3 local : SV_GroupThreadID)
{
    const uint2 texel0 = groupId.xy * kLightPdfMipsTile + local.xy;
    float value0 = 0.0;
    if (all(texel0 < push.dstSide))
    {
        // RtxdiContext's PDF format
        const RWTexture2D<float, 0, kImageFormatR32f> src = storageTex2D<float, kImageFormatR32f>(push.srcImage);
        const uint2 base = texel0 * 2;
        value0 = (src[base] + src[base + uint2(1, 0)] + src[base + uint2(0, 1)] + src[base + uint2(1, 1)]) * 0.25;
        storageTex2D<float, kImageFormatR32f>(push.dstImages[0])[texel0] = value0;
    }
    if (push.levelCount <= 1)
    {
        return;
    }
    level0[local.y][local.x] = value0;
    GroupMemoryBarrierWithGroupSync();

    const uint2 half = local.xy * 2;
    const uint side1 = push.dstSide >> 1;
    if (all(local.xy < kLightPdfMipsTile / 2))
    {
        const uint2 texel1 = groupId.xy * (kLightPdfMipsTile / 2) + local.xy;
        if (all(texel1 < side1))
        {
            const float value1 = (level0[half.y][half.x] + level0[half.y][half.x + 1] +
                                  level0[half.y + 1][half.x] + level0[half.y + 1][half.x + 1]) * 0.25;
            storageTex2D<float, kImageFormatR32f>(push.dstImages[1])[texel1] = value1;
            level1[local.y][local.x] = value1;
        }
    }
    if (push.levelCount <= 2)
    {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint side2 = push.dstSide >> 2;
    if (all(local.xy < kLightPdfMipsTile / 4))
    {
        const uint2 texel2 = groupId.xy * (kLightPdfMipsTile / 4) + local.xy;
        if (all(texel2 < side2))
        {
            const float value2 = (level1[half.y][half.x] + level1[half.y][half.x + 1] +
                                  level1[half.y + 1][half.x] + level1[half.y + 1][half.x + 1]) * 0.25;
            storageTex2D<float, kImageFormatR32f>(push.dstImages[2])[texel2] = value2;
            level2[local.y][local.x] = value2;
        }
    }
    if (push.levelCount <= 3)
    {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint side3 = push.dstSide >> 3;
    if (local.x == 0 && local.y == 0 && all(groupId.xy < side3))
    {
        const float value3 = (level2[0][0] + level2[0][1] + level2[1][0] + level2[1][1]) * 0.25;
        storageTex2D<float, kImageFormatR32f>(push.dstImages[3])[groupId.xy] = value3;
    }
}
