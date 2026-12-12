#include "types.slang"
#include "core/binding.slang"

// 3-mip-per-dispatch reverse-Z Hi-Z builder (min reduction = conservative farthest depth).
// Matches HiZBuildPushData in src/render/vk_hiz.hpp (48 B).
struct HiZBuildPushData
{
    uint srcWidth;
    uint srcHeight;
    uint dstWidth;
    uint dstHeight;
    uint srcHeapIndex;
    uint dstMip0HeapIndex;
    uint dstMip1HeapIndex;
    uint dstMip2HeapIndex;
    uint mipCountInBatch;
    uint sampleCount;
    uint pad0;
    uint pad1;
};

[[vk::push_constant]] ConstantBuffer<HiZBuildPushData> push;

groupshared float sDepth[8][8];

void reduceAndStoreTailMips(uint2 wgId, uint2 lid, float z0)
{
    const uint2 coord0 = wgId * 8u + lid;
    if (coord0.x < push.dstWidth && coord0.y < push.dstHeight)
    {
        rwTex2DFloat(push.dstMip0HeapIndex)[coord0] = z0;
    }

    sDepth[lid.y][lid.x] = z0;
    GroupMemoryBarrierWithGroupSync();

    if (push.mipCountInBatch >= 2u)
    {
        const uint mip1W = max(push.dstWidth >> 1u, 1u);
        const uint mip1H = max(push.dstHeight >> 1u, 1u);
        float z1 = 1.0;
        if (lid.x < 4u && lid.y < 4u)
        {
            const uint2 coord1 = wgId * 4u + lid;
            if (coord1.x < mip1W && coord1.y < mip1H)
            {
                const uint sx0 = lid.x * 2u;
                const uint sy0 = lid.y * 2u;
                const uint sx1 = (coord1.x * 2u + 1u < push.dstWidth) ? (sx0 + 1u) : sx0;
                const uint sy1 = (coord1.y * 2u + 1u < push.dstHeight) ? (sy0 + 1u) : sy0;
                z1 = min(min(sDepth[sy0][sx0], sDepth[sy0][sx1]), min(sDepth[sy1][sx0], sDepth[sy1][sx1]));
                rwTex2DFloat(push.dstMip1HeapIndex)[coord1] = z1;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lid.x < 4u && lid.y < 4u)
        {
            sDepth[lid.y][lid.x] = z1;
        }
        GroupMemoryBarrierWithGroupSync();

        if (push.mipCountInBatch >= 3u)
        {
            const uint mip2W = max(mip1W >> 1u, 1u);
            const uint mip2H = max(mip1H >> 1u, 1u);
            if (lid.x < 2u && lid.y < 2u)
            {
                const uint2 coord2 = wgId * 2u + lid;
                if (coord2.x < mip2W && coord2.y < mip2H)
                {
                    const uint sx0 = lid.x * 2u;
                    const uint sy0 = lid.y * 2u;
                    const uint sx1 = (coord2.x * 2u + 1u < mip1W) ? (sx0 + 1u) : sx0;
                    const uint sy1 = (coord2.y * 2u + 1u < mip1H) ? (sy0 + 1u) : sy0;
                    const float z2 =
                        min(min(sDepth[sy0][sx0], sDepth[sy0][sx1]), min(sDepth[sy1][sx0], sDepth[sy1][sx1]));
                    rwTex2DFloat(push.dstMip2HeapIndex)[coord2] = z2;
                }
            }
        }
    }
}

// Conservative depth footprint [x0..x1] x [y0..y1] in src covering dst texel coord (ratio in [1, 2), max 3x3 taps).
uint4 depthFootprint(uint2 coord, uint2 srcSize, uint2 dstSize)
{
    const uint x0 = (coord.x * srcSize.x) / dstSize.x;
    const uint y0 = (coord.y * srcSize.y) / dstSize.y;
    const uint x1 = min(((coord.x + 1u) * srcSize.x + dstSize.x - 1u) / dstSize.x - 1u, srcSize.x - 1u);
    const uint y1 = min(((coord.y + 1u) * srcSize.y + dstSize.y - 1u) / dstSize.y - 1u, srcSize.y - 1u);
    return uint4(x0, y0, x1, y1);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void hizFirstMain(uint3 wgId : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    const uint2 coord = wgId.xy * 8u + lid.xy;
    float z = 1.0;
    if (coord.x < push.dstWidth && coord.y < push.dstHeight)
    {
        const Texture2D<float> depthTex = tex2DFloat(push.srcHeapIndex);
        const uint4 fp = depthFootprint(coord, uint2(push.srcWidth, push.srcHeight), uint2(push.dstWidth, push.dstHeight));
        for (uint y = fp.y; y <= fp.w; ++y)
        {
            for (uint x = fp.x; x <= fp.z; ++x)
            {
                z = min(z, depthTex.Load(int3(int(x), int(y), 0)));
            }
        }
    }
    reduceAndStoreTailMips(wgId.xy, lid.xy, z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void hizFirstMsaaMain(uint3 wgId : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    const uint2 coord = wgId.xy * 8u + lid.xy;
    float z = 1.0;
    if (coord.x < push.dstWidth && coord.y < push.dstHeight)
    {
        const Texture2DMS<float> depthTex = tex2DMSFloat(push.srcHeapIndex);
        const uint4 fp = depthFootprint(coord, uint2(push.srcWidth, push.srcHeight), uint2(push.dstWidth, push.dstHeight));
        for (uint y = fp.y; y <= fp.w; ++y)
        {
            for (uint x = fp.x; x <= fp.z; ++x)
            {
                for (uint s = 0u; s < push.sampleCount; ++s)
                {
                    z = min(z, depthTex.Load(int2(int(x), int(y)), int(s)));
                }
            }
        }
    }
    reduceAndStoreTailMips(wgId.xy, lid.xy, z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void hizNextMain(uint3 wgId : SV_GroupID, uint3 lid : SV_GroupThreadID)
{
    const uint2 coord = wgId.xy * 8u + lid.xy;
    float z = 1.0;
    if (coord.x < push.dstWidth && coord.y < push.dstHeight)
    {
        const RWTexture2D<float> srcMip = rwTex2DFloat(push.srcHeapIndex);
        const uint sx0 = coord.x * 2u;
        const uint sy0 = coord.y * 2u;
        const uint sx1 = min(sx0 + 1u, push.srcWidth - 1u);
        const uint sy1 = min(sy0 + 1u, push.srcHeight - 1u);
        const float z00 = srcMip[uint2(sx0, sy0)];
        const float z10 = srcMip[uint2(sx1, sy0)];
        const float z01 = srcMip[uint2(sx0, sy1)];
        const float z11 = srcMip[uint2(sx1, sy1)];
        z = min(min(z00, z10), min(z01, z11));
    }
    reduceAndStoreTailMips(wgId.xy, lid.xy, z);
}
