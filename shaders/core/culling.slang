#ifndef ENGINE_CORE_CULLING_SLANG
#define ENGINE_CORE_CULLING_SLANG

#include "types.slang"
#include "core/binding.slang"
#include "core/math.slang"

static const uint kCullFlagFrustum      = 1u << 0;
static const uint kCullFlagOcclusion    = 1u << 1;
static const uint kCullFlagNormalCone   = 1u << 2;
static const uint kCullFlagSubPixel     = 1u << 3;
static const uint kCullFlagHistoryValid = 1u << 4;

static const uint kMaxDrawChunks = 64u;

static const float kCullEpsilon    = 1.2e-7;
static const float kCullDepthNudge = 2.0 / float(1u << 24u);

// Matches VisRasterPushData in src/render/push_data.hpp (24 B).
struct VisRasterPushData
{
    uint64_t frameRoot;
    uint64_t dispatchArgs; // IndirectCount: GpuCullDispatchArgs BDA; DGC: 0
    uint param0;           // IndirectCount: phase * 2 + bin (0..3); DGC: visibleOffset
    uint param1;           // IndirectCount: chunkStride; DGC: meshletCount
};

// Matches VkDrawMeshTasksIndirectCommandEXT (12 B).
struct GpuDrawMeshTasksCommand
{
    uint groupCountX;
    uint groupCountY;
    uint groupCountZ;
};

// Matches VisDgcSequence in src/render/push_data.hpp (48 B, 16-byte aligned).
struct VisDgcSequence
{
    VisRasterPushData pushData;
    GpuDrawMeshTasksCommand draw;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Matches GpuDrawPhaseBuffer in src/render/push_data.hpp (3856 B).
struct GpuDrawPhaseBuffer
{
    uint indirectCount;
    uint dgcSequenceCount;
    uint pad0;
    uint pad1;
    GpuDrawMeshTasksCommand indirectCommands[kMaxDrawChunks];
    VisDgcSequence dgcSequences[kMaxDrawChunks];
};

// Matches GpuCullCounters in src/render/vk_culling.hpp (64 B).
struct GpuCullCounters
{
    uint phase1Groups;
    uint phase1Visible;      // Phase 1 opaque visible meshlets
    uint phase2Instances;
    uint phase2GroupRejects;
    uint phase2Visible;      // Phase 2 opaque visible meshlets
    uint totalVisible;       // Opaque + alpha total visible meshlets
    uint culledInstances;
    uint culledGroups;
    uint culledClustersFrustum;
    uint culledClustersCone;
    uint culledClustersSubPixel;
    uint culledClustersHiZ;
    uint overflowCount;
    uint phase1AlphaVisible; // Phase 1 alpha-tested visible meshlets
    uint phase2AlphaVisible; // Phase 2 alpha-tested visible meshlets
    uint totalAlphaVisible;  // Phase 1 + Phase 2 alpha-tested visible meshlets
};

// Matches GpuCullDispatchArgs in src/render/vk_culling.hpp (96 B).
struct GpuCullDispatchArgs
{
    uint phase1GroupX;
    uint phase1GroupY;
    uint phase1GroupZ;
    uint phase1DrawX;
    uint phase1DrawY;
    uint phase1DrawZ;
    uint phase2InstX;
    uint phase2InstY;
    uint phase2InstZ;
    uint phase2GroupX;
    uint phase2GroupY;
    uint phase2GroupZ;
    uint phase2DrawX;
    uint phase2DrawY;
    uint phase2DrawZ;
    uint phase2VisibleOffset;
    uint phase1AlphaDrawX;
    uint phase1AlphaDrawY;
    uint phase1AlphaDrawZ;
    uint phase2AlphaDrawX;
    uint phase2AlphaDrawY;
    uint phase2AlphaDrawZ;
    uint phase2AlphaVisibleOffset;
    uint alphaVisibleBase;
};

// Matches GpuCullParams in src/render/vk_culling.hpp (288 B).
struct GpuCullParams
{
    float4x4 cullViewProj;
    float4x4 prevCullViewProj;
    float4 cullCameraPos; // xyz = world camera pos, w = nearZ
    float4 viewportAndHiZ; // renderW, renderH, hizW, hizH
    uint64_t frameRoot;
    uint64_t phase1Groups;
    uint64_t phase2Instances;
    uint64_t phase2GroupRejects;
    uint64_t visibleMeshlets;
    uint64_t counters;
    uint64_t dispatchArgs;
    uint64_t phase1Draws;
    uint64_t phase2Draws;
    uint64_t phase1AlphaDraws;
    uint64_t phase2AlphaDraws;
    uint hizHeapIndex;
    uint hizSamplerIndex;
    uint hizMipCount;
    uint flags;
    uint maxPhase1Groups;
    uint maxPhase2Instances;
    uint maxPhase2Rejects;
    uint maxVisibleMeshlets;
    uint maxMeshWorkgroupsX;
    uint subPixelBits;
};

struct CullPushData
{
    uint64_t cullParams;
};

// Gribb-Hartmann frustum sphere test for Vulkan [0, 1] reverse-Z clip space.
bool intersectFrustumSphere(float4x4 viewProj, float4 sphere)
{
    const float4 c = float4(sphere.xyz, 1.0);
    const float r = sphere.w;

    const float4 planes[6] = {
        viewProj[3] + viewProj[0], // left:   x >= -w
        viewProj[3] - viewProj[0], // right:  x <=  w
        viewProj[3] + viewProj[1], // bottom: y >= -w
        viewProj[3] - viewProj[1], // top:    y <=  w
        viewProj[2],               // far:    z >=  0 (reverse-Z)
        viewProj[3] - viewProj[2], // near:   z <=  w (reverse-Z)
    };

    [unroll]
    for (int i = 0; i < 6; ++i)
    {
        if (dot(planes[i], c) < -r * length(planes[i].xyz))
        {
            return false;
        }
    }
    return true;
}

uint getCullBits(float4 hPos)
{
    uint bits = 0u;
    bits |= (hPos.x < -hPos.w) ? 1u  : 0u;
    bits |= (hPos.x >  hPos.w) ? 2u  : 0u;
    bits |= (hPos.y < -hPos.w) ? 4u  : 0u;
    bits |= (hPos.y >  hPos.w) ? 8u  : 0u;
    bits |= (hPos.z <  0.0)    ? 16u : 0u; // reverse-Z far plane (z < 0)
    bits |= (hPos.z >  hPos.w) ? 32u : 0u; // reverse-Z near plane (z > w)
    bits |= (hPos.w <= 0.0)    ? 64u : 0u; // behind camera
    return bits;
}

float4 getBoxCorner(float3 aabbMin, float3 aabbMax, int corner)
{
    return float4(
        ((corner & 1) != 0) ? aabbMax.x : aabbMin.x,
        ((corner & 2) != 0) ? aabbMax.y : aabbMin.y,
        ((corner & 4) != 0) ? aabbMax.z : aabbMin.z,
        1.0);
}

float4 projectClipCorner(float4 hPos, out bool valid)
{
    valid = (hPos.w > kCullEpsilon);
    const float invW = 1.0 / max(abs(hPos.w), kCullEpsilon);
    return float4(hPos.xyz * invW, hPos.w);
}

// 8-corner clip-space AABB frustum test with reverse-Z near-plane fix (bits 32 | 64).
bool intersectFrustumAabb(
    float4x4 worldViewProj,
    float3 aabbMin,
    float3 aabbMax,
    out float4 clipMin,
    out float4 clipMax,
    out bool clipValid)
{
    bool cornerValid = false;
    float4 hPos = mul(worldViewProj, getBoxCorner(aabbMin, aabbMax, 0));
    float4 clip = projectClipCorner(hPos, cornerValid);
    uint andBits = getCullBits(hPos);
    uint orBits = andBits;
    clipMin = clip;
    clipMax = clip;
    clipValid = cornerValid;

    [unroll]
    for (int n = 1; n < 8; ++n)
    {
        hPos = mul(worldViewProj, getBoxCorner(aabbMin, aabbMax, n));
        clip = projectClipCorner(hPos, cornerValid);
        const uint bits = getCullBits(hPos);
        andBits &= bits;
        orBits |= bits;
        clipMin = min(clipMin, clip);
        clipMax = max(clipMax, clip);
        clipValid = clipValid && cornerValid;
    }

    if (andBits != 0u)
    {
        return false;
    }

    // reverse-Z near plane is z > w (bit 32) or w <= 0 (bit 64); near-crossing boxes bypass Hi-Z & sub-pixel tests
    clipValid = clipValid && ((orBits & (32u | 64u)) == 0u);
    clipMin.xy = clamp(clipMin.xy, float2(-1.0, -1.0), float2(1.0, 1.0));
    clipMax.xy = clamp(clipMax.xy, float2(-1.0, -1.0), float2(1.0, 1.0));
    clipMin.z = clamp(clipMin.z, 0.0, 1.0);
    clipMax.z = clamp(clipMax.z, 0.0, 1.0);
    return true;
}

// Fast 8-corner frustum-only check (no perspective divides), used when testing Phase 1 rejects against current frustum.
bool intersectFrustumOnly(float4x4 worldViewProj, float3 aabbMin, float3 aabbMax)
{
    uint andBits = getCullBits(mul(worldViewProj, getBoxCorner(aabbMin, aabbMax, 0)));
    [unroll]
    for (int n = 1; n < 8; ++n)
    {
        andBits &= getCullBits(mul(worldViewProj, getBoxCorner(aabbMin, aabbMax, n)));
    }
    return andBits == 0u;
}

// Lossless sub-pixel screen-rect check: rejects only when no pixel center can fall inside the snapped box.
bool intersectSubPixel(float4 clipMin, float4 clipMax, float2 viewport, uint subPixelBits)
{
    const float eps = 1.0 / float(2u << min(subPixelBits, 8u));
    const float2 pMin = round((clipMin.xy * 0.5 + 0.5) * viewport - eps);
    const float2 pMax = round((clipMax.xy * 0.5 + 0.5) * viewport + eps);
    return (pMin.x != pMax.x) && (pMin.y != pMax.y);
}

// 1-fetch reverse-Z Hi-Z occlusion test with MIN reduction sampler and Niagara mip refinement.
// Returns true if potentially visible, false if occluded behind Hi-Z.
bool intersectHiZ(
    float4 clipMin,
    float4 clipMax,
    float2 hizSize,
    uint hizHeapIndex,
    uint hizSamplerIndex,
    uint hizMipCount)
{
    if (hizHeapIndex == kNoneIndex || hizSamplerIndex == kNoneIndex || hizMipCount == 0u)
    {
        return true;
    }

    const float2 uvMin = clamp(clipMin.xy * 0.5 + 0.5, float2(0.0, 0.0), float2(1.0, 1.0));
    const float2 uvMax = clamp(clipMax.xy * 0.5 + 0.5, float2(0.0, 0.0), float2(1.0, 1.0));
    const float2 size = max(uvMax - uvMin, float2(0.0, 0.0));
    const float maxTexels = max(size.x * hizSize.x, size.y * hizSize.y);

    float mip = (maxTexels > 0.0) ? ceil(log2(maxTexels)) : 0.0;
    const float maxMip = float(hizMipCount - 1u);
    mip = clamp(mip, 0.0, maxMip);

    // Niagara refinement: drop 1 mip if the 2x2 MIN filter footprint covers the box without straddling
    if (mip > 0.0)
    {
        const float2 fineSize = max(hizSize * exp2(1.0 - mip), float2(1.0, 1.0));
        const float2 fMin = floor(uvMin * fineSize);
        const float2 fMax = floor(uvMax * fineSize);
        if (all((fMax - fMin) <= float2(1.0, 1.0)))
        {
            mip -= 1.0;
        }
    }

    const float2 uvCenter = (uvMin + uvMax) * 0.5;
    const float occluderDepth = tex2DFloat(hizHeapIndex).SampleLevel(samplerOf(hizSamplerIndex), uvCenter, mip);
    // reverse-Z: nearest box Z (clipMax.z) must be >= farthest occluder Z (occluderDepth) to be visible
    return clipMax.z >= (occluderDepth - kCullDepthNudge);
}

// Cluster backface normal-cone test (meshoptimizer sphere-center formula, conservative on non-uniform/mirrored transforms).
// Returns true if potentially front-facing, false if definitively back-facing.
bool intersectNormalCone(
    float4x4 worldMatrix,
    uint nodeFlags,
    float4 localSphere,
    uint coneAxisCutoff,
    float3 cameraPos)
{
    if ((nodeFlags & kNodeFlagFlipWinding) != 0u)
    {
        return true;
    }

    const int cutoffS8 = int(coneAxisCutoff) >> 24;
    if (cutoffS8 >= 127)
    {
        return true;
    }

    // extract world basis columns; skip cone cull under non-uniform scale to stay strictly conservative
    const float3 col0 = float3(worldMatrix[0].x, worldMatrix[1].x, worldMatrix[2].x);
    const float3 col1 = float3(worldMatrix[0].y, worldMatrix[1].y, worldMatrix[2].y);
    const float3 col2 = float3(worldMatrix[0].z, worldMatrix[1].z, worldMatrix[2].z);
    const float s0 = dot(col0, col0);
    const float s1 = dot(col1, col1);
    const float s2 = dot(col2, col2);
    const float sMax = max(s0, max(s1, s2));
    const float sMin = min(s0, min(s1, s2));
    if (sMin <= 1e-12 || (sMax - sMin) > sMax * 1e-3)
    {
        return true;
    }

    const float scale = sqrt(s0);
    const float4 cone = unpackSnorm8x4(coneAxisCutoff);
    const float3 centerW = mul(worldMatrix, float4(localSphere.xyz, 1.0)).xyz;
    const float3 axisW = normalize(mul(float3x3(worldMatrix), cone.xyz));
    const float radiusW = localSphere.w * scale;
    const float3 viewDir = centerW - cameraPos;
    const float dist = length(viewDir);

    // meshopt_computeMeshletBounds: reject when dot(center - cam, axis) >= cutoff * length(center - cam) + radius
    return dot(viewDir, axisW) < (cone.w * dist + radiusW);
}

#endif
