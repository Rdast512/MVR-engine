#ifndef ENGINE_CORE_MATH_SLANG
#define ENGINE_CORE_MATH_SLANG

#include "types.slang"

float4x4 objectToClip(GpuCameraData camera, float4x4 worldMatrix)
{
    return mul(camera.proj, mul(camera.view, worldMatrix));
}

float3 octDecode(float2 p)
{
    float3 n = float3(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    const float t = max(-n.z, 0.0);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    return normalize(n);
}

// matches packOct16Normal in src/core/geometry_store.cpp (no Int16 capability needed)
float3 unpackOct16Normal(uint packed)
{
    const float qx = float(int(packed << 16u) >> 16) / 32767.0;
    const float qy = float(int(packed) >> 16) / 32767.0;
    return octDecode(clamp(float2(qx, qy), -1.0, 1.0));
}

// matches packOct16Tangent in src/core/geometry_store.cpp: bit 16 = handedness, bits [17..31] = snorm15 Y
float4 unpackOct16Tangent(uint packed)
{
    const float qx = float(int(packed << 16u) >> 16) / 32767.0;
    const float qy = float(int(packed) >> 17) / 16383.0;
    const float handedness = ((packed >> 16u) & 1u) != 0u ? -1.0 : 1.0;
    return float4(octDecode(clamp(float2(qx, qy), -1.0, 1.0)), handedness);
}

float2 unpackHalf2(uint packed)
{
    return float2(f16tof32(packed & 0xffffu), f16tof32(packed >> 16u));
}

float4 unpackUnorm8x4(uint packed)
{
    return float4(
        float(packed & 0xffu),
        float((packed >> 8u) & 0xffu),
        float((packed >> 16u) & 0xffu),
        float((packed >> 24u) & 0xffu)) * (1.0 / 255.0);
}

float4 unpackSnorm8x4(uint packed)
{
    return float4(
        float(int(packed << 24u) >> 24),
        float(int(packed << 16u) >> 24),
        float(int(packed << 8u) >> 24),
        float(int(packed) >> 24)) * (1.0 / 127.0);
}

float2 octEncode(float3 n)
{
    const float denom = abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = (denom > 1e-8) ? (n.xy / denom) : float2(0.0, 0.0);
    if (n.z < 0.0)
    {
        p = (1.0 - abs(p.yx)) * float2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
    }
    return p;
}

uint packOct16Normal(float3 n)
{
    const float len = length(n);
    const float3 unitN = (len > 1e-8) ? (n / len) : float3(0.0, 1.0, 0.0);
    const float2 p = clamp(octEncode(unitN), -1.0, 1.0);
    const int ix = int(round(p.x * 32767.0));
    const int iy = int(round(p.y * 32767.0));
    return (uint(ix) & 0xffffu) | ((uint(iy) & 0xffffu) << 16u);
}

// Cofactor matrix C = det(M) * M^{-T}; multiply by sign(det(M)) for outward normals under mirrored transforms.
float3x3 cofactor3x3(float3x3 m)
{
    return float3x3(
        cross(m[1], m[2]),
        cross(m[2], m[0]),
        cross(m[0], m[1]));
}

// Karis / DLSS-RR specular albedo guide approximation.
float3 envBrdfApprox(float3 f0, float NdotV, float roughness)
{
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    const float4 r = roughness * c0 + c1;
    const float a004 = min(r.x * r.x, exp2(-9.28 * saturate(NdotV))) * r.x + r.y;
    const float2 ab = float2(-1.04, 1.04) * a004 + r.zw;
    return saturate(f0 * ab.x + ab.y);
}

// Surface RGBA32_UINT word 3 flag bits (bits [24..31]).
static const uint kSurfaceFlagValid        = 1u << 0;
static const uint kSurfaceFlagUnlit        = 1u << 1;
static const uint kSurfaceFlagDoubleSided  = 1u << 2;
static const uint kSurfaceFlagHasExtension = 1u << 3;
static const uint kSurfaceFlagSpecGloss    = 1u << 4;

// Packs sqrt(f0) as R5G6B5 (bits 0..15), roughness as unorm8 (bits 16..23), and flags (bits 24..31).
uint packSurfaceWord3(float3 f0, float roughness, uint flags)
{
    const float3 s = sqrt(saturate(f0));
    const uint r5 = uint(round(s.r * 31.0)) & 0x1fu;
    const uint g6 = uint(round(s.g * 63.0)) & 0x3fu;
    const uint b5 = uint(round(s.b * 31.0)) & 0x1fu;
    const uint rough8 = uint(round(saturate(roughness) * 255.0)) & 0xffu;
    return r5 | (g6 << 5u) | (b5 << 11u) | (rough8 << 16u) | ((flags & 0xffu) << 24u);
}

float3 unpackSurfaceF0(uint word3)
{
    const float3 s = float3(
        float(word3 & 0x1fu) / 31.0,
        float((word3 >> 5u) & 0x3fu) / 63.0,
        float((word3 >> 11u) & 0x1fu) / 31.0);
    return s * s;
}

float unpackSurfaceRoughness(uint word3)
{
    return float((word3 >> 16u) & 0xffu) / 255.0;
}

uint unpackSurfaceFlags(uint word3)
{
    return (word3 >> 24u) & 0xffu;
}

#endif
