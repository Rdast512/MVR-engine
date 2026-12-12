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

#endif
