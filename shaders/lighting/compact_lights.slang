module compact_lights;

import types;
import core.math;

// a world light row in 32 B (two uint4), carried by each RIS entry so RTXDI's initial sampling skips the world-row load
// (RAB_StoreCompactLightInfo / RAB_LoadCompactLightInfo; spec/m7/f1_light_presampling.md). Triangles are packed as the
// RTXDI sample packs them (PolymorphicLight.hlsli TriangleLight::Store, PackCompactLightInfo; NVIDIA RTX SDKs license):
// the centroid, two octahedral edge directions and two f16 lengths. A point light keeps its own fields. Spot lights are
// not packed, as the sample's shaped lights: their cone needs more than 32 B. Radiance and color are f16
//
//   triangle  first  = centroid.xyz, oct(edge1)          second = oct(edge2), f16 lengths, f16 rg, f16 b | header
//   point     first  = position.xyz, intensity          second = range, 0, f16 rg, f16 b | header
//
// header (high 16 bits of second.w): LightType in bits 0-7, GpuTriangleLight.flags in bits 8-15

// 32-byte compact light pair stored in risLightData (single BDA bounds check and load per RIS candidate)
public struct CompactLightRow
{
    public uint4 first;
    public uint4 second;
};

static const float kHalfMax = 65504.0;
// M8.1 BUG-A4: reject tiny non-zero f16 subnormals so packCompactLight falls back to fp32 worldLights
static const float kHalfMinNormal = 1.0e-4;
static const float kOneThird = 1.0 / 3.0;

// octahedral direction in two unorm16 (ndirToOctUnorm32)
uint packOctUnorm32(float3 direction)
{
    const float2 e = saturate(octEncode(direction) * 0.5 + 0.5);
    const uint2 q = uint2(round(e * 65535.0));
    return q.x | (q.y << 16);
}

float3 unpackOctUnorm32(uint packed)
{
    const float2 e = float2(float(packed & 0xffffu), float(packed >> 16)) * (2.0 / 65535.0) - 1.0;
    return octDecode(e);
}

uint packHalf2(float a, float b)
{
    return f32tof16(a) | (f32tof16(b) << 16);
}

// a zero-length edge keeps any direction
uint packEdgeDirection(float3 edge, float length)
{
    return packOctUnorm32(length > 0.0 ? edge / length : float3(0.0, 0.0, 1.0));
}

// false: the row stays uncompacted and RTXDI loads it from the world rows
public bool packCompactLight(GpuLight light, out uint4 first, out uint4 second)
{
    first = uint4(0, 0, 0, 0);
    second = uint4(0, 0, 0, 0);
    float3 color;
    uint header = uint(light.type);
    if (light.type == LightType.Triangle)
    {
        const GpuTriangleLight triangle = reinterpret<GpuTriangleLight>(light);
        const float length1 = length(triangle.edge1);
        const float length2 = length(triangle.edge2);
        if (max(length1, length2) > kHalfMax || (length1 > 0.0 && length1 < kHalfMinNormal) ||
            (length2 > 0.0 && length2 < kHalfMinNormal))
        {
            return false;
        }
        const float3 centroid = triangle.v0 + (triangle.edge1 + triangle.edge2) * kOneThird;
        first = uint4(asuint(centroid), packEdgeDirection(triangle.edge1, length1));
        second.x = packEdgeDirection(triangle.edge2, length2);
        second.y = packHalf2(length1, length2);
        color = triangle.radiance;
        header |= (triangle.flags & 0xffu) << 8;
    }
    else if (light.type == LightType.Point)
    {
        first = uint4(asuint(light.position), asuint(light.intensity));
        second.x = asuint(light.range);
        color = light.color;
    }
    else
    {
        return false;
    }
    if (any(color > kHalfMax) || any(color > 0.0 && color < kHalfMinNormal))
    {
        return false;
    }
    second.z = packHalf2(color.r, color.g);
    second.w = f32tof16(color.b) | (header << 16);
    return true;
}

public GpuLight unpackCompactLight(uint4 first, uint4 second)
{
    const uint header = second.w >> 16;
    const float3 color = float3(f16tof32(second.z), f16tof32(second.z >> 16), f16tof32(second.w));
    if ((header & 0xffu) == uint(LightType.Triangle))
    {
        GpuTriangleLight triangle = {};
        triangle.type = LightType.Triangle;
        triangle.flags = header >> 8;
        triangle.edge1 = unpackOctUnorm32(first.w) * f16tof32(second.y);
        triangle.edge2 = unpackOctUnorm32(second.x) * f16tof32(second.y >> 16);
        triangle.v0 = asfloat(first.xyz) - (triangle.edge1 + triangle.edge2) * kOneThird;
        triangle.radiance = color;
        return reinterpret<GpuLight>(triangle);
    }
    GpuLight light = {};
    light.type = LightType.Point;
    light.position = asfloat(first.xyz);
    light.intensity = asfloat(first.w);
    light.range = asfloat(second.x);
    light.color = color;
    return light;
}

// ReGIR cell weight directly from a 32-byte compact light row: uses stored centroid directly without v0 round-trip
public float compactLightWeightForVolume(CompactLightRow row, float3 center, float radius)
{
    const uint header = row.second.w >> 16;
    const float3 color = float3(f16tof32(row.second.z), f16tof32(row.second.z >> 16), f16tof32(row.second.w));
    const float3 pos = asfloat(row.first.xyz);
    if ((header & 0xffu) == uint(LightType.Triangle))
    {
        const uint flags = header >> 8;
        const float3 dir1 = unpackOctUnorm32(row.first.w);
        const float3 dir2 = unpackOctUnorm32(row.second.x);
        const float len1 = f16tof32(row.second.y);
        const float len2 = f16tof32(row.second.y >> 16);
        const float3 scaledNormal = cross(dir1, dir2) * (len1 * len2);
        const float doubleArea = length(scaledNormal);
        if (doubleArea <= 0.0)
        {
            return 0.0;
        }
        if ((flags & kTriangleLightFlagDoubleSided) == 0)
        {
            // dot(centroid - v0, cross(e1, e2)) == 0, so dot(center - centroid, scaledNormal) == dot(center - v0, scaledNormal)
            const float facing = (flags & kTriangleLightFlagMirrored) != 0 ? -1.0 : 1.0;
            if (facing * dot(center - pos, scaledNormal) < -radius * doubleArea)
            {
                return 0.0;
            }
        }
        const float dist = length(pos - center);
        const float spread = dist + radius * 1.1547;
        const float meanDistance = dist + radius * radius * radius / (spread * spread);
        const float solidAngle = min(0.5 * doubleArea / (meanDistance * meanDistance), 2.0 * kPi);
        return solidAngle * luminance(color);
    }
    // compact non-triangle lights are always Point (spots are never compacted)
    const float intensity = asfloat(row.first.w);
    const float range = asfloat(row.second.x);
    const float dist = length(center - pos);
    if (range > 0.0 && dist - radius >= range)
    {
        return 0.0;
    }
    const float spread = dist + radius * 1.1547;
    const float meanDistance = dist + radius * radius * radius / (spread * spread);
    return luminance(color * intensity) / (meanDistance * meanDistance);
}
