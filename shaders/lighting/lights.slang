module lights;

import types;
import core.math;

// KHR_lights_punctual evaluation; the resolve, rtxdi bridge and indirect pass all call this, none re-derives it

// flt max: a valid ray tMax, unlike inf in arithmetic
public static const float kInfiniteDistance = 3.402823466e38;

// khronos floor on d² so a light at the shading point stays finite
static const float kMinDistanceSquared = 1e-4;
static const float kMinConeCosDelta = 1e-3;

public struct LightSample
{
    public float3 l;        // unit, toward the light
    public float3 radiance; // incident radiance before NdotL
    public float distance;  // shadow ray tMax
};

// khronos window: 1 - (d/range)^4 clamped; range 0 means infinite
public float rangeWindowSq(float d2, float range)
{
    if (range <= 0.0)
    {
        return 1.0;
    }
    const float r2 = d2 / (range * range);
    return saturate(1.0 - r2 * r2);
}

public float rangeWindow(float d, float range)
{
    return rangeWindowSq(d * d, range);
}

// cosToAxis = dot(spotDir, -l): +1 on axis
public float spotCone(float cosToAxis, float innerCone, float outerCone)
{
    const float cosOuter = cos(outerCone);
    const float scale = 1.0 / max(kMinConeCosDelta, cos(innerCone) - cosOuter);
    const float t = saturate((cosToAxis - cosOuter) * scale);
    return t * t;
}

// local punctual light (Point or Spot); allows specializing out spotCone (2x Cos) on spot-free scenes
public LightSample evalLocalLight(GpuLight light, float3 p, bool allowSpot = true)
{
    LightSample s;
    const float3 toLight = light.position - p;
    const float d2 = max(dot(toLight, toLight), 1e-12);
    const float invDist = rsqrt(d2);
    s.distance = d2 * invDist;
    s.l = toLight * invDist;

    float attenuation = rangeWindowSq(d2, light.range) / max(d2, kMinDistanceSquared);
    if (allowSpot && light.type == LightType.Spot)
    {
        attenuation *= spotCone(dot(light.direction, -s.l), light.innerCone, light.outerCone);
    }
    s.radiance = light.color * (light.intensity * attenuation); // candela
    return s;
}

// light in world space (loadWorldLight): unit direction, no node scale on intensity, range or cone
public LightSample evalLight(GpuLight light, float3 p)
{
    if (light.type == LightType.Directional)
    {
        LightSample s;
        s.l = -light.direction;
        s.radiance = light.color * light.intensity; // lux
        s.distance = kInfiniteDistance;
        return s;
    }
    return evalLocalLight(light, p, true);
}

// RTXDI sample (PolymorphicLight.hlsli GetAverageDistanceToVolume; NVIDIA RTX SDKs license): the mean distance from a
// point to a random point of a sphere, fitted to a Monte Carlo curve; 0.75 r at the center, d far away
public float averageDistanceToVolume(float distanceToCenter, float volumeRadius)
{
    const float kNonlinearFactor = 1.1547;
    const float spread = distanceToCenter + volumeRadius * kNonlinearFactor;
    return distanceToCenter + volumeRadius * volumeRadius * volumeRadius / (spread * spread);
}

// whether a sphere meets a cone from its apex without acos/asin (outer halfAngle <= pi/2)
bool sphereMeetsCone(float3 apex, float3 axis, float halfAngle, float3 center, float radius)
{
    const float3 toCenter = center - apex;
    const float distSq = dot(toCenter, toCenter);
    const float radiusSq = radius * radius;
    if (distSq <= radiusSq)
    {
        return true;
    }
    float sinHalf;
    float cosHalf;
    sincos(halfAngle, sinHalf, cosHalf);
    return dot(toCenter, axis) >= sqrt(distSq - radiusSq) * cosHalf - radius * sinHalf;
}

// a punctual light's weight for every surface inside a sphere (PointLight::GetWeightForVolume): I / d^2 at the mean
// distance. Zero only where no point of the sphere can receive light: past the range, outside a spot's outer cone
public float punctualLightWeightForVolume(GpuLight light, float3 center, float radius)
{
    const float distance = length(center - light.position);
    if (light.range > 0.0 && distance - radius >= light.range)
    {
        return 0.0;
    }
    if (light.type == LightType.Spot && !sphereMeetsCone(light.position, light.direction, light.outerCone, center,
                                                         radius))
    {
        return 0.0;
    }
    const float meanDistance = averageDistanceToVolume(distance, radius);
    return luminance(light.color * light.intensity) / (meanDistance * meanDistance);
}

// Shirley-Chiu concentric square-to-disk mapping on [-1, 1]^2
public float2 sampleConcentricDisk(float2 u)
{
    const float2 uOffset = 2.0 * u - 1.0;
    if (uOffset.x == 0.0 && uOffset.y == 0.0)
    {
        return float2(0.0, 0.0);
    }
    float theta;
    float r;
    if (abs(uOffset.x) > abs(uOffset.y))
    {
        r = uOffset.x;
        theta = (kPi * 0.25) * (uOffset.y / uOffset.x);
    }
    else
    {
        r = uOffset.y;
        theta = (kPi * 0.5) - (kPi * 0.25) * (uOffset.x / uOffset.y);
    }
    float sinTheta;
    float cosTheta;
    sincos(theta, sinTheta, cosTheta);
    return r * float2(cosTheta, sinTheta);
}

// uniform tangent-disk perturbation around towardLight (matching Solis's sampleSunDirection)
public float3 sampleSunDirection(float3 towardLight, float tanAngularRadius, float2 u)
{
    const float3 dir = normalize(towardLight);
    if (!(tanAngularRadius > 0.0))
    {
        return dir;
    }
    float3 tangent;
    float3 bitangent;
    buildOrthonormalBasis(dir, tangent, bitangent);
    const float2 disk = sampleConcentricDisk(u) * tanAngularRadius;
    return normalize(dir + tangent * disk.x + bitangent * disk.y);
}
