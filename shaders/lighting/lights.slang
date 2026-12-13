#ifndef ENGINE_LIGHTING_LIGHTS_SLANG
#define ENGINE_LIGHTING_LIGHTS_SLANG

#include "types.slang"
#include "core/binding.slang"
#include "material/brdf.slang"

// Pure glTF 2.0 KHR_lights_punctual evaluation + directional sun disk sampling + emissive triangle area lights.
// Convention: L points from shading point toward the light; GpuWorldLight.direction points away from punctual lights
// and stores edge1 (w1 - w0) for kLightTypeTriangle.

struct EvaluatedLight
{
    float3 direction;    // unit vector from worldPos toward light sample
    float3 radiance;     // punctual/directional: incident radiance Li; area triangle: emitted radiance Le
    float3 samplePos;    // world-space sample position (area & point/spot lights)
    float distance;      // world distance to light sample (kInfiniteLightDistance for directional)
    float solidAnglePdf; // 1.0 for punctual/directional; d^2 / (area * cosLight) for area triangle
    bool isInfinite;
    bool isAreaLight;
    bool valid;
};

static const float kInfiniteLightDistance = 1e6;

// Eric Heitz (2019) low-distortion square-to-triangle barycentric map (exact uniform area density 1 / area).
float2 sampleTriangleUniform(float2 u)
{
    float b0 = 0.5 * u.x;
    float b1 = 0.5 * u.y;
    const float offset = b1 - b0;
    if (offset > 0.0)
    {
        b1 += offset;
    }
    else
    {
        b0 -= offset;
    }
    return float2(b0, b1);
}

// glTF 2.0 KHR_lights_punctual range window: saturate(1 - (d/range)^4)^2 / max(d^2, 1e-4)
float lightDistanceAttenuation(float distance, float range)
{
    const float d2 = max(distance * distance, 1e-4);
    float window = 1.0;
    if (range > 0.0)
    {
        const float r = distance / range;
        const float r2 = r * r;
        window = saturate(1.0 - r2 * r2);
        window *= window;
    }
    return window / d2;
}

// glTF 2.0 KHR_lights_punctual spot cone attenuation (lightTravelDir points away from light, L points toward light)
float lightSpotAttenuation(float3 lightTravelDir, float3 L, float cosInner, float cosOuter)
{
    const float cd = dot(lightTravelDir, -L);
    const float scale = 1.0 / max(cosInner - cosOuter, 1e-4);
    const float offset = -cosOuter * scale;
    const float a = saturate(cd * scale + offset);
    return a * a;
}

// Uniform cone sampling around unit axis for soft directional sun disk (angularRadius in radians; 0 = delta ray)
float3 sampleDirectionalCone(float3 axis, float angularRadius, float2 uv)
{
    if (angularRadius <= 1e-5)
    {
        return axis;
    }
    const float cosMax = cos(angularRadius);
    const float cosTheta = lerp(cosMax, 1.0, uv.x);
    const float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    const float phi = kTwoPi * uv.y;
    float3 t;
    float3 b;
    buildOrthonormalBasis(axis, t, b);
    return normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + axis * cosTheta);
}

EvaluatedLight evalWorldLight(GpuWorldLight light, float3 worldPos, float2 uv)
{
    EvaluatedLight outLight;
    outLight.direction = float3(0.0, 1.0, 0.0);
    outLight.radiance = float3(0.0, 0.0, 0.0);
    outLight.samplePos = worldPos;
    outLight.distance = 0.0;
    outLight.solidAnglePdf = 0.0;
    outLight.isInfinite = false;
    outLight.isAreaLight = false;
    outLight.valid = false;

    if ((light.flags & kWorldLightFlagActive) == 0u)
    {
        return outLight;
    }

    if (light.type == kLightTypeTriangle)
    {
        const float area = light.range;
        if (area <= 1e-10)
        {
            return outLight;
        }

        const float2 b = sampleTriangleUniform(uv);
        const float3 samplePos = light.position + b.x * light.direction + b.y * light.edge2;
        const float3 toLight = samplePos - worldPos;
        const float d2 = dot(toLight, toLight);
        if (d2 <= 1e-10)
        {
            return outLight;
        }
        const float dist = sqrt(d2);
        const float3 L = toLight / dist;

        const float3 rawN = cross(light.direction, light.edge2);
        const float nLen = length(rawN);
        if (nLen <= 1e-10)
        {
            return outLight;
        }
        const float3 lightNormal = rawN / nLen;
        float cosLight = dot(lightNormal, -L);
        if ((light.flags & kWorldLightFlagDoubleSided) != 0u)
        {
            cosLight = abs(cosLight);
        }
        if (cosLight <= 1e-6)
        {
            return outLight;
        }

        float3 Le = light.color;
        if ((light.flags & kWorldLightFlagHasEmissiveTex) != 0u && light.emissiveTex != kNoneIndex &&
            light.emissiveSamp != kNoneIndex)
        {
            const float2 sampleUv = light.uv0 * (1.0 - b.x - b.y) + light.uv1 * b.x + light.uv2 * b.y;
            Le *= max(tex2D(light.emissiveTex).SampleLevel(samplerOf(light.emissiveSamp), sampleUv, 0.0).rgb,
                      float3(0.0, 0.0, 0.0));
        }

        if (!any(Le > float3(0.0, 0.0, 0.0)))
        {
            return outLight;
        }

        outLight.direction = L;
        outLight.radiance = Le;
        outLight.samplePos = samplePos;
        outLight.distance = dist;
        outLight.solidAnglePdf = d2 / max(area * cosLight, 1e-12);
        outLight.isInfinite = false;
        outLight.isAreaLight = true;
        outLight.valid = true;
        return outLight;
    }

    if (light.intensity <= 0.0)
    {
        return outLight;
    }

    if (light.type == kLightTypeDirectional)
    {
        const float3 baseL = normalize(-light.direction);
        outLight.direction = sampleDirectionalCone(baseL, light.cosInner, uv);
        outLight.radiance = light.color * light.intensity;
        outLight.samplePos = worldPos + outLight.direction * kInfiniteLightDistance;
        outLight.distance = kInfiniteLightDistance;
        outLight.solidAnglePdf = 1.0;
        outLight.isInfinite = true;
        outLight.isAreaLight = false;
        outLight.valid = any(outLight.radiance > float3(0.0, 0.0, 0.0));
        return outLight;
    }

    const float3 toLight = light.position - worldPos;
    const float d2 = dot(toLight, toLight);
    if (d2 <= 1e-10)
    {
        return outLight;
    }
    const float dist = sqrt(d2);
    if (light.range > 0.0 && dist >= light.range)
    {
        return outLight;
    }

    const float3 L = toLight / dist;
    float atten = lightDistanceAttenuation(dist, light.range);
    if (light.type == kLightTypeSpot)
    {
        atten *= lightSpotAttenuation(light.direction, L, light.cosInner, light.cosOuter);
    }

    outLight.direction = L;
    outLight.radiance = light.color * (light.intensity * atten);
    outLight.samplePos = light.position;
    outLight.distance = dist;
    outLight.solidAnglePdf = 1.0;
    outLight.isInfinite = false;
    outLight.isAreaLight = false;
    outLight.valid = (atten > 0.0) && any(outLight.radiance > float3(0.0, 0.0, 0.0));
    return outLight;
}

#endif
