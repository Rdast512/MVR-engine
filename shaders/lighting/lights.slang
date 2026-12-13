#ifndef ENGINE_LIGHTING_LIGHTS_SLANG
#define ENGINE_LIGHTING_LIGHTS_SLANG

#include "types.slang"
#include "material/brdf.slang"

// Pure glTF 2.0 KHR_lights_punctual evaluation + directional sun disk sampling.
// Convention: L points from shading point toward the light; GpuWorldLight.direction points away from the light.

struct EvaluatedLight
{
    float3 direction; // unit vector from worldPos toward light
    float3 radiance;  // linear incident radiance Li (after distance + spot attenuation)
    float distance;   // world distance to light (kInfiniteLightDistance for directional)
    bool isInfinite;
    bool valid;
};

static const float kInfiniteLightDistance = 1e6;

// glTF 2.0 KHR_lights_punctual range window: saturate(1 - (d/range)^4) / max(d^2, 1e-4)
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

// glTF 2.0 KHR_lights_punctual spot cone: saturate((dot(spotDir, -L) - cosOuter) / (cosInner - cosOuter))^2
float lightSpotAttenuation(float3 lightDir, float3 toLight, float cosInner, float cosOuter)
{
    const float cd = dot(lightDir, -toLight);
    const float scale = 1.0 / max(cosInner - cosOuter, 1e-3);
    const float t = saturate((cd - cosOuter) * scale);
    return t * t;
}

// Uniformly samples a direction inside a cone of half-angle angularRadius around baseDir (used for soft sun shadows).
float3 sampleDirectionalCone(float3 baseDir, float angularRadius, float2 uv)
{
    if (angularRadius <= 1e-5)
    {
        return baseDir;
    }
    const float cosMax = cos(angularRadius);
    const float cosTheta = lerp(1.0, cosMax, saturate(uv.x));
    const float sinTheta = sqrt(saturate(1.0 - cosTheta * cosTheta));
    const float phi = kTwoPi * uv.y;

    float3 T;
    float3 B;
    buildOrthonormalBasis(baseDir, T, B);
    return normalize(T * (sinTheta * cos(phi)) + B * (sinTheta * sin(phi)) + baseDir * cosTheta);
}

EvaluatedLight evalWorldLight(GpuWorldLight light, float3 worldPos, float2 uv)
{
    EvaluatedLight outLight;
    outLight.direction = float3(0.0, 1.0, 0.0);
    outLight.radiance = float3(0.0, 0.0, 0.0);
    outLight.distance = 0.0;
    outLight.isInfinite = false;
    outLight.valid = false;

    if ((light.flags & kWorldLightFlagActive) == 0u || light.intensity <= 0.0)
    {
        return outLight;
    }

    if (light.type == kLightTypeDirectional)
    {
        // glTF directional light emits along light.direction; L toward light is -light.direction
        const float3 baseL = normalize(-light.direction);
        outLight.direction = sampleDirectionalCone(baseL, light.cosInner, uv);
        outLight.radiance = light.color * light.intensity;
        outLight.distance = kInfiniteLightDistance;
        outLight.isInfinite = true;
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
    outLight.distance = dist;
    outLight.isInfinite = false;
    outLight.valid = (atten > 0.0) && any(outLight.radiance > float3(0.0, 0.0, 0.0));
    return outLight;
}

#endif
