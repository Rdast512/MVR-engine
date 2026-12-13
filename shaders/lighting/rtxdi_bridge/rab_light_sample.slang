#ifndef ENGINE_LIGHTING_RAB_LIGHT_SAMPLE_SLANG
#define ENGINE_LIGHTING_RAB_LIGHT_SAMPLE_SLANG

struct RAB_LightSample
{
    float3 position;
    float3 direction; // unit vector from surface toward light
    float3 radiance;
    float distance;
    float solidAnglePdf;
    bool isInfinite;
    bool isAreaLight;
};

RAB_LightSample RAB_EmptyLightSample()
{
    RAB_LightSample s;
    s.position = float3(0.0, 0.0, 0.0);
    s.direction = float3(0.0, 1.0, 0.0);
    s.radiance = float3(0.0, 0.0, 0.0);
    s.distance = 0.0;
    s.solidAnglePdf = 0.0;
    s.isInfinite = false;
    s.isAreaLight = false;
    return s;
}

bool RAB_IsAnalyticLightSample(RAB_LightSample lightSample)
{
    return true;
}

float RAB_LightSampleSolidAnglePdf(RAB_LightSample lightSample)
{
    return lightSample.solidAnglePdf;
}

#endif
