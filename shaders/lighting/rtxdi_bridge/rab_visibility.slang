#ifndef ENGINE_LIGHTING_RAB_VISIBILITY_SLANG
#define ENGINE_LIGHTING_RAB_VISIBILITY_SLANG

#include "raytracing/trace.slang"
#include "lighting/rtxdi_bridge/rab_buffers.slang"
#include "lighting/rtxdi_bridge/rab_surface.slang"
#include "lighting/rtxdi_bridge/rab_light_sample.slang"

bool rabTraceLightVisibility(RAB_Surface surface, RAB_LightSample lightSample)
{
    if (!surface.valid || lightSample.solidAnglePdf <= 0.0 || lightSample.distance <= 1e-5)
    {
        return false;
    }

    ++gPixelRayCount;
    // Offset origin along geometric normal; shorten area-light visibility ray by 1e-3 relative (M6 §4) so it never
    // self-hits the sampled emissive triangle, while keeping full TMax for punctual & infinite lights
    const float tMax = lightSample.isAreaLight ? max(lightSample.distance * (1.0 - 1e-3), 1e-4) : lightSample.distance;
    return traceVisibility(gRoot.tlas, surface.rayOriginOffset, lightSample.direction, 0.0, tMax);
}

bool RAB_GetConservativeVisibility(RAB_Surface surface, RAB_LightSample lightSample)
{
    return rabTraceLightVisibility(surface, lightSample);
}

bool RAB_GetTemporalConservativeVisibility(RAB_Surface currentSurface, RAB_Surface previousSurface,
                                           RAB_LightSample lightSample)
{
    return rabTraceLightVisibility(currentSurface, lightSample);
}

#endif
