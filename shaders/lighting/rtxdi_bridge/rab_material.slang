#ifndef ENGINE_LIGHTING_RAB_MATERIAL_SLANG
#define ENGINE_LIGHTING_RAB_MATERIAL_SLANG

#include "core/math.slang"
#include "material/brdf.slang"
#include "lighting/rtxdi_bridge/rab_buffers.slang"

struct RAB_Material
{
    float3 diffuseAlbedo;
    float3 f0;
    float roughness;
    uint flags;
};

RAB_Material RAB_EmptyMaterial()
{
    RAB_Material m;
    m.diffuseAlbedo = float3(0.0, 0.0, 0.0);
    m.f0 = float3(0.0, 0.0, 0.0);
    m.roughness = 1.0;
    m.flags = 0u;
    return m;
}

RAB_Material RAB_GetGBufferMaterial(int2 pixelPos, bool prevFrame)
{
    if (pixelPos.x < 0 || pixelPos.y < 0 ||
        pixelPos.x >= int(gTargets.renderWidth) || pixelPos.y >= int(gTargets.renderHeight))
    {
        return RAB_EmptyMaterial();
    }

    const uint surfTex = prevFrame ? gTargets.prevSurfaceSampled : gTargets.surfaceSampled;
    const uint diffTex = prevFrame ? gTargets.prevDiffuseAlbedoSampled : gTargets.diffuseAlbedoSampled;
    if (surfTex == kNoneIndex || diffTex == kNoneIndex)
    {
        return RAB_EmptyMaterial();
    }

    const uint4 surf = tex2DUint4(surfTex).Load(int3(pixelPos, 0));
    const uint surfFlags = unpackSurfaceFlags(surf.w);
    if ((surfFlags & kSurfaceFlagValid) == 0u)
    {
        return RAB_EmptyMaterial();
    }

    RAB_Material m;
    m.diffuseAlbedo = tex2D(diffTex).Load(int3(pixelPos, 0)).rgb;
    m.f0 = unpackSurfaceF0(surf.w);
    m.roughness = max(unpackSurfaceRoughness(surf.w), 0.045);
    m.flags = surfFlags;
    return m;
}

bool RAB_AreMaterialsSimilar(RAB_Material a, RAB_Material b)
{
    if (abs(a.roughness - b.roughness) > 0.25)
    {
        return false;
    }
    const float diffLumA = brdfLuminance(a.diffuseAlbedo);
    const float diffLumB = brdfLuminance(b.diffuseAlbedo);
    if (abs(diffLumA - diffLumB) > 0.35 * max(max(diffLumA, diffLumB), 0.1))
    {
        return false;
    }
    const float f0A = brdfMax3(a.f0);
    const float f0B = brdfMax3(b.f0);
    return abs(f0A - f0B) <= 0.35;
}

#endif
