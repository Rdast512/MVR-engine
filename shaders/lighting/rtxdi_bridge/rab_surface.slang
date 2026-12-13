#ifndef ENGINE_LIGHTING_RAB_SURFACE_SLANG
#define ENGINE_LIGHTING_RAB_SURFACE_SLANG

#include <Rtxdi/Utils/RandomSamplerState.hlsli>
#include "core/math.slang"
#include "material/brdf.slang"
#include "raytracing/trace.slang"
#include "lighting/rtxdi_bridge/rab_buffers.slang"
#include "lighting/rtxdi_bridge/rab_material.slang"

struct RAB_Surface
{
    float3 worldPos;
    float3 rayOriginOffset;
    float3 worldNormal;
    float3 worldGeoNormal;
    float3 viewDir;
    float viewDepth;
    bool valid;
    RAB_Material material;
};

RAB_Surface RAB_EmptySurface()
{
    RAB_Surface s;
    s.worldPos = float3(0.0, 0.0, 0.0);
    s.rayOriginOffset = float3(0.0, 0.0, 0.0);
    s.worldNormal = float3(0.0, 1.0, 0.0);
    s.worldGeoNormal = float3(0.0, 1.0, 0.0);
    s.viewDir = float3(0.0, 0.0, 1.0);
    s.viewDepth = 0.0;
    s.valid = false;
    s.material = RAB_EmptyMaterial();
    return s;
}

bool RAB_IsSurfaceValid(RAB_Surface surface)
{
    return surface.valid;
}

float3 RAB_GetSurfaceWorldPos(RAB_Surface surface)
{
    return surface.worldPos;
}

RAB_Material RAB_GetMaterial(RAB_Surface surface)
{
    return surface.material;
}

float3 RAB_GetSurfaceNormal(RAB_Surface surface)
{
    return surface.worldNormal;
}

float RAB_GetSurfaceLinearDepth(RAB_Surface surface)
{
    return surface.viewDepth;
}

int2 RAB_ClampSamplePositionIntoView(int2 pixelPos, bool prevFrame)
{
    const int maxX = max(int(gTargets.renderWidth) - 1, 0);
    const int maxY = max(int(gTargets.renderHeight) - 1, 0);
    return clamp(pixelPos, int2(0, 0), int2(maxX, maxY));
}

float3 rabReconstructWorldPos(int2 pixelPos, float viewDepth, bool prevFrame)
{
    const float2 uv = (float2(pixelPos) + float2(0.5, 0.5)) / float2(gTargets.renderWidth, gTargets.renderHeight);
    const float2 ndc = uv * 2.0 - 1.0;
    const float4x4 invProj = prevFrame ? gCamera.prevJitteredInvProj : gCamera.jitteredInvProj;
    const float4x4 invView = prevFrame ? gCamera.prevInvView : gCamera.invView;
    const float4 viewNear = mul(invProj, float4(ndc, 1.0, 1.0));
    const float3 viewRay = viewNear.xyz / max(abs(viewNear.w), 1e-6) * (viewNear.w >= 0.0 ? 1.0 : -1.0);
    const float3 viewPos = viewRay * (viewDepth / max(-viewRay.z, 1e-6));
    return mul(invView, float4(viewPos, 1.0)).xyz;
}

RAB_Surface RAB_GetGBufferSurface(int2 pixelPos, bool prevFrame)
{
    if (prevFrame && (gRtxdi.flags & kRtxdiFlagHistoryValid) == 0u)
    {
        return RAB_EmptySurface();
    }
    if (pixelPos.x < 0 || pixelPos.y < 0 ||
        pixelPos.x >= int(gTargets.renderWidth) || pixelPos.y >= int(gTargets.renderHeight))
    {
        return RAB_EmptySurface();
    }

    const uint surfTex = prevFrame ? gTargets.prevSurfaceSampled : gTargets.surfaceSampled;
    const uint diffTex = prevFrame ? gTargets.prevDiffuseAlbedoSampled : gTargets.diffuseAlbedoSampled;
    if (surfTex == kNoneIndex || diffTex == kNoneIndex)
    {
        return RAB_EmptySurface();
    }

    const uint4 surf = tex2DUint4(surfTex).Load(int3(pixelPos, 0));
    const uint surfFlags = unpackSurfaceFlags(surf.w);
    if ((surfFlags & kSurfaceFlagValid) == 0u || (surfFlags & kSurfaceFlagUnlit) != 0u)
    {
        return RAB_EmptySurface();
    }

    const float viewDepth = asfloat(surf.x);
    if (viewDepth <= 0.0 || !isfinite(viewDepth))
    {
        return RAB_EmptySurface();
    }

    const float3 worldPos = rabReconstructWorldPos(pixelPos, viewDepth, prevFrame);
    const float3 eyePos = prevFrame ? gCamera.prevCameraPos : gCamera.cameraPos;
    const float3 toEye = eyePos - worldPos;
    const float toEyeLen = max(length(toEye), 1e-6);

    RAB_Surface s;
    s.worldPos = worldPos;
    s.worldNormal = unpackOct16Normal(surf.y);
    s.worldGeoNormal = unpackOct16Normal(surf.z);
    s.rayOriginOffset = offsetRayOrigin(worldPos, s.worldGeoNormal);
    s.viewDir = toEye / toEyeLen;
    s.viewDepth = viewDepth;
    s.valid = true;

    s.material.diffuseAlbedo = tex2D(diffTex).Load(int3(pixelPos, 0)).rgb;
    s.material.f0 = unpackSurfaceF0(surf.w);
    s.material.roughness = max(unpackSurfaceRoughness(surf.w), 0.045);
    s.material.flags = surfFlags;
    return s;
}

bool RAB_SurfaceImportanceSampleBrdf(RAB_Surface surface, inout RTXDI_RandomSamplerState rng, out float3 direction)
{
    // Stash geometric-normal offset origin for RTXDI_SampleBrdf -> RAB_TraceRayForLocalLight (M3 spec §4)
    gStashedRayOriginOffset = surface.rayOriginOffset;

    const float3 u = float3(RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng), RTXDI_GetNextRandom(rng));
    const BrdfSurface bs =
        makeBrdfSurface(surface.worldNormal, surface.material.diffuseAlbedo, surface.material.f0, surface.material.roughness);
    const BrdfSample smp = sampleBrdf(bs, surface.viewDir, u);
    direction = smp.direction;
    return smp.valid && dot(surface.worldGeoNormal, direction) > 0.0;
}

float RAB_SurfaceEvaluateBrdfPdf(RAB_Surface surface, float3 direction)
{
    const BrdfSurface bs =
        makeBrdfSurface(surface.worldNormal, surface.material.diffuseAlbedo, surface.material.f0, surface.material.roughness);
    return pdfBrdf(bs, surface.viewDir, direction);
}

#endif
