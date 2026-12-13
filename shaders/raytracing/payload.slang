#ifndef ENGINE_RT_PAYLOAD_SLANG
#define ENGINE_RT_PAYLOAD_SLANG

#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "material/brdf.slang"
#include "lighting/lights.slang"
#include "raytracing/trace.slang"

// Shared path-tracing RNG, primary-surface unpack, procedural sky, and bounce-hit NEE helpers.

struct PtRng
{
    uint state;
};

uint ptPcgHash(uint v)
{
    const uint state = v * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

PtRng ptInitRng(uint2 pix, uint frameIndex, uint salt)
{
    PtRng rng;
    uint seed = ptPcgHash(pix.x + ptPcgHash(pix.y));
    seed = ptPcgHash(seed ^ (frameIndex * 1664525u + 1013904223u));
    rng.state = ptPcgHash(seed ^ salt);
    return rng;
}

float ptNextFloat(inout PtRng rng)
{
    rng.state = ptPcgHash(rng.state + 1u);
    return float(rng.state >> 8u) * (1.0 / 16777216.0);
}

float2 ptNextFloat2(inout PtRng rng)
{
    return float2(ptNextFloat(rng), ptNextFloat(rng));
}

float3 ptNextFloat3(inout PtRng rng)
{
    return float3(ptNextFloat(rng), ptNextFloat(rng), ptNextFloat(rng));
}

struct PtPrimarySurface
{
    float3 worldPos;
    float3 rayOriginOffset;
    float3 worldNormal;
    float3 worldGeoNormal;
    float3 viewDir;
    float3 diffuseAlbedo;
    float3 specGuide;
    float3 f0;
    float roughness;
    float viewDepth;
    uint flags;
    bool valid;
    bool unlit;
};

float3 ptReconstructWorldPos(GpuCameraData camera, GpuTargets targets, int2 pix, float viewDepth)
{
    const float2 uv = (float2(pix) + float2(0.5, 0.5)) / float2(targets.renderWidth, targets.renderHeight);
    const float2 ndc = uv * 2.0 - 1.0;
    const float4 viewNear = mul(camera.jitteredInvProj, float4(ndc, 1.0, 1.0));
    const float3 viewRay = viewNear.xyz / max(abs(viewNear.w), 1e-6) * (viewNear.w >= 0.0 ? 1.0 : -1.0);
    const float3 viewPos = viewRay * (viewDepth / max(-viewRay.z, 1e-6));
    return mul(camera.invView, float4(viewPos, 1.0)).xyz;
}

PtPrimarySurface ptLoadPrimarySurface(GpuCameraData camera, GpuTargets targets, int2 pix)
{
    PtPrimarySurface s;
    s.worldPos = float3(0.0, 0.0, 0.0);
    s.rayOriginOffset = float3(0.0, 0.0, 0.0);
    s.worldNormal = float3(0.0, 1.0, 0.0);
    s.worldGeoNormal = float3(0.0, 1.0, 0.0);
    s.viewDir = float3(0.0, 0.0, 1.0);
    s.diffuseAlbedo = float3(0.0, 0.0, 0.0);
    s.specGuide = float3(0.03, 0.03, 0.03);
    s.f0 = float3(0.04, 0.04, 0.04);
    s.roughness = 0.5;
    s.viewDepth = 0.0;
    s.flags = 0u;
    s.valid = false;
    s.unlit = false;

    const uint4 surf = tex2DUint4(targets.surfaceSampled).Load(int3(pix, 0));
    const uint surfFlags = unpackSurfaceFlags(surf.w);
    s.flags = surfFlags;
    if ((surfFlags & kSurfaceFlagValid) == 0u)
    {
        return s;
    }
    if ((surfFlags & kSurfaceFlagUnlit) != 0u)
    {
        s.unlit = true;
        return s;
    }

    const float viewDepth = asfloat(surf.x);
    if (viewDepth <= 0.0 || !isfinite(viewDepth))
    {
        return s;
    }

    const float3 worldPos = ptReconstructWorldPos(camera, targets, pix, viewDepth);
    const float3 toEye = camera.cameraPos - worldPos;
    const float toEyeLen = max(length(toEye), 1e-6);

    s.worldPos = worldPos;
    s.worldNormal = unpackOct16Normal(surf.y);
    s.worldGeoNormal = unpackOct16Normal(surf.z);
    s.rayOriginOffset = offsetRayOrigin(worldPos, s.worldGeoNormal);
    s.viewDir = toEye / toEyeLen;
    s.viewDepth = viewDepth;
    s.diffuseAlbedo = tex2D(targets.diffuseAlbedoSampled).Load(int3(pix, 0)).rgb;
    s.specGuide = (targets.specAlbedoSampled != kNoneIndex)
                      ? tex2D(targets.specAlbedoSampled).Load(int3(pix, 0)).rgb
                      : float3(0.03, 0.03, 0.03);
    s.f0 = unpackSurfaceF0(surf.w);
    s.roughness = max(unpackSurfaceRoughness(surf.w), 0.045);
    s.valid = true;
    return s;
}

// Smooth physical sky dome gradient + horizon haze + optional primary-only sun disk (omitted on bounces to avoid NEE double-count).
float3 ptEvalProceduralSky(float3 dir, float3 sunToLight, float3 zenithColor, float3 horizonColor, float skyIntensity,
                           bool includeSunDisk, float3 sunRadiance)
{
    if (skyIntensity <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }

    const float up = dir.y;
    const float h = saturate(up);
    const float t = pow(h, 0.45);
    float3 sky = lerp(horizonColor, zenithColor, t);

    // Subtle Rayleigh/Mie forward-scatter glow around sun direction
    const float sunCos = saturate(dot(dir, sunToLight));
    const float mie = pow(sunCos, 8.0) * 0.25 + pow(sunCos, 64.0) * 0.35;
    sky += horizonColor * mie;

    // Ground hemisphere reflection fallback (dark warm ground bounce below horizon)
    if (up < 0.0)
    {
        const float g = saturate(-up * 4.0);
        sky = lerp(horizonColor * 0.45, horizonColor * 0.12, g);
    }

    float3 result = sky * skyIntensity;
    if (includeSunDisk && any(sunRadiance > float3(0.0, 0.0, 0.0)))
    {
        const float disk = smoothstep(0.9994, 0.99985, dot(dir, sunToLight));
        result += sunRadiance * (disk * 4.0);
    }
    return max(result, float3(0.0, 0.0, 0.0));
}

// Balance-heuristic BSDF MIS weight for emissive-triangle hits matching ptEvaluateBounceNee's 1-sample source PDF.
float ptEmissiveMisWeight(float brdfPdf, float hitDist, float triArea, float cosLight, uint totalLightCount)
{
    if (totalLightCount == 0u || triArea <= 1e-10 || cosLight <= 1e-6 || brdfPdf <= 0.0)
    {
        return 1.0;
    }
    const float pdfNee = (hitDist * hitDist) / max(float(totalLightCount) * triArea * cosLight, 1e-12);
    return brdfPdf / max(brdfPdf + pdfNee, 1e-12);
}

// 1-ray Next Event Estimation at a bounce hit using RIS (exact for 1 light; up to 8 candidates for multi-light scenes).
// Applies balance-heuristic MIS on area-triangle lights and M6 §4 1e-3 relative visibility-ray shortening.
float3 ptEvaluateBounceNee(uint64_t tlasAddress, uint64_t worldLightsAddr, uint totalLightCount, float3 worldPos,
                           float3 rayOriginOffset, float3 worldNormal, float3 worldGeoNormal, float3 viewDir,
                           BrdfSurface bs, inout PtRng rng, inout uint rayCounter)
{
    if (worldLightsAddr == 0 || totalLightCount == 0u)
    {
        return float3(0.0, 0.0, 0.0);
    }

    GpuWorldLight* lights = bdaPtr<GpuWorldLight>(worldLightsAddr);

    if (totalLightCount == 1u)
    {
        const EvaluatedLight ev = evalWorldLight(lights[0], worldPos, ptNextFloat2(rng));
        if (!ev.valid || ev.solidAnglePdf <= 0.0 || dot(worldGeoNormal, ev.direction) <= 0.0)
        {
            return float3(0.0, 0.0, 0.0);
        }
        const float NdotL = dot(worldNormal, ev.direction);
        if (NdotL <= 0.0)
        {
            return float3(0.0, 0.0, 0.0);
        }
        const BrdfEval brdf = evalBrdfSplit(bs, viewDir, ev.direction);
        float3 contrib = (brdf.diffuse + brdf.specular) * (ev.radiance * (NdotL / ev.solidAnglePdf));
        if (ev.isAreaLight)
        {
            const float pdfBsdf = pdfBrdf(bs, viewDir, ev.direction);
            contrib *= ev.solidAnglePdf / max(ev.solidAnglePdf + pdfBsdf, 1e-12);
        }
        if (!any(contrib > float3(0.0, 0.0, 0.0)))
        {
            return float3(0.0, 0.0, 0.0);
        }
        ++rayCounter;
        const float tMax = ev.isAreaLight ? max(ev.distance * (1.0 - 1e-3), 1e-4) : ev.distance;
        if (!traceVisibility(tlasAddress, rayOriginOffset, ev.direction, 0.0, tMax))
        {
            return float3(0.0, 0.0, 0.0);
        }
        return contrib;
    }

    // Multi-light RIS: evaluate M candidates against targetPdf, then trace exactly 1 shadow ray for the winner
    const uint candidateCount = min(totalLightCount, 8u);
    const float invSourcePdf = float(totalLightCount);

    float weightSum = 0.0;
    float selectedTargetPdf = 0.0;
    float3 selectedContrib = float3(0.0, 0.0, 0.0);
    float3 selectedDir = float3(0.0, 1.0, 0.0);
    float selectedDist = 0.0;
    bool selectedAreaLight = false;
    bool hasWinner = false;

    for (uint c = 0u; c < candidateCount; ++c)
    {
        const uint lightIdx = min(uint(ptNextFloat(rng) * float(totalLightCount)), totalLightCount - 1u);
        const EvaluatedLight ev = evalWorldLight(lights[lightIdx], worldPos, ptNextFloat2(rng));
        if (!ev.valid || ev.solidAnglePdf <= 0.0 || dot(worldGeoNormal, ev.direction) <= 0.0)
        {
            continue;
        }
        const float NdotL = dot(worldNormal, ev.direction);
        if (NdotL <= 0.0)
        {
            continue;
        }
        const BrdfEval brdf = evalBrdfSplit(bs, viewDir, ev.direction);
        float3 contrib = (brdf.diffuse + brdf.specular) * (ev.radiance * (NdotL / ev.solidAnglePdf));
        if (ev.isAreaLight)
        {
            const float pdfNee = ev.solidAnglePdf / invSourcePdf;
            const float pdfBsdf = pdfBrdf(bs, viewDir, ev.direction);
            contrib *= pdfNee / max(pdfNee + pdfBsdf, 1e-12);
        }
        const float targetPdf = brdfLuminance(contrib);
        if (targetPdf <= 1e-8)
        {
            continue;
        }

        const float risWeight = targetPdf * invSourcePdf;
        weightSum += risWeight;
        if (ptNextFloat(rng) * weightSum < risWeight)
        {
            selectedTargetPdf = targetPdf;
            selectedContrib = contrib;
            selectedDir = ev.direction;
            selectedDist = ev.distance;
            selectedAreaLight = ev.isAreaLight;
            hasWinner = true;
        }
    }

    if (!hasWinner || selectedTargetPdf <= 1e-8)
    {
        return float3(0.0, 0.0, 0.0);
    }

    ++rayCounter;
    const float tMax = selectedAreaLight ? max(selectedDist * (1.0 - 1e-3), 1e-4) : selectedDist;
    if (!traceVisibility(tlasAddress, rayOriginOffset, selectedDir, 0.0, tMax))
    {
        return float3(0.0, 0.0, 0.0);
    }

    const float invPdf = weightSum / (float(candidateCount) * selectedTargetPdf);
    return selectedContrib * invPdf;
}

float3 ptClampRadiance(float3 c, float maxLum)
{
    if (maxLum <= 0.0)
    {
        return c;
    }
    const float lum = brdfLuminance(c);
    if (lum > maxLum)
    {
        return c * (maxLum / lum);
    }
    return c;
}

#endif
