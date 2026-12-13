#ifndef ENGINE_RT_PAYLOAD_SLANG
#define ENGINE_RT_PAYLOAD_SLANG

#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "material/brdf.slang"
#include "lighting/lights.slang"
#include "raytracing/trace.slang"

#include <Rtxdi/RtxdiParameters.h>
#include "lighting/rtxdi_bridge/regir_view.slang"
#ifdef RTXDI_REGIR_MODE
#undef RTXDI_REGIR_MODE
#endif
#define RTXDI_REGIR_MODE RTXDI_REGIR_ONION
#define ReGIR_Parameters RegirParametersView
#include <Rtxdi/Utils/Math.hlsli>
#include <Rtxdi/ReGIR/ReGIRSampling.hlsli>
#undef ReGIR_Parameters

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

// Shared auxiliary NEE PDF for balance-heuristic MIS on emissive triangles.
// Identical on both NEE and BSDF-hit sides so w_nee + w_bsdf === 1.0 under Uniform, Power_RIS, and ReGIR_RIS.
float ptEmissiveNeeAuxPdf(float hitDist, float triArea, float cosLight, float3 emissiveLe, bool doubleSided,
                          uint totalLightCount, uint64_t presampleParamsAddr)
{
    if (totalLightCount == 0u || triArea <= 1e-10 || cosLight <= 1e-6)
    {
        return 0.0;
    }

    if (presampleParamsAddr != 0)
    {
        const GpuLightPresampleParams ps = bdaPtr<GpuLightPresampleParams>(presampleParamsAddr)[0];
        if (ps.localLightSamplingMode != kLightPresampleUniform && ps.risBuffer != 0 && ps.localLightCount > 0u)
        {
            const float pLocal = (ps.localLightCount < ps.totalLightCount) ? 0.5 : 1.0;
            float pSelect = pLocal / float(ps.localLightCount);
            if (ps.pdfTextureSampled != kNoneIndex && ps.pdfTexelCount > 0u)
            {
                const float avgFlux =
                    max(tex2D(ps.pdfTextureSampled).Load(int3(0, 0, int(ps.pdfTopMip))).x, 0.0);
                const float totalFlux = avgFlux * float(ps.pdfTexelCount);
                if (totalFlux > 1e-10)
                {
                    const float sideMul = doubleSided ? 2.0 : 1.0;
                    const float pointFlux = triArea * kPi * sideMul * brdfLuminance(emissiveLe);
                    pSelect = pLocal * clamp(pointFlux / totalFlux, 1e-6, 1.0);
                }
            }
            return pSelect * (hitDist * hitDist) / max(triArea * cosLight, 1e-12);
        }
    }

    return (hitDist * hitDist) / max(float(totalLightCount) * triArea * cosLight, 1e-12);
}

// Balance-heuristic BSDF MIS weight for emissive-triangle hits matching ptEvaluateBounceNee.
float ptEmissiveMisWeight(float brdfPdf, float hitDist, float triArea, float cosLight, float3 emissiveLe,
                          bool doubleSided, uint totalLightCount, uint64_t presampleParamsAddr)
{
    if (brdfPdf <= 0.0)
    {
        return 1.0;
    }
    const float pdfNee = ptEmissiveNeeAuxPdf(hitDist, triArea, cosLight, emissiveLe, doubleSided, totalLightCount,
                                             presampleParamsAddr);
    if (pdfNee <= 0.0)
    {
        return 1.0;
    }
    return brdfPdf / max(brdfPdf + pdfNee, 1e-12);
}

// 1-ray Next Event Estimation at a bounce hit supporting Uniform, Power_RIS, and ReGIR_RIS presampling.
// Applies balance-heuristic MIS on area-triangle lights and M6 §4 1e-3 relative visibility-ray shortening.
float3 ptEvaluateBounceNee(uint64_t tlasAddress, uint64_t worldLightsAddr, uint totalLightCount,
                           uint64_t presampleParamsAddr, float3 worldPos, float3 rayOriginOffset, float3 worldNormal,
                           float3 worldGeoNormal, float3 viewDir, BrdfSurface bs, inout PtRng rng,
                           inout uint rayCounter)
{
    if (worldLightsAddr == 0 || totalLightCount == 0u)
    {
        return float3(0.0, 0.0, 0.0);
    }

    GpuWorldLight* lights = bdaPtr<GpuWorldLight>(worldLightsAddr);

    // Check if presampled Power_RIS or ReGIR_RIS tiles are active for local lights
    bool usePresampling = false;
    GpuLightPresampleParams ps = (GpuLightPresampleParams)0;
    if (presampleParamsAddr != 0)
    {
        ps = bdaPtr<GpuLightPresampleParams>(presampleParamsAddr)[0];
        usePresampling = (ps.localLightSamplingMode != kLightPresampleUniform) && (ps.risBuffer != 0) &&
                         (ps.risBufferCapacity > 0u) && (ps.localLightCount > 0u) &&
                         (ps.localRisTileSize > 0u) && (ps.localRisTileCount > 0u);
    }

    if (usePresampling)
    {
        const uint localCount = min(ps.localLightCount, totalLightCount);
        const uint infiniteCount = totalLightCount - localCount;
        const float pLocal = (infiniteCount > 0u) ? 0.5 : 1.0;

        if (infiniteCount > 0u && ptNextFloat(rng) >= pLocal)
        {
            // Sample 1 infinite (directional) light uniformly from [localCount .. totalLightCount)
            const uint infIdx = localCount + min(uint(ptNextFloat(rng) * float(infiniteCount)), infiniteCount - 1u);
            const EvaluatedLight ev = evalWorldLight(lights[infIdx], worldPos, ptNextFloat2(rng));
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
            const float3 contrib = (brdf.diffuse + brdf.specular) * (ev.radiance * (NdotL / ev.solidAnglePdf));
            if (!any(contrib > float3(0.0, 0.0, 0.0)))
            {
                return float3(0.0, 0.0, 0.0);
            }
            ++rayCounter;
            if (!traceVisibility(tlasAddress, rayOriginOffset, ev.direction, 0.0, ev.distance))
            {
                return float3(0.0, 0.0, 0.0);
            }
            return contrib * (float(infiniteCount) / (1.0 - pLocal));
        }

        // Select tile: ReGIR Onion cell at bounce vertex worldPos (fallback to Power_RIS outside onion) or Power_RIS
        uint tileOffset = 0u;
        uint tileSize = ps.localRisTileSize;
        bool useRegirTile = false;
        if (ps.localLightSamplingMode == kLightPresampleRegirRis && ps.regirParams != 0)
        {
            const RegirParametersView regirView = makeRegirParametersView(ps.regirParams);
            const float jitterScale = RTXDI_ReGIR_GetJitterScale(regirView, worldPos);
            const float3 jitter = float3(ptNextFloat(rng) - 0.5, ptNextFloat(rng) - 0.5, ptNextFloat(rng) - 0.5);
            const int cellIndex = RTXDI_ReGIR_WorldPosToCellIndex(regirView, worldPos + jitter * jitterScale);
            if (cellIndex >= 0)
            {
                const ReGIR_CommonParameters common = regirView.commonParams;
                if (common.lightsPerCell > 0u)
                {
                    tileOffset = common.risBufferOffset + uint(cellIndex) * common.lightsPerCell;
                    tileSize = common.lightsPerCell;
                    useRegirTile = true;
                }
            }
        }
        if (!useRegirTile)
        {
            const uint tileIdx = min(uint(ptNextFloat(rng) * float(ps.localRisTileCount)), ps.localRisTileCount - 1u);
            tileOffset = ps.localRisBufferOffset + tileIdx * ps.localRisTileSize;
            tileSize = ps.localRisTileSize;
        }

        uint2* risBuf = bdaPtr<uint2>(ps.risBuffer);
        const uint candidateCount = min(localCount, 8u);

        float weightSum = 0.0;
        float selectedTargetPdf = 0.0;
        float3 selectedContrib = float3(0.0, 0.0, 0.0);
        float3 selectedDir = float3(0.0, 1.0, 0.0);
        float selectedDist = 0.0;
        bool selectedAreaLight = false;
        bool hasWinner = false;

        for (uint c = 0u; c < candidateCount; ++c)
        {
            const uint slotInTile = min(uint(ptNextFloat(rng) * float(tileSize)), tileSize - 1u);
            const uint risIdx = tileOffset + slotInTile;
            if (risIdx >= ps.risBufferCapacity)
            {
                continue;
            }
            const uint2 tileData = risBuf[risIdx];
            const uint lightIdx = tileData.x & 0x7fffffffu;
            const float invSourcePdf = asfloat(tileData.y);
            if (invSourcePdf <= 0.0 || !isfinite(invSourcePdf) || lightIdx >= totalLightCount)
            {
                continue;
            }

            const GpuWorldLight light = lights[lightIdx];
            const EvaluatedLight ev = evalWorldLight(light, worldPos, ptNextFloat2(rng));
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
                const float cosLight = (ev.distance * ev.distance) / max(light.range * ev.solidAnglePdf, 1e-12);
                const bool doubleSided = (light.flags & kWorldLightFlagDoubleSided) != 0u;
                const float pdfNee = ptEmissiveNeeAuxPdf(ev.distance, light.range, cosLight, ev.radiance, doubleSided,
                                                         totalLightCount, presampleParamsAddr);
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
        return selectedContrib * (invPdf / pLocal);
    }

    // Uniform fallback (also used when totalLightCount == 1 or localLightCount == 0)
    if (totalLightCount == 1u)
    {
        const GpuWorldLight light = lights[0];
        const EvaluatedLight ev = evalWorldLight(light, worldPos, ptNextFloat2(rng));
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

    // Multi-light Uniform RIS: evaluate M candidates against targetPdf, then trace 1 shadow ray for the winner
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
