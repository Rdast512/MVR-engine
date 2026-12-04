import types;
import core.binding;
import core.frame;
import core.math;
import lighting.nrd_common;

#include "lighting/rtxdi_bridge.slang"

// Packs NRD RELAX v4.17.3 guide and demodulated diffuse/specular noisy inputs (IN_VIEWZ, IN_NORMAL_ROUGHNESS, IN_MV,
// IN_DIFF_RADIANCE_HITDIST, IN_SPEC_RADIANCE_HITDIST). Mirrors D:\Solis nrd_guides.hlsl + rtxdi_demodulation.h.

static const uint kNrdTile = 8;

[[vk::push_constant]] ConstantBuffer<NrdPreparePushData> push;

void loadCheckerboardFallbackIndirect(GpuTargets targets, int2 pixel, uint2 renderSize, out float3 outDiff,
                                      out float3 outSpec)
{
    const int2 maxPx = int2(renderSize) - 1;
    const uint4 centerSurf = uint4Tex2D(targets.current.sampled[kGuideSurface]).Load(int3(pixel, 0));
    if (centerSurf.x == 0u)
    {
        outDiff = float3(0.0, 0.0, 0.0);
        outSpec = float3(0.0, 0.0, 0.0);
        return;
    }
    const float centerDepth = asfloat(centerSurf.x);
    const float3 centerNormal = unpackOct16(centerSurf.y);
    const float invDepth = 1.0 / max(centerDepth, 1.0e-4);

    static const int2 kOffsets[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    float3 diffSum = float3(0.0, 0.0, 0.0);
    float3 specSum = float3(0.0, 0.0, 0.0);
    float wSum = 0.0;
    float3 diffFallback = float3(0.0, 0.0, 0.0);
    float3 specFallback = float3(0.0, 0.0, 0.0);
    float fallbackCount = 0.0;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const int2 nb = clamp(pixel + kOffsets[i], int2(0, 0), maxPx);
        const float4 nbDiff = tex2D(targets.indirectRadianceSampled).Load(int3(nb, 0));
        if (nbDiff.a < 0.5 || !all(isfinite(nbDiff.rgb)))
        {
            continue;
        }
        const float3 nbSpec = targets.indirectSpecularSampled != kNoneIndex
                                  ? tex2D(targets.indirectSpecularSampled).Load(int3(nb, 0)).rgb
                                  : float3(0.0, 0.0, 0.0);
        if (!all(isfinite(nbSpec)))
        {
            continue;
        }
        diffFallback += nbDiff.rgb;
        specFallback += nbSpec;
        fallbackCount += 1.0;

        const uint4 nbSurf = uint4Tex2D(targets.current.sampled[kGuideSurface]).Load(int3(nb, 0));
        if (nbSurf.x == 0u)
        {
            continue;
        }
        const float relD = abs(asfloat(nbSurf.x) - centerDepth) * invDepth;
        const float nDot = saturate(dot(unpackOct16(nbSurf.y), centerNormal));
        const float wD = exp2(-relD * 24.0);
        const float wN = (nDot * nDot) * (nDot * nDot);
        const float w = wD * wN;
        diffSum += nbDiff.rgb * w;
        specSum += nbSpec * w;
        wSum += w;
    }
    if (wSum > 1.0e-5)
    {
        const float invW = 1.0 / wSum;
        outDiff = diffSum * invW;
        outSpec = specSum * invW;
    }
    else if (fallbackCount > 0.0)
    {
        const float invF = 1.0 / fallbackCount;
        outDiff = diffFallback * invF;
        outSpec = specFallback * invF;
    }
    else
    {
        outDiff = float3(0.0, 0.0, 0.0);
        outSpec = float3(0.0, 0.0, 0.0);
    }
}

[shader("compute")]
[numthreads(kNrdTile, kNrdTile, 1)]
void nrdPrepareMain(uint3 id : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    rtxdiBridgeInit(root);
    const GpuTargets targets = loadTargets(root);
    if (any(id.xy >= targets.renderSize))
    {
        return;
    }
    const int2 pixel = int2(id.xy);
    const GpuCameraData camera = loadCamera(root);
    const float3 motionPx = tex2D(targets.current.sampled[kGuideMotion]).Load(int3(pixel, 0)).xyz;
    const float2 motionUv = motionPx.xy / float2(targets.renderSize);
    storageTex2D<float4, kImageFormatRgba16f>(push.outMotion)[id.xy] = float4(motionUv, motionPx.z, 0.0);

    const float skyViewZ = max(camera.farZ * 2.0, 1.0e6);
    const RAB_Surface surface = RAB_GetGBufferSurface(pixel, false);
    if (!RAB_IsSurfaceValid(surface) || !surface.isLit)
    {
        storageTex2D<float, kImageFormatR32f>(push.outViewZ)[id.xy] = skyViewZ;
        storageTex2D<float4, kImageFormatRgba16f>(push.outNormalRoughness)[id.xy] =
            RAB_IsSurfaceValid(surface) ? nrdPackNormalAndRoughness(surface.normal, 1.0)
                                        : float4(0.0, 0.0, 1.0, 1.0);
        storageTex2D<float4, kImageFormatRgba16f>(push.outDiffRadianceHitDist)[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        storageTex2D<float4, kImageFormatRgba16f>(push.outSpecRadianceHitDist)[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    storageTex2D<float, kImageFormatR32f>(push.outViewZ)[id.xy] = min(surface.viewDepth, camera.farZ * 0.9999);
    storageTex2D<float4, kImageFormatRgba16f>(push.outNormalRoughness)[id.xy] =
        nrdPackNormalAndRoughness(surface.normal, surface.roughness);

    float3 directDiff = float3(0.0, 0.0, 0.0);
    float3 directSpec = float3(0.0, 0.0, 0.0);
    if (push.isDirectEnabled != 0u)
    {
        directDiff = tex2D(targets.directRadianceSampled).Load(int3(pixel, 0)).rgb;
        if (targets.directSpecularSampled != kNoneIndex)
        {
            directSpec = tex2D(targets.directSpecularSampled).Load(int3(pixel, 0)).rgb;
        }
    }

    float3 indirectDiff = float3(0.0, 0.0, 0.0);
    float3 indirectSpec = float3(0.0, 0.0, 0.0);
    if (push.isIndirectEnabled != 0u)
    {
        const float4 indSample = tex2D(targets.indirectRadianceSampled).Load(int3(pixel, 0));
        if (indSample.a < 0.5)
        {
            loadCheckerboardFallbackIndirect(targets, pixel, targets.renderSize, indirectDiff, indirectSpec);
        }
        else
        {
            indirectDiff = indSample.rgb;
            if (targets.indirectSpecularSampled != kNoneIndex)
            {
                indirectSpec = tex2D(targets.indirectSpecularSampled).Load(int3(pixel, 0)).rgb;
            }
        }
    }

    // Non-zero scene-scale fallback keeps NRD's virtual motion and bilateral hit-distance weights active when
    // indirect hit distances are absent (metals/dielectrics/direct-only) instead of collapsing at 0.0.
    const float fallbackDiffHitDist = clamp(surface.viewDepth * 0.5, max(push.defaultHitDistance, 0.1), kNrdFp16Max);
    const float fallbackSpecHitDist =
        clamp(surface.viewDepth * max(1.0 - surface.roughness, 0.05), max(push.defaultHitDistance, 0.1), kNrdFp16Max);
    float diffHitDist = fallbackDiffHitDist;
    float specHitDist = fallbackSpecHitDist;
    if (push.isIndirectEnabled != 0u)
    {
        if (targets.diffuseHitDistanceStorage != kNoneIndex)
        {
            const float d = storageTex2D<float, kImageFormatR16f>(targets.diffuseHitDistanceStorage)[id.xy];
            diffHitDist = (isfinite(d) && d > 0.0) ? d : fallbackDiffHitDist;
        }
        if (targets.specularHitDistanceStorage != kNoneIndex)
        {
            const float s = storageTex2D<float, kImageFormatR16f>(targets.specularHitDistanceStorage)[id.xy];
            specHitDist = (isfinite(s) && s > 0.0) ? s : fallbackSpecHitDist;
        }
    }

    float3 diffFactor;
    float3 specFactor;
    nrdMaterialFactors(surface.normal, surface.viewDir, surface.diffuseAlbedo, surface.specularF0,
                       surface.roughness, diffFactor, specFactor);
    const float3 diffDemod = (directDiff + indirectDiff) * (push.preExposure / diffFactor);
    const float3 specDemod = (directSpec + indirectSpec) * (push.preExposure / specFactor);

    storageTex2D<float4, kImageFormatRgba16f>(push.outDiffRadianceHitDist)[id.xy] =
        nrdRelaxPackRadianceAndHitDist(diffDemod, diffHitDist);
    storageTex2D<float4, kImageFormatRgba16f>(push.outSpecRadianceHitDist)[id.xy] =
        nrdRelaxPackRadianceAndHitDist(specDemod, specHitDist);
}
