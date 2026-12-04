import types;
import core.binding;
import core.frame;
import core.math;

// Zero-ray edge-stopping bilateral repair for sparse SingleLobe and ReSTIR GI hit-distance holes, plus
// analytic virtual reflection motion vectors when a glossy pixel sampled diffuse this frame (following
// NVIDIA RTXPT's DenoisingGuidesBaker). Runs after combine (checkerboard fill) and before Mirror PSR / glass.

static const uint kGuideFinalizeTile = 8; // matches src/render/vk_renderer.cpp kFullscreenTile

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

[shader("compute")]
[numthreads(kGuideFinalizeTile, kGuideFinalizeTile, 1)]
void guideFinalizeMain(uint3 id : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    const uint2 pixel = id.xy;
    if (any(pixel >= targets.renderSize))
    {
        return;
    }

    const uint4 surf = uint4Tex2D(targets.current.sampled[kGuideSurface]).Load(int3(pixel, 0));
    if (surf.x == 0u)
    {
        return;
    }
    float3 f0;
    float roughness;
    bool isLit;
    unpackSurfaceMaterial(surf.w, f0, roughness, isLit);
    if (!isLit)
    {
        return;
    }

    const bool hasSpecScratch =
        targets.specularHitDistanceScratch != kNoneIndex && targets.specularHitDistanceStorage != kNoneIndex;
    const bool hasDiffScratch =
        targets.diffuseHitDistanceScratch != kNoneIndex && targets.diffuseHitDistanceStorage != kNoneIndex;

    const float centerSpec = hasSpecScratch
        ? tex2D(targets.specularHitDistanceScratch).Load(int3(pixel, 0)).x
        : 0.0;
    const float centerDiff = hasDiffScratch
        ? tex2D(targets.diffuseHitDistanceScratch).Load(int3(pixel, 0)).x
        : 0.0;

    const bool fillSpec = hasSpecScratch && centerSpec <= 0.0 && any(f0 > 0.0);
    const bool fillDiff = hasDiffScratch && centerDiff <= 0.0 &&
                          any(tex2D(targets.current.sampled[kGuideDiffuseAlbedo]).Load(int3(pixel, 0)).rgb > 0.0);
    if (!fillSpec && !fillDiff)
    {
        return;
    }

    const float centerDepth = asfloat(surf.x);
    const float3 centerNormal = unpackOct16(surf.y);
    const float invDepth = 1.0 / max(centerDepth, 1.0e-4);
    const int2 maxPx = int2(targets.renderSize) - 1;

    float specSum = 0.0;
    float specWSum = 0.0;
    float diffSum = 0.0;
    float diffWSum = 0.0;

    for (int dy = -2; dy <= 2; ++dy)
    {
        for (int dx = -2; dx <= 2; ++dx)
        {
            if (dx == 0 && dy == 0)
            {
                continue;
            }
            const int2 nb = clamp(int2(pixel) + int2(dx, dy), int2(0, 0), maxPx);
            const uint4 nbSurf = uint4Tex2D(targets.current.sampled[kGuideSurface]).Load(int3(nb, 0));
            if (nbSurf.x == 0u)
            {
                continue;
            }
            const float relD = abs(asfloat(nbSurf.x) - centerDepth) * invDepth;
            if (relD > 0.1)
            {
                continue;
            }
            const float nDot = saturate(dot(unpackOct16(nbSurf.y), centerNormal));
            if (nDot <= 0.25)
            {
                continue;
            }
            const float wD = exp2(-relD * 24.0);
            const float wN = (nDot * nDot) * (nDot * nDot);
            const float wDist = 1.0 / float(dx * dx + dy * dy);
            const float w = wD * wN * wDist;
            if (fillSpec)
            {
                const float nbSpec = tex2D(targets.specularHitDistanceScratch).Load(int3(nb, 0)).x;
                if (nbSpec > 0.0 && isfinite(nbSpec))
                {
                    specSum += nbSpec * w;
                    specWSum += w;
                }
            }
            if (fillDiff)
            {
                const float nbDiff = tex2D(targets.diffuseHitDistanceScratch).Load(int3(nb, 0)).x;
                if (nbDiff > 0.0 && isfinite(nbDiff))
                {
                    diffSum += nbDiff * w;
                    diffWSum += w;
                }
            }
        }
    }

    if (fillSpec)
    {
        // Deterministic analytic fallback prevents 0.0 <-> hit.t toggling when all valid 5x5 neighbors sampled diffuse.
        const float filledSpec = specWSum > 1.0e-5
            ? clamp(specSum / specWSum, 0.0, kMaxSpecularHitDistance)
            : clamp(centerDepth * max(1.0 - roughness, 0.05), 0.1, kMaxSpecularHitDistance);
        storageTex2D<float, kImageFormatR16f>(targets.specularHitDistanceStorage)[pixel] = filledSpec;

        if (targets.reflectionMotionVectorsStorage != kNoneIndex && roughness <= 0.35 && hasHistory(root))
        {
            const GpuCameraData camera = loadCamera(root);
            const float2 targetSize = float2(targets.renderSize);
            const float3 rayVec = camera.rayOrigin + float(pixel.x) * camera.rayDx + float(pixel.y) * camera.rayDy;
            const float3 viewDir = normalize(-rayVec);
            const float3 primaryPos = camera.cameraPos + rayVec * centerDepth;
            const float3 virtualCur = primaryPos - viewDir * filledSpec;
            const float4 curClip = mul(camera.viewProj, float4(virtualCur, 1.0));
            const float4 prevClip = mul(camera.prevViewProj, float4(virtualCur, 1.0));
            if (curClip.w > 0.0 && prevClip.w > 0.0)
            {
                float2 reflMv = (prevClip.xy / prevClip.w - curClip.xy / curClip.w) * 0.5 * targetSize;
                if (roughness > 0.20)
                {
                    const float2 primaryMv = tex2D(targets.current.sampled[kGuideMotion]).Load(int3(pixel, 0)).xy;
                    reflMv = lerp(reflMv, primaryMv, smoothstep(0.20, 0.35, roughness));
                }
                if (all(isfinite(reflMv)))
                {
                    storageTex2D<float2, kImageFormatRg16f>(targets.reflectionMotionVectorsStorage)[pixel] = reflMv;
                }
            }
        }
    }

    if (fillDiff)
    {
        const float filledDiff = diffWSum > 1.0e-5
            ? clamp(diffSum / diffWSum, 0.0, kMaxSpecularHitDistance)
            : clamp(centerDepth * 0.5, 0.1, kMaxSpecularHitDistance);
        storageTex2D<float, kImageFormatR16f>(targets.diffuseHitDistanceStorage)[pixel] = filledDiff;
    }
}
