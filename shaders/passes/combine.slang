import types;
import core.binding;
import core.dominant_lights;
import core.frame;
import core.math;

// noisyColor = direct + indirect + emissive (PBR plan G6, engine spec §11.6), the DLSS-RR color input; the only place
// the lighting terms meet. No AO here: direct never takes it, indirect applied it to the cache term.
// M9F Phase D: specialized on active terms (SO-6), C8 smooth soft-knee indirect spike guard, and C9 edge-stopping
// bilateral checkerboard fill.

static const uint kCombineTile = 8; // matches src/render/vk_renderer.cpp kFullscreenTile

[vk::constant_id(36)] const bool kGameIndirectCheckerboardSpec = false;
[vk::constant_id(37)] const uint kCombineDirectSpec = 2u;     // 0 = Off, 1 = On, 2 = Dynamic
[vk::constant_id(38)] const uint kCombineIndirectSpec = 2u;   // 0 = Off, 1 = On, 2 = Dynamic
[vk::constant_id(39)] const bool kCombineSoftClampSpec = false;
[vk::constant_id(40)] const uint kCombineAccumulateSpec = 2u; // 0 = Off, 1 = On, 2 = Dynamic

float lum(float3 color)
{
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

// M9F Phase D C9: edge-stopping 4-neighbor depth+normal bilateral fill for skipped checkerboard indirect pixels
// (radiance plus optional hit-distance and reflection-MV guides so DLSS-RR sees zero checkerboard holes)
float3 fillCheckerboardIndirect(GpuTargets targets, int2 pixel)
{
    const int2 maxPx = int2(targets.renderSize) - 1;
    const uint4 centerSurf = uint4Tex2D(targets.current.sampled[kGuideSurface]).Load(int3(pixel, 0));
    if (centerSurf.x == 0u)
    {
        return float3(0.0, 0.0, 0.0);
    }
    const float centerDepth = asfloat(centerSurf.x);
    const float3 centerNormal = unpackOct16(centerSurf.y);
    const float invDepth = 1.0 / max(centerDepth, 1.0e-4);

    const bool fillSpecDist = targets.specularHitDistanceStorage != kNoneIndex;
    const bool fillDiffDist = targets.diffuseHitDistanceStorage != kNoneIndex;
    const bool fillReflMv = targets.reflectionMotionVectorsStorage != kNoneIndex;

    static const int2 kOffsets[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
    float3 sum = float3(0.0, 0.0, 0.0);
    float wSum = 0.0;
    float specDistSum = 0.0;
    float specDistWSum = 0.0;
    float diffDistSum = 0.0;
    float diffDistWSum = 0.0;
    float2 reflMvSum = float2(0.0, 0.0);
    float3 fallbackSum = float3(0.0, 0.0, 0.0);
    float fallbackSpecDistSum = 0.0;
    float fallbackSpecDistCount = 0.0;
    float fallbackDiffDistSum = 0.0;
    float fallbackDiffDistCount = 0.0;
    float2 fallbackReflMvSum = float2(0.0, 0.0);
    float fallbackCount = 0.0;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const int2 nb = clamp(pixel + kOffsets[i], int2(0, 0), maxPx);
        const float4 nbInd = tex2D(targets.indirectRadianceSampled).Load(int3(nb, 0));
        if (nbInd.a < 0.5 || !all(isfinite(nbInd.rgb)))
        {
            continue;
        }
        const float nbSpecDist =
            fillSpecDist ? storageTex2D<float, kImageFormatR16f>(targets.specularHitDistanceStorage)[nb] : 0.0;
        const float nbDiffDist =
            fillDiffDist ? storageTex2D<float, kImageFormatR16f>(targets.diffuseHitDistanceStorage)[nb] : 0.0;
        const bool validSpecDist = fillSpecDist && nbSpecDist > 0.0 && isfinite(nbSpecDist);
        const bool validDiffDist = fillDiffDist && nbDiffDist > 0.0 && isfinite(nbDiffDist);
        const float2 nbReflMv =
            fillReflMv ? storageTex2D<float2, kImageFormatRg16f>(targets.reflectionMotionVectorsStorage)[nb]
                       : float2(0.0, 0.0);
        fallbackSum += nbInd.rgb;
        if (validSpecDist)
        {
            fallbackSpecDistSum += nbSpecDist;
            fallbackSpecDistCount += 1.0;
        }
        if (validDiffDist)
        {
            fallbackDiffDistSum += nbDiffDist;
            fallbackDiffDistCount += 1.0;
        }
        fallbackReflMvSum += nbReflMv;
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
        sum += nbInd.rgb * w;
        if (validSpecDist)
        {
            specDistSum += nbSpecDist * w;
            specDistWSum += w;
        }
        if (validDiffDist)
        {
            diffDistSum += nbDiffDist * w;
            diffDistWSum += w;
        }
        reflMvSum += nbReflMv * w;
        wSum += w;
    }
    const bool useWeighted = wSum > 1.0e-5;
    if (useWeighted || fallbackCount > 0.0)
    {
        const float invNorm = useWeighted ? (1.0 / wSum) : (1.0 / fallbackCount);
        if (fillSpecDist && (specDistWSum > 1.0e-5 || fallbackSpecDistCount > 0.0))
        {
            const float d = specDistWSum > 1.0e-5
                ? (specDistSum / specDistWSum)
                : (fallbackSpecDistSum / fallbackSpecDistCount);
            storageTex2D<float, kImageFormatR16f>(targets.specularHitDistanceStorage)[pixel] =
                isfinite(d) ? clamp(d, 0.0, kMaxSpecularHitDistance) : 0.0;
        }
        if (fillDiffDist && (diffDistWSum > 1.0e-5 || fallbackDiffDistCount > 0.0))
        {
            const float d = diffDistWSum > 1.0e-5
                ? (diffDistSum / diffDistWSum)
                : (fallbackDiffDistSum / fallbackDiffDistCount);
            storageTex2D<float, kImageFormatR16f>(targets.diffuseHitDistanceStorage)[pixel] =
                isfinite(d) ? clamp(d, 0.0, kMaxSpecularHitDistance) : 0.0;
        }
        if (fillReflMv)
        {
            const float2 mv = (useWeighted ? reflMvSum : fallbackReflMvSum) * invNorm;
            storageTex2D<float2, kImageFormatRg16f>(targets.reflectionMotionVectorsStorage)[pixel] =
                all(isfinite(mv)) ? mv : tex2D(targets.current.sampled[kGuideMotion]).Load(int3(pixel, 0)).xy;
        }
        return (useWeighted ? sum : fallbackSum) * invNorm;
    }
    return float3(0.0, 0.0, 0.0);
}

// M9F Phase D C8: smooth soft-knee clamp of indirect radiance against 5-tap spatial median luminance.
// Under C9 checkerboard indirect, always sample 4 traced neighbors: diagonals (±1, ±1) for traced pixels (same parity)
// and cardinals (±1, 0)/(0, ±1) for skipped pixels (opposite parity) so unfilled zeros never poison the median.
// 2nd-largest finite luminance among the 8 surrounding 3x3 neighbors: preserves 1px thin rims and shadow edges
// (where >= 2 neighbors share the lit feature) while catching isolated 1/pdf stochastic fireflies.
void secondMax3x3Luminances(GpuTargets targets, int2 pixel, bool isDirectEnabled, bool isIndirectEnabled,
                            out float outDirectTop2, out float outIndirectTop2)
{
    const int2 maxPx = int2(targets.renderSize) - 1;
    float dTop1 = 0.0;
    float dTop2 = 0.0;
    float iTop1 = 0.0;
    float iTop2 = 0.0;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            if (dx == 0 && dy == 0)
            {
                continue;
            }
            const int2 nb = clamp(pixel + int2(dx, dy), int2(0, 0), maxPx);
            if (isDirectEnabled)
            {
                const float dl = lum(tex2D(targets.directRadianceSampled).Load(int3(nb, 0)).rgb);
                if (isfinite(dl))
                {
                    if (dl > dTop1)
                    {
                        dTop2 = dTop1;
                        dTop1 = dl;
                    }
                    else if (dl > dTop2)
                    {
                        dTop2 = dl;
                    }
                }
            }
            if (isIndirectEnabled)
            {
                const float4 nbInd = tex2D(targets.indirectRadianceSampled).Load(int3(nb, 0));
                if (!kGameIndirectCheckerboardSpec || nbInd.a >= 0.5)
                {
                    const float il = lum(nbInd.rgb);
                    if (isfinite(il))
                    {
                        if (il > iTop1)
                        {
                            iTop2 = iTop1;
                            iTop1 = il;
                        }
                        else if (il > iTop2)
                        {
                            iTop2 = il;
                        }
                    }
                }
            }
        }
    }
    outDirectTop2 = dTop2;
    outIndirectTop2 = iTop2;
}

float3 softClampByNeighbor(float3 radiance, float top2Lum, float mult, float minFloor)
{
    if (!(mult > 0.0))
    {
        return radiance;
    }
    const float threshold = max(top2Lum * mult, minFloor);
    return softKneeClampRadiance(radiance, threshold);
}

// the 3x3 neighbors' mean luminance of this frame's noisy input, the center excluded
float neighborLuminance(GpuTargets targets, int2 pixel, bool isDirectEnabled, bool isIndirectEnabled)
{
    float directTotal = 0.0;
    float directCount = 0.0;
    float indirectTotal = 0.0;
    float indirectCount = 0.0;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            const int2 neighbor = pixel + int2(x, y);
            if ((x == 0 && y == 0) || any(neighbor < 0) || any(neighbor >= int2(targets.renderSize)))
            {
                continue;
            }
            if (isDirectEnabled)
            {
                const float3 direct = tex2D(targets.directRadianceSampled).Load(int3(neighbor, 0)).rgb;
                if (all(isfinite(direct)))
                {
                    directTotal += lum(direct);
                    directCount += 1.0;
                }
            }
            if (isIndirectEnabled)
            {
                const float4 nbInd = tex2D(targets.indirectRadianceSampled).Load(int3(neighbor, 0));
                if ((!kGameIndirectCheckerboardSpec || nbInd.a >= 0.5) && all(isfinite(nbInd.rgb)))
                {
                    indirectTotal += lum(nbInd.rgb);
                    indirectCount += 1.0;
                }
            }
        }
    }
    const float directMean = directCount > 0.0 ? (directTotal / directCount) : 0.0;
    const float indirectMean = indirectCount > 0.0 ? (indirectTotal / indirectCount) : 0.0;
    return directMean + indirectMean;
}

// the largest luminance of DLSS-RR's last output around where this pixel was last frame; < 0 without one
float historyLuminance(GpuFrameRoot root, GpuTargets targets, int2 pixel)
{
    if ((root.frameFlags & kFrameFlagDlssHistoryValid) == 0)
    {
        return -1.0;
    }
    const float2 motion = tex2D(targets.current.sampled[kGuideMotion]).Load(int3(pixel, 0)).xy;
    const float2 previous = (float2(pixel) + 0.5 + motion) / float2(targets.renderSize);
    if (any(previous < 0.0) || any(previous >= 1.0))
    {
        return -1.0;
    }
    const int2 center = int2(previous * float2(targets.displaySize));
    float largest = 0.0;
    bool hasFiniteSample = false;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            const int2 texel = clamp(center + int2(x, y), int2(0, 0), int2(targets.displaySize) - 1);
            const float3 sample = tex2D(targets.upscaledSampled).Load(int3(texel, 0)).rgb;
            if (all(isfinite(sample)))
            {
                largest = max(largest, lum(sample));
                hasFiniteSample = true;
            }
        }
    }
    if (!hasFiniteSample)
    {
        return -1.0;
    }
    // the output carries the input scale
    return root.exposure != 1.0 ? largest / max(root.exposure, 1e-6) : largest;
}

// full_testing T11: the lighting's luminance held to root.preDenoiserClamp times the reference, emission untouched
float3 clampLighting(GpuFrameRoot root, GpuTargets targets, int2 pixel, float3 lighting, bool isDirectEnabled,
                     bool isIndirectEnabled)
{
    const float reference = (root.frameFlags & kFrameFlagPreDenoiserClampNeighbors) != 0
        ? neighborLuminance(targets, pixel, isDirectEnabled, isIndirectEnabled)
        : historyLuminance(root, targets, pixel);
    const float luminance = lum(lighting);
    const float bound = root.preDenoiserClamp * reference;
    return reference > 0.0 && luminance > bound ? lighting * (bound / luminance) : lighting;
}

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

[shader("compute")]
[numthreads(kCombineTile, kCombineTile, 1)]
void combineMain(uint3 id : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    if (any(id.xy >= targets.renderSize))
    {
        return;
    }
    const float3 emissive = tex2D(targets.current.sampled[kGuideEmissive]).Load(int3(id.xy, 0)).rgb;
    float3 color;
    if ((root.frameFlags & kFrameFlagCleanDlssInput) != 0)
    {
        // ENGINE_DLSS_CHECK (m8 I14 F25): noise-free analytical radiance identical across guide-perturbation controls
        float3 normal = tex2D(targets.current.sampled[kGuideNormalRoughness]).Load(int3(id.xy, 0)).xyz;
        if ((root.frameFlags & kFrameFlagInvertDlssNormal) != 0)
        {
            normal = -normal;
        }
        const float3 albedo = tex2D(targets.current.sampled[kGuideDiffuseAlbedo]).Load(int3(id.xy, 0)).rgb;
        const float3 lightDir = normalize(float3(0.4, 0.8, 0.3));
        const bool hasSurface = dot(normal, normal) > 0.0;
        color = hasSurface ? albedo * (0.25 + 0.75 * saturate(dot(normal, lightDir))) + emissive : float3(0.0, 0.0, 0.0);
    }
    else
    {
        const bool isDirectEnabled =
            kCombineDirectSpec == 2u
                ? ((root.frameFlags & (kFrameFlagDirectDisabled | kFrameFlagDlssInputIndirectOnly)) == 0)
                : (kCombineDirectSpec == 1u);
        const bool isIndirectEnabled =
            kCombineIndirectSpec == 2u
                ? ((root.frameFlags & (kFrameFlagIndirectDisabled | kFrameFlagDlssInputDirectOnly)) == 0)
                : (kCombineIndirectSpec == 1u);
        float3 direct = isDirectEnabled
            ? tex2D(targets.directRadianceSampled).Load(int3(id.xy, 0)).rgb
            : float3(0.0, 0.0, 0.0);
        float3 indirect = float3(0.0, 0.0, 0.0);
        if (isIndirectEnabled)
        {
            const float4 indSample = tex2D(targets.indirectRadianceSampled).Load(int3(id.xy, 0));
            const bool isSkippedCheckerboard = kGameIndirectCheckerboardSpec && indSample.a < 0.5;
            if (isSkippedCheckerboard)
            {
                indirect = fillCheckerboardIndirect(targets, int2(id.xy));
            }
            else
            {
                indirect = indSample.rgb;
            }
        }
        if (kCombineSoftClampSpec)
        {
            const float rawExposure =
                WaveIsFirstLane() ? storageTex2D<float, kImageFormatR32f>(targets.exposureStorage)[uint2(0, 0)] : 0.0;
            const float exposureVal = WaveReadLaneFirst(rawExposure);
            const float safeInvExp = 1.0 / ((isfinite(exposureVal) && exposureVal > 1.0e-4) ? exposureVal : 1.0);
            const float mult = gamePreDenoiserSoftClamp(root);
            if (mult > 0.0)
            {
                const uint surfW = uint4Tex2D(targets.current.sampled[kGuideSurface]).Load(int3(id.xy, 0)).w;
                const uint matCode = surfW >> 24u;
                const float linearRoughness = matCode > 0u ? float(matCode - 1u) * (1.0 / 254.0) : 1.0;
                const float indirectFloor = lerp(0.6, 10.0, linearRoughness * linearRoughness) * safeInvExp;
                const float directFloor = indirectFloor * 2.0;
                float directTop2;
                float indirectTop2;
                secondMax3x3Luminances(targets, int2(id.xy), isDirectEnabled, isIndirectEnabled, directTop2,
                                       indirectTop2);
                if (isDirectEnabled)
                {
                    direct = softClampByNeighbor(direct, directTop2, mult * 2.0, directFloor);
                }
                if (isIndirectEnabled)
                {
                    indirect = softClampByNeighbor(indirect, indirectTop2, mult, indirectFloor);
                }
            }
        }
        float3 lighting = direct + indirect;
        if (root.preDenoiserClamp > 0.0)
        {
            lighting = clampLighting(root, targets, int2(id.xy), lighting, isDirectEnabled, isIndirectEnabled);
        }
        // the exposure after DLSS-RR meters its output, so a scale here changes only what the network sees
        color = lighting + emissive;
        if (root.exposure != 1.0)
        {
            color *= max(root.exposure, 1e-6);
        }
        const bool hasAccum =
            kCombineAccumulateSpec == 2u ? (targets.dlssInputAccumulationStorage != kNoneIndex)
                                         : (kCombineAccumulateSpec == 1u);
        if (hasAccum && targets.dlssInputAccumulationStorage != kNoneIndex)
        {
            const bool isAccumulating = (root.frameFlags & kFrameFlagDlssInputAccumulate) != 0;
            const bool isFrozen = (root.frameFlags & kFrameFlagDlssInputFrozen) != 0;
            if (isAccumulating || isFrozen)
            {
                let accumulation = storageTex2D<float4, kImageFormatRgba32f>(targets.dlssInputAccumulationStorage);
                const bool isRestarted = isAccumulating && (root.frameFlags & kFrameFlagHistoryReset) != 0;
                const float4 stored = accumulation[id.xy];
                float4 sum = isRestarted || !all(isfinite(stored)) ? float4(0.0, 0.0, 0.0, 0.0) : stored;
                if (isAccumulating && all(isfinite(color)))
                {
                    sum += float4(color, 1.0);
                    accumulation[id.xy] = sum;
                }
                color = sum.w > 0.0 ? sum.rgb / sum.w : color;
            }
            else if (root.inputHistoryWeight > 0.0)
            {
                // a still camera's exponential average; motion or a reset restarts it at this frame's value
                let average = storageTex2D<float4, kImageFormatRgba32f>(targets.dlssInputAccumulationStorage);
                const float2 motion = tex2D(targets.current.sampled[kGuideMotion]).Load(int3(id.xy, 0)).xy;
                // a still camera's motion is float noise of two separately computed matrices, not zero
                const bool isKept = (root.frameFlags & kFrameFlagHistoryReset) == 0 && all(abs(motion) < 0.01);
                const float4 history = average[id.xy];
                color = isKept && history.w > 0.0 && all(isfinite(history))
                    ? lerp(history.rgb, color, saturate(root.inputHistoryWeight))
                    : color;
                if (all(isfinite(color)))
                {
                    average[id.xy] = float4(color, 1.0);
                }
            }
        }
    }
    float3 clean = float3(isfinite(color.r) ? max(color.r, 0.0) : 0.0,
                          isfinite(color.g) ? max(color.g, 0.0) : 0.0,
                          isfinite(color.b) ? max(color.b, 0.0) : 0.0);
    const float maxChannel = max(clean.r, max(clean.g, clean.b));
    if (maxChannel > kMaxSpecularHitDistance)
    {
        clean *= (kMaxSpecularHitDistance / maxChannel);
    }
    storageTex2D<float4, kImageFormatRgba16f>(targets.noisyColorStorage)[id.xy] = float4(clean, 1.0);
}
