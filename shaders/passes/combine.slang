#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"
#include "raytracing/payload.slang"

// M4.4 Combine pass (engine_spec.md §11.6):
// Combines active lighting stages (Direct, Indirect, Emissive, optional Primary Cache, and procedural sky) with zero
// sampling of disabled stages. Material AO (diffuseAlbedo.a) modulates ONLY the primary radiance-cache query term
// (never direct lighting). Outputs combined linear HDR noisyColor (RGBA16F) and, when NRD ReBLUR/ReLAX is active,
// exposure-normalized combined demodulated diffuse/specular + hit distance for nrd_pack.slang.

static const uint kCombineFlagDirectActive       = 1u << 0;
static const uint kCombineFlagIndirectActive     = 1u << 1;
static const uint kCombineFlagPrimaryCacheActive = 1u << 2;
static const uint kCombineFlagSkyEnabled         = 1u << 3;
static const uint kCombineFlagOutputNrdDemod     = 1u << 4;

struct GpuCombineParams
{
    uint directRadianceSampled;
    uint indirectRadianceSampled;
    uint primaryCacheSampled;
    uint directDemodDiffSampled;

    uint directDemodSpecSampled;
    uint indirectDemodDiffSampled;
    uint indirectDemodSpecSampled;
    uint outNoisyColorStorage;

    uint outCombinedDemodDiffStorage;
    uint outCombinedDemodSpecStorage;
    uint flags;
    float demodExposure;

    float skyIntensity;
    uint pad0;
    uint pad1;
    uint pad2;

    float3 sunToLight;
    float pad3;
    float3 skyZenithColor;
    float pad4;
    float3 skyHorizonColor;
    float pad5;
    float3 sunRadiance;
    float pad6;
};

struct CombinePushData
{
    uint64_t frameRoot;
    uint64_t combineParams;
};

[[vk::push_constant]] ConstantBuffer<CombinePushData> push;

float3 sanitizeColor(float3 c)
{
    return all(isfinite(c)) ? max(c, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void combineMain(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pix = tid.xy;
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    if (pix.x >= targets.renderWidth || pix.y >= targets.renderHeight)
    {
        return;
    }

    const GpuCombineParams params = bdaPtr<GpuCombineParams>(push.combineParams)[0];
    const bool directActive = (params.flags & kCombineFlagDirectActive) != 0u && params.directRadianceSampled != kNoneIndex;
    const bool indirectActive = (params.flags & kCombineFlagIndirectActive) != 0u && params.indirectRadianceSampled != kNoneIndex;
    const bool primaryCacheActive =
        (params.flags & kCombineFlagPrimaryCacheActive) != 0u && params.primaryCacheSampled != kNoneIndex;
    const bool skyEnabled = (params.flags & kCombineFlagSkyEnabled) != 0u && params.skyIntensity > 0.0;
    const bool outputNrd = (params.flags & kCombineFlagOutputNrdDemod) != 0u &&
        params.outCombinedDemodDiffStorage != kNoneIndex && params.outCombinedDemodSpecStorage != kNoneIndex;

    const uint4 surfWord = tex2DUint4(targets.surfaceSampled).Load(int3(int2(pix), 0));
    const uint surfFlags = unpackSurfaceFlags(surfWord.w);
    const bool validSurface = (surfFlags & kSurfaceFlagValid) != 0u;
    const bool unlitSurface = (surfFlags & kSurfaceFlagUnlit) != 0u;

    // Background / unlit pixel
    if (!validSurface || unlitSurface)
    {
        float3 bgColor = float3(0.0, 0.0, 0.0);
        if (unlitSurface)
        {
            if (targets.emissiveSampled != kNoneIndex)
            {
                bgColor = sanitizeColor(tex2D(targets.emissiveSampled).Load(int3(int2(pix), 0)).rgb);
            }
        }
        else if (skyEnabled)
        {
            const GpuCameraData camera = loadCamera(root);
            float3 rayOrigin;
            float3 rayDir;
            float tNear;
            float tFar;
            computePrimaryRay(camera, pix, uint2(targets.renderWidth, targets.renderHeight), rayOrigin, rayDir,
                              tNear, tFar);
            bgColor = sanitizeColor(ptEvalProceduralSky(rayDir, params.sunToLight, params.skyZenithColor,
                                                        params.skyHorizonColor, params.skyIntensity, true,
                                                        params.sunRadiance));
        }

        rwTex2DFloat4(params.outNoisyColorStorage)[pix] = float4(bgColor, 0.0);
        if (outputNrd)
        {
            rwTex2DFloat4(params.outCombinedDemodDiffStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
            rwTex2DFloat4(params.outCombinedDemodSpecStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
        }
        return;
    }

    // Valid lit primary surface: sample ONLY enabled lighting stages
    float3 combinedHdr = float3(0.0, 0.0, 0.0);
    float hitDist = 0.0;

    if (directActive)
    {
        // directRadiance already includes emissive when DirectLighting is active
        combinedHdr += sanitizeColor(tex2D(params.directRadianceSampled).Load(int3(int2(pix), 0)).rgb);
    }
    else if (targets.emissiveSampled != kNoneIndex)
    {
        combinedHdr += sanitizeColor(tex2D(targets.emissiveSampled).Load(int3(int2(pix), 0)).rgb);
    }

    if (indirectActive)
    {
        const float4 ind = tex2D(params.indirectRadianceSampled).Load(int3(int2(pix), 0));
        combinedHdr += sanitizeColor(ind.rgb);
        hitDist = isfinite(ind.a) ? max(ind.a, 0.0) : 0.0;
    }

    float3 primaryCacheMod = float3(0.0, 0.0, 0.0);
    float4 diffAlbedoAo = float4(0.03, 0.03, 0.03, 1.0);
    if (primaryCacheActive)
    {
        if (targets.diffuseAlbedoSampled != kNoneIndex)
        {
            diffAlbedoAo = tex2D(targets.diffuseAlbedoSampled).Load(int3(int2(pix), 0));
        }
        // Material AO (diffuseAlbedo.a) modulates ONLY the primary radiance-cache query term (never direct lighting)
        const float materialAo = saturate(diffAlbedoAo.a);
        const float3 pc = sanitizeColor(tex2D(params.primaryCacheSampled).Load(int3(int2(pix), 0)).rgb);
        primaryCacheMod = pc * materialAo;
        combinedHdr += primaryCacheMod;
    }

    rwTex2DFloat4(params.outNoisyColorStorage)[pix] = float4(combinedHdr, hitDist);

    if (outputNrd)
    {
        float4 rawDiff = float4(0.0, 0.0, 0.0, 0.0);
        float4 rawSpec = float4(0.0, 0.0, 0.0, 0.0);

        if (directActive && params.directDemodDiffSampled != kNoneIndex && params.directDemodSpecSampled != kNoneIndex)
        {
            rawDiff = tex2D(params.directDemodDiffSampled).Load(int3(int2(pix), 0));
            rawSpec = tex2D(params.directDemodSpecSampled).Load(int3(int2(pix), 0));
            rawDiff.rgb = sanitizeColor(rawDiff.rgb);
            rawSpec.rgb = sanitizeColor(rawSpec.rgb);
            rawDiff.w = isfinite(rawDiff.w) ? max(rawDiff.w, 0.0) : 0.0;
            rawSpec.w = isfinite(rawSpec.w) ? max(rawSpec.w, 0.0) : 0.0;
        }

        if (indirectActive && params.indirectDemodDiffSampled != kNoneIndex &&
            params.indirectDemodSpecSampled != kNoneIndex)
        {
            float4 indDiff = tex2D(params.indirectDemodDiffSampled).Load(int3(int2(pix), 0));
            float4 indSpec = tex2D(params.indirectDemodSpecSampled).Load(int3(int2(pix), 0));
            indDiff.rgb = sanitizeColor(indDiff.rgb);
            indSpec.rgb = sanitizeColor(indSpec.rgb);
            indDiff.w = isfinite(indDiff.w) ? max(indDiff.w, 0.0) : 0.0;
            indSpec.w = isfinite(indSpec.w) ? max(indSpec.w, 0.0) : 0.0;

            const float dLum0 = dot(rawDiff.rgb, float3(0.2126, 0.7152, 0.0722));
            const float dLum1 = dot(indDiff.rgb, float3(0.2126, 0.7152, 0.0722));
            const float sLum0 = dot(rawSpec.rgb, float3(0.2126, 0.7152, 0.0722));
            const float sLum1 = dot(indSpec.rgb, float3(0.2126, 0.7152, 0.0722));

            rawDiff.rgb += indDiff.rgb;
            rawSpec.rgb += indSpec.rgb;
            rawDiff.w = (dLum0 + dLum1 > 1e-5) ? ((rawDiff.w * dLum0 + indDiff.w * dLum1) / (dLum0 + dLum1))
                                               : max(rawDiff.w, indDiff.w);
            rawSpec.w = (sLum0 + sLum1 > 1e-5) ? ((rawSpec.w * sLum0 + indSpec.w * sLum1) / (sLum0 + sLum1))
                                               : max(rawSpec.w, indSpec.w);
        }

        if (primaryCacheActive && any(primaryCacheMod > float3(0.0, 0.0, 0.0)))
        {
            const float3 diffFactor = max(diffAlbedoAo.rgb, float3(0.03, 0.03, 0.03));
            rawDiff.rgb += (primaryCacheMod / diffFactor) * params.demodExposure;
            if (rawDiff.w <= 0.0)
            {
                rawDiff.w = 1.0;
            }
        }

        rwTex2DFloat4(params.outCombinedDemodDiffStorage)[pix] = rawDiff;
        rwTex2DFloat4(params.outCombinedDemodSpecStorage)[pix] = rawSpec;
    }
}
