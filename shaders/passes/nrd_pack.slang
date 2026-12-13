#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"

#include <NRD.hlsli>

static const uint kNrdVariantReblur    = 0u;
static const uint kNrdVariantRelax     = 1u;
static const uint kNrdVariantReference = 2u;

struct NrdPackPushData
{
    uint64_t frameRoot;
    uint inRawDiffHitDistSampled;
    uint inRawSpecHitDistSampled;
    uint inIndirectDiffSampled;
    uint inIndirectSpecSampled;
    uint inNoisyColorSampled;
    uint outViewZStorage;
    uint outMvStorage;
    uint outDiffStorage;
    uint outSpecStorage;
    uint variant;
    float denoisingRange;
    uint pad0;
    uint pad1;
    uint pad2;
    float4 hitDistParams;
};

[[vk::push_constant]] ConstantBuffer<NrdPackPushData> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void nrdPackMain(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pix = tid.xy;
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    if (pix.x >= targets.renderWidth || pix.y >= targets.renderHeight)
    {
        return;
    }

    const uint4 surfWord = tex2DUint4(targets.surfaceSampled).Load(int3(int2(pix), 0));
    const uint surfFlags = unpackSurfaceFlags(surfWord.w);
    const bool validSurface = (surfFlags & kSurfaceFlagValid) != 0u && (surfFlags & kSurfaceFlagUnlit) == 0u;

    // Sky/unlit pixels get viewZ > denoisingRange so NRD skips them cleanly
    const float skyViewZ = push.denoisingRange * 2.0;
    const float viewZ = validSurface ? clamp(asfloat(surfWord.x), 1e-4, push.denoisingRange * 0.95) : skyViewZ;
    rwTex2DFloat(push.outViewZStorage)[pix] = viewZ;

    // NRD's prepass modifies IN_MV in-place (gInOut_Mv); copy GBuffer::motion into a dedicated NRD buffer
    const float4 mv = tex2D(targets.motionSampled).Load(int3(int2(pix), 0));
    rwTex2DFloat4(push.outMvStorage)[pix] = mv;

    if (push.variant == kNrdVariantReference)
    {
        const float3 noisy = (push.inNoisyColorSampled != kNoneIndex)
                                 ? tex2D(push.inNoisyColorSampled).Load(int3(int2(pix), 0)).rgb
                                 : float3(0.0, 0.0, 0.0);
        const float3 safeNoisy = all(isfinite(noisy)) ? max(noisy, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
        rwTex2DFloat4(push.outDiffStorage)[pix] = float4(safeNoisy, 1.0);
        return;
    }

    float4 rawDiff = (push.inRawDiffHitDistSampled != kNoneIndex)
                         ? tex2D(push.inRawDiffHitDistSampled).Load(int3(int2(pix), 0))
                         : float4(0.0, 0.0, 0.0, 0.0);
    float4 rawSpec = (push.inRawSpecHitDistSampled != kNoneIndex)
                         ? tex2D(push.inRawSpecHitDistSampled).Load(int3(int2(pix), 0))
                         : float4(0.0, 0.0, 0.0, 0.0);
    if (push.inIndirectDiffSampled != kNoneIndex && push.inIndirectSpecSampled != kNoneIndex)
    {
        const float4 indDiff = tex2D(push.inIndirectDiffSampled).Load(int3(int2(pix), 0));
        const float4 indSpec = tex2D(push.inIndirectSpecSampled).Load(int3(int2(pix), 0));
        const float dLum0 = dot(max(rawDiff.rgb, float3(0.0, 0.0, 0.0)), float3(0.2126, 0.7152, 0.0722));
        const float dLum1 = dot(max(indDiff.rgb, float3(0.0, 0.0, 0.0)), float3(0.2126, 0.7152, 0.0722));
        const float sLum0 = dot(max(rawSpec.rgb, float3(0.0, 0.0, 0.0)), float3(0.2126, 0.7152, 0.0722));
        const float sLum1 = dot(max(indSpec.rgb, float3(0.0, 0.0, 0.0)), float3(0.2126, 0.7152, 0.0722));
        rawDiff.rgb += indDiff.rgb;
        rawSpec.rgb += indSpec.rgb;
        rawDiff.w = (dLum0 + dLum1 > 1e-5) ? ((rawDiff.w * dLum0 + indDiff.w * dLum1) / (dLum0 + dLum1))
                                           : max(rawDiff.w, indDiff.w);
        rawSpec.w = (sLum0 + sLum1 > 1e-5) ? ((rawSpec.w * sLum0 + indSpec.w * sLum1) / (sLum0 + sLum1))
                                           : max(rawSpec.w, indSpec.w);
    }
    const float roughness = tex2D(targets.normalRoughnessSampled).Load(int3(int2(pix), 0)).w;

    float4 packedDiff = float4(0.0, 0.0, 0.0, 0.0);
    float4 packedSpec = float4(0.0, 0.0, 0.0, 0.0);

    if (validSurface)
    {
        if (push.variant == kNrdVariantReblur)
        {
            const float normDiffHit = REBLUR_FrontEnd_GetNormHitDist(rawDiff.w, viewZ, push.hitDistParams.xyz, 1.0);
            const float normSpecHit =
                REBLUR_FrontEnd_GetNormHitDist(rawSpec.w, viewZ, push.hitDistParams.xyz, saturate(roughness));
            packedDiff = REBLUR_FrontEnd_PackRadianceAndNormHitDist(rawDiff.rgb, normDiffHit, true);
            packedSpec = REBLUR_FrontEnd_PackRadianceAndNormHitDist(rawSpec.rgb, normSpecHit, true);
        }
        else
        {
            packedDiff = RELAX_FrontEnd_PackRadianceAndHitDist(rawDiff.rgb, rawDiff.w, true);
            packedSpec = RELAX_FrontEnd_PackRadianceAndHitDist(rawSpec.rgb, rawSpec.w, true);
        }
    }

    rwTex2DFloat4(push.outDiffStorage)[pix] = packedDiff;
    rwTex2DFloat4(push.outSpecStorage)[pix] = packedSpec;
}
