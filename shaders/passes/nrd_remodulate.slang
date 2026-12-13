#include "types.slang"
#include "core/binding.slang"
#include "core/frame.slang"
#include "core/math.slang"

#include <NRD.hlsli>

static const uint kNrdVariantReblur    = 0u;
static const uint kNrdVariantRelax     = 1u;
static const uint kNrdVariantReference = 2u;

struct NrdRemodulatePushData
{
    uint64_t frameRoot;
    uint inDiffDenoisedSampled;
    uint inSpecDenoisedSampled;
    uint outColorStorage;
    uint variant;
    float demodExposure;
    uint pad0;
};

[[vk::push_constant]] ConstantBuffer<NrdRemodulatePushData> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void nrdRemodulateMain(uint3 tid : SV_DispatchThreadID)
{
    const uint2 pix = tid.xy;
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    if (pix.x >= targets.renderWidth || pix.y >= targets.renderHeight)
    {
        return;
    }

    if (push.variant == kNrdVariantReference)
    {
        const float3 refHdr = tex2D(push.inDiffDenoisedSampled).Load(int3(int2(pix), 0)).rgb;
        const float3 safeRef = all(isfinite(refHdr)) ? max(refHdr, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
        rwTex2DFloat4(push.outColorStorage)[pix] = float4(safeRef, 1.0);
        return;
    }

    const uint4 surfWord = tex2DUint4(targets.surfaceSampled).Load(int3(int2(pix), 0));
    const uint surfFlags = unpackSurfaceFlags(surfWord.w);
    const float3 emissive = (targets.emissiveSampled != kNoneIndex)
                                ? tex2D(targets.emissiveSampled).Load(int3(int2(pix), 0)).rgb
                                : float3(0.0, 0.0, 0.0);

    if ((surfFlags & kSurfaceFlagValid) == 0u)
    {
        const float3 sky = (targets.noisyColorSampled != kNoneIndex)
                               ? tex2D(targets.noisyColorSampled).Load(int3(int2(pix), 0)).rgb
                               : float3(0.0, 0.0, 0.0);
        const float3 safeSky = all(isfinite(sky)) ? max(sky, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
        rwTex2DFloat4(push.outColorStorage)[pix] = float4(safeSky, 1.0);
        return;
    }
    if ((surfFlags & kSurfaceFlagUnlit) != 0u)
    {
        rwTex2DFloat4(push.outColorStorage)[pix] = float4(max(emissive, float3(0.0, 0.0, 0.0)), 1.0);
        return;
    }

    const float4 rawDiff = tex2D(push.inDiffDenoisedSampled).Load(int3(int2(pix), 0));
    const float4 rawSpec = tex2D(push.inSpecDenoisedSampled).Load(int3(int2(pix), 0));

    float3 diffUnpacked = float3(0.0, 0.0, 0.0);
    float3 specUnpacked = float3(0.0, 0.0, 0.0);
    if (push.variant == kNrdVariantReblur)
    {
        diffUnpacked = REBLUR_BackEnd_UnpackRadianceAndNormHitDist(rawDiff).rgb;
        specUnpacked = REBLUR_BackEnd_UnpackRadianceAndNormHitDist(rawSpec).rgb;
    }
    else
    {
        diffUnpacked = RELAX_BackEnd_UnpackRadiance(rawDiff).rgb;
        specUnpacked = RELAX_BackEnd_UnpackRadiance(rawSpec).rgb;
    }

    const float invExp = 1.0 / max(push.demodExposure, 1e-4);
    diffUnpacked = all(isfinite(diffUnpacked)) ? max(diffUnpacked * invExp, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
    specUnpacked = all(isfinite(specUnpacked)) ? max(specUnpacked * invExp, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);

    // Exact match to rtxdi_direct.slang demodulation factors
    const float3 diffGuide = tex2D(targets.diffuseAlbedoSampled).Load(int3(int2(pix), 0)).rgb;
    const float3 specGuide = tex2D(targets.specAlbedoSampled).Load(int3(int2(pix), 0)).rgb;
    const float3 diffFactor = max(diffGuide, float3(0.03, 0.03, 0.03));
    const float3 specFactor = max(specGuide, float3(0.03, 0.03, 0.03));

    const float3 hdr = diffUnpacked * diffFactor + specUnpacked * specFactor + max(emissive, float3(0.0, 0.0, 0.0));
    rwTex2DFloat4(push.outColorStorage)[pix] = float4(hdr, 1.0);
}
