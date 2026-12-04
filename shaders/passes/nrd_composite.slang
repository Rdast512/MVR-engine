import types;
import core.binding;
import core.frame;
import lighting.nrd_common;

#include "lighting/rtxdi_bridge.slang"

// Re-modulates NRD RELAX diffuse and specular denoised radiance by identical material factors, restores scene-linear
// exposure, adds primary emission, and writes noisyColor for glass overlay + post-processing.

static const uint kNrdCompositeTile = 8;

[[vk::push_constant]] ConstantBuffer<NrdCompositePushData> push;

[shader("compute")]
[numthreads(kNrdCompositeTile, kNrdCompositeTile, 1)]
void nrdCompositeMain(uint3 id : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    rtxdiBridgeInit(root);
    const GpuTargets targets = loadTargets(root);
    if (any(id.xy >= targets.renderSize))
    {
        return;
    }
    const int2 pixel = int2(id.xy);
    const float3 emissive = tex2D(targets.current.sampled[kGuideEmissive]).Load(int3(pixel, 0)).rgb;

    float3 color = emissive;
    const RAB_Surface surface = RAB_GetGBufferSurface(pixel, false);
    if (RAB_IsSurfaceValid(surface) && surface.isLit)
    {
        const float3 diffRadiance = tex2D(push.inDiffSampled).Load(int3(pixel, 0)).rgb;
        const float3 specRadiance = tex2D(push.inSpecSampled).Load(int3(pixel, 0)).rgb;
        float3 diffFactor;
        float3 specFactor;
        nrdMaterialFactors(surface.normal, surface.viewDir, surface.diffuseAlbedo, surface.specularF0,
                           surface.roughness, diffFactor, specFactor);
        color += (diffRadiance * diffFactor + specRadiance * specFactor) * push.invPreExposure;
    }

    const float3 clean = float3(isfinite(color.r) ? max(color.r, 0.0) : 0.0,
                                isfinite(color.g) ? max(color.g, 0.0) : 0.0,
                                isfinite(color.b) ? max(color.b, 0.0) : 0.0);
    const float maxChannel = max(clean.r, max(clean.g, clean.b));
    const float3 clamped = maxChannel > 65504.0 ? clean * (65504.0 / maxChannel) : clean;
    storageTex2D<float4, kImageFormatRgba16f>(targets.noisyColorStorage)[id.xy] = float4(clamped, 1.0);
}
