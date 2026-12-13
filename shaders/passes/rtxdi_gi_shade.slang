#include "core/debug.slang"
#include "lighting/rtxdi_gi_bridge.slang"
#include "raytracing/payload.slang"

// M4.4 ReSTIR GI Final Shading Pass
// Reads final GI reservoir, traces optional final visibility ray, evaluates full glTF BSDF * cosTheta * radiance * W,
// and writes indirectRadiance, specHitDist, optional NRD demodulated diff/spec, and optional DebugView::RtIndirect.

[shader("compute")]
[numthreads(8, 8, 1)]
void rtxdiGiShadeMain(uint3 tid : SV_DispatchThreadID)
{
    rabGiInitThreadState();

    const uint2 pix = tid.xy;
    if (pix.x >= gGiTargets.renderWidth || pix.y >= gGiTargets.renderHeight)
    {
        return;
    }

    const bool writeNrd = (gRtxdiGi.flags & kRtxdiGiFlagWriteNrdDemod) != 0u;
    const bool writeDebug = (gRtxdiGi.flags & kRtxdiGiFlagWriteDebugView) != 0u;
    const bool applyClamp = (gRtxdiGi.flags & kRtxdiGiFlagFireflyClamp) != 0u && gRtxdiGi.maxBounceRadiance > 0.0;

    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pix), false);
    float3 indirectDiff = float3(0.0, 0.0, 0.0);
    float3 indirectSpec = float3(0.0, 0.0, 0.0);
    float hitDist = 0.0;
    float specHitDist = 0.0;

    if (RAB_IsSurfaceValid(surface))
    {
        const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, gRtxdiGi.runtimeParams.activeCheckerboardField);
        const RTXDI_GIReservoir reservoir = RTXDI_LoadGIReservoir(
            gRtxdiGi.reservoirBufferParams, resPos, gRtxdiGi.bufferIndices.finalShadingInputBufferIndex);

        if (RTXDI_IsValidGIReservoir(reservoir) && reservoir.weightSum > 0.0 && isfinite(reservoir.weightSum))
        {
            const float3 toSample = reservoir.position - surface.worldPos;
            const float dist2 = dot(toSample, toSample);
            if (dist2 > 1e-8)
            {
                const float dist = sqrt(dist2);
                const float3 wi = toSample / dist;
                const float nDotL = dot(surface.worldNormal, wi);
                if (nDotL > 0.0 && dot(surface.worldGeoNormal, wi) > 0.0)
                {
                    bool visible = true;
                    if (gRtxdiGi.finalShadingParams.enableFinalVisibility != 0u)
                    {
                        visible = rabGiTraceVisibility(surface, reservoir.position);
                    }
                    if (visible)
                    {
                        const BrdfEval brdf = evalBrdfSplit(surface.worldNormal, surface.material.diffuseAlbedo,
                                                            surface.material.f0, surface.material.roughness,
                                                            surface.viewDir, wi);
                        const float3 weightedRad = max(reservoir.radiance, float3(0.0, 0.0, 0.0)) *
                                                   (nDotL * reservoir.weightSum);
                        indirectDiff = brdf.diffuse * weightedRad;
                        indirectSpec = brdf.specular * weightedRad;

                        hitDist = (dist > 500.0) ? min(gGiCamera.farZ, 10000.0) : clamp(dist, 0.001, 65504.0);
                        if (brdfLuminance(indirectSpec) > 1e-6)
                        {
                            specHitDist = hitDist;
                        }
                    }
                }
            }
        }
    }

    indirectDiff = all(isfinite(indirectDiff)) ? max(indirectDiff, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
    indirectSpec = all(isfinite(indirectSpec)) ? max(indirectSpec, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);

    if (applyClamp)
    {
        indirectDiff = ptClampRadiance(indirectDiff, gRtxdiGi.maxBounceRadiance);
        indirectSpec = ptClampRadiance(indirectSpec, gRtxdiGi.maxBounceRadiance);
    }

    const float3 indirectTotal = indirectDiff + indirectSpec;
    if (gRtxdiGi.indirectRadianceStorage != kNoneIndex)
    {
        rwTex2DFloat4(gRtxdiGi.indirectRadianceStorage)[pix] = float4(indirectTotal, hitDist);
    }
    if (gRtxdiGi.specHitDistStorage != kNoneIndex)
    {
        rwTex2DFloat(gRtxdiGi.specHitDistStorage)[pix] = specHitDist;
    }

    if (writeNrd && gRtxdiGi.indirectDemodDiffStorage != kNoneIndex && gRtxdiGi.indirectDemodSpecStorage != kNoneIndex)
    {
        if (RAB_IsSurfaceValid(surface))
        {
            const float3 specGuide = (gGiTargets.specAlbedoSampled != kNoneIndex)
                                         ? tex2D(gGiTargets.specAlbedoSampled).Load(int3(int2(pix), 0)).rgb
                                         : surface.material.f0;
            const float3 diffFactor = max(surface.material.diffuseAlbedo, float3(0.03, 0.03, 0.03));
            const float3 specFactor = max(specGuide, float3(0.03, 0.03, 0.03));
            const float expScale = gRtxdiGi.demodExposure;
            const float diffHit = max(hitDist, 0.001);
            const float specHit = (specHitDist > 0.0) ? specHitDist : diffHit;
            rwTex2DFloat4(gRtxdiGi.indirectDemodDiffStorage)[pix] = float4((indirectDiff / diffFactor) * expScale, diffHit);
            rwTex2DFloat4(gRtxdiGi.indirectDemodSpecStorage)[pix] = float4((indirectSpec / specFactor) * expScale, specHit);
        }
        else
        {
            rwTex2DFloat4(gRtxdiGi.indirectDemodDiffStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
            rwTex2DFloat4(gRtxdiGi.indirectDemodSpecStorage)[pix] = float4(0.0, 0.0, 0.0, 0.0);
        }
    }

    if (writeDebug && gGiTargets.resolvedColorStorage != kNoneIndex)
    {
        const uint param = debugParam(gGiRoot);
        const float scale = debugScale(gGiRoot);
        const uint channel = debugChannel(gGiRoot);
        float3 outColor = float3(0.0, 0.0, 0.0);

        if (param == 1u)
        {
            outColor = debugApplyChannel(float4(indirectDiff * scale, 1.0), channel);
        }
        else if (param == 2u)
        {
            outColor = debugApplyChannel(float4(indirectSpec * scale, 1.0), channel);
        }
        else if (param == 3u)
        {
            outColor = debugHeatmap(specHitDist * 0.05 * scale);
        }
        else
        {
            outColor = debugApplyChannel(float4(indirectTotal * scale, 1.0), channel);
        }
        rwTex2DFloat4(gGiTargets.resolvedColorStorage)[pix] = float4(outColor, 1.0);
    }
}
