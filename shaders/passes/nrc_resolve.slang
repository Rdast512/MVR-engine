#define ENABLE_NRC 1
#define NRC_QUERY 1

#include "types.slang"
#include "core/binding.slang"
#include "core/debug.slang"
#include "core/frame.slang"
#include "gi/nrc.slang"
#include "lighting/rtxdi_gi_common.slang"
#include "raytracing/payload.slang"

// M4.2/M4.4 Custom NRC 0.16 BDA resolve pass.
// Reads QueryPathInfo + QueryRadiance (12-byte scalar float3 stride), unpacks inferred multi-bounce radiance,
// and adds prefixThroughput * queryRadiance into indirectRadiance + optional NRD demod diff/spec, OR adds into
// the initial ReSTIR GI reservoir, OR writes primary-cache irradiance / DebugView::NrcCache / DebugView::RtIndirect.

static const uint kNrcResolveFlagWriteNrdDemod     = 1u << 0;
static const uint kNrcResolveFlagWriteDebugView    = 1u << 1;
static const uint kNrcResolveFlagDirectCacheView   = 1u << 2;
static const uint kNrcResolveFlagFireflyClamp      = 1u << 3;
static const uint kNrcResolveFlagWriteGiReservoir  = 1u << 4;

struct NrcResolvePushData
{
    uint64_t frameRoot;
    uint64_t nrcData;
    uint64_t giConstants;
    uint indirectRadianceStorage;
    uint primaryCacheStorage;
    uint indirectDemodDiffStorage;
    uint indirectDemodSpecStorage;
    uint indirectDiffFracSampled;
    uint flags;
    float demodExposure;
    float maxBounceRadiance;
};

[[vk::push_constant]] ConstantBuffer<NrcResolvePushData> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void nrcResolveMain(uint3 tid : SV_DispatchThreadID)
{
    if (push.nrcData == 0)
    {
        return;
    }

    const uint2 pix = tid.xy;
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    if (pix.x >= targets.renderWidth || pix.y >= targets.renderHeight)
    {
        return;
    }

    const GpuNrcData nrcData = nrcLoadData(push.nrcData);
    const bool directCacheView = (push.flags & kNrcResolveFlagDirectCacheView) != 0u;
    const bool writeNrd = (push.flags & kNrcResolveFlagWriteNrdDemod) != 0u;
    const bool writeDebug = (push.flags & kNrcResolveFlagWriteDebugView) != 0u;
    const bool applyClamp = (push.flags & kNrcResolveFlagFireflyClamp) != 0u && push.maxBounceRadiance > 0.0;
    const bool writeGiReservoir = (push.flags & kNrcResolveFlagWriteGiReservoir) != 0u && push.giConstants != 0;

    const uint pathIdx =
        NrcCalculateQueryPathIndex(nrcData.constants.frameDimensions, pix, 0u, nrcData.constants.samplesPerPixel);
    const NrcPackedQueryPathInfo packedPath = bdaPtr<NrcPackedQueryPathInfo>(nrcData.queryPathInfoAddress)[pathIdx];
    const NrcQueryPathInfo qPath = NrcUnpackQueryPathInfo(packedPath);

    float3 nrcContrib = float3(0.0, 0.0, 0.0);
    if (qPath.queryBufferIndex < nrcData.maxQueryCount)
    {
        const float3 rawRad = bdaPtr<float3>(nrcData.queryRadianceAddress)[qPath.queryBufferIndex];
        float3 unpacked = NrcUnpackQueryRadiance(nrcData.constants, rawRad);
        unpacked = all(isfinite(unpacked)) ? max(unpacked, float3(0.0, 0.0, 0.0)) : float3(0.0, 0.0, 0.0);
        const float3 prefix = all(isfinite(qPath.prefixThroughput))
                                  ? max(qPath.prefixThroughput, float3(0.0, 0.0, 0.0))
                                  : float3(0.0, 0.0, 0.0);
        nrcContrib = unpacked * prefix;
        if (applyClamp && !directCacheView)
        {
            nrcContrib = ptClampRadiance(nrcContrib, push.maxBounceRadiance);
        }
    }

    if (directCacheView)
    {
        if (push.primaryCacheStorage != kNoneIndex)
        {
            rwTex2DFloat4(push.primaryCacheStorage)[pix] = float4(nrcContrib, 0.0);
        }
        if (writeDebug && targets.resolvedColorStorage != kNoneIndex)
        {
            const float scale = debugScale(root);
            const uint channel = debugChannel(root);
            const float3 outColor = debugApplyChannel(float4(nrcContrib * scale, 1.0), channel);
            rwTex2DFloat4(targets.resolvedColorStorage)[pix] = float4(outColor, 1.0);
        }
        return;
    }

    if (writeGiReservoir)
    {
        const RtxdiGiGpuConstants gi = bdaPtr<RtxdiGiGpuConstants>(push.giConstants)[0];
        gRtxdiGiReservoirs = rtxdiGiMakeReservoirView(gi);
        const uint2 resPos = RTXDI_PixelPosToReservoirPos(pix, gi.runtimeParams.activeCheckerboardField);
        RTXDI_GIReservoir res = RTXDI_LoadGIReservoir(gi.reservoirBufferParams, resPos,
                                                      gi.bufferIndices.secondarySurfaceReSTIRDIOutputBufferIndex);
        if (RTXDI_IsValidGIReservoir(res) && any(nrcContrib > float3(0.0, 0.0, 0.0)))
        {
            res.radiance = max(res.radiance + nrcContrib, float3(0.0, 0.0, 0.0));
            if (applyClamp)
            {
                res.radiance = ptClampRadiance(res.radiance, push.maxBounceRadiance);
            }
            RTXDI_StoreGIReservoir(res, gi.reservoirBufferParams, resPos,
                                   gi.bufferIndices.secondarySurfaceReSTIRDIOutputBufferIndex);
        }
        if (writeDebug && targets.resolvedColorStorage != kNoneIndex && debugMode(root) == kDebugViewNrcCache)
        {
            const float scale = debugScale(root);
            const uint channel = debugChannel(root);
            const float3 outColor = debugApplyChannel(float4(nrcContrib * scale, 1.0), channel);
            rwTex2DFloat4(targets.resolvedColorStorage)[pix] = float4(outColor, 1.0);
        }
        return;
    }

    float4 indirectVal = float4(0.0, 0.0, 0.0, 0.0);
    if (push.indirectRadianceStorage != kNoneIndex)
    {
        indirectVal = rwTex2DFloat4(push.indirectRadianceStorage)[pix];
        indirectVal.rgb = max(indirectVal.rgb + nrcContrib, float3(0.0, 0.0, 0.0));
        rwTex2DFloat4(push.indirectRadianceStorage)[pix] = indirectVal;
    }

    float3 diffFrac = float3(1.0, 1.0, 1.0);
    if (writeNrd && push.indirectDemodDiffStorage != kNoneIndex && push.indirectDemodSpecStorage != kNoneIndex &&
        any(nrcContrib > float3(0.0, 0.0, 0.0)))
    {
        if (push.indirectDiffFracSampled != kNoneIndex)
        {
            diffFrac = saturate(tex2D(push.indirectDiffFracSampled).Load(int3(int2(pix), 0)).rgb);
        }
        const float3 nrcDiff = nrcContrib * diffFrac;
        const float3 nrcSpec = nrcContrib * (float3(1.0, 1.0, 1.0) - diffFrac);

        const float3 diffAlbedo = (targets.diffuseAlbedoSampled != kNoneIndex)
                                      ? tex2D(targets.diffuseAlbedoSampled).Load(int3(int2(pix), 0)).rgb
                                      : float3(0.03, 0.03, 0.03);
        const float3 specGuide = (targets.specAlbedoSampled != kNoneIndex)
                                     ? tex2D(targets.specAlbedoSampled).Load(int3(int2(pix), 0)).rgb
                                     : float3(0.03, 0.03, 0.03);
        const float3 diffFactor = max(diffAlbedo, float3(0.03, 0.03, 0.03));
        const float3 specFactor = max(specGuide, float3(0.03, 0.03, 0.03));

        float4 demodDiff = rwTex2DFloat4(push.indirectDemodDiffStorage)[pix];
        demodDiff.rgb += (nrcDiff / diffFactor) * push.demodExposure;
        rwTex2DFloat4(push.indirectDemodDiffStorage)[pix] = demodDiff;

        float4 demodSpec = rwTex2DFloat4(push.indirectDemodSpecStorage)[pix];
        demodSpec.rgb += (nrcSpec / specFactor) * push.demodExposure;
        rwTex2DFloat4(push.indirectDemodSpecStorage)[pix] = demodSpec;
    }

    if (writeDebug && targets.resolvedColorStorage != kNoneIndex)
    {
        const uint mode = debugMode(root);
        const uint param = debugParam(root);
        const float scale = debugScale(root);
        const uint channel = debugChannel(root);
        float3 outColor = float3(0.0, 0.0, 0.0);

        if (mode == kDebugViewNrcCache)
        {
            outColor = debugApplyChannel(float4(nrcContrib * scale, 1.0), channel);
        }
        else if (mode == kDebugViewRtIndirect)
        {
            if (param == 3u)
            {
                outColor = debugHeatmap(indirectVal.a * 0.05 * scale);
            }
            else
            {
                outColor = debugApplyChannel(float4(indirectVal.rgb * scale, 1.0), channel);
            }
        }
        rwTex2DFloat4(targets.resolvedColorStorage)[pix] = float4(outColor, 1.0);
    }
}
