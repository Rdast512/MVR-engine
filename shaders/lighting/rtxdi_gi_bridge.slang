#ifndef ENGINE_LIGHTING_RTXDI_GI_BRIDGE_SLANG
#define ENGINE_LIGHTING_RTXDI_GI_BRIDGE_SLANG

#include "core/frame.slang"
#include "core/math.slang"
#include "material/brdf.slang"
#include "raytracing/trace.slang"
#include "lighting/rtxdi_gi_common.slang"

#include <Rtxdi/Utils/RandomSamplerState.hlsli>

struct RtxdiGiPushData
{
    uint64_t frameRoot;
    uint64_t giConstants;
};

[[vk::push_constant]] ConstantBuffer<RtxdiGiPushData> giPush;

struct RtxdiGiNeighborOffsetView
{
    float2* ptr;
    uint capacity;

    __subscript(uint index) -> float2
    {
        get
        {
            if (ptr == (float2*)0 || index >= capacity)
            {
                return float2(0.0, 0.0);
            }
            return ptr[index];
        }
    }
};

static GpuFrameRoot gGiRoot;
static GpuCameraData gGiCamera;
static GpuTargets gGiTargets;
static RtxdiGiGpuConstants gRtxdiGi;
static RtxdiGiNeighborOffsetView gRtxdiGiNeighborOffsets;

#define RTXDI_NEIGHBOR_OFFSETS_BUFFER gRtxdiGiNeighborOffsets

void rabGiInitThreadState()
{
    gGiRoot = bdaPtr<GpuFrameRoot>(giPush.frameRoot)[0];
    gGiCamera = loadCamera(gGiRoot);
    gGiTargets = loadTargets(gGiRoot);
    gRtxdiGi = bdaPtr<RtxdiGiGpuConstants>(giPush.giConstants)[0];
    gRtxdiGiReservoirs = rtxdiGiMakeReservoirView(gRtxdiGi);
    gRtxdiGiNeighborOffsets.ptr = bdaPtr<float2>(gRtxdiGi.neighborOffsetsBuffer);
    gRtxdiGiNeighborOffsets.capacity = gRtxdiGi.neighborOffsetCapacity;
}

struct RAB_Material
{
    float3 diffuseAlbedo;
    float3 f0;
    float roughness;
    uint flags;
};

RAB_Material RAB_EmptyMaterial()
{
    RAB_Material m;
    m.diffuseAlbedo = float3(0.0, 0.0, 0.0);
    m.f0 = float3(0.0, 0.0, 0.0);
    m.roughness = 1.0;
    m.flags = 0u;
    return m;
}

bool RAB_AreMaterialsSimilar(RAB_Material a, RAB_Material b)
{
    if (abs(a.roughness - b.roughness) > 0.25)
    {
        return false;
    }
    const float diffLumA = brdfLuminance(a.diffuseAlbedo);
    const float diffLumB = brdfLuminance(b.diffuseAlbedo);
    if (abs(diffLumA - diffLumB) > 0.35 * max(max(diffLumA, diffLumB), 0.1))
    {
        return false;
    }
    const float f0A = brdfMax3(a.f0);
    const float f0B = brdfMax3(b.f0);
    return abs(f0A - f0B) <= 0.35;
}

struct RAB_Surface
{
    float3 worldPos;
    float3 rayOriginOffset;
    float3 worldNormal;
    float3 worldGeoNormal;
    float3 viewDir;
    float viewDepth;
    bool valid;
    RAB_Material material;
};

RAB_Surface RAB_EmptySurface()
{
    RAB_Surface s;
    s.worldPos = float3(0.0, 0.0, 0.0);
    s.rayOriginOffset = float3(0.0, 0.0, 0.0);
    s.worldNormal = float3(0.0, 1.0, 0.0);
    s.worldGeoNormal = float3(0.0, 1.0, 0.0);
    s.viewDir = float3(0.0, 0.0, 1.0);
    s.viewDepth = 0.0;
    s.valid = false;
    s.material = RAB_EmptyMaterial();
    return s;
}

bool RAB_IsSurfaceValid(RAB_Surface surface)
{
    return surface.valid;
}

float3 RAB_GetSurfaceWorldPos(RAB_Surface surface)
{
    return surface.worldPos;
}

RAB_Material RAB_GetMaterial(RAB_Surface surface)
{
    return surface.material;
}

float3 RAB_GetSurfaceNormal(RAB_Surface surface)
{
    return surface.worldNormal;
}

float RAB_GetSurfaceLinearDepth(RAB_Surface surface)
{
    return surface.viewDepth;
}

int2 RAB_ClampSamplePositionIntoView(int2 pixelPos, bool prevFrame)
{
    const int maxX = max(int(gGiTargets.renderWidth) - 1, 0);
    const int maxY = max(int(gGiTargets.renderHeight) - 1, 0);
    return clamp(pixelPos, int2(0, 0), int2(maxX, maxY));
}

float3 rabGiReconstructWorldPos(int2 pixelPos, float viewDepth, bool prevFrame)
{
    const float2 uv = (float2(pixelPos) + float2(0.5, 0.5)) / float2(gGiTargets.renderWidth, gGiTargets.renderHeight);
    const float2 ndc = uv * 2.0 - 1.0;
    const float4x4 invProj = prevFrame ? gGiCamera.prevJitteredInvProj : gGiCamera.jitteredInvProj;
    const float4x4 invView = prevFrame ? gGiCamera.prevInvView : gGiCamera.invView;
    const float4 viewNear = mul(invProj, float4(ndc, 1.0, 1.0));
    const float3 viewRay = viewNear.xyz / max(abs(viewNear.w), 1e-6) * (viewNear.w >= 0.0 ? 1.0 : -1.0);
    const float3 viewPos = viewRay * (viewDepth / max(-viewRay.z, 1e-6));
    return mul(invView, float4(viewPos, 1.0)).xyz;
}

RAB_Surface RAB_GetGBufferSurface(int2 pixelPos, bool prevFrame)
{
    if (prevFrame && (gRtxdiGi.flags & kRtxdiGiFlagHistoryValid) == 0u)
    {
        return RAB_EmptySurface();
    }
    if (pixelPos.x < 0 || pixelPos.y < 0 ||
        pixelPos.x >= int(gGiTargets.renderWidth) || pixelPos.y >= int(gGiTargets.renderHeight))
    {
        return RAB_EmptySurface();
    }

    const uint surfTex = prevFrame ? gGiTargets.prevSurfaceSampled : gGiTargets.surfaceSampled;
    const uint diffTex = prevFrame ? gGiTargets.prevDiffuseAlbedoSampled : gGiTargets.diffuseAlbedoSampled;
    if (surfTex == kNoneIndex || diffTex == kNoneIndex)
    {
        return RAB_EmptySurface();
    }

    const uint4 surf = tex2DUint4(surfTex).Load(int3(pixelPos, 0));
    const uint surfFlags = unpackSurfaceFlags(surf.w);
    if ((surfFlags & kSurfaceFlagValid) == 0u || (surfFlags & kSurfaceFlagUnlit) != 0u)
    {
        return RAB_EmptySurface();
    }

    const float viewDepth = asfloat(surf.x);
    if (viewDepth <= 0.0 || !isfinite(viewDepth))
    {
        return RAB_EmptySurface();
    }

    const float3 worldPos = rabGiReconstructWorldPos(pixelPos, viewDepth, prevFrame);
    const float3 eyePos = prevFrame ? gGiCamera.prevCameraPos : gGiCamera.cameraPos;
    const float3 toEye = eyePos - worldPos;
    const float eyeLen2 = dot(toEye, toEye);
    const float3 viewDir = (eyeLen2 > 1e-12) ? (toEye * rsqrt(eyeLen2)) : float3(0.0, 0.0, 1.0);

    float3 shadingN = unpackOct16Normal(surf.y);
    float3 geoN = unpackOct16Normal(surf.z);
    if (dot(geoN, viewDir) < 0.0)
    {
        geoN = -geoN;
    }
    if (dot(shadingN, geoN) < 0.0)
    {
        shadingN = -shadingN;
    }

    RAB_Surface s;
    s.worldPos = worldPos;
    s.rayOriginOffset = offsetRayOrigin(worldPos, geoN);
    s.worldNormal = shadingN;
    s.worldGeoNormal = geoN;
    s.viewDir = viewDir;
    s.viewDepth = viewDepth;
    s.valid = true;
    s.material.diffuseAlbedo = tex2D(diffTex).Load(int3(pixelPos, 0)).rgb;
    s.material.f0 = unpackSurfaceF0(surf.w);
    s.material.roughness = max(unpackSurfaceRoughness(surf.w), 0.045);
    s.material.flags = surfFlags;
    return s;
}

float RAB_GetGISampleTargetPdfForSurface(float3 samplePosition, float3 sampleRadiance, RAB_Surface surface)
{
    if (!surface.valid)
    {
        return 0.0;
    }
    const float3 toSample = samplePosition - surface.worldPos;
    const float dist2 = dot(toSample, toSample);
    if (dist2 <= 1e-8)
    {
        return 0.0;
    }
    const float3 wi = toSample * rsqrt(dist2);
    const float nDotL = dot(surface.worldNormal, wi);
    if (nDotL <= 0.0 || dot(surface.worldGeoNormal, wi) <= 0.0)
    {
        return 0.0;
    }
    const BrdfEval brdf = evalBrdfSplit(surface.worldNormal, surface.material.diffuseAlbedo, surface.material.f0,
                                        surface.material.roughness, surface.viewDir, wi);
    const float3 contrib = brdf.total() * nDotL * max(sampleRadiance, float3(0.0, 0.0, 0.0));
    const float lum = brdfLuminance(contrib);
    return isfinite(lum) ? max(lum, 0.0) : 0.0;
}

bool RAB_ValidateGISampleWithJacobian(inout float jacobian)
{
    if (!isfinite(jacobian) || jacobian <= 0.0)
    {
        return false;
    }
    if (jacobian > 10.0 || jacobian < 0.1)
    {
        return false;
    }
    return true;
}

bool rabGiTraceVisibility(RAB_Surface surface, float3 samplePosition)
{
    if (!surface.valid)
    {
        return false;
    }
    const float3 toSample = samplePosition - surface.worldPos;
    const float dist2 = dot(toSample, toSample);
    if (dist2 <= 1e-8)
    {
        return false;
    }
    const float dist = sqrt(dist2);
    const float3 wi = toSample / dist;
    if (dot(surface.worldGeoNormal, wi) <= 0.0)
    {
        return false;
    }
    // Virtual sky hits live at primaryPos + dir * 1000.0; trace to farZ for sky, pull back 0.999 for finite surfaces
    const float tMax = (dist > 500.0) ? gGiCamera.farZ : max(dist * 0.999, 1e-4);
    return traceVisibility(gGiRoot.tlas, surface.rayOriginOffset, wi, 0.0, tMax);
}

bool RAB_GetConservativeVisibility(RAB_Surface surface, float3 samplePosition)
{
    return rabGiTraceVisibility(surface, samplePosition);
}

bool RAB_GetTemporalConservativeVisibility(RAB_Surface currentSurface, RAB_Surface temporalSurface,
                                           float3 samplePosition)
{
    return rabGiTraceVisibility(currentSurface, samplePosition);
}

#endif
