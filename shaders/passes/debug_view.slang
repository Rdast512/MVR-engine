import types;
import core.binding;
import core.frame;
import core.math;
import geometry.hit;
import geometry.surface;
import geometry.visbuffer;
import material.brdf;
import material.pbr;
import lighting.lights;

#include "lighting/rtxdi_bridge.slang"
#include "Rtxdi/DI/ReservoirStorage.hlsli"
#include "Rtxdi/GI/Reservoir.hlsli"
#include "gi/nrc_bridge.slang"
#include "gi/sharc_bridge.slang"

// the display image until lighting (M3): the albedo guide, or the selected debug view (src/render/debug_view.hpp)

static const uint kDebugViewTile = 8; // matches src/render/vk_renderer.cpp

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

// pcg: neighbouring ids map to unrelated colors
uint hashId(uint value)
{
    const uint state = value * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float3 idColor(uint id)
{
    const uint hash = hashId(id);
    const float hue = float(hash & 0xffffu) / 65535.0;
    const float saturation = 0.55 + 0.45 * float((hash >> 16) & 0xffu) / 255.0;
    const float3 rgb = saturate(abs(frac(hue + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0);
    return lerp(float3(1.0, 1.0, 1.0), rgb, saturation);
}

bool isIdView(uint mode)
{
    return mode >= kDebugViewMeshlets && mode <= kDebugViewCullPhase;
}

bool isRayView(uint mode)
{
    return mode >= kDebugViewRayMeshlets && mode <= kDebugViewRayShadingNormal;
}

// flat headlight from the geometric normal keeps the shape readable under flat colors
float headlight(float3 geoNormal, float3 view)
{
    return 0.35 + 0.65 * abs(dot(geoNormal, view));
}

// the id the geometry views color by, from the decoded payload
float3 idViewColor(uint mode, DrawContext draw, uint triangle)
{
    // model-relative: instances of one model show the same meshlet colors
    const uint meshletId = draw.visible.meshletRow;
    switch (mode)
    {
    case kDebugViewMeshlets:
        return idColor(meshletId);
    case kDebugViewPrimitives:
        // model-relative row, made distinct across models
        return idColor(draw.primitiveRow ^ (draw.nodeInstance.modelIndex * 0x9E3779B1u));
    case kDebugViewNodeInstances:
        return idColor(draw.visible.nodeInstanceIndex);
    case kDebugViewBins:
        // opaque one-sided grey, opaque two-sided green (alpha-tested lands in M6)
        return draw.isDoubleSided ? float3(0.3, 0.85, 0.35) : float3(0.7, 0.7, 0.7);
    case kDebugViewCullPhase:
        // early blue, late orange
        return draw.visibleRow >= draw.root.lateVisibleBase ? float3(1.0, 0.55, 0.1) : float3(0.25, 0.5, 1.0);
    default:
        return idColor((meshletId << kVisTriangleBits) | triangle);
    }
}

// a primary ray through the TLAS, colored like the raster view it must match (plan C3); black on a miss
float3 rayViewColor(uint mode, GpuFrameRoot root, GpuCameraData camera, uint2 pixel, float2 targetSize)
{
    const PrimaryRay primary = primaryRay(camera, pixel, targetSize);
    RayHit hit;
    if (!traceClosest(root, primary.ray, hit))
    {
        return float3(0.0, 0.0, 0.0);
    }
    const DecodedHit decoded = decodeHit(root, hit, primary.ray.Direction, primary.cone);
    if (mode == kDebugViewRayShadingNormal)
    {
        // ray-cone gradients: the normal map's mip comes from the cone, not from screen derivatives
        const GpuMaterial material = loadMaterial(root, materialRow(decoded.draw.primitive));
        return sampleMaterial(material, decoded.surface, 0.0).n * 0.5 + 0.5;
    }
    const uint rasterMode = mode == kDebugViewRayMeshlets ? kDebugViewMeshlets : kDebugViewNodeInstances;
    return idViewColor(rasterMode, decoded.draw, hit.triangle) *
        headlight(decoded.surface.geoNormal, -primary.ray.Direction);
}

float4 loadGuide(GpuGuideSet set, uint guide, uint2 pixel)
{
    return tex2D(set.sampled[guide]).Load(int3(pixel, 0));
}

uint4 loadSurfaceGuide(GpuGuideSet set, uint2 pixel)
{
    return uint4Tex2D(set.sampled[kGuideSurface]).Load(int3(pixel, 0));
}

// log-scaled linear depth, as passes/hiz_view.slang: near white, far black
float depthShade(float depth, GpuCameraData camera)
{
    const float linearZ = camera.nearZ * camera.farZ / (camera.nearZ + depth * (camera.farZ - camera.nearZ));
    return 1.0 - saturate(log(linearZ / camera.nearZ) / log(camera.farZ / camera.nearZ));
}

// this frame's albedo against last frame's at the reprojected position (spec/features/done/motion_vectors.md §5)
float3 reprojectionError(GpuTargets targets, uint2 pixel)
{
    const float2 motion = loadGuide(targets.current, kGuideMotion, pixel).xy;
    const float2 uv = (float2(pixel) + 0.5 + motion) / float2(targets.renderSize);
    const float3 previous = tex2D(targets.previous.sampled[kGuideDiffuseAlbedo])
                                .SampleLevel(samplerOf(targets.linearSampler), uv, 0.0)
                                .rgb;
    return saturate(abs(loadGuide(targets.current, kGuideDiffuseAlbedo, pixel).rgb - previous) * 4.0);
}

// the point, spot and directional rows, around the triangle region: the per-light views loop over these only, since
// triangle lights are area lights that only ReSTIR DI samples (spec/m7/e2_emissive_triangles.md)
uint punctualLightCount(GpuFrameRoot root)
{
    return root.lightCount - root.triangleLightCount;
}

uint punctualLightRow(GpuFrameRoot root, uint index)
{
    return index < root.firstTriangleLight ? index : index + root.triangleLightCount;
}

// every punctual world light, no visibility, on the guides as the RTXDI surface bridge reads them (plan F2). Unlit
// surfaces (specular weight 0) take no light; ao is for indirect light only
float3 unshadowedLights(GpuFrameRoot root, GpuGuideSet set, GpuCameraData camera, uint2 pixel, float depth,
                        float2 targetSize)
{
    const float3 emissive = loadGuide(set, kGuideEmissive, pixel).rgb;
    float3 specularF0;
    float packedRoughness;
    bool isLit;
    unpackSurfaceMaterial(loadSurfaceGuide(set, pixel).w, specularF0, packedRoughness, isLit);
    if (depth == 0.0 || !isLit)
    {
        return emissive;
    }
    const float4 normalRoughness = loadGuide(set, kGuideNormalRoughness, pixel);
    const float3 cDiff = loadGuide(set, kGuideDiffuseAlbedo, pixel).rgb;
    // the depth was rasterized at the jittered sample: the unjittered matrix reaches it at ndc - jitter
    const float2 ndc = pixelToNdc(float2(pixel) + 0.5, targetSize) - camera.jitterOffset;
    const float4 world = mul(camera.invViewProj, float4(ndc, depth, 1.0));
    const float3 position = world.xyz / world.w;
    const float3 view = normalize(camera.cameraPos - position);

    float3 color = emissive;
    for (uint i = 0; i < punctualLightCount(root); ++i)
    {
        const LightSample sample = evalLight(loadWorldLight(root, punctualLightRow(root, i)), position);
        const float nDotL = dot(normalRoughness.xyz, sample.l);
        if (nDotL > 0.0)
        {
            color += evalBrdf(normalRoughness.xyz, cDiff, specularF0, normalRoughness.w, view, sample.l) *
                     sample.radiance * nDotL;
        }
    }
    return color;
}

// every punctual world light through the RTXDI bridge with one visibility ray each: the RAB_* surfaces, samples,
// shading and rays ReSTIR DI uses, and the noise-free reference of its punctual direct light
float3 shadowedLights(GpuFrameRoot root, GpuGuideSet set, uint2 pixel)
{
    rtxdiBridgeInit(root);
    float3 color = loadGuide(set, kGuideEmissive, pixel).rgb;
    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pixel), false);
    if (!RAB_IsSurfaceValid(surface))
    {
        return color;
    }
    for (uint i = 0; i < punctualLightCount(root); ++i)
    {
        const RAB_LightSample sample =
            RAB_SamplePolymorphicLight(RAB_LoadLightInfo(punctualLightRow(root, i), false), surface, float2(0.5, 0.5));
        const float3 shade = shadeLightSample(surface, sample);
        if (any(shade > 0.0) && RAB_GetConservativeVisibility(surface, sample))
        {
            color += shade;
        }
    }
    return color;
}

// the reservoir rtxdi_shade stored this frame: hue by light index, brightness by M against maxHistoryLength.
// Spatial reuse adds neighbor counts on top, so a pixel can saturate. Black: no light sampled
float3 rtxdiReservoir(GpuFrameRoot root, uint2 pixel)
{
    // with no lights rtxdi_shade stores no reservoir
    if (root.lightCount == 0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    rtxdiBridgeInit(root);
    const GpuRtxdiConstants constants = loadRtxdiConstants(root);
    if (constants.reservoirs == 0 || constants.reservoirCount == 0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    const RTXDI_DIReservoir reservoir = RTXDI_LoadDIReservoir(
        constants.reservoirBuffer, RTXDI_PixelPosToReservoirPos(pixel, constants.runtime.activeCheckerboardField),
        constants.bufferIndices.shadingInputBufferIndex);
    if (!RTXDI_IsValidDIReservoir(reservoir))
    {
        return float3(0.0, 0.0, 0.0);
    }
    const float historyCap = max(float(constants.temporalResampling.maxHistoryLength), 1.0);
    return idColor(RTXDI_GetDIReservoirLightIndex(reservoir)) * (0.15 + 0.85 * saturate(reservoir.M / historyCap));
}

// the indirect pass's initial reservoir at this pixel, shaded without reuse: evalBrdf · Lo(X2) · NdotL / pdf, the
// one-sample estimate ReSTIR GI's output converges to (cache term included after the NRC resolve)
float3 indirectSample(GpuFrameRoot root, uint2 pixel)
{
    rtxdiBridgeInit(root);
    const GpuRtxdiConstants constants = loadRtxdiConstants(root);
    if (constants.giReservoirs == 0 || constants.giReservoirCount == 0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    const RAB_Surface surface = RAB_GetGBufferSurface(int2(pixel), false);
    const RTXDI_GIReservoir reservoir = RTXDI_LoadGIReservoir(
        constants.giReservoirBuffer, RTXDI_PixelPosToReservoirPos(pixel, constants.runtime.activeCheckerboardField),
        kGiInitialReservoirArray);
    if (!RTXDI_IsValidGIReservoir(reservoir))
    {
        return float3(0.0, 0.0, 0.0);
    }
    return shadeGiSample(surface, reservoir.position, reservoir.radiance) * reservoir.weightSum;
}

// classify's bin per pixel: Background black, Standard grey, Unlit orange
float3 materialBinColor(GpuTargets targets, uint2 pixel)
{
    switch (uintTex2D(targets.binIdsSampled).Load(int3(pixel, 0)))
    {
    case kMaterialBinStandard:
        return float3(0.55, 0.6, 0.65);
    case kMaterialBinUnlit:
        return float3(1.0, 0.55, 0.1);
    default:
        return float3(0.0, 0.0, 0.0);
    }
}

float3 guideViewColor(uint mode, GpuFrameRoot root, GpuTargets targets, GpuCameraData camera, uint2 pixel, float depth)
{
    const GpuGuideSet set = targets.current;
    switch (mode)
    {
    case kDebugViewDepth:
        return depthShade(depth, camera).xxx;
    case kDebugViewShadingNormal:
        return loadGuide(set, kGuideNormalRoughness, pixel).xyz * 0.5 + 0.5;
    case kDebugViewRoughness:
        return loadGuide(set, kGuideNormalRoughness, pixel).www;
    case kDebugViewGeometricNormal:
        return depth == 0.0 ? float3(0.0, 0.0, 0.0) : unpackOct16(loadSurfaceGuide(set, pixel).z) * 0.5 + 0.5;
    case kDebugViewSpecularF0:
    {
        float3 specularF0;
        float roughness;
        bool isLit;
        unpackSurfaceMaterial(loadSurfaceGuide(set, pixel).w, specularF0, roughness, isLit);
        return specularF0;
    }
    case kDebugViewSpecularAlbedo:
        return loadGuide(set, kGuideSpecAlbedo, pixel).rgb;
    case kDebugViewEmissive:
        return loadGuide(set, kGuideEmissive, pixel).rgb;
    case kDebugViewAmbientOcclusion:
        return loadGuide(set, kGuideDiffuseAlbedo, pixel).aaa;
    case kDebugViewUnshadowedLights:
        return unshadowedLights(root, set, camera, pixel, depth, float2(targets.renderSize));
    case kDebugViewShadowedLights:
        return shadowedLights(root, set, pixel);
    case kDebugViewDlssInput:
        return tex2D(targets.noisyColorSampled).Load(int3(pixel, 0)).rgb;
    case kDebugViewGlass:
    {
        const bool isReflectionShown = (root.debugView & kDebugViewFlagGlassReflection) != 0;
        if ((root.glassFlags & kGlassFlagPass) == 0)
        {
            return isReflectionShown ? float3(0.0, 0.0, 0.0) : float3(1.0, 1.0, 1.0);
        }
        // the glass pass wrote its throughput (or reflection term) over noisyColor for this view; DLSS-RR is skipped
        return tex2D(targets.noisyColorSampled).Load(int3(pixel, 0)).rgb;
    }
    case kDebugViewRtxdiReservoirs:
        return rtxdiReservoir(root, pixel);
    case kDebugViewIndirectSamples:
        return indirectSample(root, pixel);
    case kDebugViewIndirectRadiance:
    {
        if ((root.frameFlags & kFrameFlagIndirectDisabled) != 0)
        {
            return float3(0.0, 0.0, 0.0);
        }
        const float4 indSample = tex2D(targets.indirectRadianceSampled).Load(int3(pixel, 0));
        if ((root.gameFlags & kGameFlagCheckerboardIndirect) != 0u && indSample.a < 0.5)
        {
            // Mirror combine.slang C9 bilateral checkerboard fill so DebugView::IndirectRadiance / giBias evaluates
            // the reconstructed indirect radiance entering combine instead of unfilled alpha=0 checkerboard holes
            const int2 px = int2(pixel);
            const int2 maxPx = int2(targets.renderSize) - 1;
            const uint4 centerSurf = uint4Tex2D(targets.current.sampled[kGuideSurface]).Load(int3(px, 0));
            if (centerSurf.x == 0u)
            {
                return float3(0.0, 0.0, 0.0);
            }
            const float centerDepth = asfloat(centerSurf.x);
            const float3 centerNormal = unpackOct16(centerSurf.y);
            const float invDepth = 1.0 / max(centerDepth, 1.0e-4);
            static const int2 kOffsets[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
            float3 sum = float3(0.0, 0.0, 0.0);
            float wSum = 0.0;
            float3 fallbackSum = float3(0.0, 0.0, 0.0);
            float fallbackCount = 0.0;
            [unroll]
            for (uint i = 0u; i < 4u; ++i)
            {
                const int2 nb = clamp(px + kOffsets[i], int2(0, 0), maxPx);
                const float4 nbInd = tex2D(targets.indirectRadianceSampled).Load(int3(nb, 0));
                if (nbInd.a < 0.5 || !all(isfinite(nbInd.rgb)))
                {
                    continue;
                }
                fallbackSum += nbInd.rgb;
                fallbackCount += 1.0;
                const uint4 nbSurf = uint4Tex2D(targets.current.sampled[kGuideSurface]).Load(int3(nb, 0));
                if (nbSurf.x == 0u)
                {
                    continue;
                }
                const float relD = abs(asfloat(nbSurf.x) - centerDepth) * invDepth;
                const float nDot = saturate(dot(unpackOct16(nbSurf.y), centerNormal));
                const float w = exp2(-relD * 24.0) * (nDot * nDot) * (nDot * nDot);
                sum += nbInd.rgb * w;
                wSum += w;
            }
            if (wSum > 1.0e-5)
            {
                return sum / wSum;
            }
            return fallbackCount > 0.0 ? (fallbackSum / fallbackCount) : float3(0.0, 0.0, 0.0);
        }
        return indSample.rgb;
    }
    case kDebugViewSpecularHitDistance:
    {
        if (targets.specularHitDistanceStorage == kNoneIndex)
        {
            return float3(0.0, 0.0, 0.0);
        }
        const float distance = storageTex2D<float, kImageFormatR16f>(targets.specularHitDistanceStorage)[pixel];
        if (isnan(distance) || isinf(distance))
        {
            return float3(1.0, 0.0, 1.0);
        }
        const float clamped = max(distance, 0.0);
        return clamped >= kMaxSpecularHitDistance ? float3(0.0, 0.0, 1.0) : (clamped / (clamped + 1.0)).xxx;
    }
    case kDebugViewNrcCache:
    {
        if ((root.frameFlags & kFrameFlagIndirectDisabled) != 0)
        {
            return float3(0.0, 0.0, 0.0);
        }
        const GpuNrcConstants nrc = loadNrcConstants(root);
        // the query pass queried at the primary this frame (kNrcFlagCacheView)
        return nrc.queryRadiance != 0 ? nrcQueryResult(nrc, pixel) : float3(0.0, 0.0, 0.0);
    }
    case kDebugViewSharcCache:
    {
        if ((root.frameFlags & kFrameFlagIndirectDisabled) != 0 || root.sharcConstants == 0)
        {
            return float3(0.0, 0.0, 0.0);
        }
        const GpuSharcConstants sharc = loadSharcConstants(root);
        const SharcSdkParams sharcParams = sharcSdkParamsFrom(sharc);
        const uint sharcMode = (sharc.flags & kSharcFlagDebugModeMask) >> kSharcFlagDebugModeShift;
        if (sharcMode == kSharcDebugOccupancy)
        {
            return sharcDebugOccupancy(pixel, targets.renderSize, sharcParams);
        }
        rtxdiBridgeInit(root);
        const RAB_Surface primary = RAB_GetGBufferSurface(int2(pixel), false);
        if (!RAB_IsSurfaceValid(primary))
        {
            return float3(0.0, 0.0, 0.0);
        }
        const bool isAntiLeak = (root.gameFlags & kGameFlagSharcAntiLeak) != 0;
        const float3 queryPos = sharcApplyAntiLeakOffset(sharcParams, primary.position, primary.geoNormal, isAntiLeak);
        switch (sharcMode)
        {
        case kSharcDebugCachedRadiance:
        {
            const SharcSdkHit hitData = sharcMakeHitData(sharc, queryPos, primary.geoNormal,
                                                         primary.diffuseAlbedo, primary.specularF0,
                                                         float3(0.0, 0.0, 0.0));
            float3 cached = float3(0.0, 0.0, 0.0);
            if (sharcQueryCachedRadiance(sharcParams, hitData, cached) && sharcIsFiniteFloat3(cached))
            {
                return max(cached, 0.0);
            }
            return float3(0.0, 0.0, 0.0);
        }
        case kSharcDebugColoredHash:
            return sharcDebugColoredHash(queryPos, primary.geoNormal, sharcParams);
        case kSharcDebugHashCollisions:
            return sharcDebugHashCollisions(queryPos, primary.geoNormal, sharcParams);
        case kSharcDebugVoxelSize:
        {
            const float voxelSize = sharcGetVoxelSize(queryPos, sharcParams);
            return (voxelSize / (voxelSize + 1.0)).xxx;
        }
        case kSharcDebugGridLevel:
            return idColor(sharcGetGridLevel(queryPos, sharcParams));
        default:
            return float3(0.0, 0.0, 0.0);
        }
    }
    case kDebugViewDirectLighting:
    {
        // the combine's terms without indirect; converges to Shadowed lights
        const float3 direct = (root.frameFlags & kFrameFlagDirectDisabled) != 0
            ? float3(0.0, 0.0, 0.0)
            : tex2D(targets.directRadianceSampled).Load(int3(pixel, 0)).rgb;
        return direct + loadGuide(set, kGuideEmissive, pixel).rgb;
    }
    case kDebugViewMotionVectors:
    {
        // direction as hue-like red/green, 16 px of motion saturates
        const float2 motion = loadGuide(set, kGuideMotion, pixel).xy;
        return float3(saturate(abs(motion) / 16.0), 0.0) + (all(motion == 0.0) ? 0.0 : 0.1);
    }
    case kDebugViewMaterialBin:
        return materialBinColor(targets, pixel);
    case kDebugViewReprojection:
        // a reset frame has nothing valid to compare against
        return hasHistory(root) ? reprojectionError(targets, pixel) : float3(0.0, 0.0, 0.0);
    default:
        return loadGuide(set, kGuideDiffuseAlbedo, pixel).rgb;
    }
}

[shader("compute")]
[numthreads(kDebugViewTile, kDebugViewTile, 1)]
void debugViewMain(uint3 id : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    if (any(id.xy >= targets.renderSize))
    {
        return;
    }
    const GpuCameraData camera = loadCamera(root);
    const uint mode = root.debugView & kDebugViewModeMask;
    const float depth = tex2D(targets.depth).Load(int3(id.xy, 0)).r;
    const bool isEmpty = depth == 0.0;
    const bool isEdges = (root.debugView & kDebugViewFlagEdges) != 0;

    float3 color = float3(0.0, 0.0, 0.0);
    if (isRayView(mode))
    {
        color = rayViewColor(mode, root, camera, id.xy, float2(targets.renderSize));
    }
    else if (!isIdView(mode))
    {
        color = guideViewColor(mode, root, targets, camera, id.xy, depth);
    }
    if (!isEmpty && (isIdView(mode) || isEdges))
    {
        const uint payload = uintTex2D(targets.visBuffer).Load(int3(id.xy, 0));
        const DrawContext draw = loadDrawContext(root, visPayloadRow(payload));
        const uint triangle = visPayloadTriangle(payload);
        if (isIdView(mode))
        {
            const float3 geoNormal = unpackOct16(loadSurfaceGuide(targets.current, id.xy).z);
            const float2 ndc = pixelToNdc(float2(id.xy) + 0.5, float2(targets.renderSize));
            const float4 farPoint = mul(camera.invViewProj, float4(ndc, 0.0, 1.0));
            const float3 view = normalize(camera.cameraPos - farPoint.xyz / farPoint.w);
            color = idViewColor(mode, draw, triangle) * headlight(geoNormal, view);
        }
        if (isEdges)
        {
            // about one pixel wide at any distance, from the analytic barycentric derivatives
            const TriangleCorners corners = loadTriangleCorners(draw, camera, triangle);
            const Barycentrics bary = computeBarycentrics(corners.clip0, corners.clip1, corners.clip2,
                                                          pixelToNdc(float2(id.xy) + 0.5, float2(targets.renderSize)),
                                                          2.0 / float2(targets.renderSize));
            const float3 edgeDistance = bary.lambda / max(abs(bary.ddx) + abs(bary.ddy), 1e-6);
            const float edge = 1.0 - saturate(min(edgeDistance.x, min(edgeDistance.y, edgeDistance.z)));
            color = lerp(color, float3(0.0, 0.0, 0.0), edge);
        }
    }
    // the glass pass's layer count (glass.slang) rides along for the guide capture; 0 when the pass did not run
    const float alpha = mode == kDebugViewGlass
        ? ((root.glassFlags & kGlassFlagPass) != 0 ? tex2D(targets.noisyColorSampled).Load(int3(id.xy, 0)).a : 0.0)
        : 1.0;
    // RenderTargets::kDisplayFormat
    storageTex2D<float4, kImageFormatRgba16f>(targets.displayStorage)[id.xy] = float4(color, alpha);
}
