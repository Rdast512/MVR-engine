import types;
import core.binding;
import core.dominant_lights;
import core.frame;
import core.math;
import geometry.surface;
import geometry.visbuffer;
import material.brdf;
import material.pbr;

// vis buffer -> shading surface -> guides of this frame's set (spec/features/done/visibility_buffer.md §3.5). One entry per
// material bin, launched by the resolve's DGC execute with one group per tile of the bin's list
// (spec/m7/e1_material_binning.md)

[[vk::push_constant]] ConstantBuffer<ResolvePushData> push;

// render-resolution pixels from this frame's unjittered position to last frame's; z is the view depth there minus
// here (clip w), RTXDI's expected previous linear depth offset
float3 motionPixels(GpuFrameRoot root, float4 currentClip, float4 previousClip, float2 targetSize)
{
    if (!hasHistory(root) || currentClip.w <= 0.0)
    {
        return float3(0.0, 0.0, 0.0);
    }
    const float depthDelta = previousClip.w - currentClip.w;
    if (previousClip.w <= 0.0)
    {
        // behind last frame's camera plane: off-screen sentinel finite in RGBA16F (Pathtracer.hlsl:832, m8 I14 F25)
        return float3(-2.0 * targetSize, depthDelta);
    }
    return float3((previousClip.xy / previousClip.w - currentClip.xy / currentClip.w) * 0.5 * targetSize, depthDelta);
}

// diffuseAlbedo.a = ao; surfaceGuide packs viewDepth, shading/geo normals, specularF0, roughness and isLit (m8 O4)
void writeGuides(GpuGuideSet set, uint2 pixel, float4 normalRoughness, float4 diffuseAlbedo, float3 specAlbedo,
                 float3 emissive, float3 motion, uint4 surfaceGuide)
{
    // formats: RenderTargets kGuideFormats
    storageTex2D<float4, kImageFormatRgba16f>(set.storage[kGuideNormalRoughness])[pixel] = normalRoughness;
    storageTex2D<float4, kImageFormatRgba8>(set.storage[kGuideDiffuseAlbedo])[pixel] = diffuseAlbedo;
    storageTex2D<float3, kImageFormatR11g11b10f>(set.storage[kGuideSpecAlbedo])[pixel] = specAlbedo;
    storageTex2D<float3, kImageFormatR11g11b10f>(set.storage[kGuideEmissive])[pixel] = emissive;
    storageTex2D<float4, kImageFormatRgba16f>(set.storage[kGuideMotion])[pixel] = float4(motion, 0.0);
    storageTex2D<uint4, kImageFormatRgba32ui>(set.storage[kGuideSurface])[pixel] = surfaceGuide;
}

// empty pixel: zero guides, and the motion of a direction at infinity
void resolveBackground(GpuFrameRoot root, GpuTargets targets, uint2 pixel)
{
    const GpuCameraData camera = loadCamera(root);
    const float2 targetSize = float2(targets.renderSize);
    // jittered ray basis at unit view depth (m8 O4); scale cancels in clip xy / w
    const float3 direction = camera.rayOrigin + float(pixel.x) * camera.rayDx + float(pixel.y) * camera.rayDy;
    const float4 previousClip = mul(camera.prevViewProj, float4(direction, 0.0));
    const float4 currentClip = mul(camera.viewProj, float4(direction, 0.0));
    const float3 none = float3(0.0, 0.0, 0.0);
    const float4 none4 = float4(0.0, 0.0, 0.0, 0.0);
    // a direction has no depth: only the screen motion is meaningful
    const float3 motion = float3(motionPixels(root, currentClip, previousClip, targetSize).xy, 0.0);
    writeGuides(targets.current, pixel, none4, none4, none, none, motion, uint4(0u, 0u, 0u, 0u));
    if (targets.disocclusionMaskStorage != kNoneIndex)
    {
        float disocc = 0.0;
        if (!hasHistory(root))
        {
            disocc = 1.0;
        }
        else
        {
            const float2 prevPos = float2(pixel) + motion.xy;
            const int2 maxPixel = int2(targets.renderSize) - 1;
            const int2 basePixel = int2(floor(prevPos));
            if (any(basePixel < -1) || any(basePixel > maxPixel))
            {
                disocc = 1.0;
            }
            else
            {
                const Texture2D<uint4> prevGuide = uint4Tex2D(targets.previous.sampled[kGuideSurface]);
                const int2 nearestTap = clamp(int2(round(prevPos)), int2(0, 0), maxPixel);
                if (prevGuide.Load(int3(nearestTap, 0)).x != 0u)
                {
                    // Confirm across the 2x2 footprint so subpixel jitter on foreground/sky edges isn't flagged
                    disocc = 1.0;
                    [unroll]
                    for (int dy = 0; dy <= 1; ++dy)
                    {
                        [unroll]
                        for (int dx = 0; dx <= 1; ++dx)
                        {
                            const int2 tap = clamp(basePixel + int2(dx, dy), int2(0, 0), maxPixel);
                            if (prevGuide.Load(int3(tap, 0)).x == 0u)
                            {
                                disocc = 0.0;
                            }
                        }
                    }
                }
            }
        }
        storageTex2D<float, kImageFormatR16f>(targets.disocclusionMaskStorage)[pixel] = disocc;
    }
    if (targets.dlssDepthStorage != kNoneIndex)
    {
        storageTex2D<float, kImageFormatR32f>(targets.dlssDepthStorage)[pixel] = 0.0;
    }
}

// M9F.3 / SO-11 tangent-plane primary disocclusion test against previous frame's surface guide.
// Tests the nearest reprojected tap first (1 texture load on ~95%+ of interior pixels), then falls back to the
// bilinear footprint for subpixel-jittered silhouettes. Comparing world-space tangent-plane distance against
// surface.prevPosition handles both grazing surfaces and moving instances without false positives.
bool isPrevTapConsistent(GpuCameraData camera, Texture2D<uint4> prevGuide, int2 tap, float3 prevWorldTarget,
                         float3 geoNormal, float expectedPrevDepth, float depthDenom, float planeTol)
{
    const uint4 prevPacked = prevGuide.Load(int3(tap, 0));
    if (prevPacked.x == 0u)
    {
        return false;
    }
    const float prevDepth = asfloat(prevPacked.x);
    const float relDepthDiff = abs(prevDepth - expectedPrevDepth) / depthDenom;
    if (relDepthDiff > 0.15)
    {
        return false;
    }
    const float3 prevGeoNormal = unpackOct16(prevPacked.z);
    if (dot(prevGeoNormal, geoNormal) < 0.75)
    {
        return false;
    }
    const float3 prevRayVec = camera.prevRayOrigin + float(tap.x) * camera.prevRayDx + float(tap.y) * camera.prevRayDy;
    const float3 prevWorldPos = camera.prevCameraPos + prevRayVec * prevDepth;
    const float planeDist = abs(dot(prevWorldPos - prevWorldTarget, geoNormal));
    return planeDist <= planeTol;
}

float computeDisocclusion(GpuFrameRoot root, GpuCameraData camera, GpuTargets targets, uint2 pixel, float viewDepth,
                          float3 prevWorldTarget, float3 geoNormal, float3 motion)
{
    if (!hasHistory(root))
    {
        return 1.0;
    }
    const float2 prevPos = float2(pixel) + motion.xy;
    const int2 maxPixel = int2(targets.renderSize) - 1;
    const int2 basePixel = int2(floor(prevPos));
    if (any(basePixel < -1) || any(basePixel > maxPixel))
    {
        return 1.0;
    }
    const float expectedPrevDepth = viewDepth + motion.z;
    const float depthDenom = max(abs(expectedPrevDepth), 1.0e-4);
    const float planeTol = max(abs(expectedPrevDepth), 0.25) * 0.025;
    const Texture2D<uint4> prevGuide = uint4Tex2D(targets.previous.sampled[kGuideSurface]);
    // SO-11: test nearest tap first so interior pixels succeed in 1 load instead of 4
    const int2 nearestTap = clamp(int2(round(prevPos)), int2(0, 0), maxPixel);
    if (isPrevTapConsistent(camera, prevGuide, nearestTap, prevWorldTarget, geoNormal, expectedPrevDepth, depthDenom,
                            planeTol))
    {
        return 0.0;
    }
    // Still-camera fast check: subpixel jitter shifts silhouettes by up to +/-1 px across frames
    const bool isStill = all(abs(motion.xy) < 0.05) && abs(motion.z) < 0.005 * max(viewDepth, 1.0);
    const int minOff = isStill ? -1 : 0;
    const int maxOff = 1;
    for (int dy = minOff; dy <= maxOff; ++dy)
    {
        for (int dx = minOff; dx <= maxOff; ++dx)
        {
            const int2 tap = clamp(basePixel + int2(dx, dy), int2(0, 0), maxPixel);
            if (isStill)
            {
                const uint4 prevPacked = prevGuide.Load(int3(tap, 0));
                if (prevPacked.x != 0u &&
                    abs(asfloat(prevPacked.x) - expectedPrevDepth) / depthDenom <= 0.15)
                {
                    return 0.0;
                }
                continue;
            }
            if (all(tap == nearestTap))
            {
                continue;
            }
            if (isPrevTapConsistent(camera, prevGuide, tap, prevWorldTarget, geoNormal, expectedPrevDepth, depthDenom,
                                    planeTol))
            {
                return 0.0;
            }
        }
    }
    return 1.0;
}

// covered pixel; isUnlit is a constant per entry. Returns true when pixel qualifies for Mirror PSR (M9F SO-3)
bool resolveSurface(GpuFrameRoot root, GpuTargets targets, uint2 pixel, bool isUnlit)
{
    const GpuCameraData camera = loadCamera(root);
    const float2 targetSize = float2(targets.renderSize);
    const float2 ndc = pixelToNdc(float2(pixel) + 0.5, targetSize);

    const uint payload = uintTex2D(targets.visBuffer).Load(int3(pixel, 0));
    const DrawContext draw = loadDrawContext(root, visPayloadRow(payload));
    const GpuMaterial mat = loadMaterial(root, materialRow(draw.primitive));
    const bool needsTangents = !isUnlit && materialNeedsTangents(mat);
    const bool needsUv1 = materialUsesUv1(mat, !isUnlit, !isUnlit);
    const TriangleCorners corners = loadTriangleCorners(draw, camera, visPayloadTriangle(payload));
    const Barycentrics bary =
        computeBarycentrics(corners.clip0, corners.clip1, corners.clip2, ndc, 2.0 / targetSize);
    const Surface surface = buildSurface(draw, corners, bary, needsTangents, needsUv1);

    // log2(render / display): DLSS-RR reconstructs display-resolution texture detail
    const SampledMaterial material = sampleMaterial(mat, surface, camera.lodBias, isUnlit, !isUnlit, true);

    const float3 view = normalize(camera.cameraPos - surface.position);
    const BrdfInputs brdfInputs = fromMaterial(material);
    // Geometric Specular AA: gently widen GGX roughness only on high-curvature sub-pixel geometry (zero on flat planes)
    float effectiveRoughness = material.roughness;
    if (!isUnlit && surface.normalVariance > 0.0)
    {
        const float r2 = effectiveRoughness * effectiveRoughness;
        const float aaAlpha2 = saturate(r2 * r2 + min(0.08 * surface.normalVariance, 0.06));
        effectiveRoughness = max(effectiveRoughness, sqrt(sqrt(aaAlpha2)));
    }
    // unlit: f0 and the DLSS specular albedo go to 0 with the weight
    const float3 f0 = brdfInputs.f0 * material.specularWeight;
    float3 specAlbedo = envBrdfApprox(brdfInputs.f0, saturate(dot(material.n, view)), effectiveRoughness) *
                        material.specularWeight;
    if (!isUnlit && material.specularWeight > 0.0 && dot(brdfInputs.cDiff + specAlbedo, float3(1.0 / 3.0)) < 1.0e-4)
    {
        specAlbedo = max(specAlbedo, float3(1.0e-4, 1.0e-4, 1.0e-4));
    }
    const float4 currentClip = mul(camera.viewProj, float4(surface.position, 1.0));
    const float4 previousClip = mul(camera.prevViewProj, float4(surface.prevPosition, 1.0));
    const uint4 surfaceGuide = uint4(asuint(currentClip.w), packOct16(material.n), packOct16(surface.geoNormal),
                                     packSurfaceMaterial(f0, effectiveRoughness, material.specularWeight > 0.0));
    const float3 dlssNormal = (root.frameFlags & kFrameFlagInvertDlssNormal) != 0 ? -material.n : material.n;
    const float dlssRoughness = (root.frameFlags & kFrameFlagSquareDlssRoughness) != 0
        ? effectiveRoughness * effectiveRoughness
        : effectiveRoughness;
    const float3 motion = motionPixels(root, currentClip, previousClip, targetSize);
    writeGuides(targets.current, pixel, float4(dlssNormal, dlssRoughness), float4(brdfInputs.cDiff, material.ao),
                specAlbedo, material.emissive, motion, surfaceGuide);
    if (targets.disocclusionMaskStorage != kNoneIndex)
    {
        storageTex2D<float, kImageFormatR16f>(targets.disocclusionMaskStorage)[pixel] =
            computeDisocclusion(root, camera, targets, pixel, currentClip.w, surface.prevPosition, surface.geoNormal,
                                motion);
    }
    if (targets.dlssDepthStorage != kNoneIndex)
    {
        storageTex2D<float, kImageFormatR32f>(targets.dlssDepthStorage)[pixel] =
            tex2D(targets.depth).Load(int3(pixel, 0)).x;
    }
    if (!isUnlit && (root.gameFlags & kGameFlagPsr) != 0)
    {
        // Match psr.slang's quantized surfaceGuide test bit-for-bit so no mirror tile is missed
        const uint matCode = surfaceGuide.w >> 24u;
        if (matCode != 0u)
        {
            const float qRough = float(matCode - 1u) * (1.0 / 254.0);
            const float3 qF0 = float3(float(surfaceGuide.w & 0xffu), float((surfaceGuide.w >> 8u) & 0xffu),
                                      float((surfaceGuide.w >> 16u) & 0xffu)) *
                               (1.0 / 255.0);
            return qRough <= gamePsrRoughnessThreshold(root) && max(qF0.r, max(qF0.g, qF0.b)) > 0.04;
        }
    }
    return false;
}

// the pixel of this thread in its group's tile; false outside the target or on another bin's pixel, so every pixel is
// written by exactly one bin
bool binPixel(GpuTargets targets, uint bin, uint3 groupId, uint3 threadId, out uint2 pixel)
{
    const uint tile = bdaPtr<uint>(push.tileList)[groupId.x];
    pixel = uint2(tile & 0xffffu, tile >> 16) * kMaterialTileSize + threadId.xy;
    return all(pixel < targets.renderSize) &&
           uintTex2D(targets.binIdsSampled).Load(int3(pixel, 0)) == bin;
}

groupshared uint tileHasPsr;

[shader("compute")]
[numthreads(kMaterialTileSize, kMaterialTileSize, 1)]
void resolveBackgroundMain(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    uint2 pixel;
    if (binPixel(targets, kMaterialBinBackground, groupId, threadId, pixel))
    {
        resolveBackground(root, targets, pixel);
    }
}

[shader("compute")]
[numthreads(kMaterialTileSize, kMaterialTileSize, 1)]
void resolveStandardMain(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID, uint index : SV_GroupIndex)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    const bool trackPsr = (root.gameFlags & kGameFlagPsr) != 0;
    if (trackPsr)
    {
        if (index == 0u)
        {
            tileHasPsr = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint2 pixel;
    bool isMirror = false;
    if (binPixel(targets, kMaterialBinStandard, groupId, threadId, pixel))
    {
        isMirror = resolveSurface(root, targets, pixel, false);
    }
    if (trackPsr)
    {
        if (WaveActiveAnyTrue(isMirror) && WaveIsFirstLane())
        {
            InterlockedOr(tileHasPsr, 1u);
        }
        GroupMemoryBarrierWithGroupSync();
        if (index == 0u && tileHasPsr != 0u)
        {
            GpuMaterialBins* bins = bdaPtr<GpuMaterialBins>(root.materialBins);
            const uint2 tiles = (targets.renderSize + kMaterialTileSize - 1u) / kMaterialTileSize;
            const uint tileCap = tiles.x * tiles.y;
            uint* psrTileList = (uint*)(bins + 1) + kMaterialBinCount * tileCap;
            uint slot;
            InterlockedAdd(bins.psrDispatch.x, 1u, slot);
            psrTileList[slot] = bdaPtr<uint>(push.tileList)[groupId.x];
        }
    }
}

[shader("compute")]
[numthreads(kMaterialTileSize, kMaterialTileSize, 1)]
void resolveUnlitMain(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    uint2 pixel;
    if (binPixel(targets, kMaterialBinUnlit, groupId, threadId, pixel))
    {
        resolveSurface(root, targets, pixel, true);
    }
}
