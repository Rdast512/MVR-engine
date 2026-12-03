import types;
import core.binding;
import core.frame;
import core.math;
import core.dominant_lights;
import geometry.hit;
import geometry.surface;
import material.brdf;
import material.pbr;
import raytracing.trace;

// M9.2 / M9F.3 / SO-3: Tile-indirect Full Mirror Primary Surface Replacement (PSR) pass.
// Runs after combine and before glass on smooth mirror-like surfaces (roughness <= psrRoughnessThreshold and
// F0 > 0.04). Dispatched via vkCmdDispatchIndirect over exact mirror tiles populated by resolveStandardMain
// (0.00 ms on mirror-free scenes). Traces up to 2 pure reflection bounces along reflect(-V, N), evaluates the
// full textured material (fixes A12), and replaces DLSS-RR's guides on mirror pixels (reflected NormalRoughness,
// Fresnel-modulated DiffuseAlbedo & SpecAlbedo, virtual-image Motion, ReflectionMotionVectors, SpecularHitDistance).

[[vk::push_constant]] ConstantBuffer<ResolvePushData> push;

float3 reflectDisplacement(float3 disp, float3 bounceNormals[2], uint bounceCount)
{
    if (bounceCount == 2u)
    {
        disp = disp - 2.0 * dot(disp, bounceNormals[1]) * bounceNormals[1];
    }
    return disp - 2.0 * dot(disp, bounceNormals[0]) * bounceNormals[0];
}

[shader("compute")]
[numthreads(kMaterialTileSize, kMaterialTileSize, 1)]
void psrMain(uint3 groupId : SV_GroupID, uint3 threadId : SV_GroupThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    const uint tile = bdaPtr<uint>(push.tileList)[groupId.x];
    const uint2 pixel = uint2(tile & 0xffffu, tile >> 16) * kMaterialTileSize + threadId.xy;
    const bool inBounds = all(pixel < targets.renderSize);

    uint4 packed = uint4(0u, 0u, 0u, 0u);
    bool isMirror = false;
    float viewDepth = 0.0;
    float primaryRoughness = 1.0;
    float3 primaryF0 = float3(0.0, 0.0, 0.0);
    float3 normal = float3(0.0, 0.0, 1.0);
    float3 geoNormal = float3(0.0, 0.0, 1.0);
    const float threshold = gamePsrRoughnessThreshold(root);
    if (inBounds)
    {
        packed = uint4Tex2D(targets.current.sampled[kGuideSurface]).Load(int3(pixel, 0));
        if (packed.x != 0u)
        {
            const uint matCode = packed.w >> 24u;
            if (matCode != 0u)
            {
                const float roughness = float(matCode - 1u) * (1.0 / 254.0);
                const float3 f0 = float3(float(packed.w & 0xffu), float((packed.w >> 8u) & 0xffu),
                                         float((packed.w >> 16u) & 0xffu)) *
                                  (1.0 / 255.0);
                if (roughness <= threshold && max(f0.r, max(f0.g, f0.b)) > 0.04)
                {
                    isMirror = true;
                    viewDepth = asfloat(packed.x);
                    primaryRoughness = roughness;
                    primaryF0 = f0;
                    normal = unpackOct16(packed.y);
                    geoNormal = unpackOct16(packed.z);
                }
            }
        }
    }
    if (!WaveActiveAnyTrue(isMirror))
    {
        return;
    }
    if (!isMirror)
    {
        return;
    }

    const GpuCameraData camera = loadCamera(root);
    const float3 rayVec = camera.rayOrigin + float(pixel.x) * camera.rayDx + float(pixel.y) * camera.rayDy;
    const float3 primaryPos = camera.cameraPos + rayVec * viewDepth;
    const float3 viewDir = normalize(camera.cameraPos - primaryPos);
    float3 curOrigin = primaryPos + geoNormal * (max(length(primaryPos), viewDepth) * (1.0 / 65536.0));
    float3 curDir = reflect(-viewDir, normal);
    if (dot(curDir, geoNormal) <= 0.0)
    {
        return;
    }

    const RayScene rays = loadRayScene(root);
    const float coneSpread = 2.0 / (abs(camera.proj[1][1]) * float(targets.renderSize.y));
    float totalDist = 0.0;
    bool hitReflected = false;
    float3 lastHitWorldPos = primaryPos;
    float3 lastHitPrevPos = primaryPos;
    float3 mirrorReflectance = envBrdfApprox(primaryF0, saturate(dot(normal, viewDir)), primaryRoughness);
    float3 bounceNormals[2] = { normal, normal };
    uint mirrorBounceCount = 1u;
    float3 hitNormal = normal;
    float hitRoughness = 1.0;
    float3 hitDiffuseAlbedo = float3(0.0, 0.0, 0.0);
    float3 hitSpecAlbedo = float3(0.0, 0.0, 0.0);
    float hitAo = 1.0;

    // Trace up to 2 delta mirror bounces to find the first non-mirror reflected surface (A12: full material decode)
    for (uint b = 0u; b < 2u; ++b)
    {
        RayDesc ray;
        ray.Origin = curOrigin;
        ray.Direction = curDir;
        ray.TMin = 0.0;
        ray.TMax = 1.0e5;
        RayHit hit;
        if (!traceClosest(rays, ray, hit))
        {
            break;
        }
        const float coneStart = viewDepth + totalDist;
        totalDist += hit.t;
        const float3 hitObjPos =
            hit.objectPos[0] + (hit.objectPos[1] - hit.objectPos[0]) * hit.barycentrics.x +
            (hit.objectPos[2] - hit.objectPos[0]) * hit.barycentrics.y;
        lastHitWorldPos = mul(hit.objectToWorld, float4(hitObjPos, 1.0));
        const GpuRayInstance rayInst = bdaPtr<GpuRayInstance>(root.rayInstances)[hit.rayInstance];
        const GpuNodeInstance node = bdaPtr<GpuNodeInstance>(root.nodeInstances)[rayInst.nodeInstanceIndex];
        lastHitPrevPos = mul(node.prevWorldMatrix, float4(hitObjPos, 1.0)).xyz;
        hitReflected = true;

        RayCone cone;
        cone.spread = coneSpread;
        cone.width = coneSpread * coneStart;
        const DrawContext draw = loadRayDrawContext(root, hit.rayInstance, hit.meshletRow, hit.objectToWorld);
        const GpuMaterial mat = loadMaterial(root, materialRow(draw.primitive));
        const bool isUnlit = materialBin(mat.flags) == kMaterialBinUnlit;
        const bool needsTangents = !isUnlit && materialNeedsTangents(mat);
        const bool needsUv1 = materialUsesUv1(mat, false, !isUnlit);
        const DecodedHit decoded = decodeHitForDraw(draw, hit, curDir, cone, needsTangents, needsUv1, !isUnlit);
        const SampledMaterial sampled = sampleMaterial(mat, decoded.surface, 0.0, isUnlit, false, !isUnlit);
        const BrdfInputs hitBrdf = fromMaterial(sampled);
        const float3 hitF0 = hitBrdf.f0 * sampled.specularWeight;
        const float hitNdotV = saturate(dot(sampled.n, -curDir));
        const bool isSecondMirror =
            !isUnlit && sampled.roughness <= threshold && max(hitF0.r, max(hitF0.g, hitF0.b)) > 0.04;

        if (!isSecondMirror || b == 1u)
        {
            hitNormal = sampled.n;
            hitRoughness = sampled.roughness;
            hitDiffuseAlbedo = hitBrdf.cDiff;
            hitSpecAlbedo = envBrdfApprox(hitBrdf.f0, hitNdotV, sampled.roughness) * sampled.specularWeight;
            hitAo = sampled.ao;
            break;
        }
        mirrorReflectance *= envBrdfApprox(hitBrdf.f0, hitNdotV, sampled.roughness) * sampled.specularWeight;
        bounceNormals[1] = sampled.n;
        mirrorBounceCount = 2u;
        curOrigin = safeSpawnPoint(hit, decoded.surface.geoNormal);
        curDir = reflect(curDir, sampled.n);
        if (dot(curDir, decoded.surface.geoNormal) <= 0.0)
        {
            hitNormal = sampled.n;
            hitRoughness = sampled.roughness;
            hitDiffuseAlbedo = hitBrdf.cDiff;
            hitSpecAlbedo = envBrdfApprox(hitBrdf.f0, hitNdotV, sampled.roughness) * sampled.specularWeight;
            hitAo = sampled.ao;
            break;
        }
    }

    float2 reflMv = float2(0.0, 0.0);
    float virtualDepthDelta = 0.0;
    const float3 virtualCur = hitReflected ? (primaryPos - viewDir * totalDist) : float3(0.0, 0.0, 0.0);
    const float4 curClip = hitReflected ? mul(camera.viewProj, float4(virtualCur, 1.0))
                                        : mul(camera.viewProj, float4(-viewDir, 0.0));
    if (hasHistory(root))
    {
        const float2 targetSize = float2(targets.renderSize);
        if (hitReflected)
        {
            // Virtual-image reflection reprojection: place reflected hit at totalDist along -viewDir and reflect
            // the object's displacement across the mirror plane(s) into virtual-image space
            const float3 virtualPrev =
                virtualCur + reflectDisplacement(lastHitPrevPos - lastHitWorldPos, bounceNormals, mirrorBounceCount);
            const float4 prevClip = mul(camera.prevViewProj, float4(virtualPrev, 1.0));
            if (curClip.w > 0.0 && prevClip.w > 0.0)
            {
                reflMv = (prevClip.xy / prevClip.w - curClip.xy / curClip.w) * 0.5 * targetSize;
                virtualDepthDelta = prevClip.w - curClip.w;
            }
        }
        else
        {
            // Sky reflection: virtual image of a point at infinity lies along -viewDir (w = 0)
            const float4 prevClip = mul(camera.prevViewProj, float4(-viewDir, 0.0));
            if (curClip.w > 0.0 && prevClip.w > 0.0)
            {
                reflMv = (prevClip.xy / prevClip.w - curClip.xy / curClip.w) * 0.5 * targetSize;
            }
        }
    }

    if (targets.specularHitDistanceStorage != kNoneIndex)
    {
        const float hitDist = hitReflected ? min(totalDist, 65504.0) : 65504.0;
        storageTex2D<float, kImageFormatR16f>(targets.specularHitDistanceStorage)[pixel] = hitDist;
    }
    if (targets.reflectionMotionVectorsStorage != kNoneIndex)
    {
        storageTex2D<float2, kImageFormatRg16f>(targets.reflectionMotionVectorsStorage)[pixel] = reflMv;
    }

    // M9F.3 Full Mirror PSR guide replacement for DLSS-RR (kGuideSurface stays untouched for glass behindDepth)
    if (hitReflected)
    {
        // Reflect hit shading normal back across mirror plane(s) into virtual-image space
        float3 virtNormal = hitNormal;
        if (mirrorBounceCount == 2u)
        {
            virtNormal = virtNormal - 2.0 * dot(virtNormal, bounceNormals[1]) * bounceNormals[1];
        }
        virtNormal = normalize(virtNormal - 2.0 * dot(virtNormal, bounceNormals[0]) * bounceNormals[0]);
        const float3 dlssNormal = (root.frameFlags & kFrameFlagInvertDlssNormal) != 0 ? -virtNormal : virtNormal;
        const float dlssRoughness = (root.frameFlags & kFrameFlagSquareDlssRoughness) != 0
            ? hitRoughness * hitRoughness
            : hitRoughness;
        const float3 virtDiff = saturate(hitDiffuseAlbedo * mirrorReflectance);
        float3 virtSpec = saturate(hitSpecAlbedo * mirrorReflectance);
        if (dot(virtDiff + virtSpec, float3(1.0 / 3.0)) < 1.0e-4)
        {
            virtSpec = max(virtSpec, float3(1.0e-4, 1.0e-4, 1.0e-4));
        }
        storageTex2D<float4, kImageFormatRgba16f>(targets.current.storage[kGuideNormalRoughness])[pixel] =
            float4(dlssNormal, dlssRoughness);
        storageTex2D<float4, kImageFormatRgba8>(targets.current.storage[kGuideDiffuseAlbedo])[pixel] =
            float4(virtDiff, hitAo);
        storageTex2D<float3, kImageFormatR11g11b10f>(targets.current.storage[kGuideSpecAlbedo])[pixel] = virtSpec;
        storageTex2D<float4, kImageFormatRgba16f>(targets.current.storage[kGuideMotion])[pixel] =
            float4(reflMv, virtualDepthDelta, 0.0);
        if (targets.dlssDepthStorage != kNoneIndex && curClip.w > 0.0)
        {
            storageTex2D<float, kImageFormatR32f>(targets.dlssDepthStorage)[pixel] =
                clamp(curClip.z / curClip.w, 0.0, 1.0);
        }
        if (targets.disocclusionMaskStorage != kNoneIndex)
        {
            float reflDisocc = 0.0;
            if (!hasHistory(root))
            {
                reflDisocc = 1.0;
            }
            else
            {
                const float2 prevPos = float2(pixel) + reflMv;
                const int2 maxPixel = int2(targets.renderSize) - 1;
                const int2 basePixel = int2(floor(prevPos));
                if (any(basePixel < -1) || any(basePixel > maxPixel))
                {
                    reflDisocc = 1.0;
                }
                else
                {
                    const Texture2D prevNormRough = tex2D(targets.previous.sampled[kGuideNormalRoughness]);
                    const int2 nearestTap = clamp(int2(round(prevPos)), int2(0, 0), maxPixel);
                    const float4 nrNearest = prevNormRough.Load(int3(nearestTap, 0));
                    bool matched =
                        dot(nrNearest.xyz, dlssNormal) >= 0.7 && abs(nrNearest.w - dlssRoughness) <= 0.25;
                    if (!matched)
                    {
                        [unroll]
                        for (int dy = 0; dy <= 1; ++dy)
                        {
                            [unroll]
                            for (int dx = 0; dx <= 1; ++dx)
                            {
                                const int2 tap = clamp(basePixel + int2(dx, dy), int2(0, 0), maxPixel);
                                const float4 nrTap = prevNormRough.Load(int3(tap, 0));
                                if (dot(nrTap.xyz, dlssNormal) >= 0.7 && abs(nrTap.w - dlssRoughness) <= 0.25)
                                {
                                    matched = true;
                                }
                            }
                        }
                    }
                    if (!matched)
                    {
                        reflDisocc = 1.0;
                    }
                }
            }
            if (reflDisocc > 0.0)
            {
                storageTex2D<float, kImageFormatR16f>(targets.disocclusionMaskStorage)[pixel] = 1.0;
            }
        }
    }
}
