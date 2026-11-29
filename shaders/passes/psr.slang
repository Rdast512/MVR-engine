import types;
import core.binding;
import core.frame;
import core.math;
import core.dominant_lights;
import geometry.hit;
import geometry.surface;
import material.pbr;
import raytracing.trace;

// M9.2 Wave-early-out Primary Surface Replacement (PSR) reflection guide pass (spec/m9/README.md §4 M9.2).
// Runs after indirect/glass on smooth mirror-like surfaces (roughness <= psrRoughnessThreshold and F0 > 0.04).
// Traces up to 2 pure reflection bounces along reflect(-V, N) and writes exact virtual-image reflection motion
// vectors (pInMotionVectorsReflections) and specular hit distance (pInSpecularHitDistance) so DLSS-RR tracks
// reflected geometry cleanly under camera motion without smearing or edge boiling.
// Non-mirror waves exit immediately after 1 uint4 surface-guide load (< 0.02 ms overhead on diffuse tiles).

static const uint kPsrTile = 8;

[[vk::push_constant]] ConstantBuffer<FramePushData> push;

[shader("compute")]
[numthreads(kPsrTile, kPsrTile, 1)]
void psrMain(uint3 id : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    const uint2 pixel = id.xy;
    const bool inBounds = all(pixel < targets.renderSize);
    const bool hasOutputs = targets.reflectionMotionVectorsStorage != kNoneIndex ||
                            targets.specularHitDistanceStorage != kNoneIndex;
    if (!hasOutputs)
    {
        return;
    }

    uint4 packed = uint4(0u, 0u, 0u, 0u);
    bool isMirror = false;
    float viewDepth = 0.0;
    float3 normal = float3(0.0, 0.0, 1.0);
    float3 geoNormal = float3(0.0, 0.0, 1.0);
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
                const float threshold = gamePsrRoughnessThreshold(root);
                if (roughness <= threshold && max(f0.r, max(f0.g, f0.b)) > 0.04)
                {
                    isMirror = true;
                    viewDepth = asfloat(packed.x);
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
    float totalDist = 0.0;
    bool hitReflected = false;
    float3 lastHitWorldPos = primaryPos;
    float3 lastHitPrevPos = primaryPos;
    // Trace up to 2 delta mirror bounces to find the first non-mirror reflected surface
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
        totalDist += hit.t;
        const float3 hitObjPos =
            hit.objectPos[0] + (hit.objectPos[1] - hit.objectPos[0]) * hit.barycentrics.x +
            (hit.objectPos[2] - hit.objectPos[0]) * hit.barycentrics.y;
        lastHitWorldPos = mul(hit.objectToWorld, float4(hitObjPos, 1.0));
        const GpuRayInstance rayInst = bdaPtr<GpuRayInstance>(root.rayInstances)[hit.rayInstance];
        const GpuNodeInstance node = bdaPtr<GpuNodeInstance>(root.nodeInstances)[rayInst.nodeInstanceIndex];
        lastHitPrevPos = mul(node.prevWorldMatrix, float4(hitObjPos, 1.0)).xyz;
        hitReflected = true;
        // Stop at the first non-mirror hit (or after 2 bounces)
        const GpuPrimitive prim = bdaPtr<GpuPrimitive>(root.primitives)[rayInst.primitiveRow];
        const GpuMaterial mat = loadMaterial(root, materialRow(prim));
        if (mat.roughnessFactor > gamePsrRoughnessThreshold(root) || b == 1u)
        {
            break;
        }
        const float3 hitNormal =
            normalize(cross(hit.objectPos[1] - hit.objectPos[0], hit.objectPos[2] - hit.objectPos[0]));
        float3 worldGeoN = normalize(mul(float3x3(hit.objectToWorld), hitNormal));
        if (dot(worldGeoN, curDir) > 0.0)
        {
            worldGeoN = -worldGeoN;
        }
        curOrigin = safeSpawnPoint(hit, worldGeoN);
        curDir = reflect(curDir, worldGeoN);
    }

    if (targets.specularHitDistanceStorage != kNoneIndex)
    {
        const float hitDist = hitReflected ? min(totalDist, 65504.0) : 65504.0;
        storageTex2D<float, kImageFormatR16f>(targets.specularHitDistanceStorage)[pixel] = hitDist;
    }
    if (targets.reflectionMotionVectorsStorage != kNoneIndex)
    {
        float2 reflMv = float2(0.0, 0.0);
        if (hasHistory(root))
        {
            const float2 targetSize = float2(targets.renderSize);
            if (hitReflected)
            {
                // Virtual-image reflection reprojection: place reflected hit at totalDist along -viewDir
                const float3 virtualCur = primaryPos - viewDir * totalDist;
                const float3 virtualPrev = virtualCur + (lastHitPrevPos - lastHitWorldPos);
                const float4 curClip = mul(camera.viewProj, float4(virtualCur, 1.0));
                const float4 prevClip = mul(camera.prevViewProj, float4(virtualPrev, 1.0));
                if (curClip.w > 0.0 && prevClip.w > 0.0)
                {
                    reflMv = (prevClip.xy / prevClip.w - curClip.xy / curClip.w) * 0.5 * targetSize;
                }
            }
            else
            {
                // Sky reflection: infinite direction motion
                const float4 curClip = mul(camera.viewProj, float4(curDir, 0.0));
                const float4 prevClip = mul(camera.prevViewProj, float4(curDir, 0.0));
                if (curClip.w > 0.0 && prevClip.w > 0.0)
                {
                    reflMv = (prevClip.xy / prevClip.w - curClip.xy / curClip.w) * 0.5 * targetSize;
                }
            }
        }
        storageTex2D<float2, kImageFormatRg16f>(targets.reflectionMotionVectorsStorage)[pixel] = reflMv;
    }
}
