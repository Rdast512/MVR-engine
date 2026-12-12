#include "types.slang"
#include "core/binding.slang"
#include "core/debug.slang"
#include "core/frame.slang"
#include "raytracing/hit.slang"
#include "raytracing/trace.slang"

// Primary-ray RT geometry debug pass (8x8 compute): visualizes CLAS cluster IDs (RtClusters) and
// hit distance heatmaps (RtHitDistance) directly from the live PTLAS, writing into GBuffer::resolvedColor.

struct RtDebugPushData
{
    uint64_t frameRoot;
};

[[vk::push_constant]] ConstantBuffer<RtDebugPushData> push;

[shader("compute")]
[numthreads(8, 8, 1)]
void rtDebugMain(uint3 tid : SV_DispatchThreadID)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuTargets targets = loadTargets(root);
    const uint2 pix = tid.xy;
    if (pix.x >= targets.renderWidth || pix.y >= targets.renderHeight)
    {
        return;
    }

    const GpuCameraData camera = loadCamera(root);
    float3 rayOrigin;
    float3 rayDir;
    float tNear;
    float tFar;
    computePrimaryRay(camera, pix, uint2(targets.renderWidth, targets.renderHeight), rayOrigin, rayDir, tNear, tFar);

    // Cull back-facing triangles on single-sided primitives to match vis_raster; double-sided PTLAS instances
    // set CULL_DISABLE so both faces still hit.
    const RayHit hit = traceClosest(root.tlas, rayOrigin, rayDir, tNear, tFar, RAY_FLAG_CULL_BACK_FACING_TRIANGLES);
    if (!hit.hit)
    {
        rwTex2DFloat4(targets.resolvedColorStorage)[pix] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    const uint mode = debugMode(root);
    float3 outColor = float3(0.0, 0.0, 0.0);

    if (mode == kDebugViewRtClusters)
    {
        const DecodedHitGeometry geo = decodeHitGeometry(root, hit, rayDir);
        outColor = debugIdColor(hit.clusterId);
        const float headlight = abs(dot(geo.worldGeoNormal, -rayDir));
        outColor *= 0.35 + 0.65 * headlight;

        if (debugHasFlag(root, kDebugFlagEdges))
        {
            const float minBary = min(geo.baryLambda.x, min(geo.baryLambda.y, geo.baryLambda.z));
            const float wire = 1.0 - smoothstep(0.0, 0.03, minBary);
            outColor = lerp(outColor, float3(0.0, 0.0, 0.0), wire);
        }
    }
    else if (mode == kDebugViewRtHitDistance)
    {
        outColor = debugHeatmap(hit.hitT * debugScale(root));
    }
    else
    {
        // Exercises full decodeHit (sampleMaterialLod + offsetRayOrigin) and traceVisibility in SPIR-V validation
        const DecodedHit decoded = decodeHit(root, hit, rayDir, 0.0);
        const bool visible = traceVisibility(root.tlas, decoded.rayOriginOffset, decoded.worldGeoNormal, 0.0, 1e-2);
        outColor = decoded.material.diffuseAlbedo * (visible ? 1.0 : 0.5);
    }

    rwTex2DFloat4(targets.resolvedColorStorage)[pix] = float4(outColor, 1.0);
}
