import types;
import core.binding;
import core.frame;
import core.math;
import core.dominant_lights;
import lighting.lights;
import lighting.triangle_lights;

// M9.3 Per-cluster deterministic top-K dominant local lights (spec/m9/README.md §4 M9.3).
// Runs on async compute right after light_world (overlapping graphics vis-buffer & resolve):
//   1. selectBrightestLightsMain: reduces all localLightCount world lights into 256 deterministic
//      highest-flux candidate indices (1 workgroup of 256 threads, <0.02 ms on Bistro).
//   2. assignClusterDominantLightsMain: 16x9x16 workgroups of 64 threads; each cluster computes its
//      world-space bounding sphere from camera.rayOrigin/rayDx/rayDy + log depth slice, scores all
//      candidates by volume irradiance weight, and stores deterministic top-4 light indices in grid[cluster].

[[vk::push_constant]] ConstantBuffer<DominantLightsPushData> push;

float localLightFlux(GpuLight light)
{
    if (light.type == LightType.Triangle)
    {
        const GpuTriangleLight tri = asTriangleLight(light);
        const float area = 0.5 * length(cross(tri.edge1, tri.edge2));
        const float sides = (tri.flags & kTriangleLightFlagDoubleSided) != 0 ? 2.0 : 1.0;
        return area * sides * kPi * luminance(tri.radiance);
    }
    if (light.type == LightType.Directional)
    {
        return 0.0;
    }
    return 4.0 * kPi * light.intensity * luminance(light.color);
}

float localLightVolumeWeight(GpuLight light, float3 center, float radius)
{
    if (light.type == LightType.Triangle)
    {
        return triangleLightWeightForVolume(asTriangleLight(light), center, radius);
    }
    if (light.type == LightType.Directional)
    {
        return 0.0;
    }
    return punctualLightWeightForVolume(light, center, radius);
}

// Stage 1: 1 workgroup of 256 threads selects the brightest light from each strided partition of localLightCount.
// Deterministic, O(localLightCount / 256) per thread, zero atomics, always preserves all lights when count <= 256.
[shader("compute")]
[numthreads(kDominantCandidateCount, 1, 1)]
void selectBrightestLightsMain(uint tid : SV_GroupIndex)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const uint localCount = root.localLightCount;
    uint bestIndex = kNoneIndex;
    float bestFlux = -1.0;
    for (uint i = tid; i < localCount; i += kDominantCandidateCount)
    {
        const float flux = localLightFlux(loadWorldLight(root, i));
        if (flux > bestFlux)
        {
            bestFlux = flux;
            bestIndex = i;
        }
    }
    bdaPtr<uint>(push.candidates)[tid] = bestFlux > 0.0 ? bestIndex : kNoneIndex;
}

static const uint kAssignGroupSize = 64u;
groupshared uint gCandidateLight[kDominantCandidateCount];
groupshared float gCandidateWeight[kDominantCandidateCount];

// Stage 2: 16 x 9 x 16 workgroups, 64 threads per cluster. Scores all 256 candidates against the cluster's
// world-space bounding sphere and extracts the deterministic top-4 (ordered by descending weight, tie-broken by index).
[shader("compute")]
[numthreads(kAssignGroupSize, 1, 1)]
void assignClusterDominantLightsMain(uint3 groupId : SV_GroupID, uint tid : SV_GroupIndex)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuCameraData camera = loadCamera(root);
    const uint clusterIdx = (groupId.z * kDominantGridY + groupId.y) * kDominantGridX + groupId.x;

    // Reconstruct the 8 world-space corners of this frustum cluster from the camera ray basis (at unit view depth)
    const float2 tileMinPx = (float2(groupId.xy) / float2(kDominantGridX, kDominantGridY)) * camera.renderTargetSize;
    const float2 tileMaxPx =
        (float2(groupId.xy + 1u) / float2(kDominantGridX, kDominantGridY)) * camera.renderTargetSize;
    const float zNear = dominantSliceDepth(groupId.z);
    const float zFar = dominantSliceDepth(groupId.z + 1u);

    const float3 dir00 = camera.rayOrigin + tileMinPx.x * camera.rayDx + tileMinPx.y * camera.rayDy;
    const float3 dir10 = camera.rayOrigin + tileMaxPx.x * camera.rayDx + tileMinPx.y * camera.rayDy;
    const float3 dir01 = camera.rayOrigin + tileMinPx.x * camera.rayDx + tileMaxPx.y * camera.rayDy;
    const float3 dir11 = camera.rayOrigin + tileMaxPx.x * camera.rayDx + tileMaxPx.y * camera.rayDy;

    const float3 dirMid = 0.25 * (dir00 + dir10 + dir01 + dir11);
    const float zMid = 0.5 * (zNear + zFar);
    const float3 center = camera.cameraPos + dirMid * zMid;

    float maxDistSq = 0.0;
    const float3 c0 = camera.cameraPos + dir00 * zNear - center;
    const float3 c1 = camera.cameraPos + dir10 * zNear - center;
    const float3 c2 = camera.cameraPos + dir01 * zNear - center;
    const float3 c3 = camera.cameraPos + dir11 * zNear - center;
    const float3 c4 = camera.cameraPos + dir00 * zFar - center;
    const float3 c5 = camera.cameraPos + dir10 * zFar - center;
    const float3 c6 = camera.cameraPos + dir01 * zFar - center;
    const float3 c7 = camera.cameraPos + dir11 * zFar - center;
    maxDistSq = max(max(dot(c0, c0), dot(c1, c1)), max(dot(c2, c2), dot(c3, c3)));
    maxDistSq = max(maxDistSq, max(max(dot(c4, c4), dot(c5, c5)), max(dot(c6, c6), dot(c7, c7))));
    const float radius = sqrt(maxDistSq);

    const uint localCount = root.localLightCount;
    for (uint s = tid; s < kDominantCandidateCount; s += kAssignGroupSize)
    {
        const uint idx = bdaPtr<uint>(push.candidates)[s];
        float w = 0.0;
        if (idx != kNoneIndex && idx < localCount)
        {
            w = localLightVolumeWeight(loadWorldLight(root, idx), center, radius);
        }
        gCandidateLight[s] = w > 0.0 ? idx : kNoneIndex;
        gCandidateWeight[s] = w;
    }
    GroupMemoryBarrierWithGroupSync();

    // Thread 0 selects deterministic top-K (K <= 4) from the 256 scored candidates in shared memory
    if (tid == 0u)
    {
        uint topIdx[4] = {kNoneIndex, kNoneIndex, kNoneIndex, kNoneIndex};
        float topW[4] = {0.0, 0.0, 0.0, 0.0};
        const uint k = min(push.dominantCount, 4u);
        for (uint s = 0u; s < kDominantCandidateCount; ++s)
        {
            const float w = gCandidateWeight[s];
            const uint idx = gCandidateLight[s];
            if (idx == kNoneIndex || !(w > topW[3]))
            {
                continue;
            }
            // Insertion sort into top-4 (deterministic tie-break by smaller light index)
            for (uint slot = 0u; slot < k; ++slot)
            {
                if (w > topW[slot] || (w == topW[slot] && idx < topIdx[slot]))
                {
                    for (uint shift = 3u; shift > slot; --shift)
                    {
                        topW[shift] = topW[shift - 1u];
                        topIdx[shift] = topIdx[shift - 1u];
                    }
                    topW[slot] = w;
                    topIdx[slot] = idx;
                    break;
                }
            }
        }
        bdaPtr<uint4>(push.grid)[clusterIdx] = uint4(topIdx[0], topIdx[1], topIdx[2], topIdx[3]);
    }
}
