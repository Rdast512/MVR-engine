import types;
import core.binding;
import core.frame;
import core.math;
import core.dominant_lights;
import lighting.lights;
import lighting.triangle_lights;

// M9.3 Per-cluster deterministic top-K dominant local lights (spec/m9/README.md §4 M9.3).
// Runs on async compute right after light_world (overlapping graphics vis-buffer & resolve):
//   1. selectBrightestLightsMain: 256 threads scan all localLightCount world lights and retain top-2 per strided
//      partition (= 512 candidates) ranked by camera-frustum proximity irradiance (flux / (dist^2 + 1) weighted by
//      frustum proximity) so nearby interior sconces beat distant high-flux outdoor lights.
//   2. assignClusterDominantLightsMain: 16x9x16 workgroups of 64 threads; each cluster computes its unjittered
//      world-space bounding sphere from camera.invView + camera.proj (matching dominantClusterForWorldPos's unjittered
//      viewProj so still-camera clusters never shift with Halton jitter), scores all 512 candidates by exact volume
//      irradiance weight, and stores deterministic top-4 light indices in grid[cluster].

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

float3 localLightPosition(GpuLight light)
{
    if (light.type == LightType.Triangle)
    {
        const GpuTriangleLight tri = asTriangleLight(light);
        return tri.v0 + (tri.edge1 + tri.edge2) * (1.0 / 3.0);
    }
    return light.position;
}

// Camera-frustum proximity irradiance score for Stage 1 candidate filtering (fixes M9.3 global-flux blindness to
// nearby lower-flux interior lights while keeping distant behind-camera lights from evicting in-view fixtures).
float localLightProximityScore(GpuLight light, GpuCameraData camera)
{
    const float flux = localLightFlux(light);
    if (!(flux > 0.0))
    {
        return 0.0;
    }
    const float3 pos = localLightPosition(light);
    const float3 toLight = pos - camera.cameraPos;
    const float distSq = dot(toLight, toLight);
    const float4 clip = mul(camera.viewProj, float4(pos, 1.0));
    float frustumScale = 0.15;
    if (clip.w > 0.0)
    {
        const float2 ndc = clip.xy / clip.w;
        frustumScale = all(abs(ndc) <= 1.35) ? 1.0 : (all(abs(ndc) <= 2.25) ? 0.5 : 0.25);
    }
    else if (clip.w > -4.0)
    {
        // Lights immediately beside/behind the near plane still illuminate nearby foreground surfaces
        frustumScale = 0.5;
    }
    return (flux * frustumScale) / (distSq + 1.0);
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

static const uint kSelectGroupSize = 256u;

// Stage 1: 1 workgroup of 256 threads retains top-2 proximity-ranked lights per strided partition (= 512 candidates).
// Deterministic (tie-broken by smaller light index), zero atomics, preserves every light when count <= 512.
[shader("compute")]
[numthreads(kSelectGroupSize, 1, 1)]
void selectBrightestLightsMain(uint tid : SV_GroupIndex)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuCameraData camera = loadCamera(root);
    const uint localCount = root.localLightCount;
    uint bestIdx0 = kNoneIndex;
    uint bestIdx1 = kNoneIndex;
    float bestScore0 = 0.0;
    float bestScore1 = 0.0;
    for (uint i = tid; i < localCount; i += kSelectGroupSize)
    {
        const float score = localLightProximityScore(loadWorldLight(root, i), camera);
        if (score > bestScore0 || (score == bestScore0 && score > 0.0 && i < bestIdx0))
        {
            bestScore1 = bestScore0;
            bestIdx1 = bestIdx0;
            bestScore0 = score;
            bestIdx0 = i;
        }
        else if (score > bestScore1 || (score == bestScore1 && score > 0.0 && i < bestIdx1))
        {
            bestScore1 = score;
            bestIdx1 = i;
        }
    }
    uint* outCandidates = bdaPtr<uint>(push.candidates);
    outCandidates[tid * 2u + 0u] = bestScore0 > 0.0 ? bestIdx0 : kNoneIndex;
    outCandidates[tid * 2u + 1u] = bestScore1 > 0.0 ? bestIdx1 : kNoneIndex;
}

static const uint kAssignGroupSize = 64u;
groupshared uint gCandidateLight[kDominantCandidateCount];
groupshared float gCandidateWeight[kDominantCandidateCount];

// Stage 2: 16 x 9 x 16 workgroups, 64 threads per cluster. Reconstructs the unjittered frustum cluster's world-space
// bounding sphere from invView + proj (matching dominantClusterForWorldPos's unjittered viewProj), scores all 512
// candidates by exact volume irradiance weight, and extracts deterministic top-4 (ordered by weight, tie-broken by ID).
[shader("compute")]
[numthreads(kAssignGroupSize, 1, 1)]
void assignClusterDominantLightsMain(uint3 groupId : SV_GroupID, uint tid : SV_GroupIndex)
{
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const GpuCameraData camera = loadCamera(root);
    const uint clusterIdx = (groupId.z * kDominantGridY + groupId.y) * kDominantGridX + groupId.x;

    // Unjittered NDC corners of this frustum cluster -> unit-depth world ray directions matching camera.viewProj
    const float2 ndcMin = (float2(groupId.xy) / float2(kDominantGridX, kDominantGridY)) * 2.0 - 1.0;
    const float2 ndcMax = (float2(groupId.xy + 1u) / float2(kDominantGridX, kDominantGridY)) * 2.0 - 1.0;
    const float invP00 = 1.0 / camera.proj[0][0];
    const float invP11 = 1.0 / camera.proj[1][1];
    const float zNear = dominantSliceDepth(groupId.z);
    const float zFar = dominantSliceDepth(groupId.z + 1u);

    const float3 dir00 = mul(camera.invView, float4(ndcMin.x * invP00, ndcMin.y * invP11, -1.0, 0.0)).xyz;
    const float3 dir10 = mul(camera.invView, float4(ndcMax.x * invP00, ndcMin.y * invP11, -1.0, 0.0)).xyz;
    const float3 dir01 = mul(camera.invView, float4(ndcMin.x * invP00, ndcMax.y * invP11, -1.0, 0.0)).xyz;
    const float3 dir11 = mul(camera.invView, float4(ndcMax.x * invP00, ndcMax.y * invP11, -1.0, 0.0)).xyz;

    const float3 dirMid = 0.25 * (dir00 + dir10 + dir01 + dir11);
    const float zMid = 0.5 * (zNear + zFar);
    const float3 center = camera.cameraPos + dirMid * zMid;

    const float3 c0 = camera.cameraPos + dir00 * zNear - center;
    const float3 c1 = camera.cameraPos + dir10 * zNear - center;
    const float3 c2 = camera.cameraPos + dir01 * zNear - center;
    const float3 c3 = camera.cameraPos + dir11 * zNear - center;
    const float3 c4 = camera.cameraPos + dir00 * zFar - center;
    const float3 c5 = camera.cameraPos + dir10 * zFar - center;
    const float3 c6 = camera.cameraPos + dir01 * zFar - center;
    const float3 c7 = camera.cameraPos + dir11 * zFar - center;
    float maxDistSq = max(max(dot(c0, c0), dot(c1, c1)), max(dot(c2, c2), dot(c3, c3)));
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

    // Thread 0 selects deterministic top-K (K <= 4) from the 512 scored candidates in shared memory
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
