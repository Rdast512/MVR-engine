module dominant_lights;

import types;
import core.binding;

// M9 Game Mode packed parameter accessors and 3D frustum cluster helpers (mirrors src/render/game_mode.hpp)

public uint gameDominantLightCount(GpuFrameRoot root)
{
    return root.gameParams & 0xfu;
}

public uint gameIndirectBounces(GpuFrameRoot root)
{
    return max((root.gameParams >> 4u) & 0xfu, 1u);
}

public float gamePathRoughnessFloor(GpuFrameRoot root)
{
    return float((root.gameParams >> 8u) & 0xffu) * (1.0 / 255.0);
}

public float gameDiDecorrelationFactor(GpuFrameRoot root)
{
    return float((root.gameParams >> 16u) & 0xffu) * (1.0 / 255.0);
}

public float gamePsrRoughnessThreshold(GpuFrameRoot root)
{
    return float((root.gameParams >> 24u) & 0xffu) * (1.0 / 255.0);
}

// Logarithmic depth slice [0, kDominantGridZ - 1] for positive linear view depth
public uint dominantDepthSlice(float viewDepth)
{
    const float clamped = clamp(viewDepth, kDominantMinDepth, kDominantMaxDepth);
    const float logNorm = log2(clamped / kDominantMinDepth) / log2(kDominantMaxDepth / kDominantMinDepth);
    return min(uint(saturate(logNorm) * float(kDominantGridZ)), kDominantGridZ - 1u);
}

public float dominantSliceDepth(uint slice)
{
    return kDominantMinDepth * exp2((float(slice) / float(kDominantGridZ)) * log2(kDominantMaxDepth / kDominantMinDepth));
}

// Maps any world position to its 3D frustum cluster index (pure function of worldPos + camera.viewProj so
// ReSTIR DI/GI temporal & spatial MIS share the exact same target-PDF exclusion domain per surface!)
// Returns kNoneIndex if the point is behind the camera or outside the frustum.
public uint dominantClusterForWorldPos(GpuCameraData camera, float3 worldPos)
{
    const float4 clip = mul(camera.viewProj, float4(worldPos, 1.0));
    if (clip.w <= 0.0)
    {
        return kNoneIndex;
    }
    const float2 uv = (clip.xy / clip.w) * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv >= 1.0))
    {
        return kNoneIndex;
    }
    const uint cx = min(uint(uv.x * float(kDominantGridX)), kDominantGridX - 1u);
    const uint cy = min(uint(uv.y * float(kDominantGridY)), kDominantGridY - 1u);
    const uint cz = dominantDepthSlice(clip.w);
    return (cz * kDominantGridY + cy) * kDominantGridX + cx;
}

public uint4 loadDominantLightsForWorldPos(GpuFrameRoot root, GpuCameraData camera, float3 worldPos)
{
    if (root.dominantLightGrid == 0)
    {
        return uint4(kNoneIndex, kNoneIndex, kNoneIndex, kNoneIndex);
    }
    const uint cluster = dominantClusterForWorldPos(camera, worldPos);
    if (cluster == kNoneIndex)
    {
        return uint4(kNoneIndex, kNoneIndex, kNoneIndex, kNoneIndex);
    }
    return bdaPtr<uint4>(root.dominantLightGrid)[cluster];
}

public bool isLightInDominantSet(uint4 dominantLights, uint dominantCount, uint lightIndex)
{
    if (dominantCount > 0u && lightIndex == dominantLights.x)
    {
        return true;
    }
    if (dominantCount > 1u && lightIndex == dominantLights.y)
    {
        return true;
    }
    if (dominantCount > 2u && lightIndex == dominantLights.z)
    {
        return true;
    }
    if (dominantCount > 3u && lightIndex == dominantLights.w)
    {
        return true;
    }
    return false;
}
