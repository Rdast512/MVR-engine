module dominant_lights;

import types;
import core.binding;

// M9F.1 World-space camera-snapped 2-level 3D cascade for deterministic top-K physical light fixtures
// and M9F.2 NEE-AT visibility-guided tail sampling.
// Level 0 (fine):   16x8x16 cells @ 1.5 m (24x12x24 m around snapped camera origin)
// Level 1 (coarse): 16x8x16 cells @ 6.0 m (96x48x96 m around snapped camera origin)
// Pure function of worldPos + snapped world origins: zero rotation pop, exact ReSTIR DI temporal/spatial MIS,
// and usable at bounce-1 indirect hits inside the cascade.

// M9 scalar parameter unpacking (matches packGameParams in src/render/game_mode.hpp)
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

// M9F Phase D scalar parameter unpacking (matches packGameParams2 in src/render/game_mode.hpp)
public float gameMaxSpecTraceRoughness(GpuFrameRoot root)
{
    return float(root.gameParams2 & 0xffu) * (1.0 / 255.0);
}

public float gamePreDenoiserSoftClamp(GpuFrameRoot root)
{
    return float((root.gameParams2 >> 8u) & 0xffffu) * (1.0 / 256.0);
}

public uint dominantCascadeCellIndex(uint level, uint3 cell)
{
    return level * kDominantLevelCellCount + (cell.z * kDominantGridY + cell.y) * kDominantGridX + cell.x;
}

public uint dominantCascadeCellForWorldPos(GpuDominantCascadeHeader header, float3 worldPos)
{
    // Level 0 (fine)
    const int3 fine = int3(floor((worldPos - header.fineOrigin) / header.fineCellSize));
    if (all(fine >= int3(0, 0, 0)) &&
        all(fine < int3(int(kDominantGridX), int(kDominantGridY), int(kDominantGridZ))))
    {
        return dominantCascadeCellIndex(0u, uint3(fine));
    }
    // Level 1 (coarse)
    const int3 coarse = int3(floor((worldPos - header.coarseOrigin) / header.coarseCellSize));
    if (all(coarse >= int3(0, 0, 0)) &&
        all(coarse < int3(int(kDominantGridX), int(kDominantGridY), int(kDominantGridZ))))
    {
        return dominantCascadeCellIndex(1u, uint3(coarse));
    }
    return kNoneIndex;
}

public uint dominantCascadeCellForWorldPos(GpuFrameRoot root, float3 worldPos)
{
    if (root.dominantLightGrid == 0)
    {
        return kNoneIndex;
    }
    const GpuDominantCascadeHeader header = bdaPtr<GpuDominantCascadeHeader>(root.dominantLightGrid)[0];
    return dominantCascadeCellForWorldPos(header, worldPos);
}

public uint4 loadDominantLightsForCell(GpuFrameRoot root, uint cellIndex)
{
    if (root.dominantLightGrid == 0 || cellIndex >= kDominantClusterCount)
    {
        return uint4(kNoneIndex, kNoneIndex, kNoneIndex, kNoneIndex);
    }
    return bdaPtr<uint4>(root.dominantLightGrid + kDominantCascadeHeaderBytes)[cellIndex];
}

public uint4 loadDominantLightsForWorldPos(GpuFrameRoot root, float3 worldPos)
{
    const uint cellIndex = dominantCascadeCellForWorldPos(root, worldPos);
    return loadDominantLightsForCell(root, cellIndex);
}

// O(1) light index -> physical fixture ID lookup
public uint loadLightFixtureId(GpuFrameRoot root, uint lightIndex)
{
    if (root.lightFixtureIds == 0 || lightIndex >= root.localLightCount)
    {
        return kNoneIndex;
    }
    return bdaPtr<uint>(root.lightFixtureIds)[lightIndex];
}

// Check if fixtureId is in the cell's active deterministic top-K fixture set
public bool isLightInDominantSet(uint4 domFixtures, uint domCount, uint fixtureId)
{
    if (fixtureId == kNoneIndex || domCount == 0u)
    {
        return false;
    }
    if (domFixtures.x == fixtureId)
    {
        return true;
    }
    if (domCount > 1u && domFixtures.y == fixtureId)
    {
        return true;
    }
    if (domCount > 2u && domFixtures.z == fixtureId)
    {
        return true;
    }
    if (domCount > 3u && domFixtures.w == fixtureId)
    {
        return true;
    }
    return false;
}

// Binary search inside a fixture's unnormalized inclusive flux prefix-sum CDF.
// Returns the selected worldLights index and its discrete selection flux (triFlux = curCdf - prevCdf).
public bool sampleLightInFixture(GpuFrameRoot root, GpuLightFixture fixture, float u, out uint lightIndex,
                                 out float triFlux)
{
    lightIndex = kNoneIndex;
    triFlux = 0.0;
    if (fixture.lightCount == 0u || !(fixture.totalFlux > 0.0))
    {
        return false;
    }
    if (fixture.lightCount == 1u)
    {
        lightIndex = fixture.firstLightIndex;
        triFlux = fixture.totalFlux;
        return true;
    }
    if (root.lightFixtureCdf == 0)
    {
        return false;
    }
    float* cdf = bdaPtr<float>(root.lightFixtureCdf);
    const float target = clamp(u, 0.0, 0.99999994) * fixture.totalFlux;
    uint low = 0u;
    uint high = fixture.lightCount - 1u;
    while (low < high)
    {
        const uint mid = (low + high) >> 1u;
        if (cdf[fixture.cdfOffset + mid] <= target)
        {
            low = mid + 1u;
        }
        else
        {
            high = mid;
        }
    }
    const float curCdf = cdf[fixture.cdfOffset + low];
    const float prevCdf = low > 0u ? cdf[fixture.cdfOffset + low - 1u] : 0.0;
    triFlux = curCdf - prevCdf;
    if (!(triFlux > 0.0))
    {
        return false;
    }
    lightIndex = fixture.firstLightIndex + low;
    return true;
}

// Geometric irradiance score of a physical fixture at a cascade cell center (shared by dominantAssign & light_nee_at)
public float fixtureCellScore(GpuLightFixture fix, float3 cellCenter, float cellSize)
{
    if (!(fix.totalFlux > 0.0) || fix.lightCount == 0u)
    {
        return 0.0;
    }
    const float centerDist = length(fix.boundingSphere.xyz - cellCenter);
    const float d = max(centerDist - fix.boundingSphere.w, 0.35 * cellSize);
    return fix.totalFlux / (d * d);
}
