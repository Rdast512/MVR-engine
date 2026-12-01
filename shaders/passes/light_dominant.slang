import types;
import core.binding;
import core.dominant_lights;
import core.math;

// M9F.1 + SO-2 / SO-16: Physical emissive fixture update + wave-parallel world-space 2-level dominant cascade.
// Runs on async compute right after light_world:
//   1. updateFixturesMain: 1 workgroup (64 threads) per fixture updates world-space boundingSphere, totalFlux,
//      and unnormalized inclusive flux prefix-sum CDF in a single pass.
//   2. assignCascadeDominantLightsMain: 1 workgroup (64 threads) per cascade cell (4,096 cells total) performs
//      wave-parallel top-4 reduction over all fixtures with zero local-memory spills and zero thread-0 serial loops.

[[vk::push_constant]] ConstantBuffer<DominantLightsPushData> push;

static const uint kDominantGroupSize = 64u;
static const uint kMaxWavesPerGroup = 4u; // covers wave16, wave32, wave64

groupshared float gsWaveSums[kMaxWavesPerGroup];
groupshared float3 gsMinP[kMaxWavesPerGroup];
groupshared float3 gsMaxP[kMaxWavesPerGroup];
groupshared float gsTopW[kMaxWavesPerGroup * 4u];
groupshared uint gsTopId[kMaxWavesPerGroup * 4u];

float lightPower(GpuLight light)
{
    if (light.type == LightType.Triangle)
    {
        const GpuTriangleLight tri = reinterpret<GpuTriangleLight>(light);
        const float area = 0.5 * length(cross(tri.edge1, tri.edge2));
        const float faces = (tri.flags & kTriangleLightFlagDoubleSided) != 0 ? 2.0 : 1.0;
        return area * kPi * faces * luminance(tri.radiance);
    }
    return 4.0 * kPi * luminance(light.color * light.intensity);
}

// Stage 1: update each fixture's world-space boundingSphere, totalFlux, and inclusive flux CDF
[shader("compute")]
[numthreads(kDominantGroupSize, 1, 1)]
void updateFixturesMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    const uint fixtureId = groupId.x;
    if (fixtureId >= push.fixtureCount)
    {
        return;
    }
    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    if (root.lightFixtures == 0 || root.worldLights == 0)
    {
        return;
    }
    GpuLightFixture* fixtures = bdaPtr<GpuLightFixture>(root.lightFixtures);
    const GpuLightFixture fix = fixtures[fixtureId];
    const uint tid = localId.x;
    const uint lane = WaveGetLaneIndex();
    const uint laneCount = WaveGetLaneCount();
    const uint waveId = tid / laneCount;
    const uint numWaves = (kDominantGroupSize + laneCount - 1u) / laneCount;

    GpuLight* lights = bdaPtr<GpuLight>(root.worldLights);
    const bool hasCdf = root.lightFixtureCdf != 0;
    float* cdf = bdaPtr<float>(root.lightFixtureCdf);

    float3 localMin = float3(1e30, 1e30, 1e30);
    float3 localMax = float3(-1e30, -1e30, -1e30);
    float runningPrefix = 0.0;

    // Uniform loop across all 64 lanes in the workgroup
    for (uint base = 0u; base < fix.lightCount; base += kDominantGroupSize)
    {
        const uint i = base + tid;
        float power = 0.0;
        if (i < fix.lightCount)
        {
            const uint lightIdx = fix.firstLightIndex + i;
            if (lightIdx < root.localLightCount)
            {
                const GpuLight light = lights[lightIdx];
                power = lightPower(light);
                if (light.type == LightType.Triangle)
                {
                    const GpuTriangleLight tri = reinterpret<GpuTriangleLight>(light);
                    const float3 v0 = tri.v0;
                    const float3 v1 = tri.v0 + tri.edge1;
                    const float3 v2 = tri.v0 + tri.edge2;
                    localMin = min(localMin, min(v0, min(v1, v2)));
                    localMax = max(localMax, max(v0, max(v1, v2)));
                }
                else
                {
                    localMin = min(localMin, light.position);
                    localMax = max(localMax, light.position);
                }
            }
        }
        const float waveInclusive = WavePrefixSum(power) + power;
        if (lane == laneCount - 1u || tid == kDominantGroupSize - 1u)
        {
            gsWaveSums[waveId] = waveInclusive;
        }
        GroupMemoryBarrierWithGroupSync();

        float priorWaves = 0.0;
        for (uint w = 0u; w < waveId; ++w)
        {
            priorWaves += gsWaveSums[w];
        }
        float chunkTotal = 0.0;
        for (uint w = 0u; w < numWaves; ++w)
        {
            chunkTotal += gsWaveSums[w];
        }
        if (i < fix.lightCount && hasCdf)
        {
            cdf[fix.cdfOffset + i] = runningPrefix + priorWaves + waveInclusive;
        }
        runningPrefix += chunkTotal;
        GroupMemoryBarrierWithGroupSync();
    }

    // Reduce world-space bounding box across waves
    const float3 wMin = WaveActiveMin(localMin);
    const float3 wMax = WaveActiveMax(localMax);
    if (WaveIsFirstLane())
    {
        gsMinP[waveId] = wMin;
        gsMaxP[waveId] = wMax;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u)
    {
        float3 bMin = gsMinP[0];
        float3 bMax = gsMaxP[0];
        for (uint w = 1u; w < numWaves; ++w)
        {
            bMin = min(bMin, gsMinP[w]);
            bMax = max(bMax, gsMaxP[w]);
        }
        float4 sphere = float4(0.0, 0.0, 0.0, 0.0);
        if (fix.lightCount > 0u && all(bMax >= bMin))
        {
            const float3 center = 0.5 * (bMin + bMax);
            const float radius = 0.5 * length(bMax - bMin);
            sphere = float4(center, radius);
        }
        fixtures[fixtureId].boundingSphere = sphere;
        fixtures[fixtureId].totalFlux = runningPrefix;
    }
}

// Pure scalar top-4 insertion (zero dynamic array indexing / local-memory spills; deterministic tie-break)
void insertTop4(float w, uint id, inout float w0, inout uint id0, inout float w1, inout uint id1, inout float w2,
                inout uint id2, inout float w3, inout uint id3)
{
    if (!(w > 0.0))
    {
        return;
    }
    if (w > w0 || (w == w0 && id < id0))
    {
        w3 = w2; id3 = id2;
        w2 = w1; id2 = id1;
        w1 = w0; id1 = id0;
        w0 = w;  id0 = id;
    }
    else if (w > w1 || (w == w1 && id < id1))
    {
        w3 = w2; id3 = id2;
        w2 = w1; id2 = id1;
        w1 = w;  id1 = id;
    }
    else if (w > w2 || (w == w2 && id < id2))
    {
        w3 = w2; id3 = id2;
        w2 = w;  id2 = id;
    }
    else if (w > w3 || (w == w3 && id < id3))
    {
        w3 = w;  id3 = id;
    }
}

// Stage 2: wave-parallel top-4 fixture assignment per world-space cascade cell (4,096 workgroups x 32 threads)
// Single wave on wave32/wave64 -> zero shared-memory barriers on NVIDIA & AMD
static const uint kDominantAssignGroupSize = 32u;

[shader("compute")]
[numthreads(kDominantAssignGroupSize, 1, 1)]
void assignCascadeDominantLightsMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    const uint cellIndex = groupId.x;
    if (cellIndex >= kDominantClusterCount)
    {
        return;
    }
    const uint tid = localId.x;
    if (cellIndex == 0u && tid == 0u)
    {
        GpuDominantCascadeHeader header;
        header.fineOrigin = push.fineOrigin;
        header.fineCellSize = push.fineCellSize;
        header.coarseOrigin = push.coarseOrigin;
        header.coarseCellSize = push.coarseCellSize;
        bdaPtr<GpuDominantCascadeHeader>(push.grid)[0] = header;
    }

    const uint level = cellIndex / kDominantLevelCellCount;
    const uint localCell = cellIndex - level * kDominantLevelCellCount;
    const uint cx = localCell % kDominantGridX;
    const uint cy = (localCell / kDominantGridX) % kDominantGridY;
    const uint cz = localCell / (kDominantGridX * kDominantGridY);
    const float3 origin = level == 0u ? push.fineOrigin : push.coarseOrigin;
    const float cellSize = level == 0u ? push.fineCellSize : push.coarseCellSize;
    const float3 cellCenter = origin + (float3(float(cx), float(cy), float(cz)) + 0.5) * cellSize;

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const uint fixtureCount = min(push.fixtureCount, root.lightFixtureCount);
    const bool hasFixtures = root.lightFixtures != 0;
    GpuLightFixture* fixtures = bdaPtr<GpuLightFixture>(root.lightFixtures);

    float w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0;
    uint id0 = kNoneIndex, id1 = kNoneIndex, id2 = kNoneIndex, id3 = kNoneIndex;

    if (hasFixtures)
    {
        for (uint f = tid; f < fixtureCount; f += kDominantAssignGroupSize)
        {
            const float score = fixtureCellScore(fixtures[f], cellCenter, cellSize);
            insertTop4(score, f, w0, id0, w1, id1, w2, id2, w3, id3);
        }
    }

    // Wave-parallel top-4 extraction (4 rounds of WaveActiveMax + deterministic WaveActiveMin tie-break)
    float rw[4] = { 0.0, 0.0, 0.0, 0.0 };
    uint rid[4] = { kNoneIndex, kNoneIndex, kNoneIndex, kNoneIndex };
    [unroll]
    for (uint r = 0u; r < 4u; ++r)
    {
        const float bestW = WaveActiveMax(w0);
        if (!(bestW > 0.0))
        {
            break;
        }
        const uint winnerId = WaveActiveMin((w0 == bestW) ? id0 : 0xFFFFFFFFu);
        rw[r] = bestW;
        rid[r] = winnerId;
        if (id0 == winnerId)
        {
            w0 = w1; id0 = id1;
            w1 = w2; id1 = id2;
            w2 = w3; id2 = id3;
            w3 = 0.0; id3 = kNoneIndex;
        }
    }

    const uint laneCount = WaveGetLaneCount();
    const uint waveId = tid / laneCount;
    const uint numWaves = (kDominantAssignGroupSize + laneCount - 1u) / laneCount;

    if (numWaves == 1u)
    {
        if (tid == 0u)
        {
            bdaPtr<uint4>(push.grid + kDominantCascadeHeaderBytes)[cellIndex] = uint4(rid[0], rid[1], rid[2], rid[3]);
        }
        return;
    }

    if (WaveIsFirstLane())
    {
        const uint base = waveId * 4u;
        gsTopW[base + 0u] = rw[0]; gsTopId[base + 0u] = rid[0];
        gsTopW[base + 1u] = rw[1]; gsTopId[base + 1u] = rid[1];
        gsTopW[base + 2u] = rw[2]; gsTopId[base + 2u] = rid[2];
        gsTopW[base + 3u] = rw[3]; gsTopId[base + 3u] = rid[3];
    }
    GroupMemoryBarrierWithGroupSync();

    // Wave 0 reduces the numWaves * 4 candidates in parallel (only 8 lanes active on wave32)
    if (waveId == 0u)
    {
        const uint totalCand = numWaves * 4u;
        float cw = tid < totalCand ? gsTopW[tid] : 0.0;
        uint cid = tid < totalCand ? gsTopId[tid] : kNoneIndex;
        uint outId[4] = { kNoneIndex, kNoneIndex, kNoneIndex, kNoneIndex };
        [unroll]
        for (uint r = 0u; r < 4u; ++r)
        {
            const float bestW = WaveActiveMax(cw);
            if (!(bestW > 0.0))
            {
                break;
            }
            const uint winnerId = WaveActiveMin((cw == bestW) ? cid : 0xFFFFFFFFu);
            outId[r] = winnerId;
            if (cid == winnerId)
            {
                cw = 0.0;
                cid = kNoneIndex;
            }
        }
        if (tid == 0u)
        {
            bdaPtr<uint4>(push.grid + kDominantCascadeHeaderBytes)[cellIndex] =
                uint4(outId[0], outId[1], outId[2], outId[3]);
        }
    }
}
