import types;
import core.binding;
import core.dominant_lights;
import core.math;

// M9F.2 NEE-AT Visibility-Guided Tail Sampling builder (async compute, right after dominantAssign).
// Reuses the 4,096 world-space cascade cells:
//   - Reprojects previous frame's 16-slot (fixtureId, emaVis) state by integer world-space cell shift
//   - Updates per-slot EMA visibility from last frame's atomic hit/miss counters
//   - Merges up to 8 newly discovered unoccluded tail fixtures from last frame's feedback buckets
//   - Backfills empty slots on history reset / newly entered cascade cells from geometric fixture flux
//   - Zeroes current frame's feedback & visCounters buffers in-place (zero fillBuffer / transfer barriers)
//   - Writes 128 B GpuNeeAtCell (16 fixture IDs + unnormalized inclusive weight CDF) per cell

[[vk::push_constant]] ConstantBuffer<NeeAtPushData> push;

static const uint kNeeAtGroupSize = 64u;
static const float kVisEmaAlpha = 0.25;
static const float kVisPriorDecay = 0.02;
static const float kVisPrior = 0.25;
static const float kMinVisFloor = 0.02;

groupshared uint gsSlotFix[kNeeAtSlotsPerCell];
groupshared float gsSlotVis[kNeeAtSlotsPerCell];
groupshared float gsSlotWeight[kNeeAtSlotsPerCell];
groupshared uint gsDiscFix[kNeeAtFeedbackBuckets];
groupshared uint gsNeedsSeed;
groupshared float gsBestW[4];
groupshared uint gsBestId[4];

bool isAlreadyInSlots(uint fixId)
{
    for (uint s = 0u; s < kNeeAtSlotsPerCell; ++s)
    {
        if (gsSlotFix[s] == fixId)
        {
            return true;
        }
    }
    return false;
}

[shader("compute")]
[numthreads(kNeeAtGroupSize, 1, 1)]
void buildNeeAtMain(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID)
{
    const uint cellIndex = groupId.x;
    if (cellIndex >= kDominantClusterCount)
    {
        return;
    }
    const uint tid = localId.x;

    // Step 0: zero current frame's atomic feedback & visibility counter buffers for this cell
    if (tid < kNeeAtFeedbackBuckets && push.curFeedback != 0)
    {
        bdaPtr<uint>(push.curFeedback)[cellIndex * kNeeAtFeedbackBuckets + tid] = 0u;
    }
    if (tid < kNeeAtSlotsPerCell && push.curVisCounters != 0)
    {
        bdaPtr<uint>(push.curVisCounters)[cellIndex * kNeeAtSlotsPerCell + tid] = 0u;
    }

    const GpuFrameRoot root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0];
    const uint fixtureCount = root.lightFixtureCount;
    const bool hasFixtures = root.lightFixtures != 0;
    GpuLightFixture* fixtures = bdaPtr<GpuLightFixture>(root.lightFixtures);
    const GpuDominantCascadeHeader header = bdaPtr<GpuDominantCascadeHeader>(root.dominantLightGrid)[0];

    const uint level = cellIndex / kDominantLevelCellCount;
    const uint localCell = cellIndex - level * kDominantLevelCellCount;
    const uint cx = localCell % kDominantGridX;
    const uint cy = (localCell / kDominantGridX) % kDominantGridY;
    const uint cz = localCell / (kDominantGridX * kDominantGridY);
    const float3 origin = level == 0u ? header.fineOrigin : header.coarseOrigin;
    const float cellSize = level == 0u ? header.fineCellSize : header.coarseCellSize;
    const float3 cellCenter = origin + (float3(float(cx), float(cy), float(cz)) + 0.5) * cellSize;

    const uint4 domFixtures = (push.dominantCount > 0u)
                                  ? loadDominantLightsForCell(root, cellIndex)
                                  : uint4(kNoneIndex, kNoneIndex, kNoneIndex, kNoneIndex);

    const int3 shift = level == 0u ? push.fineShift : push.coarseShift;
    const int3 prevCoord = int3(int(cx), int(cy), int(cz)) + shift;
    const bool hasPrev = (push.isHistoryReset == 0u) && (push.prevState != 0) &&
                         all(prevCoord >= int3(0, 0, 0)) &&
                         all(prevCoord < int3(int(kDominantGridX), int(kDominantGridY), int(kDominantGridZ)));
    const uint prevCellIndex = hasPrev ? dominantCascadeCellIndex(level, uint3(prevCoord)) : kNoneIndex;

    // Step 1: load & update previous 16 slots (threads 0..15) and 8 discovery buckets (threads 16..23)
    if (tid < kNeeAtSlotsPerCell)
    {
        uint fixId = kNoneIndex;
        float emaVis = 0.0;
        float weight = 0.0;
        if (hasPrev && hasFixtures)
        {
            const GpuNeeAtCellState prev = bdaPtr<GpuNeeAtCellState>(push.prevState)[prevCellIndex];
            fixId = prev.fixtureIds[tid];
            emaVis = prev.emaVis[tid];
            if (fixId < fixtureCount && !isLightInDominantSet(domFixtures, push.dominantCount, fixId))
            {
                const float geom = fixtureCellScore(fixtures[fixId], cellCenter, cellSize);
                if (geom > 0.0)
                {
                    if (push.prevVisCounters != 0)
                    {
                        const uint cnt = bdaPtr<uint>(push.prevVisCounters)[prevCellIndex * kNeeAtSlotsPerCell + tid];
                        const uint vis = cnt & 0xFFFFu;
                        const uint tot = cnt >> 16u;
                        if (tot > 0u)
                        {
                            const float obs = saturate(float(vis) / float(tot));
                            emaVis = lerp(emaVis, obs, kVisEmaAlpha);
                        }
                        else
                        {
                            emaVis = lerp(emaVis, kVisPrior, kVisPriorDecay);
                        }
                    }
                    weight = geom * max(emaVis, kMinVisFloor);
                }
                else
                {
                    fixId = kNoneIndex;
                    emaVis = 0.0;
                }
            }
            else
            {
                fixId = kNoneIndex;
                emaVis = 0.0;
            }
        }
        gsSlotFix[tid] = fixId;
        gsSlotVis[tid] = emaVis;
        gsSlotWeight[tid] = weight;
    }
    else if (tid < kNeeAtSlotsPerCell + kNeeAtFeedbackBuckets)
    {
        const uint b = tid - kNeeAtSlotsPerCell;
        uint discFix = kNoneIndex;
        if (hasPrev && push.prevFeedback != 0)
        {
            const uint packed = bdaPtr<uint>(push.prevFeedback)[prevCellIndex * kNeeAtFeedbackBuckets + b];
            if (packed != 0u)
            {
                const uint candidate = packed & 0xFFFFu;
                if (candidate < fixtureCount && !isLightInDominantSet(domFixtures, push.dominantCount, candidate))
                {
                    discFix = candidate;
                }
            }
        }
        gsDiscFix[b] = discFix;
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 2: thread 0 merges discovered visible fixtures and checks whether geometric backfill is needed
    if (tid == 0u)
    {
        if (hasFixtures)
        {
            for (uint b = 0u; b < kNeeAtFeedbackBuckets; ++b)
            {
                const uint df = gsDiscFix[b];
                if (df == kNoneIndex)
                {
                    continue;
                }
                const float geom = fixtureCellScore(fixtures[df], cellCenter, cellSize);
                if (!(geom > 0.0))
                {
                    continue;
                }
                bool found = false;
                uint minSlot = 0u;
                float minWeight = gsSlotWeight[0];
                for (uint s = 0u; s < kNeeAtSlotsPerCell; ++s)
                {
                    if (gsSlotFix[s] == df)
                    {
                        gsSlotVis[s] = max(gsSlotVis[s], 0.5);
                        gsSlotWeight[s] = geom * max(gsSlotVis[s], kMinVisFloor);
                        found = true;
                        break;
                    }
                    if (gsSlotWeight[s] < minWeight)
                    {
                        minWeight = gsSlotWeight[s];
                        minSlot = s;
                    }
                }
                if (!found)
                {
                    const float newVis = 0.75;
                    const float newW = geom * newVis;
                    if (gsSlotFix[minSlot] == kNoneIndex || newW > minWeight)
                    {
                        gsSlotFix[minSlot] = df;
                        gsSlotVis[minSlot] = newVis;
                        gsSlotWeight[minSlot] = newW;
                    }
                }
            }
        }
        uint filled = 0u;
        for (uint s = 0u; s < kNeeAtSlotsPerCell; ++s)
        {
            if (gsSlotFix[s] != kNoneIndex)
            {
                ++filled;
            }
        }
        const uint maxTailFixtures = fixtureCount > push.dominantCount ? (fixtureCount - push.dominantCount) : 0u;
        const uint targetFilled = min(kNeeAtSlotsPerCell, maxTailFixtures);
        gsNeedsSeed = (hasFixtures && filled < targetFilled) ? (targetFilled - filled) : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 3: backfill empty slots with highest geometric-flux non-dominant fixtures (runs on reset / new cells)
    const uint seedRounds = gsNeedsSeed;
    if (seedRounds > 0u)
    {
        const uint laneCount = WaveGetLaneCount();
        const uint waveId = tid / laneCount;
        const uint numWaves = (kNeeAtGroupSize + laneCount - 1u) / laneCount;

        for (uint round = 0u; round < seedRounds; ++round)
        {
            float bestW = 0.0;
            uint bestId = kNoneIndex;
            for (uint f = tid; f < fixtureCount; f += kNeeAtGroupSize)
            {
                if (isLightInDominantSet(domFixtures, push.dominantCount, f) || isAlreadyInSlots(f))
                {
                    continue;
                }
                const float score = fixtureCellScore(fixtures[f], cellCenter, cellSize);
                if (score > bestW || (score == bestW && score > 0.0 && f < bestId))
                {
                    bestW = score;
                    bestId = f;
                }
            }
            const float waveMaxW = WaveActiveMax(bestW);
            const uint waveBestId = (waveMaxW > 0.0) ? WaveActiveMin((bestW == waveMaxW) ? bestId : 0xFFFFFFFFu)
                                                     : kNoneIndex;
            if (WaveIsFirstLane())
            {
                gsBestW[waveId] = waveMaxW;
                gsBestId[waveId] = waveBestId;
            }
            GroupMemoryBarrierWithGroupSync();

            if (tid == 0u)
            {
                float gW = 0.0;
                uint gId = kNoneIndex;
                for (uint w = 0u; w < numWaves; ++w)
                {
                    if (gsBestW[w] > gW || (gsBestW[w] == gW && gsBestW[w] > 0.0 && gsBestId[w] < gId))
                    {
                        gW = gsBestW[w];
                        gId = gsBestId[w];
                    }
                }
                if (gId != kNoneIndex && gW > 0.0)
                {
                    for (uint s = 0u; s < kNeeAtSlotsPerCell; ++s)
                    {
                        if (gsSlotFix[s] == kNoneIndex)
                        {
                            gsSlotFix[s] = gId;
                            gsSlotVis[s] = 0.5;
                            gsSlotWeight[s] = gW * 0.5;
                            break;
                        }
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    // Step 4: write updated persistent state and unnormalized inclusive CDF cell
    // M9F Phase D C3: when kGameFlagEmissiveCullFaint is active, drop faint tail fixtures below 1% of the cell's peak
    // tail weight so distant micro-bulb variance doesn't enter the cell CDF
    if (tid == 0u)
    {
        const bool cullFaint = (root.gameFlags & kGameFlagEmissiveCullFaint) != 0u;
        float maxW = 0.0;
        if (cullFaint)
        {
            for (uint s = 0u; s < kNeeAtSlotsPerCell; ++s)
            {
                maxW = max(maxW, gsSlotWeight[s]);
            }
        }
        const float minKeepW = maxW * 0.01;
        GpuNeeAtCellState outState;
        GpuNeeAtCell outCell;
        float running = 0.0;
        for (uint s = 0u; s < kNeeAtSlotsPerCell; ++s)
        {
            const float w = max(gsSlotWeight[s], 0.0);
            const bool keep = !cullFaint || (w >= minKeepW);
            outState.fixtureIds[s] = keep ? gsSlotFix[s] : kNoneIndex;
            outState.emaVis[s] = keep ? gsSlotVis[s] : 0.0;
            outCell.fixtureIds[s] = outState.fixtureIds[s];
            running += keep ? w : 0.0;
            outCell.cdf[s] = running;
        }
        bdaPtr<GpuNeeAtCellState>(push.curState)[cellIndex] = outState;
        bdaPtr<GpuNeeAtCell>(push.curCells)[cellIndex] = outCell;
    }
}
