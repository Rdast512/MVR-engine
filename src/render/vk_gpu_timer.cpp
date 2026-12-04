#include "vk_gpu_timer.hpp"

#include "core/vk_aftermath.hpp"
#include "util/vk_tracy.hpp"

#include <numeric>

GpuTimer::GpuTimer(const Device& device)
{
    const vk::PhysicalDeviceLimits& limits = device.capabilities.properties2.properties.limits;
    const auto queueFamilies = device.physicalDevice.getQueueFamilyProperties2();
    if (limits.timestampPeriod <= 0.0f || queueFamilies[device.graphicsIndex].queueFamilyProperties.timestampValidBits == 0) {
        return;
    }
    timestampPeriodNs = limits.timestampPeriod;
    pool = vk::raii::QueryPool(device.vkdevice, vk::QueryPoolCreateInfo{
                                                    .queryType = vk::QueryType::eTimestamp,
                                                    .queryCount = kQueriesPerFrame * MAX_FRAMES_IN_FLIGHT,
                                                });
}

void GpuTimer::collect(uint32_t frameSlot)
{
    if (!isSupported() || !isWritten[frameSlot]) {
        return;
    }
    isWritten[frameSlot] = false;
    const std::optional<GpuTimerScope> splitScope = std::exchange(splitScopes[frameSlot], std::nullopt);
    const uint32_t queryCount = splitScope ? kQueriesPerFrame : kBaseQueryCount;
    const auto [result, ticks] = pool.getResults<uint64_t>(frameSlot * kQueriesPerFrame, queryCount,
                                                           queryCount * sizeof(uint64_t), sizeof(uint64_t),
                                                           vk::QueryResultFlagBits::e64);
    if (result != vk::Result::eSuccess) {
        ++missedFrames;
        lastTicks.fill(0);
        return;
    }
    lastTicks.fill(0);
    for (size_t i = 0; i < queryCount; ++i) {
        lastTicks[i] = ticks[i];
    }
    const auto toMs = [this](uint64_t beginTick, uint64_t endTick) {
        return endTick > beginTick ? static_cast<float>(endTick - beginTick) * timestampPeriodNs * 1e-6f : 0.0f;
    };
    for (size_t scope = 0; scope < kSequentialScopeCount; ++scope) {
        uint64_t startTick = ticks[scope];
        if (splitScope && scope == std::to_underlying(*splitScope)) {
            startTick = ticks[kSplitQueryIndex];
        }
        const float ms = toMs(startTick, ticks[scope + 1]);
        histories[scope][historyHead] = ms;
        TracyPlot(gpuTimerScopeName(static_cast<GpuTimerScope>(scope)), static_cast<double>(ms));
    }
    const float splitMs = splitScope ? toMs(ticks[std::to_underlying(*splitScope)], ticks[kSplitQueryIndex]) : 0.0f;
    histories[std::to_underlying(GpuTimerScope::SdkSubmitWait)][historyHead] = splitMs;
    TracyPlot(gpuTimerScopeName(GpuTimerScope::SdkSubmitWait), static_cast<double>(splitMs));
    historyHead = (historyHead + 1) % kHistorySize;
    historyCount = std::min(historyCount + 1, kHistorySize);
    ++collectedFrames;
}

void GpuTimer::begin(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot)
{
    aftermath::recordCheckpoint(cmd, "FrameBegin");
    if (!isSupported()) {
        return;
    }
    frame = frameSlot;
    splitScopes[frameSlot].reset();
    cmd.resetQueryPool(*pool, frameSlot * kQueriesPerFrame, kQueriesPerFrame);
    // top-of-pipe avoids stalling frame start behind prior frame submits on the same queue
    cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eTopOfPipe, *pool, frameSlot * kQueriesPerFrame);
    isWritten[frameSlot] = true;
}

void GpuTimer::end(const vk::raii::CommandBuffer& cmd, GpuTimerScope scope) const
{
    aftermath::recordCheckpoint(cmd, gpuTimerScopeName(scope));
    if (!isSupported()) {
        return;
    }
    // all commands: the span covers every earlier command, not just one stage
    cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *pool,
                        frame * kQueriesPerFrame + std::to_underlying(scope) + 1);
}

void GpuTimer::markSubmitSplit(const vk::raii::CommandBuffer& cmd, GpuTimerScope nextScope)
{
    if (!isSupported()) {
        return;
    }
    splitScopes[frame] = nextScope;
    cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *pool, frame * kQueriesPerFrame + kSplitQueryIndex);
}

float GpuTimer::averageMs(GpuTimerScope scope) const
{
    if (historyCount == 0) {
        return 0.0f;
    }
    // unfilled slots are zero, so summing the whole ring is exact
    const auto& samples = histories[std::to_underlying(scope)];
    return std::reduce(samples.begin(), samples.end(), 0.0f) / static_cast<float>(historyCount);
}
