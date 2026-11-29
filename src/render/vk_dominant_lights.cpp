#include "vk_dominant_lights.hpp"
#include "push_data.hpp"
#include "static_headers/logger.hpp"
#include "util/vk_tracy.hpp"
#include "util/vk_utils.hpp"

#include <algorithm>
#include <format>
#include <numeric>

DominantLights::DominantLights(const Device& device, const VkAllocator& allocator, const ShaderObjects& shaderObjects) :
    device(device), allocator(allocator), shaderObjects(shaderObjects)
{
    const vk::PhysicalDeviceLimits& limits = device.capabilities.properties2.properties.limits;
    const auto queueFamilies = device.physicalDevice.getQueueFamilyProperties2();
    if (limits.timestampPeriod > 0.0f &&
        queueFamilies[device.computeIndex].queueFamilyProperties.timestampValidBits > 0) {
        timestampPeriodNs = limits.timestampPeriod;
        timestamps = vk::raii::QueryPool(device.vkdevice, vk::QueryPoolCreateInfo{
                                                              .queryType = vk::QueryType::eTimestamp,
                                                              .queryCount = kQueriesPerFrame * MAX_FRAMES_IN_FLIGHT,
                                                          });
    }
}

DominantLights::~DominantLights() { releaseBuffers(); }

void DominantLights::ensureBuffers()
{
    if (gridBuffers[0] != nullptr) {
        return;
    }
    constexpr vk::DeviceSize kCandidateBytes = static_cast<vk::DeviceSize>(kDominantCandidateCount) * sizeof(uint32_t);
    constexpr vk::DeviceSize kGridBytes =
        static_cast<vk::DeviceSize>(kDominantClusterCount) * sizeof(uint32_t) * kDominantMaxLights;
    constexpr vk::BufferUsageFlags2 kUsage =
        vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress;

    for (uint32_t slot = 0; slot < MAX_FRAMES_IN_FLIGHT; ++slot) {
        createBuffer(kCandidateBytes, kUsage, vk::MemoryPropertyFlagBits::eDeviceLocal, candidateBuffers[slot],
                     candidateMemories[slot], allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("DominantLightCandidates_{}", slot));
        candidateAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *candidateBuffers[slot]});

        createBuffer(kGridBytes, kUsage, vk::MemoryPropertyFlagBits::eDeviceLocal, gridBuffers[slot],
                     gridMemories[slot], allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("DominantLightGrid_{}", slot));
        gridAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *gridBuffers[slot]});
    }
    logInfo(std::format("Dominant light grid allocated: {} clusters x {} lights ({:.1f} KiB/slot)",
                        kDominantClusterCount, kDominantMaxLights, static_cast<double>(kGridBytes) / 1024.0),
            "DominantLights");
}

void DominantLights::releaseBuffers()
{
    if (gridBuffers[0] == nullptr) {
        return;
    }
    for (uint32_t slot = 0; slot < MAX_FRAMES_IN_FLIGHT; ++slot) {
        destroyVmaBuffer(allocator.allocator, candidateBuffers[slot], candidateMemories[slot]);
        candidateAddresses[slot] = 0;
        destroyVmaBuffer(allocator.allocator, gridBuffers[slot], gridMemories[slot]);
        gridAddresses[slot] = 0;
    }
    logInfo("Dominant light grid retired", "DominantLights");
}

void DominantLights::prepareFrame(uint32_t frameSlot, uint32_t frameNumber, uint32_t dominantCount,
                                  uint32_t localLightCount)
{
    collectTimestamps(frameSlot);
    const uint32_t clamped = localLightCount > 0 ? std::min(dominantCount, kDominantMaxLights) : 0u;
    activeDominantCount = clamped;
    if (clamped > 0) {
        ensureBuffers();
        lastActiveFrame = frameNumber;
    } else if (gridBuffers[0] != nullptr && frameNumber >= lastActiveFrame + MAX_FRAMES_IN_FLIGHT) {
        releaseBuffers();
    }
}

void DominantLights::recordBuild(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, vk::DeviceAddress frameRoot)
{
    if (!isActive()) {
        skipBuild(frameSlot);
        return;
    }
    ZoneScopedN("DominantLights::recordBuild");
    const uint32_t firstQuery = frameSlot * kQueriesPerFrame;
    const bool recordTiming = timestampPeriodNs > 0.0f;
    isTimed[frameSlot] = recordTiming;
    if (recordTiming) {
        cmd.resetQueryPool(*timestamps, firstQuery, kQueriesPerFrame);
        cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *timestamps, firstQuery);
    }
    const DominantLightsPushData push{
        .frameRoot = frameRoot,
        .candidates = candidateAddresses[frameSlot],
        .grid = gridAddresses[frameSlot],
        .dominantCount = activeDominantCount,
        .pad0 = 0,
    };
    // Stage 1: reduce all local lights into top-512 candidates (1 workgroup of 256 threads)
    ShaderObjects::bindComputeShader(cmd, shaderObjects.frameShaders.dominantSelect);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(1, 1, 1);
    if (recordTiming) {
        cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *timestamps, firstQuery + 1);
    }

    const vk::MemoryBarrier2 candidateBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &candidateBarrier});

    // Stage 2: assign deterministic top-K dominant lights to each 16x9x16 frustum cluster
    ShaderObjects::bindComputeShader(cmd, shaderObjects.frameShaders.dominantAssign);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(kDominantGridX, kDominantGridY, kDominantGridZ);
    if (recordTiming) {
        cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eAllCommands, *timestamps, firstQuery + 2);
    }
}

void DominantLights::skipBuild(uint32_t frameSlot) noexcept
{
    isTimed[frameSlot] = false;
    lastStartTick = 0;
    lastEndTick = 0;
    histories[0][historyHead] = 0.0f;
    histories[1][historyHead] = 0.0f;
    historyHead = (historyHead + 1) % kHistorySize;
    historyCount = std::min(historyCount + 1, kHistorySize);
}

void DominantLights::collectTimestamps(uint32_t frameSlot)
{
    if (!isTimed[frameSlot]) {
        return;
    }
    isTimed[frameSlot] = false;
    const auto [result, ticks] = timestamps.getResults<uint64_t>(
        frameSlot * kQueriesPerFrame, kQueriesPerFrame, kQueriesPerFrame * sizeof(uint64_t), sizeof(uint64_t),
        vk::QueryResultFlagBits::e64);
    if (result != vk::Result::eSuccess) {
        return;
    }
    const auto toMs = [this](uint64_t begin, uint64_t end) {
        return end > begin ? static_cast<float>(end - begin) * timestampPeriodNs * 1e-6f : 0.0f;
    };
    lastStartTick = ticks[0];
    lastEndTick = ticks[2];
    histories[0][historyHead] = toMs(ticks[0], ticks[1]);
    histories[1][historyHead] = toMs(ticks[1], ticks[2]);
    TracyPlot("Dominant select (async)", static_cast<double>(histories[0][historyHead]));
    TracyPlot("Dominant assign (async)", static_cast<double>(histories[1][historyHead]));
    historyHead = (historyHead + 1) % kHistorySize;
    historyCount = std::min(historyCount + 1, kHistorySize);
}

DominantLights::Stats DominantLights::getStats() const noexcept
{
    const auto average = [this](const std::array<float, kHistorySize>& samples) {
        return historyCount == 0
            ? 0.0f
            : std::reduce(samples.begin(), samples.end(), 0.0f) / static_cast<float>(historyCount);
    };
    const float selectMs = average(histories[0]);
    const float assignMs = average(histories[1]);
    return Stats{
        .selectMs = selectMs,
        .assignMs = assignMs,
        .totalMs = selectMs + assignMs,
        .lastStartTick = lastStartTick,
        .lastEndTick = lastEndTick,
    };
}
