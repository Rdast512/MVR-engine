#pragma once

#include "../Constants.h"
#include "core/types.hpp"
#include "core/vk_allocator.hpp"
#include "core/vk_device.hpp"
#include "game_mode.hpp"
#include "vk_shader_objects.hpp"

#include <array>
#include <cstdint>
#include <vulkan/vulkan_raii.hpp>

// M9.3 Per-cluster deterministic top-K dominant local light builder (spec/m9/README.md §4 M9.3).
// Runs on async compute right after light_world, overlapping graphics vis-buffer & resolve:
//   1. selectBrightestLightsMain: reduces all localLightCount world lights to top-256 flux candidates.
//   2. assignClusterDominantLightsMain: evaluates candidates per 16x9x16 view-frustum cluster and writes
//      uint4 dominant light indices (36 KiB per frame slot, fits in L2).
// Lazily allocates buffers only when dominantLocalLights > 0 and retires them after MAX_FRAMES_IN_FLIGHT.
class DominantLights
{
public:
    DominantLights(const Device& device, const VkAllocator& allocator, const ShaderObjects& shaderObjects);
    ~DominantLights();

    DominantLights(const DominantLights&) = delete;
    DominantLights& operator=(const DominantLights&) = delete;
    DominantLights(DominantLights&&) = delete;
    DominantLights& operator=(DominantLights&&) = delete;

    // rolling 120-frame averages of the async-compute dominant-light passes (M9F N7)
    struct Stats
    {
        float selectMs = 0.0f;
        float assignMs = 0.0f;
        float totalMs = 0.0f;
        uint64_t lastStartTick = 0;
        uint64_t lastEndTick = 0;
    };

    // Called at frame boundary after slot fence: collects previous timestamps and allocates/retires buffers lazily
    void prepareFrame(uint32_t frameSlot, uint32_t frameNumber, uint32_t dominantCount, uint32_t localLightCount);

    // Async compute command buffer, right after light_world's writes are visible
    void recordBuild(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, vk::DeviceAddress frameRoot);
    // Called when dominant lights are skipped this frame so rolling averages decay cleanly to 0
    void skipBuild(uint32_t frameSlot) noexcept;

    [[nodiscard]] bool isActive() const noexcept { return activeDominantCount > 0 && gridBuffers[0] != nullptr; }
    [[nodiscard]] uint32_t appliedDominantCount() const noexcept { return activeDominantCount; }
    [[nodiscard]] Stats getStats() const noexcept;
    [[nodiscard]] vk::DeviceAddress gridAddress(uint32_t frameSlot) const noexcept
    {
        return isActive() ? gridAddresses[frameSlot] : 0;
    }

private:
    static constexpr size_t kHistorySize = 120;
    // start, after dominantSelect, after dominantAssign
    static constexpr uint32_t kQueriesPerFrame = 3;

    void ensureBuffers();
    void releaseBuffers();
    void collectTimestamps(uint32_t frameSlot);

    const Device& device;
    const VkAllocator& allocator;
    const ShaderObjects& shaderObjects;

    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> candidateBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> candidateMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> candidateAddresses{};

    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> gridBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> gridMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> gridAddresses{};

    vk::raii::QueryPool timestamps = nullptr;
    float timestampPeriodNs = 0.0f;
    std::array<bool, MAX_FRAMES_IN_FLIGHT> isTimed{};
    std::array<std::array<float, kHistorySize>, 2> histories{};
    size_t historyHead = 0;
    size_t historyCount = 0;
    uint64_t lastStartTick = 0;
    uint64_t lastEndTick = 0;

    uint32_t activeDominantCount = 0;
    uint32_t lastActiveFrame = 0;
};
