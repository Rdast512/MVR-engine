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

    // Called at frame boundary after slot fence: allocates or retires buffers lazily
    void prepareFrame(uint32_t frameNumber, uint32_t dominantCount, uint32_t localLightCount);

    // Async compute command buffer, right after light_world's writes are visible
    void recordBuild(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, vk::DeviceAddress frameRoot) const;

    [[nodiscard]] bool isActive() const noexcept { return activeDominantCount > 0 && gridBuffers[0] != nullptr; }
    [[nodiscard]] uint32_t appliedDominantCount() const noexcept { return activeDominantCount; }
    [[nodiscard]] vk::DeviceAddress gridAddress(uint32_t frameSlot) const noexcept
    {
        return isActive() ? gridAddresses[frameSlot] : 0;
    }

private:
    void ensureBuffers();
    void releaseBuffers();

    const Device& device;
    const VkAllocator& allocator;
    const ShaderObjects& shaderObjects;

    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> candidateBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> candidateMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> candidateAddresses{};

    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> gridBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> gridMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> gridAddresses{};

    uint32_t activeDominantCount = 0;
    uint32_t lastActiveFrame = 0;
};
