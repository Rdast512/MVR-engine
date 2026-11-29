#pragma once

#include "core/types.hpp"
#include "core/vk_allocator.hpp"
#include "core/vk_descriptors.hpp"
#include "core/vk_device.hpp"
#include "core/vk_frame_sync.hpp"

#include <cstdint>
#include <vulkan/vulkan_raii.hpp>

// M9.1 Spatiotemporal Blue Noise (STBN): 4 independent 64x64 Void-and-Cluster spatial blue-noise masks packed in
// a single 64x64 RGBA8_UNORM texture (16 KiB VRAM, L1 cache resident), combined in shaders with an exact 32-bit
// integer Roberts R4 Kronecker temporal sequence (zero FP32 overflow at any 32-bit frameIndex, zero periodicity).
class BlueNoiseTexture
{
public:
    static constexpr uint32_t kTileSize = 64;

    BlueNoiseTexture(const Device& device, const VkAllocator& allocator, FrameSync& frameSync,
                     DescriptorManager& descriptorManager);
    ~BlueNoiseTexture();

    BlueNoiseTexture(const BlueNoiseTexture&) = delete;
    BlueNoiseTexture& operator=(const BlueNoiseTexture&) = delete;
    BlueNoiseTexture(BlueNoiseTexture&&) = delete;
    BlueNoiseTexture& operator=(BlueNoiseTexture&&) = delete;

    [[nodiscard]] uint32_t descriptorIndex() const noexcept { return sampledIndex; }

private:
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;
    vk::raii::Image image = nullptr;
    VmaAllocation memory = nullptr;
    vk::raii::ImageView view = nullptr;
    uint32_t sampledIndex = kNoneIndex;
};
