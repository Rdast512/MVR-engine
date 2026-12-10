#pragma once
#include <vulkan/vulkan_raii.hpp>
#include "vma/vk_mem_alloc.h"

#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

inline constexpr vk::DeviceSize kStagingAlignment = 16;

[[nodiscard]] constexpr vk::DeviceSize alignUpSize(vk::DeviceSize size, vk::DeviceSize alignment) noexcept
{
    if (alignment <= 1) {
        return size;
    }
    return (size + alignment - 1) / alignment * alignment;
}

// Persistently mapped host-visible buffer (VMA_ALLOCATION_CREATE_MAPPED_BIT)
struct HostBuffer {
    vk::raii::Buffer buffer = nullptr;
    VmaAllocation memory = nullptr;
    void* mapped = nullptr;
    vk::DeviceAddress address = 0;
};

// Placement policy for growable GPU storage buffers (DeviceOnly for GPU-populated / streamed data, Rebar for direct CPU writes).
enum class BufferMemoryMode : uint8_t {
    DeviceOnly,
    Rebar,
};

// Growable VRAM buffer with BDA; mapped is non-null iff memoryMode == BufferMemoryMode::Rebar (write-combined, CPU write-only).
struct GpuBuffer {
    vk::raii::Buffer buffer = nullptr;
    VmaAllocation memory = nullptr;
    void* mapped = nullptr;
    vk::DeviceAddress address = 0;
    vk::DeviceSize usedBytes = 0;
    vk::DeviceSize capacityBytes = 0;
    BufferMemoryMode memoryMode = BufferMemoryMode::DeviceOnly;

    [[nodiscard]] bool isValid() const noexcept { return memory != nullptr; }
    [[nodiscard]] bool isDirectWritable() const noexcept { return mapped != nullptr; }
};

// Inserts a pipeline barrier to transition an image between layouts.
// Pure utility — does not depend on any manager class.
void transitionImageLayout(
    vk::raii::CommandBuffer* commandBuffer,
    vk::Image image,
    vk::ImageLayout oldLayout,
    vk::ImageLayout newLayout,
    const vk::ImageSubresourceRange& subresourceRange = {
        vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1
    },
    uint32_t srcQueueFamily = VK_QUEUE_FAMILY_IGNORED,
    uint32_t dstQueueFamily = VK_QUEUE_FAMILY_IGNORED,
    std::optional<vk::PipelineStageFlags2> srcStageMaskOverride = std::nullopt,
    std::optional<vk::PipelineStageFlags2> dstStageMaskOverride = std::nullopt,
    std::optional<vk::AccessFlags2> srcAccessMaskOverride = std::nullopt,
    std::optional<vk::AccessFlags2> dstAccessMaskOverride = std::nullopt);

// Creates a VkBuffer with VMA allocation, named before its memory is bound. Pure utility — does not depend on any
// manager class. minAlignment: lower bound on the buffer's start, on top of its memory requirements; 0 for none.
void createBuffer(
    vk::DeviceSize size,
    vk::BufferUsageFlags2 usage,
    vk::MemoryPropertyFlags properties,
    vk::raii::Buffer& buffer,
    VmaAllocation& bufferMemory,
    VmaAllocator allocator,
    const vk::raii::Device& device,
    const std::vector<uint32_t>& queueFamilyIndices,
    std::string_view debugName,
    VmaAllocationCreateFlags extraAllocationFlags = 0,
    vk::DeviceSize minAlignment = 0);

// Ends a one-time command buffer, submits it and blocks until the queue drains.
void submitAndWait(vk::raii::CommandBuffer& commandBuffer, const vk::raii::Queue& queue);

// One host-to-device copy region consumed by uploadBuffersStaged.
struct BufferCopyWrite {
    vk::Buffer dstBuffer = nullptr;
    vk::DeviceSize dstOffset = 0;
    std::span<const std::byte> bytes;
};

// Move-only RAII persistently mapped host-visible transfer source buffer.
class StagingBuffer {
public:
    StagingBuffer() = default;
    StagingBuffer(vk::DeviceSize size, VmaAllocator allocator, const vk::raii::Device& device,
                  const std::vector<uint32_t>& queueFamilyIndices, std::string_view debugName = "StagingBuffer");
    ~StagingBuffer();

    StagingBuffer(const StagingBuffer&) = delete;
    StagingBuffer& operator=(const StagingBuffer&) = delete;
    StagingBuffer(StagingBuffer&& other) noexcept;
    StagingBuffer& operator=(StagingBuffer&& other) noexcept;

    void write(vk::DeviceSize dstOffset, std::span<const std::byte> bytes) const;
    [[nodiscard]] vk::Buffer handle() const noexcept { return *buffer; }
    [[nodiscard]] vk::DeviceSize sizeBytes() const noexcept { return size; }
    [[nodiscard]] bool isValid() const noexcept { return memory != nullptr; }

private:
    VmaAllocator allocator = nullptr;
    vk::raii::Buffer buffer = nullptr;
    VmaAllocation memory = nullptr;
    void* mapped = nullptr;
    vk::DeviceSize size = 0;
};

// Records a buffer-to-buffer copy; no-op when size is 0.
void recordCopyBuffer(const vk::raii::CommandBuffer& cmd, vk::Buffer srcBuffer, vk::Buffer dstBuffer,
                      vk::DeviceSize size, vk::DeviceSize srcOffset = 0, vk::DeviceSize dstOffset = 0);
// Orders prior transfer writes before subsequent transfer writes on overlapping ranges.
void recordCopyToCopyBarrier(const vk::raii::CommandBuffer& cmd);

// Direct sequential write into persistently mapped ReBAR VRAM (WC: never read back on CPU).
void writeGpuBufferDirect(const GpuBuffer& dst, vk::DeviceSize dstOffset, std::span<const std::byte> bytes);

// Creates a VRAM buffer (StorageBuffer | ShaderDeviceAddress | TransferSrc | TransferDst | extraUsage).
// Rebar buffers are persistently mapped (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT).
[[nodiscard]] GpuBuffer createGpuBuffer(vk::DeviceSize capacityBytes, BufferMemoryMode memoryMode,
                                        VmaAllocator allocator, const vk::raii::Device& device,
                                        const std::vector<uint32_t>& queueFamilyIndices, std::string_view debugName,
                                        const char* tracyName = nullptr, vk::BufferUsageFlags2 extraUsage = {});
void destroyGpuBuffer(VmaAllocator allocator, GpuBuffer& target, const char* tracyName = nullptr);

// Non-blocking staged upload for streaming/async queues: packs writes into one StagingBuffer, records copy commands
// into an already-begun cmd, and returns the StagingBuffer for the caller to keep alive until GPU completion.
[[nodiscard]] StagingBuffer recordStagedCopies(const vk::raii::Device& device, VmaAllocator allocator,
                                               const std::vector<uint32_t>& queueFamilyIndices,
                                               const vk::raii::CommandBuffer& cmd,
                                               std::span<const BufferCopyWrite> writes,
                                               std::string_view stagingDebugName = "BatchStagingBuffer");

// Synchronous convenience wrappers built on recordStagedCopies + submitAndWait.
void uploadBufferStaged(const vk::raii::Device& device, VmaAllocator allocator,
                        const std::vector<uint32_t>& queueFamilyIndices, vk::raii::CommandBuffer& cmd,
                        const vk::raii::Queue& queue, vk::Buffer dstBuffer, std::span<const std::byte> bytes,
                        vk::DeviceSize dstOffset = 0, std::string_view stagingDebugName = "StagingBuffer");
void uploadBuffersStaged(const vk::raii::Device& device, VmaAllocator allocator,
                         const std::vector<uint32_t>& queueFamilyIndices, vk::raii::CommandBuffer& cmd,
                         const vk::raii::Queue& queue, std::span<const BufferCopyWrite> writes,
                         std::string_view stagingDebugName = "BatchStagingBuffer");

// Frees a VMA-backed buffer / image; no-op when allocation is null.
// Explicit vmaMapMemory mappings must be unmapped first (VMA asserts on m_MapCount).
// tracyName must match the pool used at alloc time; nullptr skips Tracy tracking.
void destroyVmaBuffer(VmaAllocator allocator, vk::raii::Buffer& buffer, VmaAllocation& allocation,
                      const char* tracyName = nullptr);
void destroyVmaImage(VmaAllocator allocator, vk::raii::Image& image, VmaAllocation& allocation,
                     const char* tracyName = nullptr);

// uniform + storage usage, host-visible coherent; tracyName nullptr skips Tracy tracking
[[nodiscard]] HostBuffer createHostBuffer(vk::DeviceSize size, VmaAllocator allocator, const vk::raii::Device& device,
                                          const std::vector<uint32_t>& queueFamilyIndices, std::string_view debugName,
                                          const char* tracyName, vk::BufferUsageFlags2 extraUsage = {});
// VMA unmaps on destroy; no-op when never created
void destroyHostBuffer(VmaAllocator allocator, HostBuffer& target, const char* tracyName);

// GPU-written counters the host reads after the slot's fence. Shaders write the device-local buffer at address; one
// copy per frame lands in host-cached readback.
struct CounterReadback {
    vk::raii::Buffer counters = nullptr;
    VmaAllocation countersMemory = nullptr;
    vk::DeviceAddress address = 0;
    vk::DeviceSize size = 0;
    HostBuffer readback;
};

[[nodiscard]] CounterReadback createCounterReadback(vk::DeviceSize size, VmaAllocator allocator,
                                                    const vk::raii::Device& device,
                                                    const std::vector<uint32_t>& queueFamilyIndices,
                                                    std::string_view debugName, vk::BufferUsageFlags2 extraUsage = {});
void destroyCounterReadback(VmaAllocator allocator, CounterReadback& target);
void recordCounterReset(const vk::raii::CommandBuffer& cmd, const CounterReadback& target);
void recordCounterReadback(const vk::raii::CommandBuffer& cmd, const CounterReadback& target,
                           vk::PipelineStageFlags2 writerStages = vk::PipelineStageFlagBits2::eComputeShader);

// first candidate whose tiling features include features; throws when none does
[[nodiscard]] vk::Format findSupportedFormat(const vk::raii::PhysicalDevice& physicalDevice,
                                             std::span<const vk::Format> candidates, vk::ImageTiling tiling,
                                             vk::FormatFeatureFlags features);
[[nodiscard]] vk::raii::ImageView createImageView(const vk::raii::Device& device, vk::Image image, vk::Format format,
                                                  vk::ImageAspectFlags aspectFlags, uint32_t mipLevels);
