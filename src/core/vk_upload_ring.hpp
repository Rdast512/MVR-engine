#pragma once

#include "../util/vk_utils.hpp"
#include "types.hpp"
#include "vk_allocator.hpp"
#include "vk_device.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <span>
#include <vulkan/vulkan_raii.hpp>

struct UploadRingStats
{
    vk::DeviceSize capacityBytes = 0;
    vk::DeviceSize usedBytes = 0;
    bool gpuDecompressSupported = false;
    bool gpuDecompressEnabled = false;
    uint32_t queueFamilyIndex = 0;
    bool onAsyncComputeQueue = false;
    uint64_t totalCompressedBytes = 0;
    uint64_t totalDecompressedBytes = 0;
    uint64_t totalPagesDecompressed = 0;
    double lastBatchDecompressMs = 0.0;
    double lastBatchThroughputMBps = 0.0;
};

struct GDeflatePageUpload
{
    std::span<const uint8_t> compressedBytes;
    vk::DeviceAddress dstAddress = 0;
    uint32_t uncompressedSize = 0;
};

// Persistently mapped ReBAR WC upload ring (64-128 MiB) + timeline-tracked async compute command submission
// for VK_EXT_memory_decompression (GDeflate 1.0) direct-to-VRAM streaming (M7.3 / X4).
class RebarUploadRing
{
public:
    static constexpr vk::DeviceSize kDefaultCapacityBytes = vk::DeviceSize{64u} * 1024u * 1024u;
    static constexpr uint32_t kCommandBufferSlots = 4u;

    struct Slice
    {
        void* mapped = nullptr;
        vk::DeviceAddress address = 0;
        vk::DeviceSize offset = 0;
        vk::DeviceSize size = 0;
    };

    RebarUploadRing(const Device& device, const VkAllocator& allocator,
                    vk::DeviceSize capacityBytes = kDefaultCapacityBytes);
    ~RebarUploadRing();

    RebarUploadRing(const RebarUploadRing&) = delete;
    RebarUploadRing& operator=(const RebarUploadRing&) = delete;
    RebarUploadRing(RebarUploadRing&&) = delete;
    RebarUploadRing& operator=(RebarUploadRing&&) = delete;

    [[nodiscard]] bool isGpuDecompressionSupported() const noexcept { return gpuDecompressSupported; }
    [[nodiscard]] bool isGpuDecompressionActive() const noexcept
    {
        return gpuDecompressSupported && gpuDecompressEnabled.load(std::memory_order_relaxed);
    }
    [[nodiscard]] bool getGpuDecompressionEnabled() const noexcept
    {
        return gpuDecompressEnabled.load(std::memory_order_relaxed);
    }
    void setGpuDecompressionEnabled(bool enabled) noexcept
    {
        gpuDecompressEnabled.store(enabled && gpuDecompressSupported, std::memory_order_relaxed);
    }
    [[nodiscard]] bool usesAsyncComputeQueue() const noexcept { return onAsyncCompute; }
    [[nodiscard]] bool usesDedicatedAssetQueue() const noexcept { return onDedicatedAssetQueue; }
    [[nodiscard]] uint32_t uploadQueueFamilyIndex() const noexcept { return queueFamilyIndex; }
    [[nodiscard]] vk::Semaphore timelineSemaphore() const noexcept { return *uploadTimeline; }
    [[nodiscard]] vk::Buffer ringBuffer() const noexcept { return *ring.buffer; }
    [[nodiscard]] uint64_t completedTimeline() const noexcept;
    [[nodiscard]] vk::DeviceSize capacityBytes() const noexcept { return ring.capacityBytes; }
    [[nodiscard]] vk::DeviceSize usedBytes() const noexcept;
    [[nodiscard]] UploadRingStats stats() const noexcept;

    // Serializes command-pool / ring / queue access across background asset workers and main-thread commit (M7.4).
    [[nodiscard]] std::unique_lock<std::mutex> lockUpload() { return std::unique_lock<std::mutex>(uploadMutex); }

    // Non-blocking reclamation of completed ring allocations and command slots; plots Upload/RingUsedBytes.
    void reclaimCompleted();

    // Waits until uploadTimeline reaches value and reclaims ring space.
    void waitTimeline(uint64_t value);

    // Allocates an aligned slice inside the ReBAR ring, draining the oldest in-flight batch only if full.
    [[nodiscard]] Slice allocate(vk::DeviceSize bytes, vk::DeviceSize alignment = 16u);

    // Acquires the next primary command buffer on the decompression queue (async compute, or graphics fallback).
    [[nodiscard]] vk::raii::CommandBuffer& beginCommandBuffer();

    // Ends and submits the command buffer on the decompression queue, signaling uploadTimeline and tracking ring tail.
    // Optional waitSemaphore/waitValue orders GPU copies after an in-flight frame without blocking the CPU.
    [[nodiscard]] uint64_t
    submitCommandBuffer(vk::raii::CommandBuffer& cmd, vk::Semaphore waitSemaphore = nullptr, uint64_t waitValue = 0u,
                        vk::PipelineStageFlags2 waitStage = vk::PipelineStageFlagBits2::eAllCommands);

    // Streams compressed GDeflate 1.0 pages through the ReBAR ring and executes vkCmdDecompressMemoryEXT in batches
    // that fit the ring, emitting a post-decompression barrier and updating throughput stats & Tracy plots.
    // Returns the final timeline value covering all submitted decompression batches (0 if pages is empty).
    [[nodiscard]] uint64_t decompressPagesToDevice(std::span<const GDeflatePageUpload> pages, bool waitForCompletion);

    // Streams uncompressed host bytes through the ReBAR ring via vkCmdCopyBuffer2 into a DeviceOnly buffer.
    [[nodiscard]] uint64_t copyHostBytesToDevice(vk::Buffer dstBuffer, vk::DeviceSize dstOffset,
                                                 std::span<const std::byte> bytes, bool waitForCompletion);

    void recordDecompressStats(uint64_t compressedBytes, uint64_t decompressedBytes, uint64_t pageCount,
                               double elapsedMs);

private:
    struct PendingRange
    {
        uint64_t timelineValue = 0;
        vk::DeviceSize tailAfter = 0;
    };

    const Device& device;
    const VkAllocator& allocator;
    const vk::raii::Queue& uploadQueue;
    uint32_t queueFamilyIndex = 0;
    bool onAsyncCompute = false;
    bool onDedicatedAssetQueue = false;
    bool gpuDecompressSupported = false;
    std::atomic<bool> gpuDecompressEnabled{false};

    mutable std::mutex uploadMutex;
    mutable std::mutex statsMutex;
    std::atomic<vk::DeviceSize> trackedUsedBytes{0u};

    GpuBuffer ring;
    vk::DeviceSize head = 0;
    vk::DeviceSize tail = 0;
    std::deque<PendingRange> pendingRanges;

    vk::raii::Semaphore uploadTimeline = nullptr;
    uint64_t nextTimelineValue = 0;

    vk::raii::CommandPool commandPool = nullptr;
    std::vector<vk::raii::CommandBuffer> commandBuffers;
    std::array<uint64_t, kCommandBufferSlots> slotTimelineValues{};
    uint32_t nextSlot = 0;

    uint64_t totalCompressedBytes = 0;
    uint64_t totalDecompressedBytes = 0;
    uint64_t totalPagesDecompressed = 0;
    double lastBatchDecompressMs = 0.0;
    double lastBatchThroughputMBps = 0.0;
};
