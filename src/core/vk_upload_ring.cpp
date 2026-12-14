#include "vk_upload_ring.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string_view>

namespace
{
    constexpr const char* kUploadRingTracyName = "GPU/RebarUploadRing";

    [[nodiscard]] constexpr vk::DeviceSize alignUp(vk::DeviceSize value, vk::DeviceSize alignment) noexcept
    {
        return (value + alignment - 1u) & ~(alignment - 1u);
    }

    [[nodiscard]] vk::DeviceSize resolveRingCapacity(vk::DeviceSize defaultBytes)
    {
        if (const char* envMib = std::getenv("ENGINE_UPLOAD_RING_MIB"); envMib != nullptr && envMib[0] != '\0') {
            const int parsed = std::atoi(envMib);
            if (parsed >= 16 && parsed <= 512) {
                return static_cast<vk::DeviceSize>(parsed) * 1024u * 1024u;
            }
        }
        return defaultBytes;
    }
} // namespace

RebarUploadRing::RebarUploadRing(const Device& deviceIn, const VkAllocator& allocatorIn, vk::DeviceSize capacityBytes) :
    device(deviceIn), allocator(allocatorIn), uploadQueue(deviceIn.assetUploadQueue()),
    queueFamilyIndex(deviceIn.assetUploadQueueFamilyIndex()), onAsyncCompute(deviceIn.hasDedicatedComputeQueue()),
    onDedicatedAssetQueue(deviceIn.hasDedicatedAssetComputeQueue())
{
    const auto methods = device.capabilities.memoryDecompression.decompressionMethods;
    gpuDecompressSupported =
        (methods & vk::MemoryDecompressionMethodFlagBitsEXT::eGdeflate10) != vk::MemoryDecompressionMethodFlagsEXT{};
    gpuDecompressEnabled.store(gpuDecompressSupported, std::memory_order_relaxed);

    if (const char* envGpu = std::getenv("ENGINE_GPU_DECOMPRESS"); envGpu != nullptr && envGpu[0] != '\0') {
        const std::string_view sv(envGpu);
        if (sv == "0" || sv == "false" || sv == "off") {
            gpuDecompressEnabled.store(false, std::memory_order_relaxed);
        } else if (sv == "1" || sv == "true" || sv == "on") {
            gpuDecompressEnabled.store(gpuDecompressSupported, std::memory_order_relaxed);
        }
    }

    const vk::DeviceSize resolvedCapacity = alignUp(
        std::max<vk::DeviceSize>(resolveRingCapacity(capacityBytes), vk::DeviceSize{16u} * 1024u * 1024u), 4096u);
    ring = createGpuBuffer(resolvedCapacity, BufferMemoryMode::Rebar, allocator.allocator, device.vkdevice,
                           device.queueFamilyIndices, "RebarUploadRing", kUploadRingTracyName,
                           vk::BufferUsageFlagBits2::eMemoryDecompressionEXT);

    const vk::SemaphoreTypeCreateInfo timelineTypeInfo{
        .semaphoreType = vk::SemaphoreType::eTimeline,
        .initialValue = 0u,
    };
    uploadTimeline = vk::raii::Semaphore(device.vkdevice, vk::SemaphoreCreateInfo{.pNext = &timelineTypeInfo});
    setDebugName(device.vkdevice, uploadTimeline, "UploadRingTimeline");

    const vk::CommandPoolCreateInfo poolInfo{
        .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        .queueFamilyIndex = queueFamilyIndex,
    };
    commandPool = vk::raii::CommandPool(device.vkdevice, poolInfo);
    setDebugName(device.vkdevice, commandPool, "UploadRingCommandPool");

    const vk::CommandBufferAllocateInfo allocInfo{
        .commandPool = *commandPool,
        .level = vk::CommandBufferLevel::ePrimary,
        .commandBufferCount = kCommandBufferSlots,
    };
    commandBuffers = vk::raii::CommandBuffers(device.vkdevice, allocInfo);
    for (uint32_t i = 0; i < kCommandBufferSlots; ++i) {
        setDebugName(device.vkdevice, commandBuffers[i], std::format("UploadRingCmd_{}", i));
    }

    logInfo(std::format("RebarUploadRing ready: {:.1f} MiB ReBAR WC | queue={} (family={}, dedicated={}) | "
                        "GDeflate1.0 supported={} enabled={}",
                        static_cast<double>(ring.capacityBytes) / (1024.0 * 1024.0),
                        onAsyncCompute ? "async-compute" : "graphics", queueFamilyIndex, onDedicatedAssetQueue,
                        gpuDecompressSupported, gpuDecompressEnabled.load(std::memory_order_relaxed)),
            "UploadRing");
}

RebarUploadRing::~RebarUploadRing()
{
    if (nextTimelineValue > 0u) {
        waitTimeline(nextTimelineValue);
    }
    commandBuffers.clear();
    commandPool = nullptr;
    uploadTimeline = nullptr;
    destroyGpuBuffer(allocator.allocator, ring, kUploadRingTracyName);
}

uint64_t RebarUploadRing::completedTimeline() const noexcept
{
    if (*uploadTimeline == nullptr) {
        return 0u;
    }
    return uploadTimeline.getCounterValue();
}

vk::DeviceSize RebarUploadRing::usedBytes() const noexcept { return trackedUsedBytes.load(std::memory_order_relaxed); }

UploadRingStats RebarUploadRing::stats() const noexcept
{
    const std::lock_guard lock(statsMutex);
    return UploadRingStats{
        .capacityBytes = ring.capacityBytes,
        .usedBytes = trackedUsedBytes.load(std::memory_order_relaxed),
        .gpuDecompressSupported = gpuDecompressSupported,
        .gpuDecompressEnabled = gpuDecompressEnabled.load(std::memory_order_relaxed),
        .queueFamilyIndex = queueFamilyIndex,
        .onAsyncComputeQueue = onAsyncCompute,
        .totalCompressedBytes = totalCompressedBytes,
        .totalDecompressedBytes = totalDecompressedBytes,
        .totalPagesDecompressed = totalPagesDecompressed,
        .lastBatchDecompressMs = lastBatchDecompressMs,
        .lastBatchThroughputMBps = lastBatchThroughputMBps,
    };
}

void RebarUploadRing::reclaimCompleted()
{
    if (*uploadTimeline == nullptr) {
        return;
    }
    const uint64_t completed = uploadTimeline.getCounterValue();
    while (!pendingRanges.empty() && pendingRanges.front().timelineValue <= completed) {
        tail = pendingRanges.front().tailAfter;
        pendingRanges.pop_front();
    }
    if (pendingRanges.empty() && head == tail) {
        head = 0u;
        tail = 0u;
    }
    const vk::DeviceSize currentUsed = (pendingRanges.empty() && head == tail)
        ? 0u
        : (head >= tail ? (head - tail) : ((ring.capacityBytes - tail) + head));
    trackedUsedBytes.store(currentUsed, std::memory_order_relaxed);
#ifdef TRACY_ENABLE
    TracyPlot("Upload/RingUsedBytes", static_cast<int64_t>(currentUsed));
#endif
}

void RebarUploadRing::waitTimeline(uint64_t value)
{
    if (value == 0u || *uploadTimeline == nullptr) {
        return;
    }
    const vk::Semaphore sem = *uploadTimeline;
    const vk::SemaphoreWaitInfo waitInfo{
        .semaphoreCount = 1u,
        .pSemaphores = &sem,
        .pValues = &value,
    };
    while (vk::Result::eTimeout == device.vkdevice.waitSemaphores(waitInfo, UINT64_MAX))
        ;
    reclaimCompleted();
}

RebarUploadRing::Slice RebarUploadRing::allocate(vk::DeviceSize bytes, vk::DeviceSize alignment)
{
    const vk::DeviceSize align = std::max<vk::DeviceSize>(alignment, 16u);
    const vk::DeviceSize req = std::max<vk::DeviceSize>(bytes, align);
    if (req > ring.capacityBytes) {
        throw std::runtime_error(
            std::format("RebarUploadRing::allocate ({} B) exceeds ring capacity ({} B)", req, ring.capacityBytes));
    }

    reclaimCompleted();
    while (true) {
        const vk::DeviceSize alignedHead = alignUp(head, align);
        if (pendingRanges.empty() && head == tail) {
            head = 0u;
            tail = 0u;
            const Slice slice{
                .mapped = ring.mapped,
                .address = ring.address,
                .offset = 0u,
                .size = bytes,
            };
            head = req;
            return slice;
        }

        if (head >= tail) {
            if (alignedHead + req <= ring.capacityBytes) {
                const Slice slice{
                    .mapped = static_cast<std::byte*>(ring.mapped) + alignedHead,
                    .address = ring.address + alignedHead,
                    .offset = alignedHead,
                    .size = bytes,
                };
                head = alignedHead + req;
                return slice;
            }
            // Wrap to 0 if tail leaves enough room at the front
            if (req < tail) {
                const Slice slice{
                    .mapped = ring.mapped,
                    .address = ring.address,
                    .offset = 0u,
                    .size = bytes,
                };
                head = req;
                return slice;
            }
        } else {
            if (alignedHead + req < tail) {
                const Slice slice{
                    .mapped = static_cast<std::byte*>(ring.mapped) + alignedHead,
                    .address = ring.address + alignedHead,
                    .offset = alignedHead,
                    .size = bytes,
                };
                head = alignedHead + req;
                return slice;
            }
        }

        if (pendingRanges.empty()) {
            throw std::runtime_error(
                std::format("RebarUploadRing::allocate ({} B) exhausted uncommitted ring space", req));
        }
        // Wait for the oldest in-flight submission to free ring tail space
        waitTimeline(pendingRanges.front().timelineValue);
    }
}

vk::raii::CommandBuffer& RebarUploadRing::beginCommandBuffer()
{
    const uint32_t slot = nextSlot;
    nextSlot = (nextSlot + 1u) % kCommandBufferSlots;
    if (slotTimelineValues[slot] > 0u) {
        waitTimeline(slotTimelineValues[slot]);
    }
    vk::raii::CommandBuffer& cmd = commandBuffers[slot];
    cmd.reset();
    cmd.begin(vk::CommandBufferBeginInfo{.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    return cmd;
}

uint64_t RebarUploadRing::submitCommandBuffer(vk::raii::CommandBuffer& cmd, vk::Semaphore waitSemaphore,
                                              uint64_t waitValue, vk::PipelineStageFlags2 waitStage)
{
    cmd.end();
    const uint64_t signalValue = ++nextTimelineValue;
    const vk::CommandBufferSubmitInfo cmdInfo{.commandBuffer = *cmd};
    const vk::SemaphoreSubmitInfo waitInfo{
        .semaphore = waitSemaphore,
        .value = waitValue,
        .stageMask = waitStage,
    };
    const vk::SemaphoreSubmitInfo signalInfo{
        .semaphore = *uploadTimeline,
        .value = signalValue,
        .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
    };
    const bool hasWait = (waitSemaphore != nullptr && waitValue > 0u);
    const vk::SubmitInfo2 submitInfo{
        .waitSemaphoreInfoCount = hasWait ? 1u : 0u,
        .pWaitSemaphoreInfos = hasWait ? &waitInfo : nullptr,
        .commandBufferInfoCount = 1u,
        .pCommandBufferInfos = &cmdInfo,
        .signalSemaphoreInfoCount = 1u,
        .pSignalSemaphoreInfos = &signalInfo,
    };
    uploadQueue.submit2(submitInfo, nullptr);

    // Record timeline value for the slot that was just acquired
    const uint32_t submittedSlot = (nextSlot + kCommandBufferSlots - 1u) % kCommandBufferSlots;
    slotTimelineValues[submittedSlot] = signalValue;
    pendingRanges.push_back(PendingRange{.timelineValue = signalValue, .tailAfter = head});
    const vk::DeviceSize currentUsed = head >= tail ? (head - tail) : ((ring.capacityBytes - tail) + head);
    trackedUsedBytes.store(currentUsed, std::memory_order_relaxed);
#ifdef TRACY_ENABLE
    TracyPlot("Upload/RingUsedBytes", static_cast<int64_t>(currentUsed));
#endif
    return signalValue;
}

void RebarUploadRing::recordDecompressStats(uint64_t compressedBytes, uint64_t decompressedBytes, uint64_t pageCount,
                                            double elapsedMs)
{
    const std::lock_guard lock(statsMutex);
    totalCompressedBytes += compressedBytes;
    totalDecompressedBytes += decompressedBytes;
    totalPagesDecompressed += pageCount;
    lastBatchDecompressMs = elapsedMs;
    if (elapsedMs > 0.0 && decompressedBytes > 0u) {
        lastBatchThroughputMBps = (static_cast<double>(decompressedBytes) / (1024.0 * 1024.0)) / (elapsedMs * 0.001);
#ifdef TRACY_ENABLE
        TracyPlot("Upload/DecompressMBps", lastBatchThroughputMBps);
#endif
    }
}

uint64_t RebarUploadRing::copyHostBytesToDevice(vk::Buffer dstBuffer, vk::DeviceSize dstOffset,
                                                std::span<const std::byte> bytes, bool waitForCompletion)
{
    ZoneScopedN("UploadRing::copyHostBytesToDevice");
    if (bytes.empty()) {
        return 0u;
    }
    const vk::DeviceSize maxChunk = std::max<vk::DeviceSize>(ring.capacityBytes / 2u, vk::DeviceSize{4u} << 20);
    uint64_t lastTimeline = 0u;
    vk::DeviceSize cursor = 0u;
    while (cursor < bytes.size()) {
        const vk::DeviceSize chunk = std::min<vk::DeviceSize>(maxChunk, bytes.size() - cursor);
        const Slice slice = allocate(chunk, 16u);
        std::memcpy(slice.mapped, bytes.data() + cursor, static_cast<size_t>(chunk));

        vk::raii::CommandBuffer& cmd = beginCommandBuffer();
        recordCopyBuffer(cmd, *ring.buffer, dstBuffer, chunk, slice.offset, dstOffset + cursor);
        const vk::MemoryBarrier2 barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
            .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &barrier});
        lastTimeline = submitCommandBuffer(cmd);
        cursor += chunk;
    }
    if (waitForCompletion && lastTimeline > 0u) {
        waitTimeline(lastTimeline);
    }
    return lastTimeline;
}

uint64_t RebarUploadRing::decompressPagesToDevice(std::span<const GDeflatePageUpload> pages, bool waitForCompletion)
{
    ZoneScopedN("GPU_DecompressGDeflate");
    if (pages.empty()) {
        return 0u;
    }

    const auto start = std::chrono::steady_clock::now();
    // Leave headroom so each batch never wraps mid-command-buffer
    const vk::DeviceSize maxBatchBytes = std::max<vk::DeviceSize>(ring.capacityBytes / 2u, vk::DeviceSize{4u} << 20);
    uint64_t lastTimeline = 0u;
    uint64_t batchCompressed = 0u;
    uint64_t batchDecompressed = 0u;

    size_t idx = 0u;
    while (idx < pages.size()) {
        vk::DeviceSize chunkBytes = 0u;
        size_t chunkEnd = idx;
        while (chunkEnd < pages.size()) {
            const vk::DeviceSize pageAligned = alignUp(pages[chunkEnd].compressedBytes.size(), 16u);
            if (chunkEnd > idx && chunkBytes + pageAligned > maxBatchBytes) {
                break;
            }
            chunkBytes += pageAligned;
            ++chunkEnd;
        }

        const Slice ringSlice = allocate(chunkBytes, 16u);
        auto* dstPtr = static_cast<uint8_t*>(ringSlice.mapped);
        vk::DeviceSize cursor = 0u;

        std::vector<vk::DecompressMemoryRegionEXT> regions;
        regions.reserve(chunkEnd - idx);
        for (size_t i = idx; i < chunkEnd; ++i) {
            const GDeflatePageUpload& p = pages[i];
            if (p.compressedBytes.empty() || p.uncompressedSize == 0u) {
                continue;
            }
            std::memcpy(dstPtr + cursor, p.compressedBytes.data(), p.compressedBytes.size());
            regions.push_back(vk::DecompressMemoryRegionEXT{
                .srcAddress = ringSlice.address + cursor,
                .dstAddress = p.dstAddress,
                .compressedSize = p.compressedBytes.size(),
                .decompressedSize = p.uncompressedSize,
            });
            batchCompressed += p.compressedBytes.size();
            batchDecompressed += p.uncompressedSize;
            cursor += alignUp(p.compressedBytes.size(), 16u);
        }

        if (!regions.empty()) {
            vk::raii::CommandBuffer& cmd = beginCommandBuffer();
            const auto beginLabelFn = device.vkdevice.getDispatcher()->vkCmdBeginDebugUtilsLabelEXT;
            const auto endLabelFn = device.vkdevice.getDispatcher()->vkCmdEndDebugUtilsLabelEXT;
            if (beginLabelFn != nullptr) {
                cmd.beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{.pLabelName = "GPU_DecompressGDeflate"});
            }
            cmd.decompressMemoryEXT(vk::DecompressMemoryInfoEXT{
                .decompressionMethod = vk::MemoryDecompressionMethodFlagBitsEXT::eGdeflate10,
                .regionCount = static_cast<uint32_t>(regions.size()),
                .pRegions = regions.data(),
            });
            // Publish decompressed VRAM bytes to downstream compute/copy/graphics/AS-build readers
            const vk::MemoryBarrier2 postBarrier{
                .srcStageMask = vk::PipelineStageFlagBits2::eMemoryDecompressionEXT,
                .srcAccessMask = vk::AccessFlagBits2::eMemoryDecompressionWriteEXT,
                .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
            };
            cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &postBarrier});
            if (endLabelFn != nullptr) {
                cmd.endDebugUtilsLabelEXT();
            }
            lastTimeline = submitCommandBuffer(cmd);
        }

        idx = chunkEnd;
    }

    if (waitForCompletion && lastTimeline > 0u) {
        waitTimeline(lastTimeline);
        const double elapsedMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        recordDecompressStats(batchCompressed, batchDecompressed, pages.size(), elapsedMs);
    }
    return lastTimeline;
}
