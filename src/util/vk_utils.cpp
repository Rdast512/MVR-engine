#include "vk_utils.hpp"

#include "../static_headers/logger.hpp"
#include "debug.hpp"
#include "vk_tracy.hpp"

#include <array>
#include <atomic>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>

void transitionImageLayout(vk::raii::CommandBuffer* commandBuffer, vk::Image image, vk::ImageLayout oldLayout,
                           vk::ImageLayout newLayout, const vk::ImageSubresourceRange& subresourceRange,
                           uint32_t srcQueueFamily, uint32_t dstQueueFamily,
                           std::optional<vk::PipelineStageFlags2> srcStageMaskOverride,
                           std::optional<vk::PipelineStageFlags2> dstStageMaskOverride,
                           std::optional<vk::AccessFlags2> srcAccessMaskOverride,
                           std::optional<vk::AccessFlags2> dstAccessMaskOverride)
{
    ZoneScopedN("transitionImageLayout");
    vk::ImageMemoryBarrier2 barrier{.srcQueueFamilyIndex = srcQueueFamily,
                                    .dstQueueFamilyIndex = dstQueueFamily,
                                    .image = image,
                                    .subresourceRange = subresourceRange};
    vk::PipelineStageFlags2 srcStage = srcStageMaskOverride.value_or(vk::PipelineStageFlagBits2::eNone);
    vk::PipelineStageFlags2 dstStage = dstStageMaskOverride.value_or(vk::PipelineStageFlagBits2::eNone);
    vk::AccessFlags2 srcAccess = srcAccessMaskOverride.value_or(vk::AccessFlagBits2::eNone);
    vk::AccessFlags2 dstAccess = dstAccessMaskOverride.value_or(vk::AccessFlagBits2::eNone);
    if (srcStage == vk::PipelineStageFlagBits2::eNone && dstStage == vk::PipelineStageFlagBits2::eNone) {
        if (oldLayout == vk::ImageLayout::eUndefined && newLayout == vk::ImageLayout::eTransferDstOptimal) {
            srcStage = vk::PipelineStageFlagBits2::eTopOfPipe;
            dstStage = vk::PipelineStageFlagBits2::eTransfer;
            srcAccess = vk::AccessFlagBits2::eNone;
            dstAccess = vk::AccessFlagBits2::eTransferWrite;
        } else if (oldLayout == vk::ImageLayout::eTransferDstOptimal &&
                   newLayout == vk::ImageLayout::eShaderReadOnlyOptimal) {
            srcStage = vk::PipelineStageFlagBits2::eTransfer;
            dstStage = vk::PipelineStageFlagBits2::eFragmentShader;
            srcAccess = vk::AccessFlagBits2::eTransferWrite;
            dstAccess = vk::AccessFlagBits2::eShaderRead;
        } else if (oldLayout == vk::ImageLayout::eUndefined &&
                   newLayout == vk::ImageLayout::eDepthStencilAttachmentOptimal) {
            srcStage = vk::PipelineStageFlagBits2::eTopOfPipe;
            dstStage = vk::PipelineStageFlagBits2::eEarlyFragmentTests;
            srcAccess = vk::AccessFlagBits2::eNone;
            dstAccess =
                vk::AccessFlagBits2::eDepthStencilAttachmentWrite | vk::AccessFlagBits2::eDepthStencilAttachmentRead;
        } else if (oldLayout == vk::ImageLayout::eUndefined && newLayout == vk::ImageLayout::eColorAttachmentOptimal) {
            srcStage = vk::PipelineStageFlagBits2::eTopOfPipe;
            dstStage = vk::PipelineStageFlagBits2::eColorAttachmentOutput;
            srcAccess = vk::AccessFlagBits2::eNone;
            dstAccess = vk::AccessFlagBits2::eColorAttachmentWrite;
        } else {
            throw std::invalid_argument("unsupported layout transition");
        }
    }
    barrier.srcStageMask = srcStage;
    barrier.dstStageMask = dstStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    const vk::DependencyInfo dependencyInfo{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier};
    commandBuffer->pipelineBarrier2(dependencyInfo);
}

void createBuffer(vk::DeviceSize size, vk::BufferUsageFlags2 usage, vk::MemoryPropertyFlags properties,
                  vk::raii::Buffer& buffer, VmaAllocation& bufferMemory, VmaAllocator allocator,
                  const vk::raii::Device& device, const std::vector<uint32_t>& queueFamilyIndices,
                  std::string_view debugName, VmaAllocationCreateFlags extraAllocationFlags,
                  vk::DeviceSize minAlignment)
{
    ZoneScopedN("createBuffer");

    // maintenance5: usage lives in BufferUsageFlags2CreateInfo
    const vk::BufferUsageFlags2CreateInfo usage2{.usage = usage};
    // concurrent sharing needs at least two distinct families (VUID-VkBufferCreateInfo-sharingMode-00914)
    const bool isShared = queueFamilyIndices.size() > 1;
    vk::BufferCreateInfo bufferInfo{
        .pNext = &usage2,
        .size = size,
        .sharingMode = isShared ? vk::SharingMode::eConcurrent : vk::SharingMode::eExclusive,
        .queueFamilyIndexCount = isShared ? static_cast<uint32_t>(queueFamilyIndices.size()) : 0u,
        .pQueueFamilyIndices = isShared ? queueFamilyIndices.data() : nullptr};

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.preferredFlags = static_cast<VkMemoryPropertyFlags>(properties);

    const bool isHostVisible = (properties & vk::MemoryPropertyFlagBits::eHostVisible) != vk::MemoryPropertyFlags{};
    const bool isDeviceLocal = (properties & vk::MemoryPropertyFlagBits::eDeviceLocal) != vk::MemoryPropertyFlags{};
    if (isHostVisible && isDeviceLocal) {
        // ReBAR: host-visible device-local VRAM (write-combined, GPU-read priority)
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        allocInfo.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        allocInfo.priority = 0.75f;
    } else if (isHostVisible) {
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        const bool isHostCached = (properties & vk::MemoryPropertyFlagBits::eHostCached) != vk::MemoryPropertyFlags{};
        allocInfo.flags = isHostCached ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                                       : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        allocInfo.priority = 0.25f; // staging / CPU-visible (NVIDIA memory priority)
    } else {
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (isDeviceLocal) {
            allocInfo.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        }
        allocInfo.priority = 0.75f;
    }
    allocInfo.flags |= extraAllocationFlags;
    // BestPractices-vkBindBufferMemory-small-dedicated-allocation: do not force
    // dedicated blocks for small buffers (validation threshold is typically 1 MiB).
    // dgc preprocess faults on nvidia when suballocated, so it stays dedicated
    constexpr vk::DeviceSize kMinDedicatedAllocationBytes = 1024 * 1024;
    const bool isPreprocess = (usage & vk::BufferUsageFlagBits2::ePreprocessBufferEXT) != vk::BufferUsageFlags2{};
    if ((allocInfo.flags & VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT) != 0 && size < kMinDedicatedAllocationBytes &&
        !isPreprocess) {
        allocInfo.flags &= ~VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    }

    // bind after naming so bind-time validation messages carry the name
    allocInfo.flags |= VMA_ALLOCATION_CREATE_DONT_BIND_BIT;
    VkBuffer rawBuffer{};
    if (vmaCreateBufferWithAlignment(allocator, &static_cast<const VkBufferCreateInfo&>(bufferInfo), &allocInfo,
                                     minAlignment, &rawBuffer, &bufferMemory, nullptr) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate buffer with VMA");
    }
    buffer = vk::raii::Buffer(device, rawBuffer);
    setDebugName(device, buffer, debugName);
    if (vmaBindBufferMemory(allocator, bufferMemory, rawBuffer) != VK_SUCCESS) {
        buffer = nullptr;
        vmaFreeMemory(allocator, bufferMemory);
        bufferMemory = nullptr;
        throw std::runtime_error(std::format("Failed to bind memory for buffer {}", debugName));
    }

    static std::atomic<uint64_t> allocationCounter = 0;
    const uint64_t id = allocationCounter.fetch_add(1, std::memory_order_relaxed);
    const std::string uniqueName = std::format("{}Memory_{}", debugName, id);
    vmaSetAllocationName(allocator, bufferMemory, uniqueName.c_str());
}

void submitAndWait(vk::raii::CommandBuffer& commandBuffer, const vk::raii::Queue& queue)
{
    ZoneScopedN("submitAndWait");
    commandBuffer.end();
    // sync2 submit avoids WARNING-deprecation-sync2 / legacy QueueSubmit
    const vk::CommandBufferSubmitInfo commandBufferInfo{.commandBuffer = *commandBuffer};
    const vk::SubmitInfo2 submitInfo{.commandBufferInfoCount = 1, .pCommandBufferInfos = &commandBufferInfo};
    queue.submit2(submitInfo, nullptr);
    queue.waitIdle();
}

StagingBuffer::StagingBuffer(vk::DeviceSize sizeIn, VmaAllocator allocatorIn, const vk::raii::Device& device,
                             const std::vector<uint32_t>& queueFamilyIndices, std::string_view debugName)
{
    if (sizeIn == 0) {
        return;
    }
    createBuffer(sizeIn, vk::BufferUsageFlagBits2::eTransferSrc,
                 vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent, buffer, memory,
                 allocatorIn, device, queueFamilyIndices, debugName, VMA_ALLOCATION_CREATE_MAPPED_BIT);
    VmaAllocationInfo allocationInfo{};
    vmaGetAllocationInfo(allocatorIn, memory, &allocationInfo);
    allocator = allocatorIn;
    mapped = allocationInfo.pMappedData;
    size = sizeIn;
}

StagingBuffer::~StagingBuffer()
{
    if (allocator != nullptr) {
        // persistently mapped (MAPPED_BIT): VMA unmaps on destroy
        destroyVmaBuffer(allocator, buffer, memory);
        mapped = nullptr;
    }
}

StagingBuffer::StagingBuffer(StagingBuffer&& other) noexcept :
    allocator(std::exchange(other.allocator, nullptr)), buffer(std::move(other.buffer)),
    memory(std::exchange(other.memory, nullptr)), mapped(std::exchange(other.mapped, nullptr)),
    size(std::exchange(other.size, 0))
{
}

StagingBuffer& StagingBuffer::operator=(StagingBuffer&& other) noexcept
{
    if (this != &other) {
        if (allocator != nullptr) {
            destroyVmaBuffer(allocator, buffer, memory);
        }
        allocator = std::exchange(other.allocator, nullptr);
        buffer = std::move(other.buffer);
        memory = std::exchange(other.memory, nullptr);
        mapped = std::exchange(other.mapped, nullptr);
        size = std::exchange(other.size, 0);
    }
    return *this;
}

void StagingBuffer::write(vk::DeviceSize dstOffset, std::span<const std::byte> bytes) const
{
    if (bytes.empty()) {
        return;
    }
    if (mapped == nullptr || bytes.size_bytes() > size || dstOffset > size - bytes.size_bytes()) {
        throw std::out_of_range("StagingBuffer::write out of bounds");
    }
    std::memcpy(static_cast<std::byte*>(mapped) + dstOffset, bytes.data(), bytes.size_bytes());
}

void recordCopyBuffer(const vk::raii::CommandBuffer& cmd, vk::Buffer srcBuffer, vk::Buffer dstBuffer,
                      vk::DeviceSize size, vk::DeviceSize srcOffset, vk::DeviceSize dstOffset)
{
    if (size == 0) {
        return;
    }
    const vk::BufferCopy region{.srcOffset = srcOffset, .dstOffset = dstOffset, .size = size};
    cmd.copyBuffer(srcBuffer, dstBuffer, region);
}

void recordCopyToCopyBarrier(const vk::raii::CommandBuffer& cmd)
{
    const vk::MemoryBarrier2 barrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
        .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eCopy,
        .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
}

void writeGpuBufferDirect(const GpuBuffer& dst, vk::DeviceSize dstOffset, std::span<const std::byte> bytes)
{
    if (bytes.empty()) {
        return;
    }
    if (!dst.isDirectWritable()) {
        throw std::logic_error("writeGpuBufferDirect: target buffer is not ReBAR-mapped");
    }
    if (bytes.size_bytes() > dst.capacityBytes || dstOffset > dst.capacityBytes - bytes.size_bytes()) {
        throw std::out_of_range("writeGpuBufferDirect out of bounds");
    }
    std::memcpy(static_cast<std::byte*>(dst.mapped) + dstOffset, bytes.data(), bytes.size_bytes());
}

GpuBuffer createGpuBuffer(vk::DeviceSize capacityBytes, BufferMemoryMode memoryMode, VmaAllocator allocator,
                          const vk::raii::Device& device, const std::vector<uint32_t>& queueFamilyIndices,
                          std::string_view debugName, const char* tracyName, vk::BufferUsageFlags2 extraUsage)
{
    GpuBuffer target;
    target.memoryMode = memoryMode;
    target.capacityBytes = capacityBytes;
    if (capacityBytes == 0) {
        return target;
    }

    const vk::BufferUsageFlags2 usage = vk::BufferUsageFlagBits2::eTransferSrc |
        vk::BufferUsageFlagBits2::eTransferDst | vk::BufferUsageFlagBits2::eStorageBuffer |
        vk::BufferUsageFlagBits2::eShaderDeviceAddress | vk::BufferUsageFlagBits2::eMemoryDecompressionEXT | extraUsage;
    const bool isRebar = memoryMode == BufferMemoryMode::Rebar;
    const vk::MemoryPropertyFlags properties = isRebar
        ? (vk::MemoryPropertyFlagBits::eDeviceLocal | vk::MemoryPropertyFlagBits::eHostVisible |
           vk::MemoryPropertyFlagBits::eHostCoherent)
        : vk::MemoryPropertyFlags{vk::MemoryPropertyFlagBits::eDeviceLocal};
    const VmaAllocationCreateFlags allocFlags = isRebar ? VMA_ALLOCATION_CREATE_MAPPED_BIT : 0u;

    createBuffer(capacityBytes, usage, properties, target.buffer, target.memory, allocator, device, queueFamilyIndices,
                 debugName, allocFlags);
    if (isRebar) {
        VmaAllocationInfo allocationInfo{};
        vmaGetAllocationInfo(allocator, target.memory, &allocationInfo);
        target.mapped = allocationInfo.pMappedData;
    }
    target.address = device.getBufferAddress({.buffer = *target.buffer});
    if (tracyName != nullptr) {
        tracyResourceAlloc(static_cast<VkBuffer>(*target.buffer), static_cast<size_t>(capacityBytes), tracyName);
    }
    return target;
}

void destroyGpuBuffer(VmaAllocator allocator, GpuBuffer& target, const char* tracyName)
{
    // Rebar uses MAPPED_BIT: VMA unmaps on destroy
    destroyVmaBuffer(allocator, target.buffer, target.memory, tracyName);
    target.mapped = nullptr;
    target.address = 0;
    target.usedBytes = 0;
    target.capacityBytes = 0;
}

StagingBuffer recordStagedCopies(const vk::raii::Device& device, VmaAllocator allocator,
                                 const std::vector<uint32_t>& queueFamilyIndices, const vk::raii::CommandBuffer& cmd,
                                 std::span<const BufferCopyWrite> writes, std::string_view stagingDebugName)
{
    ZoneScopedN("recordStagedCopies");
    std::vector<vk::DeviceSize> stagingOffsets(writes.size());
    vk::DeviceSize totalBytes = 0;
    for (size_t i = 0; i < writes.size(); ++i) {
        stagingOffsets[i] = totalBytes;
        totalBytes = alignUpSize(totalBytes + writes[i].bytes.size_bytes(), kStagingAlignment);
    }
    if (totalBytes == 0) {
        return {};
    }
    ZoneValue(static_cast<uint64_t>(totalBytes));

    StagingBuffer staging(totalBytes, allocator, device, queueFamilyIndices, stagingDebugName);
    for (size_t i = 0; i < writes.size(); ++i) {
        staging.write(stagingOffsets[i], writes[i].bytes);
        recordCopyBuffer(cmd, staging.handle(), writes[i].dstBuffer, writes[i].bytes.size_bytes(), stagingOffsets[i],
                         writes[i].dstOffset);
    }
    return staging;
}

void uploadBufferStaged(const vk::raii::Device& device, VmaAllocator allocator,
                        const std::vector<uint32_t>& queueFamilyIndices, vk::raii::CommandBuffer& cmd,
                        const vk::raii::Queue& queue, vk::Buffer dstBuffer, std::span<const std::byte> bytes,
                        vk::DeviceSize dstOffset, std::string_view stagingDebugName)
{
    if (bytes.empty()) {
        return;
    }
    const std::array writes{BufferCopyWrite{.dstBuffer = dstBuffer, .dstOffset = dstOffset, .bytes = bytes}};
    uploadBuffersStaged(device, allocator, queueFamilyIndices, cmd, queue, writes, stagingDebugName);
}

void uploadBuffersStaged(const vk::raii::Device& device, VmaAllocator allocator,
                         const std::vector<uint32_t>& queueFamilyIndices, vk::raii::CommandBuffer& cmd,
                         const vk::raii::Queue& queue, std::span<const BufferCopyWrite> writes,
                         std::string_view stagingDebugName)
{
    ZoneScopedN("uploadBuffersStaged");
    bool hasBytes = false;
    for (const BufferCopyWrite& write : writes) {
        if (!write.bytes.empty()) {
            hasBytes = true;
            break;
        }
    }
    if (!hasBytes) {
        return;
    }

    StagingBuffer staging;
    cmd.begin(vk::CommandBufferBeginInfo{.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    try {
        staging = recordStagedCopies(device, allocator, queueFamilyIndices, cmd, writes, stagingDebugName);
        submitAndWait(cmd, queue);
    } catch (...) {
        try {
            cmd.reset();
        } catch (const vk::SystemError& error) {
            logError(std::format("staged upload command buffer reset failed: {}", error.what()), "VkUtils");
        }
        throw;
    }
}

HostBuffer createHostBuffer(vk::DeviceSize size, VmaAllocator allocator, const vk::raii::Device& device,
                            const std::vector<uint32_t>& queueFamilyIndices, std::string_view debugName,
                            const char* tracyName, vk::BufferUsageFlags2 extraUsage)
{
    HostBuffer target;
    createBuffer(size,
                 vk::BufferUsageFlagBits2::eUniformBuffer | vk::BufferUsageFlagBits2::eStorageBuffer |
                     vk::BufferUsageFlagBits2::eShaderDeviceAddress | extraUsage,
                 vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent, target.buffer,
                 target.memory, allocator, device, queueFamilyIndices, debugName, VMA_ALLOCATION_CREATE_MAPPED_BIT);
    VmaAllocationInfo allocationInfo{};
    vmaGetAllocationInfo(allocator, target.memory, &allocationInfo);
    target.mapped = allocationInfo.pMappedData;
    target.address = device.getBufferAddress({.buffer = *target.buffer});
    tracyResourceAlloc(static_cast<VkBuffer>(*target.buffer), static_cast<size_t>(size), tracyName);
    return target;
}

void destroyHostBuffer(VmaAllocator allocator, HostBuffer& target, const char* tracyName)
{
    // persistently mapped (MAPPED_BIT): VMA unmaps on destroy
    destroyVmaBuffer(allocator, target.buffer, target.memory, tracyName);
    target.mapped = nullptr;
    target.address = 0;
}

CounterReadback createCounterReadback(vk::DeviceSize size, VmaAllocator allocator, const vk::raii::Device& device,
                                      const std::vector<uint32_t>& queueFamilyIndices, std::string_view debugName,
                                      vk::BufferUsageFlags2 extraUsage)
{
    CounterReadback target;
    target.size = size;
    createBuffer(size,
                 vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress |
                     vk::BufferUsageFlagBits2::eTransferSrc | vk::BufferUsageFlagBits2::eTransferDst | extraUsage,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, target.counters, target.countersMemory, allocator, device,
                 queueFamilyIndices, debugName);
    target.address = device.getBufferAddress({.buffer = *target.counters});
    // host-cached: the CPU reads it, uncached ReBAR reads are slow
    createBuffer(size, vk::BufferUsageFlagBits2::eTransferDst | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                 vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent |
                     vk::MemoryPropertyFlagBits::eHostCached,
                 target.readback.buffer, target.readback.memory, allocator, device, queueFamilyIndices,
                 std::format("{}Readback", debugName), VMA_ALLOCATION_CREATE_MAPPED_BIT);
    VmaAllocationInfo allocationInfo{};
    vmaGetAllocationInfo(allocator, target.readback.memory, &allocationInfo);
    target.readback.mapped = allocationInfo.pMappedData;
    target.readback.address = device.getBufferAddress({.buffer = *target.readback.buffer});
    std::memset(target.readback.mapped, 0, static_cast<size_t>(size));
    return target;
}

void destroyCounterReadback(VmaAllocator allocator, CounterReadback& target)
{
    destroyVmaBuffer(allocator, target.counters, target.countersMemory);
    destroyHostBuffer(allocator, target.readback, nullptr);
    target.address = 0;
}

void recordCounterReset(const vk::raii::CommandBuffer& cmd, const CounterReadback& target)
{
    cmd.fillMemoryKHR(vk::DeviceAddressRangeKHR{.address = target.address, .size = target.size},
                      vk::AddressCommandFlagBitsKHR::eStorageBufferUsage, 0u);
    const vk::BufferMemoryBarrier2 resetBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eClear,
        .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = *target.counters,
        .offset = 0,
        .size = vk::WholeSize,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &resetBarrier});
}

void recordCounterReadback(const vk::raii::CommandBuffer& cmd, const CounterReadback& target,
                           vk::PipelineStageFlags2 writerStages)
{
    const vk::BufferMemoryBarrier2 copyBarrier{
        .srcStageMask = writerStages,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eCopy,
        .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = *target.counters,
        .offset = 0,
        .size = vk::WholeSize,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &copyBarrier});
    recordCopyBuffer(cmd, *target.counters, *target.readback.buffer, target.size);
    // a fence wait alone does not make device writes visible to the host
    const vk::BufferMemoryBarrier2 hostBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
        .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eHost,
        .dstAccessMask = vk::AccessFlagBits2::eHostRead,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = *target.readback.buffer,
        .offset = 0,
        .size = vk::WholeSize,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &hostBarrier});
}

vk::Format findSupportedFormat(const vk::raii::PhysicalDevice& physicalDevice, std::span<const vk::Format> candidates,
                               vk::ImageTiling tiling, vk::FormatFeatureFlags features)
{
    for (const auto format : candidates) {
        vk::FormatProperties props = physicalDevice.getFormatProperties2(format).formatProperties;

        if (tiling == vk::ImageTiling::eLinear && (props.linearTilingFeatures & features) == features) {
            return format;
        }
        if (tiling == vk::ImageTiling::eOptimal && (props.optimalTilingFeatures & features) == features) {
            return format;
        }
    }
    throw std::runtime_error("failed to find supported format!");
}

vk::raii::ImageView createImageView(const vk::raii::Device& device, vk::Image image, vk::Format format,
                                    vk::ImageAspectFlags aspectFlags, uint32_t mipLevels)
{
    vk::ImageViewCreateInfo viewInfo{.image = image,
                                     .viewType = vk::ImageViewType::e2D,
                                     .format = format,
                                     .subresourceRange = {.aspectMask = aspectFlags,
                                                          .baseMipLevel = 0,
                                                          .levelCount = mipLevels,
                                                          .baseArrayLayer = 0,
                                                          .layerCount = 1}};
    return vk::raii::ImageView(device, viewInfo);
}

void destroyVmaBuffer(VmaAllocator allocator, vk::raii::Buffer& buffer, VmaAllocation& allocation,
                      const char* tracyName)
{
    if (allocation == nullptr) {
        return;
    }
    // release first: raii destructor would vkDestroyBuffer the handle VMA frees
    VkBuffer raw = buffer.release();
    if (tracyName != nullptr) {
        tracyResourceFree(raw, tracyName);
    }
    vmaDestroyBuffer(allocator, raw, allocation);
    allocation = nullptr;
}

void destroyVmaImage(VmaAllocator allocator, vk::raii::Image& image, VmaAllocation& allocation, const char* tracyName)
{
    if (allocation == nullptr) {
        return;
    }
    VkImage raw = image.release();
    if (tracyName != nullptr) {
        tracyResourceFree(raw, tracyName);
    }
    vmaDestroyImage(allocator, raw, allocation);
    allocation = nullptr;
}
