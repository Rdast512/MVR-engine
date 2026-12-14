#include "vk_frame_sync.hpp"
#include "Constants.h"
#include "static_headers/logger.hpp"
#include "util/debug.hpp"

#include <format>

FrameSync::FrameSync(const Device& device) : device(device)
{
    createCommandPool();
    createCommandBuffers();

    const vk::SemaphoreTypeCreateInfo timelineTypeInfo{
        .semaphoreType = vk::SemaphoreType::eTimeline,
        .initialValue = 0,
    };
    frameTimelineSemaphore = vk::raii::Semaphore(device.vkdevice, vk::SemaphoreCreateInfo{.pNext = &timelineTypeInfo});
    setDebugName(device.vkdevice, frameTimelineSemaphore, "FrameTimelineSemaphore");
}

void FrameSync::recreate(uint32_t swapChainImageCount)
{
    logInfo("recreate() started", "FrameSync");
    const vk::raii::Device& vkDevice = device.vkdevice;
    presentCompleteSemaphore.clear();
    renderFinishedSemaphore.clear();
    inFlightFences.clear();
    rtTimelineSemaphore = nullptr;
    rtTimelineValue = 0;
    lastGfxRtDoneValue = 0;
    slotAsyncDoneValue.fill(0);

    // acquire semaphore and fence per frame-in-flight
    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        presentCompleteSemaphore.emplace_back(vkDevice, vk::SemaphoreCreateInfo());
        inFlightFences.emplace_back(vkDevice, vk::FenceCreateInfo{.flags = vk::FenceCreateFlagBits::eSignaled});
    }
    // present signal per swapchain image
    for (size_t i = 0; i < swapChainImageCount; i++) {
        renderFinishedSemaphore.emplace_back(vkDevice, vk::SemaphoreCreateInfo());
    }

    // Vulkan 1.4 timeline semaphore for async compute <-> graphics synchronization
    const vk::SemaphoreTypeCreateInfo timelineTypeInfo{
        .semaphoreType = vk::SemaphoreType::eTimeline,
        .initialValue = 0,
    };
    rtTimelineSemaphore = vk::raii::Semaphore(vkDevice, vk::SemaphoreCreateInfo{.pNext = &timelineTypeInfo});
    setDebugName(vkDevice, rtTimelineSemaphore, "RtTimelineSemaphore");
}

void FrameSync::waitRtTimeline(uint64_t value) const
{
    if (value == 0 || *rtTimelineSemaphore == nullptr) {
        return;
    }
    const vk::Semaphore sem = *rtTimelineSemaphore;
    const vk::SemaphoreWaitInfo waitInfo{
        .semaphoreCount = 1u,
        .pSemaphores = &sem,
        .pValues = &value,
    };
    while (vk::Result::eTimeout == device.vkdevice.waitSemaphores(waitInfo, UINT64_MAX))
        ;
}

uint64_t FrameSync::completedFrameTimeline() const
{
    if (*frameTimelineSemaphore == nullptr) {
        return 0;
    }
    return frameTimelineSemaphore.getCounterValue();
}

FrameSync::OneTimeCommands FrameSync::oneTimeCommands()
{
    if (transferCommandBuffer.empty()) {
        return {.cmd = oneTimeGraphicsCommandBuffer, .queue = device.graphicsQueue};
    }
    return {.cmd = transferCommandBuffer[0], .queue = device.transferQueue};
}

void FrameSync::createCommandPool()
{
    logInfo("createCommandPool() started", "FrameSync");
    const vk::raii::Device& vkDevice = device.vkdevice;
    const vk::CommandPoolCreateInfo poolInfo{.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                             .queueFamilyIndex = device.graphicsIndex};
    commandPool = vk::raii::CommandPool(vkDevice, poolInfo);
    setDebugName(vkDevice, commandPool, "GraphicsCommandPool");

    if (device.hasDedicatedTransferQueue()) {
        const vk::CommandPoolCreateInfo transferPoolInfo{.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                                         .queueFamilyIndex = device.transferIndex};
        transferCommandPool = vk::raii::CommandPool(vkDevice, transferPoolInfo);
        setDebugName(vkDevice, transferCommandPool, "TransferCommandPool");
    }

    if (device.hasDedicatedComputeQueue()) {
        const vk::CommandPoolCreateInfo computePoolInfo{.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                                        .queueFamilyIndex = device.computeIndex};
        computeCommandPool = vk::raii::CommandPool(vkDevice, computePoolInfo);
        setDebugName(vkDevice, computeCommandPool, "AsyncComputeCommandPool");
    }
}

void FrameSync::createCommandBuffers()
{
    logInfo("createCommandBuffers() started", "FrameSync");
    const vk::raii::Device& vkDevice = device.vkdevice;
    commandBuffers.clear();
    postRtCommandBuffers.clear();
    nrcBeginCommandBuffers.clear();
    nrcTrainCommandBuffers.clear();
    nrcPostCommandBuffers.clear();
    dlssCommandBuffers.clear();
    nrdCommandBuffers.clear();
    compositeCommandBuffers.clear();
    transferCommandBuffer.clear();
    computeCommandBuffers.clear();

    const vk::CommandBufferAllocateInfo allocInfo{.commandPool = commandPool,
                                                  .level = vk::CommandBufferLevel::ePrimary,
                                                  .commandBufferCount = MAX_FRAMES_IN_FLIGHT};
    commandBuffers = vk::raii::CommandBuffers(vkDevice, allocInfo);
    postRtCommandBuffers = vk::raii::CommandBuffers(vkDevice, allocInfo);
    nrcBeginCommandBuffers = vk::raii::CommandBuffers(vkDevice, allocInfo);
    nrcTrainCommandBuffers = vk::raii::CommandBuffers(vkDevice, allocInfo);
    nrcPostCommandBuffers = vk::raii::CommandBuffers(vkDevice, allocInfo);
    dlssCommandBuffers = vk::raii::CommandBuffers(vkDevice, allocInfo);
    nrdCommandBuffers = vk::raii::CommandBuffers(vkDevice, allocInfo);
    compositeCommandBuffers = vk::raii::CommandBuffers(vkDevice, allocInfo);
    {
        const vk::CommandBufferAllocateInfo oneTimeInfo{
            .commandPool = commandPool, .level = vk::CommandBufferLevel::ePrimary, .commandBufferCount = 1};
        oneTimeGraphicsCommandBuffer = std::move(vk::raii::CommandBuffers(vkDevice, oneTimeInfo).front());
        setDebugName(vkDevice, oneTimeGraphicsCommandBuffer, "OneTimeGraphicsCommandBuffer");
    }
    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        setDebugName(vkDevice, commandBuffers[i], std::format("GraphicsCommandBuffer_{}", i));
        setDebugName(vkDevice, postRtCommandBuffers[i], std::format("GraphicsPostRtCommandBuffer_{}", i));
        setDebugName(vkDevice, nrcBeginCommandBuffers[i], std::format("GraphicsNrcBeginCommandBuffer_{}", i));
        setDebugName(vkDevice, nrcTrainCommandBuffers[i], std::format("GraphicsNrcTrainCommandBuffer_{}", i));
        setDebugName(vkDevice, nrcPostCommandBuffers[i], std::format("GraphicsNrcPostCommandBuffer_{}", i));
        setDebugName(vkDevice, dlssCommandBuffers[i], std::format("GraphicsDlssCommandBuffer_{}", i));
        setDebugName(vkDevice, nrdCommandBuffers[i], std::format("GraphicsNrdCommandBuffer_{}", i));
        setDebugName(vkDevice, compositeCommandBuffers[i], std::format("GraphicsCompositeCommandBuffer_{}", i));
    }

    if (device.hasDedicatedTransferQueue()) {
        const vk::CommandBufferAllocateInfo transferAllocInfo{.commandPool = transferCommandPool,
                                                              .level = vk::CommandBufferLevel::ePrimary,
                                                              .commandBufferCount = MAX_FRAMES_IN_FLIGHT};
        transferCommandBuffer = vk::raii::CommandBuffers(vkDevice, transferAllocInfo);
        for (size_t i = 0; i < transferCommandBuffer.size(); ++i) {
            setDebugName(vkDevice, transferCommandBuffer[i], std::format("TransferCommandBuffer_{}", i));
        }
    }

    if (device.hasDedicatedComputeQueue()) {
        const vk::CommandBufferAllocateInfo computeAllocInfo{.commandPool = computeCommandPool,
                                                             .level = vk::CommandBufferLevel::ePrimary,
                                                             .commandBufferCount = MAX_FRAMES_IN_FLIGHT};
        computeCommandBuffers = vk::raii::CommandBuffers(vkDevice, computeAllocInfo);
        for (size_t i = 0; i < computeCommandBuffers.size(); ++i) {
            setDebugName(vkDevice, computeCommandBuffers[i], std::format("AsyncComputeCommandBuffer_{}", i));
        }
        const vk::CommandBufferAllocateInfo oneTimeComputeInfo{
            .commandPool = computeCommandPool, .level = vk::CommandBufferLevel::ePrimary, .commandBufferCount = 1};
        oneTimeComputeCommandBuffer = std::move(vk::raii::CommandBuffers(vkDevice, oneTimeComputeInfo).front());
        setDebugName(vkDevice, oneTimeComputeCommandBuffer, "OneTimeComputeCommandBuffer");
    }

    logInfo(std::format("Command buffers allocated: gfx={} postRt={} transfer={} compute={}", commandBuffers.size(),
                        postRtCommandBuffers.size(), transferCommandBuffer.size(), computeCommandBuffers.size()),
            "FrameSync");
}
