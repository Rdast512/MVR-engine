#pragma once
#include "Constants.h"
#include "vk_device.hpp"

#include <array>
#include <cstdint>
#include <vector>
#include <vulkan/vulkan_raii.hpp>

// Fences, binary & timeline semaphores, and graphics / transfer / async-compute command buffers.
class FrameSync
{
public:
    // command buffer and the queue it is submitted to
    struct OneTimeCommands
    {
        vk::raii::CommandBuffer& cmd;
        const vk::raii::Queue& queue;
    };

    explicit FrameSync(const Device& device);

    FrameSync(const FrameSync&) = delete;
    FrameSync& operator=(const FrameSync&) = delete;
    FrameSync(FrameSync&&) = delete;
    FrameSync& operator=(FrameSync&&) = delete;

    // device idle: recreates every fence (signaled), binary semaphore, and timeline semaphore (value = 0)
    void recreate(uint32_t swapChainImageCount);
    // blocks host until rtTimelineSemaphore reaches value (no-op when value == 0)
    void waitRtTimeline(uint64_t value) const;
    // non-blocking query of the completed frame timeline semaphore counter (0 if uninitialized)
    [[nodiscard]] uint64_t completedFrameTimeline() const;
    // load-time copies: the transfer pool when a transfer family exists, dedicated one-time buffer otherwise
    [[nodiscard]] OneTimeCommands oneTimeCommands();

    // Acquire: one per frame-in-flight. Present signal: one per swapchain image.
    std::vector<vk::raii::Semaphore> presentCompleteSemaphore;
    std::vector<vk::raii::Semaphore> renderFinishedSemaphore;
    std::vector<vk::raii::Fence> inFlightFences;

    // Monotonic device-lifetime timeline semaphore signaled at eAllCommands on every submitted frame (M7.1 RetireQueue)
    vk::raii::Semaphore frameTimelineSemaphore = nullptr;
    uint64_t frameTimelineValue = 0;

    // Vulkan 1.4 timeline semaphore coordinating async compute (PTLAS/lights) <-> graphics
    vk::raii::Semaphore rtTimelineSemaphore = nullptr;
    uint64_t rtTimelineValue = 0;
    uint64_t lastGfxRtDoneValue = 0;
    std::array<uint64_t, MAX_FRAMES_IN_FLIGHT> slotAsyncDoneValue{};

    // declared before the buffers: destroyed after them
    vk::raii::CommandPool commandPool = nullptr;
    vk::raii::CommandPool transferCommandPool = nullptr;
    vk::raii::CommandPool computeCommandPool = nullptr;
    // graphics Pre-RT (or full frame when async compute is off)
    std::vector<vk::raii::CommandBuffer> commandBuffers;
    // graphics Post-RT (waits on rtTimelineSemaphore + presentCompleteSemaphore when async compute is on)
    std::vector<vk::raii::CommandBuffer> postRtCommandBuffers;
    // isolated primary command buffers for NRC 0.16 BeginFrame & QueryAndTrain + post-NRC resolve/denoise (M4 §4)
    std::vector<vk::raii::CommandBuffer> nrcBeginCommandBuffers;
    std::vector<vk::raii::CommandBuffer> nrcTrainCommandBuffers;
    std::vector<vk::raii::CommandBuffer> nrcPostCommandBuffers;
    // isolated primary command buffer for NGX DLSS-RR driver-heap evaluation (M3 §4)
    std::vector<vk::raii::CommandBuffer> dlssCommandBuffers;
    // isolated primary command buffer for NRD legacy compute pipelines & descriptor sets
    std::vector<vk::raii::CommandBuffer> nrdCommandBuffers;
    // graphics post-denoiser remodulate/composite + ImGui + present transition (rebinds engine descriptor heaps)
    std::vector<vk::raii::CommandBuffer> compositeCommandBuffers;
    std::vector<vk::raii::CommandBuffer> transferCommandBuffer;
    std::vector<vk::raii::CommandBuffer> computeCommandBuffers;
    vk::raii::CommandBuffer oneTimeGraphicsCommandBuffer = nullptr;
    vk::raii::CommandBuffer oneTimeComputeCommandBuffer = nullptr;

private:
    void createCommandPool();
    void createCommandBuffers();

    const Device& device;
};
