#include "vk_post.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>

namespace
{
    constexpr uint32_t kHistogramBins = 256u;
    constexpr vk::DeviceSize kHistogramBytes = kHistogramBins * sizeof(uint32_t);
    constexpr uint32_t kExposureFlagManual = 1u << 0;
    constexpr uint32_t kExposureFlagReset = 1u << 1;
    constexpr uint32_t kCompositeFlagAgxPunchy = 1u << 0;

    struct AutoExposurePushData
    {
        vk::DeviceAddress histogramBuffer = 0;
        vk::DeviceAddress exposureBuffer = 0;
        uint32_t hdrInputSampled = kNoneIndex;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t flags = 0;
        float minLogLum = -10.0f;
        float invLogLumRange = 1.0f / 22.0f;
        float lowPercentile = 0.10f;
        float highPercentile = 0.95f;
        float keyValue = 0.18f;
        float evBias = 0.0f;
        float manualEv = 0.0f;
        float deltaTime = 0.016f;
        float speedUp = 3.0f;
        float speedDown = 1.5f;
        float minExposure = 0.02f;
        float maxExposure = 64.0f;
    };
    static_assert(sizeof(AutoExposurePushData) == 80);

    struct CompositePushData
    {
        vk::DeviceAddress frameRoot = 0;
        uint32_t tonemapOperator = 0;
        uint32_t flags = 0;
    };
    static_assert(sizeof(CompositePushData) == 16);

    [[nodiscard]] uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }
} // namespace

PostProcessor::PostProcessor(const Device& deviceIn, const VkAllocator& allocatorIn,
                             DescriptorManager& descriptorManagerIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn)
{
}

PostProcessor::~PostProcessor()
{
    for (HostBuffer& buf : exposureReadbacks) {
        destroyHostBuffer(allocator.allocator, buf, nullptr);
    }
    destroyVmaBuffer(allocator.allocator, exposureBuffer, exposureMemory);
    destroyVmaBuffer(allocator.allocator, histogramBuffer, histogramMemory);
    exposureAddress = 0;
    histogramAddress = 0;
}

void PostProcessor::init(const ShaderObjects& shaderObjects, vk::raii::CommandBuffer& oneTimeCmd)
{
    ZoneScopedN("PostProcessor::init");

    histogramShader =
        shaderObjects.createComputeShader("auto_exposure.spv", "exposureHistogramMain", "AutoExposureHist");
    adaptShader = shaderObjects.createComputeShader("auto_exposure.spv", "exposureAdaptMain", "AutoExposureAdapt");
    compositeShaders = shaderObjects.createFullscreenShaderPair("composite.spv", "compositeVertMain",
                                                                "compositeFragMain", "Composite");

    // DeviceOnly histogram & exposure buffers (initialized via one-shot staging copy to avoid legacy vkCmdFillBuffer)
    createBuffer(kHistogramBytes,
                 vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eTransferDst |
                     vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, histogramBuffer, histogramMemory, allocator.allocator,
                 device.vkdevice, device.queueFamilyIndices, "AutoExposureHistogram");
    histogramAddress = device.vkdevice.getBufferAddress({.buffer = *histogramBuffer});

    createBuffer(sizeof(GpuExposure),
                 vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eTransferDst |
                     vk::BufferUsageFlagBits2::eTransferSrc | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, exposureBuffer, exposureMemory, allocator.allocator,
                 device.vkdevice, device.queueFamilyIndices, "GpuExposure");
    exposureAddress = device.vkdevice.getBufferAddress({.buffer = *exposureBuffer});

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        exposureReadbacks[i] =
            createHostBuffer(sizeof(GpuExposure), allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                             std::format("GpuExposureReadback_{}", i), nullptr, vk::BufferUsageFlagBits2::eTransferDst);
        std::memset(exposureReadbacks[i].mapped, 0, sizeof(GpuExposure));
        readbackWritten[i] = false;
    }

    // Zero histogram and initialize GpuExposure on GPU before first frame
    HostBuffer staging = createHostBuffer(kHistogramBytes + sizeof(GpuExposure), allocator.allocator, device.vkdevice,
                                          device.queueFamilyIndices, "AutoExposureInitStaging", nullptr,
                                          vk::BufferUsageFlagBits2::eTransferSrc);
    std::memset(staging.mapped, 0, static_cast<size_t>(kHistogramBytes));
    const GpuExposure initExp{};
    std::memcpy(static_cast<uint8_t*>(staging.mapped) + kHistogramBytes, &initExp, sizeof(GpuExposure));

    oneTimeCmd.reset();
    oneTimeCmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    oneTimeCmd.copyBuffer(*staging.buffer, *histogramBuffer, vk::BufferCopy{0u, 0u, kHistogramBytes});
    oneTimeCmd.copyBuffer(*staging.buffer, *exposureBuffer, vk::BufferCopy{kHistogramBytes, 0u, sizeof(GpuExposure)});
    const vk::MemoryBarrier2 initBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
        .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eFragmentShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
    };
    oneTimeCmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &initBarrier});
    submitAndWait(oneTimeCmd, device.graphicsQueue);
    destroyHostBuffer(allocator.allocator, staging, nullptr);

    needsInitialReset = true;
    logInfo(std::format("PostProcessor ready (tonemap={}, autoExposure={})", tonemapOperatorName(settings.tonemap),
                        settings.autoExposure ? "ON" : "OFF"),
            "Post");
}

void PostProcessor::beginFrame(uint32_t frameSlot)
{
    if (!readbackWritten[frameSlot] || exposureReadbacks[frameSlot].mapped == nullptr) {
        return;
    }

    GpuExposure gpu{};
    std::memcpy(&gpu, exposureReadbacks[frameSlot].mapped, sizeof(GpuExposure));
    if (std::isfinite(gpu.exposure) && gpu.exposure > 0.0f && std::isfinite(gpu.avgLuminance)) {
        lastStats.exposure = gpu.exposure;
        lastStats.avgLuminance = gpu.avgLuminance;
        lastStats.targetExposure = gpu.targetExposure;
        lastStats.ev100 = std::log2(std::max(gpu.avgLuminance, 1e-5f) * 100.0f / 12.5f);
        lastStats.validPixelCount = gpu.validPixelCount;
        lastStats.hasGpuReadback = true;
    }

#ifdef TRACY_ENABLE
    TracyPlot("Post/Exposure", static_cast<double>(lastStats.exposure));
    TracyPlot("Post/AvgLuminance", static_cast<double>(lastStats.avgLuminance));
#endif
}

void PostProcessor::recordAutoExposure(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t hdrInputSampled,
                                       vk::Extent2D displayExtent, float deltaTime, bool cameraCut,
                                       [[maybe_unused]] VkTracyContext* tracyCtx)
{
    if (*histogramShader == nullptr || *adaptShader == nullptr || displayExtent.width == 0u ||
        displayExtent.height == 0u) {
        return;
    }

    ZoneScopedN("AutoExposure");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneAutoExposure, *cmd, "GPU_AutoExposure", gpuTrace);
#endif

    const float logRange = std::max(settings.maxLogLum - settings.minLogLum, 1.0f);
    const float lowPct = std::clamp(settings.lowPercentile, 0.0f, 0.95f);
    const float highPct = std::clamp(settings.highPercentile, lowPct + 0.01f, 1.0f);
    const bool resetNow = needsInitialReset || cameraCut || settings.forceResetAdaptation;
    needsInitialReset = false;
    settings.forceResetAdaptation = false;

    uint32_t flags = 0u;
    if (!settings.autoExposure) {
        flags |= kExposureFlagManual;
    }
    if (resetNow) {
        flags |= kExposureFlagReset;
    }

    const AutoExposurePushData push{
        .histogramBuffer = histogramAddress,
        .exposureBuffer = exposureAddress,
        .hdrInputSampled = hdrInputSampled,
        .width = displayExtent.width,
        .height = displayExtent.height,
        .flags = flags,
        .minLogLum = settings.minLogLum,
        .invLogLumRange = 1.0f / logRange,
        .lowPercentile = lowPct,
        .highPercentile = highPct,
        .keyValue = std::clamp(settings.keyValue, 0.01f, 1.0f),
        .evBias = std::clamp(settings.evBias, -8.0f, 8.0f),
        .manualEv = std::clamp(settings.manualEv, -12.0f, 12.0f),
        .deltaTime = std::clamp(deltaTime, 0.0f, 0.5f),
        .speedUp = std::clamp(settings.speedUp, 0.05f, 30.0f),
        .speedDown = std::clamp(settings.speedDown, 0.05f, 30.0f),
        .minExposure = std::max(settings.minExposure, 1e-4f),
        .maxExposure = std::max(settings.maxExposure, settings.minExposure),
    };

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);

    // 1. 256-bin log2 luminance histogram (skip when no valid HDR input)
    if (hdrInputSampled != kNoneIndex) {
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *histogramShader);
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
        cmd.dispatch(divCeil(displayExtent.width, 16u), divCeil(displayExtent.height, 16u), 1u);
    }

    // Order histogram writes AND previous frame's exposure reads (fragment/copy) before exposureAdaptMain writes
    const vk::MemoryBarrier2 preAdaptBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eFragmentShader |
            vk::PipelineStageFlagBits2::eCopy,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &preAdaptBarrier});

    // 2. Temporal adaptation + self-clear histogram -> GpuExposure
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *adaptShader);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(1u, 1u, 1u);

    // Make GpuExposure visible to both composite fragment shader and host readback copy
    const vk::MemoryBarrier2 adaptToCompositeAndCopy{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eCopy |
            vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eTransferRead |
            vk::AccessFlagBits2::eShaderStorageWrite,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &adaptToCompositeAndCopy});

    cmd.copyBuffer(*exposureBuffer, *exposureReadbacks[frameSlot].buffer, vk::BufferCopy{0u, 0u, sizeof(GpuExposure)});
    readbackWritten[frameSlot] = true;
}

void PostProcessor::recordComposite(const vk::raii::CommandBuffer& cmd, const ShaderObjects& shaderObjects,
                                    vk::DeviceAddress frameRootAddress, vk::Extent2D displayExtent,
                                    [[maybe_unused]] VkTracyContext* tracyCtx) const
{
    ZoneScopedN("Composite");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneComposite, *cmd, "GPU_Composite", gpuTrace);
#endif

    const vk::Viewport viewport(0.0f, 0.0f, static_cast<float>(displayExtent.width),
                                static_cast<float>(displayExtent.height), 0.0f, 1.0f);
    const vk::Rect2D scissor(vk::Offset2D(0, 0), displayExtent);

    shaderObjects.bindFullscreenState(cmd, compositeShaders, vk::SampleCountFlagBits::e1);
    cmd.setViewportWithCount(viewport);
    cmd.setScissorWithCount(scissor);

    const CompositePushData push{
        .frameRoot = frameRootAddress,
        .tonemapOperator = static_cast<uint32_t>(settings.tonemap),
        .flags = settings.agxPunchy ? kCompositeFlagAgxPunchy : 0u,
    };
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.draw(3u, 1u, 0u, 0u);
}
