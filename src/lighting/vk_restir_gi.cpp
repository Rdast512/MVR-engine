#include "vk_restir_gi.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <format>

namespace
{
    constexpr uint32_t kRtxdiGiFlagHistoryValid = 1u << 0;
    constexpr uint32_t kRtxdiGiFlagWriteNrdDemod = 1u << 1;
    constexpr uint32_t kRtxdiGiFlagWriteDebugView = 1u << 2;
    constexpr uint32_t kRtxdiGiFlagFireflyClamp = 1u << 3;

    // Must match RtxdiGiGpuConstants in shaders/lighting/rtxdi_gi_common.slang (240 B)
    struct RtxdiGiGpuConstants
    {
        RTXDI_RuntimeParameters runtimeParams{};
        RTXDI_ReservoirBufferParameters reservoirBufferParams{};
        RTXDI_GIBufferIndices bufferIndices{};
        RTXDI_GITemporalResamplingParameters temporalResamplingParams{};
        RTXDI_BoilingFilterParameters boilingFilterParams{};
        RTXDI_GISpatialResamplingParameters spatialResamplingParams{};
        RTXDI_GIFinalShadingParameters finalShadingParams{};

        uint64_t giReservoirBuffer = 0;
        uint64_t neighborOffsetsBuffer = 0;

        uint32_t reservoirCapacity = 0;
        uint32_t neighborOffsetCapacity = 0;
        uint32_t indirectRadianceStorage = kNoneIndex;
        uint32_t specHitDistStorage = kNoneIndex;

        uint32_t indirectDemodDiffStorage = kNoneIndex;
        uint32_t indirectDemodSpecStorage = kNoneIndex;
        uint32_t flags = 0;
        float demodExposure = 1.0f;

        float maxBounceRadiance = 20.0f;
        uint32_t pad0 = 0;
        uint32_t pad1 = 0;
        uint32_t pad2 = 0;
    };
    static_assert(sizeof(RTXDI_PackedGIReservoir) == 32);
    static_assert(offsetof(RtxdiGiGpuConstants, giReservoirBuffer) == 160);
    static_assert(offsetof(RtxdiGiGpuConstants, neighborOffsetsBuffer) == 168);
    static_assert(offsetof(RtxdiGiGpuConstants, reservoirCapacity) == 176);
    static_assert(offsetof(RtxdiGiGpuConstants, maxBounceRadiance) == 208);
    static_assert(sizeof(RtxdiGiGpuConstants) == 224);

    struct RtxdiGiPushData
    {
        uint64_t frameRoot = 0;
        uint64_t giConstants = 0;
    };
    static_assert(sizeof(RtxdiGiPushData) == 16);

    [[nodiscard]] uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }

    [[nodiscard]] rtxdi::ReSTIRGI_ResamplingMode toRtxdiResamplingMode(RestirGiResamplingMode mode) noexcept
    {
        switch (mode) {
        case RestirGiResamplingMode::None:
            return rtxdi::ReSTIRGI_ResamplingMode::None;
        case RestirGiResamplingMode::Temporal:
            return rtxdi::ReSTIRGI_ResamplingMode::Temporal;
        case RestirGiResamplingMode::Spatial:
            return rtxdi::ReSTIRGI_ResamplingMode::Spatial;
        case RestirGiResamplingMode::TemporalAndSpatial:
        case RestirGiResamplingMode::Count:
            return rtxdi::ReSTIRGI_ResamplingMode::TemporalAndSpatial;
        }
        return rtxdi::ReSTIRGI_ResamplingMode::TemporalAndSpatial;
    }

    [[nodiscard]] RTXDI_GIBiasCorrectionMode toRtxdiBiasCorrection(RestirGiBiasCorrection mode) noexcept
    {
        switch (mode) {
        case RestirGiBiasCorrection::Off:
            return RTXDI_GIBiasCorrectionMode::Off;
        case RestirGiBiasCorrection::Basic:
            return RTXDI_GIBiasCorrectionMode::Basic;
        case RestirGiBiasCorrection::Raytraced:
            return RTXDI_GIBiasCorrectionMode::Raytraced;
        case RestirGiBiasCorrection::Count:
            return RTXDI_GIBiasCorrectionMode::Basic;
        }
        return RTXDI_GIBiasCorrectionMode::Basic;
    }
} // namespace

RestirGi::RestirGi(const Device& deviceIn, const VkAllocator& allocatorIn, DescriptorManager& descriptorManagerIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn)
{
}

RestirGi::~RestirGi()
{
    destroyReservoirResources();
    for (HostBuffer& buf : constantsBuffers) {
        destroyHostBuffer(allocator.allocator, buf, nullptr);
    }
}

void RestirGi::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("RestirGi::init");
    temporalShader = shaderObjects.createComputeShader("rtxdi_gi_temporal.spv", "rtxdiGiTemporalMain", "RestirGiTemp");
    spatialShader = shaderObjects.createComputeShader("rtxdi_gi_temporal.spv", "rtxdiGiSpatialMain", "RestirGiSpatial");
    shadeShader = shaderObjects.createComputeShader("rtxdi_gi_shade.spv", "rtxdiGiShadeMain", "RestirGiShade");

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        constantsBuffers[i] = createHostBuffer(sizeof(RtxdiGiGpuConstants), allocator.allocator, device.vkdevice,
                                               device.queueFamilyIndices, std::format("RestirGiConstants_{}", i),
                                               nullptr);
    }
    logInfo("RestirGi initialized (lazy reservoir allocation; 0 MiB when off)", "Lighting");
}

void RestirGi::destroyReservoirResources() noexcept
{
    destroyVmaBuffer(allocator.allocator, reservoirBuffer, reservoirMemory);
    reservoirAddress = 0;
    reservoirBytes = 0;
    reservoirCapacity = 0;
    giContext.reset();
    extent = vk::Extent2D{0u, 0u};
    historyValid = false;
    needsClear = false;
}

void RestirGi::ensureReservoirResources(vk::Extent2D renderExtent)
{
    if (renderExtent.width == 0u || renderExtent.height == 0u) {
        return;
    }
    if (giContext != nullptr && reservoirBuffer != nullptr && extent == renderExtent) {
        return;
    }

    destroyReservoirResources();
    extent = renderExtent;

    rtxdi::ReSTIRGIStaticParameters staticParams{};
    staticParams.RenderWidth = renderExtent.width;
    staticParams.RenderHeight = renderExtent.height;
    staticParams.CheckerboardSamplingMode = rtxdi::CheckerboardMode::Off;
    giContext = std::make_unique<rtxdi::ReSTIRGIContext>(staticParams);

    const RTXDI_ReservoirBufferParameters bufParams = giContext->GetReservoirBufferParameters();
    reservoirCapacity = bufParams.reservoirArrayPitch * rtxdi::c_NumReSTIRGIReservoirBuffers;
    reservoirBytes = static_cast<vk::DeviceSize>(reservoirCapacity) * sizeof(RTXDI_PackedGIReservoir);

    createBuffer(reservoirBytes,
                 vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress |
                     vk::BufferUsageFlagBits2::eTransferDst,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, reservoirBuffer, reservoirMemory, allocator.allocator,
                 device.vkdevice, device.queueFamilyIndices, "RestirGiReservoirs");
    reservoirAddress = device.vkdevice.getBufferAddress({.buffer = *reservoirBuffer});
    historyValid = false;
    needsClear = true;

    logInfo(std::format("Allocated ReSTIR GI reservoir buffer {}x{} ({} elements, {:.2f} MiB)", renderExtent.width,
                        renderExtent.height, reservoirCapacity,
                        static_cast<double>(reservoirBytes) / (1024.0 * 1024.0)),
            "Lighting");
}

void RestirGi::recreate(vk::Extent2D renderExtent)
{
    ZoneScopedN("RestirGi::recreate");
    if (reservoirBuffer != nullptr) {
        ensureReservoirResources(renderExtent);
    }
}

void RestirGi::release() noexcept
{
    destroyReservoirResources();
    activeThisFrame = false;
    lastStats = RestirGiStats{};
}

void RestirGi::invalidateHistory() noexcept { historyValid = false; }

void RestirGi::beginFrame(uint32_t frameSlot, const RestirGiFrameInputs& inputs)
{
    ZoneScopedN("RestirGi::beginFrame");

    if (!inputs.enabled || inputs.renderExtent.width == 0u || inputs.renderExtent.height == 0u) {
        if (reservoirBuffer != nullptr) {
            device.vkdevice.waitIdle();
            destroyReservoirResources();
        }
        activeThisFrame = false;
        lastStats = RestirGiStats{};
        return;
    }

    if (inputs.renderExtent != extent || reservoirBuffer == nullptr) {
        if (reservoirBuffer != nullptr) {
            device.vkdevice.waitIdle();
        }
        ensureReservoirResources(inputs.renderExtent);
    }

    if (settings.resamplingMode != lastResamplingMode) {
        historyValid = false;
        lastResamplingMode = settings.resamplingMode;
    }

    giContext->SetFrameIndex(inputs.frameNumber);
    giContext->SetResamplingMode(toRtxdiResamplingMode(settings.resamplingMode));

    RTXDI_GITemporalResamplingParameters tempParams = rtxdi::GetDefaultReSTIRGITemporalResamplingParams();
    tempParams.depthThreshold = std::clamp(settings.depthThreshold, 0.01f, 0.5f);
    tempParams.normalThreshold = std::clamp(settings.normalThreshold, 0.0f, 0.99f);
    tempParams.maxHistoryLength = std::clamp(settings.maxHistoryLength, 1u, 64u);
    tempParams.enableFallbackSampling = settings.enableFallbackSampling ? 1u : 0u;
    tempParams.biasCorrectionMode = toRtxdiBiasCorrection(settings.biasCorrection);
    tempParams.maxReservoirAge = std::clamp(settings.maxReservoirAge, 1u, 255u);
    tempParams.enablePermutationSampling = settings.enablePermutationSampling ? 1u : 0u;
    // Per-frame 32-bit hash for permutation sampling decorrelation
    tempParams.uniformRandomNumber = inputs.frameNumber * 0x9E3779B9u + 0x7F4A7C15u;
    giContext->SetTemporalResamplingParameters(tempParams);

    RTXDI_BoilingFilterParameters boilingParams = rtxdi::GetDefaultReSTIRGIBoilingFilterParams();
    boilingParams.enableBoilingFilter = settings.enableBoilingFilter ? 1u : 0u;
    boilingParams.boilingFilterStrength = std::clamp(settings.boilingFilterStrength, 0.0f, 1.0f);
    giContext->SetBoilingFilterParameters(boilingParams);

    RTXDI_GISpatialResamplingParameters spatParams = rtxdi::GetDefaultReSTIRGISpatialResamplingParams();
    spatParams.depthThreshold = std::clamp(settings.depthThreshold, 0.01f, 0.5f);
    spatParams.normalThreshold = std::clamp(settings.normalThreshold, 0.0f, 0.99f);
    spatParams.numSamples = std::clamp(settings.spatialSamples, 1u, 16u);
    spatParams.samplingRadius = std::clamp(settings.spatialRadius, 2.0f, 64.0f);
    spatParams.biasCorrectionMode = toRtxdiBiasCorrection(settings.biasCorrection);
    giContext->SetSpatialResamplingParameters(spatParams);

    RTXDI_GIFinalShadingParameters shadeParams = rtxdi::GetDefaultReSTIRGIFinalShadingParams();
    shadeParams.enableFinalVisibility = settings.enableFinalVisibility ? 1u : 0u;
    shadeParams.enableFinalMIS = 0u;
    giContext->SetFinalShadingParameters(shadeParams);

    RtxdiGiGpuConstants gpu{};
    gpu.runtimeParams.neighborOffsetMask =
        (inputs.neighborOffsetCapacity > 0u) ? (inputs.neighborOffsetCapacity - 1u) : 0u;
    gpu.runtimeParams.activeCheckerboardField = 0u;
    gpu.runtimeParams.frameIndex = inputs.frameNumber;
    gpu.reservoirBufferParams = giContext->GetReservoirBufferParameters();
    gpu.bufferIndices = giContext->GetBufferIndices();
    gpu.temporalResamplingParams = giContext->GetTemporalResamplingParameters();
    gpu.boilingFilterParams = giContext->GetBoilingFilterParameters();
    gpu.spatialResamplingParams = giContext->GetSpatialResamplingParameters();
    gpu.finalShadingParams = giContext->GetFinalShadingParameters();

    gpu.giReservoirBuffer = reservoirAddress;
    gpu.neighborOffsetsBuffer = inputs.neighborOffsetsAddress;
    gpu.reservoirCapacity = reservoirCapacity;
    gpu.neighborOffsetCapacity = inputs.neighborOffsetCapacity;
    gpu.indirectRadianceStorage = inputs.indirectRadianceStorage;
    gpu.specHitDistStorage = inputs.specHitDistStorage;
    gpu.indirectDemodDiffStorage = inputs.indirectDemodDiffStorage;
    gpu.indirectDemodSpecStorage = inputs.indirectDemodSpecStorage;

    uint32_t flags = 0u;
    if (historyValid) {
        flags |= kRtxdiGiFlagHistoryValid;
    }
    if (inputs.writeNrdDemod) {
        flags |= kRtxdiGiFlagWriteNrdDemod;
    }
    if (inputs.writeDebugView) {
        flags |= kRtxdiGiFlagWriteDebugView;
    }
    if (inputs.enableFireflyClamp && inputs.maxBounceRadiance > 0.0f) {
        flags |= kRtxdiGiFlagFireflyClamp;
    }
    gpu.flags = flags;
    gpu.demodExposure = inputs.demodExposure;
    gpu.maxBounceRadiance = inputs.maxBounceRadiance;

    std::memcpy(constantsBuffers[frameSlot].mapped, &gpu, sizeof(gpu));

    activeThisFrame = (*temporalShader != nullptr) && (*spatialShader != nullptr) && (*shadeShader != nullptr) &&
        (reservoirBuffer != nullptr);
    lastStats = RestirGiStats{
        .activeThisFrame = activeThisFrame,
        .allocated = (reservoirBuffer != nullptr),
        .historyValid = historyValid,
        .reservoirBytes = reservoirBytes,
    };
}

void RestirGi::recordClearIfNeeded(const vk::raii::CommandBuffer& cmd)
{
    if (!activeThisFrame || !needsClear || reservoirBuffer == nullptr || reservoirBytes == 0u) {
        return;
    }
    cmd.fillBuffer(*reservoirBuffer, 0u, reservoirBytes, 0u);
    const vk::MemoryBarrier2 clearBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
        .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &clearBarrier});
    needsClear = false;
}

void RestirGi::recordResampleAndShade(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot,
                                      const RestirGiShadeTargets& targets, [[maybe_unused]] VkTracyContext* tracyCtx)
{
    if (!activeThisFrame || extent.width == 0u || extent.height == 0u) {
        return;
    }

    ZoneScopedN("RestirGI");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneRestirGi, *cmd, "GPU_RestirGI", gpuTrace);
#endif

    // Ensure initial GI reservoirs written by pathtrace / nrc_resolve are visible to resampling
    const vk::MemoryBarrier2 computeRwBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &computeRwBarrier});

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);

    const RtxdiGiPushData push{
        .frameRoot = targets.frameRootAddress,
        .giConstants = constantsBuffers[frameSlot].address,
    };

    const bool doTemporal = (settings.resamplingMode == RestirGiResamplingMode::Temporal ||
                             settings.resamplingMode == RestirGiResamplingMode::TemporalAndSpatial);
    const bool doSpatial = (settings.resamplingMode == RestirGiResamplingMode::Spatial ||
                            settings.resamplingMode == RestirGiResamplingMode::TemporalAndSpatial);

    if (doTemporal) {
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *temporalShader);
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
        cmd.dispatch(divCeil(extent.width, 16u), divCeil(extent.height, 16u), 1u);
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &computeRwBarrier});
    }

    if (doSpatial) {
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *spatialShader);
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
        cmd.dispatch(divCeil(extent.width, 8u), divCeil(extent.height, 8u), 1u);
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &computeRwBarrier});
    }

    // Final GI shading writes indirectRadiance, specHitDist, optional NRD demod diff/spec, and optional RtIndirect
    // debug
    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
    std::array<vk::Image, 5> writeImages{};
    uint32_t writeCount = 0u;
    if (targets.indirectRadianceImage) {
        writeImages[writeCount++] = targets.indirectRadianceImage;
    }
    if (targets.specHitDistImage) {
        writeImages[writeCount++] = targets.specHitDistImage;
    }
    if (targets.writeNrdDemod && targets.indirectDemodDiffImage && targets.indirectDemodSpecImage) {
        writeImages[writeCount++] = targets.indirectDemodDiffImage;
        writeImages[writeCount++] = targets.indirectDemodSpecImage;
    }
    if (targets.writeDebugView && targets.resolvedColorImage) {
        writeImages[writeCount++] = targets.resolvedColorImage;
    }

    if (writeCount > 0u) {
        std::array<vk::ImageMemoryBarrier2, 5> preBarriers{};
        for (uint32_t i = 0u; i < writeCount; ++i) {
            preBarriers[i] = vk::ImageMemoryBarrier2{
                .srcStageMask =
                    vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
                .srcAccessMask = vk::AccessFlagBits2::eNone,
                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                .oldLayout = vk::ImageLayout::eUndefined,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = writeImages[i],
                .subresourceRange = colorRange,
            };
        }
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .imageMemoryBarrierCount = writeCount,
            .pImageMemoryBarriers = preBarriers.data(),
        });
    }

    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *shadeShader);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(extent.width, 8u), divCeil(extent.height, 8u), 1u);

    if (writeCount > 0u) {
        std::array<vk::ImageMemoryBarrier2, 5> postBarriers{};
        for (uint32_t i = 0u; i < writeCount; ++i) {
            postBarriers[i] = vk::ImageMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                .dstStageMask =
                    vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = writeImages[i],
                .subresourceRange = colorRange,
            };
        }
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .imageMemoryBarrierCount = writeCount,
            .pImageMemoryBarriers = postBarriers.data(),
        });
    }

    historyValid = true;
}
