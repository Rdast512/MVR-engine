#include "vk_indirect_pt.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>

namespace
{
    constexpr uint32_t kPtFlagDirectActive = 1u << 0;
    constexpr uint32_t kPtFlagWriteNrdDemod = 1u << 1;
    constexpr uint32_t kPtFlagWriteDebugView = 1u << 2;
    constexpr uint32_t kPtFlagSkyEnabled = 1u << 3;
    constexpr uint32_t kPtFlagFireflyClamp = 1u << 4;
    constexpr uint32_t kPtFlagNrcActive = 1u << 5;

    // Must match PathTracePushData in shaders/passes/pathtrace.slang (128 B scalar layout)
    struct PathTracePushData
    {
        uint64_t frameRoot = 0;
        uint64_t worldLights = 0;
        uint64_t nrcData = 0;
        uint32_t totalLightCount = 0;
        uint32_t maxBounces = 1;
        uint32_t rrStartBounce = 2;
        uint32_t flags = 0;

        uint32_t directRadianceSampled = kNoneIndex;
        uint32_t indirectRadianceStorage = kNoneIndex;
        uint32_t specHitDistStorage = kNoneIndex;
        uint32_t combinedRadianceStorage = kNoneIndex;

        uint32_t indirectDemodDiffStorage = kNoneIndex;
        uint32_t indirectDemodSpecStorage = kNoneIndex;
        uint32_t indirectDiffFracStorage = kNoneIndex;
        float demodExposure = 1.0f;
        float maxBounceRadiance = 20.0f;
        float skyIntensity = 0.85f;

        glm::vec3 sunToLight{0.0f, 1.0f, 0.0f};
        glm::vec3 skyZenithColor{0.18f, 0.42f, 0.85f};
        glm::vec3 skyHorizonColor{0.68f, 0.78f, 0.92f};
        glm::vec3 sunRadiance{0.0f, 0.0f, 0.0f};
    };
    static_assert(sizeof(PathTracePushData) == 128);
    static_assert(offsetof(PathTracePushData, nrcData) == 16);
    static_assert(offsetof(PathTracePushData, directRadianceSampled) == 40);
    static_assert(offsetof(PathTracePushData, indirectDiffFracStorage) == 64);
    static_assert(offsetof(PathTracePushData, sunToLight) == 80);
    static_assert(offsetof(PathTracePushData, sunRadiance) == 116);

    [[nodiscard]] uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }
} // namespace

IndirectPathTracer::IndirectPathTracer(const Device& deviceIn, const VkAllocator& allocatorIn,
                                       DescriptorManager& descriptorManagerIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn)
{
}

IndirectPathTracer::~IndirectPathTracer() { release(); }

void IndirectPathTracer::destroyTargetImage(TargetImage& target) noexcept
{
    if (target.sampledHeapIndex != kNoneIndex) {
        descriptorManager.freeImageDescriptor(target.sampledHeapIndex);
        target.sampledHeapIndex = kNoneIndex;
    }
    if (target.storageHeapIndex != kNoneIndex) {
        descriptorManager.freeImageDescriptor(target.storageHeapIndex);
        target.storageHeapIndex = kNoneIndex;
    }
    target.view = nullptr;
    destroyVmaImage(allocator.allocator, target.image, target.memory);
}

void IndirectPathTracer::createTargetImage(TargetImage& target, vk::Format format, std::string_view debugName)
{
    destroyTargetImage(target);

    allocator.createImage2D(extent.width, extent.height, 1u, vk::SampleCountFlagBits::e1, format,
                            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, target.image,
                            target.memory, std::format("{}Memory", debugName));
    setDebugName(device.vkdevice, target.image, debugName);

    const vk::ImageViewCreateInfo viewInfo{
        .image = *target.image,
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                             .baseMipLevel = 0u,
                             .levelCount = 1u,
                             .baseArrayLayer = 0u,
                             .layerCount = 1u},
    };
    target.view = vk::raii::ImageView(device.vkdevice, viewInfo);
    target.sampledHeapIndex = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eSampledImage,
                                                                     vk::ImageLayout::eShaderReadOnlyOptimal);
    target.storageHeapIndex =
        descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eStorageImage, vk::ImageLayout::eGeneral);
}

void IndirectPathTracer::destroyNrdDemodTargets() noexcept
{
    destroyTargetImage(indirectDemodDiff);
    destroyTargetImage(indirectDemodSpec);
    destroyTargetImage(indirectDiffFrac);
}

void IndirectPathTracer::ensureNrdDemodTargets()
{
    if (extent.width == 0u || extent.height == 0u || indirectDemodDiff.image != nullptr) {
        return;
    }
    createTargetImage(indirectDemodDiff, vk::Format::eR16G16B16A16Sfloat, "IndirectDemodDiff");
    createTargetImage(indirectDemodSpec, vk::Format::eR16G16B16A16Sfloat, "IndirectDemodSpec");
    createTargetImage(indirectDiffFrac, vk::Format::eR8G8B8A8Unorm, "IndirectDiffFrac");
}

void IndirectPathTracer::ensureCoreTargets(vk::Extent2D renderExtent)
{
    if (renderExtent.width == 0u || renderExtent.height == 0u) {
        return;
    }
    if (indirectRadiance.image != nullptr && extent == renderExtent) {
        return;
    }
    extent = renderExtent;
    createTargetImage(indirectRadiance, vk::Format::eR16G16B16A16Sfloat, "IndirectRadiance");
    createTargetImage(specHitDist, vk::Format::eR16Sfloat, "SpecHitDistance");
    createTargetImage(combinedRadiance, vk::Format::eR16G16B16A16Sfloat, "CombinedRadiance");
    destroyNrdDemodTargets();

    logInfo(std::format("Allocated IndirectPathTracer targets {}x{}", extent.width, extent.height), "Lighting");
}

void IndirectPathTracer::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("IndirectPathTracer::init");
    pathtraceShader = shaderObjects.createComputeShader("pathtrace.spv", "pathtraceMain", "IndirectPathTrace");
    logInfo(std::format("IndirectPathTracer initialized (mode={}, maxBounces={})",
                        indirectLightingModeName(settings.mode), settings.maxBounces),
            "Lighting");
}

void IndirectPathTracer::release() noexcept
{
    destroyNrdDemodTargets();
    destroyTargetImage(indirectRadiance);
    destroyTargetImage(specHitDist);
    destroyTargetImage(combinedRadiance);
    extent = vk::Extent2D{0u, 0u};
    activeThisFrame = false;
    writeNrdDemodThisFrame = false;
    writeDebugViewThisFrame = false;
}

void IndirectPathTracer::recreate(vk::Extent2D renderExtent)
{
    ZoneScopedN("IndirectPathTracer::recreate");
    release();
    if (settings.mode != IndirectLightingMode::Off && renderExtent.width > 0u && renderExtent.height > 0u) {
        ensureCoreTargets(renderExtent);
    }
}

void IndirectPathTracer::beginFrame(vk::Extent2D renderExtent, bool needNrdDemod, DebugView activeDebugView)
{
    ZoneScopedN("IndirectPathTracer::beginFrame");

    if (settings.mode == IndirectLightingMode::Off || renderExtent.width == 0u || renderExtent.height == 0u) {
        if (isAllocated()) {
            device.vkdevice.waitIdle();
            release();
        }
        activeThisFrame = false;
        writeNrdDemodThisFrame = false;
        writeDebugViewThisFrame = false;
        lastStats = IndirectLightingStats{
            .activeMode = IndirectLightingMode::Off,
            .activeBounces = 0u,
            .allocated = false,
            .nrdDemodAllocated = false,
        };
        return;
    }

    if (renderExtent != extent || !isAllocated()) {
        if (isAllocated()) {
            device.vkdevice.waitIdle();
        }
        ensureCoreTargets(renderExtent);
    }

    if (needNrdDemod) {
        ensureNrdDemodTargets();
    } else if (indirectDemodDiff.image != nullptr) {
        device.vkdevice.waitIdle();
        destroyNrdDemodTargets();
    }

    activeThisFrame = (*pathtraceShader != nullptr) && isAllocated();
    writeNrdDemodThisFrame = activeThisFrame && needNrdDemod && (indirectDemodDiff.image != nullptr);
    writeDebugViewThisFrame = (activeDebugView == DebugView::RtIndirect);

    lastStats = IndirectLightingStats{
        .activeMode = settings.mode,
        .activeBounces = std::clamp(settings.maxBounces, 1u, 8u),
        .allocated = isAllocated(),
        .nrdDemodAllocated = (indirectDemodDiff.image != nullptr),
    };
}

void IndirectPathTracer::recordTrace(const vk::raii::CommandBuffer& cmd, const IndirectTraceInputs& inputs,
                                     [[maybe_unused]] VkTracyContext* tracyCtx) const
{
    const bool directCacheOnly = inputs.nrcActive && inputs.nrcDirectCacheView && (inputs.nrcDataAddress != 0u);
    if (*pathtraceShader == nullptr || (!directCacheOnly && (!activeThisFrame || !isAllocated()))) {
        return;
    }
    const vk::Extent2D dispatchExtent = directCacheOnly ? inputs.renderExtent : extent;
    if (dispatchExtent.width == 0u || dispatchExtent.height == 0u) {
        return;
    }

    ZoneScopedN("IndirectPT");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneIndirectPt, *cmd, "GPU_IndirectPT", gpuTrace);
#endif

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
    const bool doNrd =
        !directCacheOnly && writeNrdDemodThisFrame && inputs.writeNrdDemod && (indirectDemodDiff.image != nullptr);
    // When NRC is active, nrc_resolve writes DebugView::RtIndirect after adding multi-bounce cache radiance
    const bool doDebug = !directCacheOnly && !inputs.nrcActive && writeDebugViewThisFrame && inputs.writeDebugView &&
        (inputs.resolvedColorImage != vk::Image{});

    std::array<vk::Image, 7> writeImages{};
    uint32_t writeCount = 0u;
    if (!directCacheOnly) {
        writeImages[writeCount++] = *indirectRadiance.image;
        writeImages[writeCount++] = *specHitDist.image;
        writeImages[writeCount++] = *combinedRadiance.image;
        if (doNrd) {
            writeImages[writeCount++] = *indirectDemodDiff.image;
            writeImages[writeCount++] = *indirectDemodSpec.image;
            writeImages[writeCount++] = *indirectDiffFrac.image;
        }
        if (doDebug) {
            writeImages[writeCount++] = inputs.resolvedColorImage;
        }
    }

    if (writeCount > 0u) {
        std::array<vk::ImageMemoryBarrier2, 7> preBarriers{};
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

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *pathtraceShader);

    uint32_t flags = 0u;
    if (!directCacheOnly && inputs.directActive && inputs.directRadianceSampled != kNoneIndex) {
        flags |= kPtFlagDirectActive;
    }
    if (doNrd) {
        flags |= kPtFlagWriteNrdDemod;
    }
    if (doDebug) {
        flags |= kPtFlagWriteDebugView;
    }
    if (settings.sky.enabled && settings.sky.intensity > 0.0f) {
        flags |= kPtFlagSkyEnabled;
    }
    // Keep unbiased multi-bounce Accumulation free of firefly clamping bias
    if (settings.enableFireflyClamp && !inputs.unbiasedAccumulation && settings.maxBounceRadiance > 0.0f) {
        flags |= kPtFlagFireflyClamp;
    }
    if (inputs.nrcActive && inputs.nrcDataAddress != 0u) {
        flags |= kPtFlagNrcActive;
    }

    const PathTracePushData push{
        .frameRoot = inputs.frameRootAddress,
        .worldLights = inputs.worldLightsAddress,
        .nrcData = inputs.nrcActive ? inputs.nrcDataAddress : 0u,
        .totalLightCount = inputs.totalLightCount,
        .maxBounces = std::clamp(settings.maxBounces, 1u, 8u),
        .rrStartBounce = std::clamp(settings.rrStartBounce, 1u, 8u),
        .flags = flags,
        .directRadianceSampled = directCacheOnly ? kNoneIndex : inputs.directRadianceSampled,
        .indirectRadianceStorage = directCacheOnly ? kNoneIndex : indirectRadiance.storageHeapIndex,
        .specHitDistStorage = directCacheOnly ? kNoneIndex : specHitDist.storageHeapIndex,
        .combinedRadianceStorage = directCacheOnly ? kNoneIndex : combinedRadiance.storageHeapIndex,
        .indirectDemodDiffStorage = doNrd ? indirectDemodDiff.storageHeapIndex : kNoneIndex,
        .indirectDemodSpecStorage = doNrd ? indirectDemodSpec.storageHeapIndex : kNoneIndex,
        .indirectDiffFracStorage = doNrd ? indirectDiffFrac.storageHeapIndex : kNoneIndex,
        .demodExposure = std::max(inputs.demodExposure, 1e-4f),
        .maxBounceRadiance = std::max(settings.maxBounceRadiance, 0.0f),
        .skyIntensity = std::max(settings.sky.intensity, 0.0f),
        .sunToLight = inputs.sunToLight,
        .skyZenithColor = settings.sky.zenithColor,
        .skyHorizonColor = settings.sky.horizonColor,
        .sunRadiance = inputs.sunRadiance,
    };

    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(dispatchExtent.width, 8u), divCeil(dispatchExtent.height, 8u), 1u);

    if (writeCount > 0u) {
        std::array<vk::ImageMemoryBarrier2, 7> postBarriers{};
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
}
