#include "vk_indirect_pt.hpp"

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
    constexpr uint32_t kPtFlagWriteNrdDemod = 1u << 0;
    constexpr uint32_t kPtFlagWriteDebugView = 1u << 1;
    constexpr uint32_t kPtFlagSkyEnabled = 1u << 2;
    constexpr uint32_t kPtFlagFireflyClamp = 1u << 3;
    constexpr uint32_t kPtFlagNrcActive = 1u << 4;
    constexpr uint32_t kPtFlagSharcActive = 1u << 5;
    constexpr uint32_t kPtFlagSharcMaterialDemod = 1u << 6;
    constexpr uint32_t kPtFlagSharcDebugView = 1u << 7;
    constexpr uint32_t kPtFlagRestirGiActive = 1u << 8;
    constexpr uint32_t kPtFlagDirectActive = 1u << 9;

    // Mirrored in shaders/passes/pathtrace.slang (GpuPathTraceParams, 160 B)
    struct GpuPathTraceParams
    {
        uint64_t worldLights = 0;
        uint64_t cacheData = 0;
        uint64_t giConstants = 0;
        uint64_t lightPresample = 0;
        uint32_t totalLightCount = 0;
        uint32_t maxBounces = 1;

        uint32_t rrStartBounce = 2;
        uint32_t flags = 0;
        uint32_t indirectRadianceStorage = kNoneIndex;
        uint32_t specHitDistStorage = kNoneIndex;

        uint32_t indirectDemodDiffStorage = kNoneIndex;
        uint32_t indirectDemodSpecStorage = kNoneIndex;
        uint32_t indirectDiffFracStorage = kNoneIndex;
        float demodExposure = 1.0f;

        float maxBounceRadiance = 20.0f;
        float skyIntensity = 0.85f;
        uint32_t emissiveLightCount = 0;
        uint32_t pad1 = 0;
        uint32_t pad6 = 0;
        uint32_t pad7 = 0;

        glm::vec3 sunToLight{0.0f, 1.0f, 0.0f};
        float pad2 = 0.0f;
        glm::vec3 skyZenithColor{0.18f, 0.42f, 0.85f};
        float pad3 = 0.0f;
        glm::vec3 skyHorizonColor{0.68f, 0.78f, 0.92f};
        float pad4 = 0.0f;
        glm::vec3 sunRadiance{0.0f, 0.0f, 0.0f};
        float pad5 = 0.0f;
    };
    static_assert(offsetof(GpuPathTraceParams, giConstants) == 16);
    static_assert(offsetof(GpuPathTraceParams, lightPresample) == 24);
    static_assert(offsetof(GpuPathTraceParams, rrStartBounce) == 40);
    static_assert(offsetof(GpuPathTraceParams, indirectDemodDiffStorage) == 56);
    static_assert(offsetof(GpuPathTraceParams, maxBounceRadiance) == 72);
    static_assert(offsetof(GpuPathTraceParams, sunToLight) == 96);
    static_assert(offsetof(GpuPathTraceParams, sunRadiance) == 144);
    static_assert(sizeof(GpuPathTraceParams) == 160);

    struct PathTracePushData
    {
        uint64_t frameRoot = 0;
        uint64_t ptParams = 0;
    };
    static_assert(sizeof(PathTracePushData) == 16);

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

IndirectPathTracer::~IndirectPathTracer()
{
    release();
    for (HostBuffer& buf : paramsBuffers) {
        destroyHostBuffer(allocator.allocator, buf, nullptr);
    }
}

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
    destroyNrdDemodTargets();

    logInfo(std::format("Allocated IndirectPathTracer targets {}x{}", extent.width, extent.height), "Lighting");
}

void IndirectPathTracer::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("IndirectPathTracer::init");
    pathtraceShader = shaderObjects.createComputeShader("pathtrace.spv", "pathtraceMain", "IndirectPathTrace");
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        paramsBuffers[i] = createHostBuffer(sizeof(GpuPathTraceParams), allocator.allocator, device.vkdevice,
                                            device.queueFamilyIndices, std::format("PathTraceParams_{}", i), nullptr);
    }
    logInfo(std::format("IndirectPathTracer initialized (mode={}, maxBounces={})",
                        indirectLightingModeName(settings.mode), settings.maxBounces),
            "Lighting");
}

void IndirectPathTracer::release() noexcept
{
    destroyNrdDemodTargets();
    destroyTargetImage(indirectRadiance);
    destroyTargetImage(specHitDist);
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
        .activeBounces =
            (settings.mode == IndirectLightingMode::RestirGi) ? 1u : std::clamp(settings.maxBounces, 1u, 8u),
        .allocated = isAllocated(),
        .nrdDemodAllocated = (indirectDemodDiff.image != nullptr),
    };
}

void IndirectPathTracer::recordTrace(const vk::raii::CommandBuffer& cmd, const IndirectTraceInputs& inputs,
                                     [[maybe_unused]] VkTracyContext* tracyCtx) const
{
    const bool directCacheOnly = inputs.nrcActive && inputs.nrcDirectCacheView && (inputs.cacheDataAddress != 0u);
    const bool sharcDebugOnly = inputs.sharcActive && inputs.sharcDebugView && (inputs.cacheDataAddress != 0u) &&
        (!activeThisFrame || !isAllocated());
    const bool restirGiMode = !directCacheOnly && !sharcDebugOnly && inputs.restirGiActive &&
        (inputs.giConstantsAddress != 0u) && activeThisFrame && isAllocated();
    const bool writeIndirectTargets =
        !directCacheOnly && !sharcDebugOnly && !restirGiMode && activeThisFrame && isAllocated();
    if (*pathtraceShader == nullptr ||
        (!directCacheOnly && !sharcDebugOnly && !restirGiMode && !writeIndirectTargets)) {
        return;
    }
    const vk::Extent2D dispatchExtent = (writeIndirectTargets || restirGiMode) ? extent : inputs.renderExtent;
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
        writeIndirectTargets && writeNrdDemodThisFrame && inputs.writeNrdDemod && (indirectDemodDiff.image != nullptr);
    const bool doSharcDebug = inputs.sharcActive && inputs.sharcDebugView && (inputs.cacheDataAddress != 0u) &&
        (inputs.resolvedColorImage != vk::Image{});
    // When NRC or ReSTIR GI is active, nrc_resolve / rtxdi_gi_shade writes DebugView::RtIndirect instead
    const bool doDebug = doSharcDebug ||
        (writeIndirectTargets && !inputs.nrcActive && writeDebugViewThisFrame && inputs.writeDebugView &&
         (inputs.resolvedColorImage != vk::Image{}));

    std::array<vk::Image, 6> writeImages{};
    uint32_t writeCount = 0u;
    if (writeIndirectTargets) {
        writeImages[writeCount++] = *indirectRadiance.image;
        writeImages[writeCount++] = *specHitDist.image;
        if (doNrd) {
            writeImages[writeCount++] = *indirectDemodDiff.image;
            writeImages[writeCount++] = *indirectDemodSpec.image;
            writeImages[writeCount++] = *indirectDiffFrac.image;
        }
    }
    if (doDebug) {
        writeImages[writeCount++] = inputs.resolvedColorImage;
    }

    if (writeCount > 0u) {
        std::array<vk::ImageMemoryBarrier2, 6> preBarriers{};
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
    if (doNrd) {
        flags |= kPtFlagWriteNrdDemod;
    }
    if (doDebug && !doSharcDebug) {
        flags |= kPtFlagWriteDebugView;
    }
    if (settings.sky.enabled && settings.sky.intensity > 0.0f) {
        flags |= kPtFlagSkyEnabled;
    }
    // Disable firefly clamp during unbiased Accumulation ground truth so multi-bounce reference stays unbiased
    if (settings.enableFireflyClamp && !inputs.unbiasedAccumulation && settings.maxBounceRadiance > 0.0f) {
        flags |= kPtFlagFireflyClamp;
    }
    if (inputs.nrcActive && inputs.cacheDataAddress != 0u) {
        flags |= kPtFlagNrcActive;
    }
    if (!inputs.nrcActive && inputs.sharcActive && inputs.cacheDataAddress != 0u) {
        flags |= kPtFlagSharcActive;
        if (inputs.sharcMaterialDemod) {
            flags |= kPtFlagSharcMaterialDemod;
        }
        if (doSharcDebug) {
            flags |= kPtFlagSharcDebugView;
        }
    }
    if (restirGiMode) {
        flags |= kPtFlagRestirGiActive;
    }
    if (inputs.directLightingActive) {
        flags |= kPtFlagDirectActive;
    }

    const GpuPathTraceParams ptParams{
        .worldLights = inputs.worldLightsAddress,
        .cacheData = (inputs.nrcActive || inputs.sharcActive) ? inputs.cacheDataAddress : 0u,
        .giConstants = restirGiMode ? inputs.giConstantsAddress : 0u,
        .lightPresample = inputs.lightPresampleAddress,
        .totalLightCount = inputs.totalLightCount,
        .maxBounces = restirGiMode ? 1u : std::clamp(settings.maxBounces, 1u, 8u),
        .rrStartBounce = std::clamp(settings.rrStartBounce, 1u, 8u),
        .flags = flags,
        .indirectRadianceStorage = writeIndirectTargets ? indirectRadiance.storageHeapIndex : kNoneIndex,
        .specHitDistStorage = writeIndirectTargets ? specHitDist.storageHeapIndex : kNoneIndex,
        .indirectDemodDiffStorage = doNrd ? indirectDemodDiff.storageHeapIndex : kNoneIndex,
        .indirectDemodSpecStorage = doNrd ? indirectDemodSpec.storageHeapIndex : kNoneIndex,
        .indirectDiffFracStorage = doNrd ? indirectDiffFrac.storageHeapIndex : kNoneIndex,
        .demodExposure = inputs.demodExposure,
        .maxBounceRadiance = settings.maxBounceRadiance,
        .skyIntensity = settings.sky.enabled ? std::max(settings.sky.intensity, 0.0f) : 0.0f,
        .emissiveLightCount = inputs.emissiveLightCount,
        .sunToLight = inputs.sunToLight,
        .skyZenithColor = settings.sky.zenithColor,
        .skyHorizonColor = settings.sky.horizonColor,
        .sunRadiance = inputs.sunRadiance,
    };
    const uint32_t slot = inputs.frameSlot % MAX_FRAMES_IN_FLIGHT;
    std::memcpy(paramsBuffers[slot].mapped, &ptParams, sizeof(ptParams));

    const PathTracePushData push{
        .frameRoot = inputs.frameRootAddress,
        .ptParams = paramsBuffers[slot].address,
    };
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(dispatchExtent.width, 8u), divCeil(dispatchExtent.height, 8u), 1u);

    if (writeCount > 0u) {
        std::array<vk::ImageMemoryBarrier2, 6> postBarriers{};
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
