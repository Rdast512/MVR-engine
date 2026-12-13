#include "vk_combine.hpp"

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
    constexpr uint32_t kCombineFlagDirectActive = 1u << 0;
    constexpr uint32_t kCombineFlagIndirectActive = 1u << 1;
    constexpr uint32_t kCombineFlagPrimaryCacheActive = 1u << 2;
    constexpr uint32_t kCombineFlagSkyEnabled = 1u << 3;
    constexpr uint32_t kCombineFlagOutputNrdDemod = 1u << 4;

    // Mirrored in shaders/passes/combine.slang (GpuCombineParams, 128 B)
    struct GpuCombineParams
    {
        uint32_t directRadianceSampled = kNoneIndex;
        uint32_t indirectRadianceSampled = kNoneIndex;
        uint32_t primaryCacheSampled = kNoneIndex;
        uint32_t directDemodDiffSampled = kNoneIndex;

        uint32_t directDemodSpecSampled = kNoneIndex;
        uint32_t indirectDemodDiffSampled = kNoneIndex;
        uint32_t indirectDemodSpecSampled = kNoneIndex;
        uint32_t outNoisyColorStorage = kNoneIndex;

        uint32_t outCombinedDemodDiffStorage = kNoneIndex;
        uint32_t outCombinedDemodSpecStorage = kNoneIndex;
        uint32_t flags = 0;
        float demodExposure = 1.0f;

        float skyIntensity = 0.85f;
        uint32_t pad0 = 0;
        uint32_t pad1 = 0;
        uint32_t pad2 = 0;

        glm::vec3 sunToLight{0.0f, 1.0f, 0.0f};
        float pad3 = 0.0f;
        glm::vec3 skyZenithColor{0.18f, 0.42f, 0.85f};
        float pad4 = 0.0f;
        glm::vec3 skyHorizonColor{0.68f, 0.78f, 0.92f};
        float pad5 = 0.0f;
        glm::vec3 sunRadiance{0.0f, 0.0f, 0.0f};
        float pad6 = 0.0f;
    };
    static_assert(offsetof(GpuCombineParams, directDemodSpecSampled) == 16);
    static_assert(offsetof(GpuCombineParams, outCombinedDemodDiffStorage) == 32);
    static_assert(offsetof(GpuCombineParams, skyIntensity) == 48);
    static_assert(offsetof(GpuCombineParams, sunToLight) == 64);
    static_assert(offsetof(GpuCombineParams, sunRadiance) == 112);
    static_assert(sizeof(GpuCombineParams) == 128);

    struct CombinePushData
    {
        uint64_t frameRoot = 0;
        uint64_t combineParams = 0;
    };
    static_assert(sizeof(CombinePushData) == 16);

    [[nodiscard]] uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }
} // namespace

CombinePass::CombinePass(const Device& deviceIn, const VkAllocator& allocatorIn,
                         DescriptorManager& descriptorManagerIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn)
{
}

CombinePass::~CombinePass()
{
    release();
    for (HostBuffer& buf : paramsBuffers) {
        destroyHostBuffer(allocator.allocator, buf, nullptr);
    }
}

void CombinePass::destroyTargetImage(TargetImage& target) noexcept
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

void CombinePass::createTargetImage(TargetImage& target, vk::Format format, std::string_view debugName)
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

void CombinePass::destroyNrdTargets() noexcept
{
    destroyTargetImage(combinedDemodDiff);
    destroyTargetImage(combinedDemodSpec);
}

void CombinePass::ensureNrdTargets()
{
    if (extent.width == 0u || extent.height == 0u || combinedDemodDiff.image != nullptr) {
        return;
    }
    createTargetImage(combinedDemodDiff, vk::Format::eR16G16B16A16Sfloat, "CombinedDemodDiff");
    createTargetImage(combinedDemodSpec, vk::Format::eR16G16B16A16Sfloat, "CombinedDemodSpec");
}

void CombinePass::destroyPrimaryCacheTarget() noexcept { destroyTargetImage(primaryCache); }

void CombinePass::ensurePrimaryCacheTarget()
{
    if (extent.width == 0u || extent.height == 0u || primaryCache.image != nullptr) {
        return;
    }
    createTargetImage(primaryCache, vk::Format::eR16G16B16A16Sfloat, "PrimaryRadianceCache");
}

void CombinePass::ensureCoreTargets(vk::Extent2D renderExtent)
{
    if (renderExtent.width == 0u || renderExtent.height == 0u) {
        return;
    }
    if (noisyColor.image != nullptr && extent == renderExtent) {
        return;
    }
    extent = renderExtent;
    createTargetImage(noisyColor, vk::Format::eR16G16B16A16Sfloat, "CombinedNoisyColor");
    destroyNrdTargets();
    destroyPrimaryCacheTarget();
}

void CombinePass::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("CombinePass::init");
    combineShader = shaderObjects.createComputeShader("combine.spv", "combineMain", "Combine");
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        paramsBuffers[i] = createHostBuffer(sizeof(GpuCombineParams), allocator.allocator, device.vkdevice,
                                            device.queueFamilyIndices, std::format("CombineParams_{}", i), nullptr);
    }
    logInfo("CombinePass initialized", "Lighting");
}

void CombinePass::release() noexcept
{
    destroyPrimaryCacheTarget();
    destroyNrdTargets();
    destroyTargetImage(noisyColor);
    extent = vk::Extent2D{0u, 0u};
}

void CombinePass::recreate(vk::Extent2D renderExtent)
{
    ZoneScopedN("CombinePass::recreate");
    release();
    ensureCoreTargets(renderExtent);
}

void CombinePass::beginFrame(vk::Extent2D renderExtent, bool needNrdDemod, bool needPrimaryCache)
{
    ZoneScopedN("CombinePass::beginFrame");
    if (renderExtent.width == 0u || renderExtent.height == 0u) {
        return;
    }

    if (renderExtent != extent || noisyColor.image == nullptr) {
        if (noisyColor.image != nullptr) {
            device.vkdevice.waitIdle();
        }
        ensureCoreTargets(renderExtent);
    }

    if (needNrdDemod) {
        ensureNrdTargets();
    } else if (combinedDemodDiff.image != nullptr) {
        device.vkdevice.waitIdle();
        destroyNrdTargets();
    }

    if (needPrimaryCache) {
        ensurePrimaryCacheTarget();
    } else if (primaryCache.image != nullptr) {
        device.vkdevice.waitIdle();
        destroyPrimaryCacheTarget();
    }
}

void CombinePass::recordCombine(const vk::raii::CommandBuffer& cmd, const CombineInputs& inputs,
                                [[maybe_unused]] VkTracyContext* tracyCtx) const
{
    if (!isReady() || extent.width == 0u || extent.height == 0u) {
        return;
    }

    ZoneScopedN("Combine");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneCombine, *cmd, "GPU_Combine", gpuTrace);
#endif

    const bool doNrd =
        inputs.outputNrdDemod && (combinedDemodDiff.image != nullptr) && (combinedDemodSpec.image != nullptr);
    const bool doPrimaryCache = inputs.primaryCacheActive && (primaryCache.sampledHeapIndex != kNoneIndex);

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
    std::array<vk::Image, 3> writeImages{};
    uint32_t writeCount = 0u;
    writeImages[writeCount++] = *noisyColor.image;
    if (doNrd) {
        writeImages[writeCount++] = *combinedDemodDiff.image;
        writeImages[writeCount++] = *combinedDemodSpec.image;
    }

    std::array<vk::ImageMemoryBarrier2, 3> preBarriers{};
    for (uint32_t i = 0u; i < writeCount; ++i) {
        preBarriers[i] = vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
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

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *combineShader);

    uint32_t flags = 0u;
    if (inputs.directActive && inputs.directRadianceSampled != kNoneIndex) {
        flags |= kCombineFlagDirectActive;
    }
    if (inputs.indirectActive && inputs.indirectRadianceSampled != kNoneIndex) {
        flags |= kCombineFlagIndirectActive;
    }
    if (doPrimaryCache) {
        flags |= kCombineFlagPrimaryCacheActive;
    }
    if (inputs.skyEnabled && inputs.skyIntensity > 0.0f) {
        flags |= kCombineFlagSkyEnabled;
    }
    if (doNrd) {
        flags |= kCombineFlagOutputNrdDemod;
    }

    const GpuCombineParams params{
        .directRadianceSampled = inputs.directActive ? inputs.directRadianceSampled : kNoneIndex,
        .indirectRadianceSampled = inputs.indirectActive ? inputs.indirectRadianceSampled : kNoneIndex,
        .primaryCacheSampled = doPrimaryCache ? primaryCache.sampledHeapIndex : kNoneIndex,
        .directDemodDiffSampled = (doNrd && inputs.directActive) ? inputs.directDemodDiffSampled : kNoneIndex,
        .directDemodSpecSampled = (doNrd && inputs.directActive) ? inputs.directDemodSpecSampled : kNoneIndex,
        .indirectDemodDiffSampled = (doNrd && inputs.indirectActive) ? inputs.indirectDemodDiffSampled : kNoneIndex,
        .indirectDemodSpecSampled = (doNrd && inputs.indirectActive) ? inputs.indirectDemodSpecSampled : kNoneIndex,
        .outNoisyColorStorage = noisyColor.storageHeapIndex,
        .outCombinedDemodDiffStorage = doNrd ? combinedDemodDiff.storageHeapIndex : kNoneIndex,
        .outCombinedDemodSpecStorage = doNrd ? combinedDemodSpec.storageHeapIndex : kNoneIndex,
        .flags = flags,
        .demodExposure = inputs.demodExposure,
        .skyIntensity = inputs.skyEnabled ? std::max(inputs.skyIntensity, 0.0f) : 0.0f,
        .sunToLight = inputs.sunToLight,
        .skyZenithColor = inputs.skyZenithColor,
        .skyHorizonColor = inputs.skyHorizonColor,
        .sunRadiance = inputs.sunRadiance,
    };
    const uint32_t slot = inputs.frameSlot % MAX_FRAMES_IN_FLIGHT;
    std::memcpy(paramsBuffers[slot].mapped, &params, sizeof(params));

    const CombinePushData push{
        .frameRoot = inputs.frameRootAddress,
        .combineParams = paramsBuffers[slot].address,
    };
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(extent.width, 8u), divCeil(extent.height, 8u), 1u);

    std::array<vk::ImageMemoryBarrier2, 3> postBarriers{};
    for (uint32_t i = 0u; i < writeCount; ++i) {
        postBarriers[i] = vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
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
