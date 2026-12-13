#include "vk_gbuffer.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#include <cmath>
#include <cstring>
#include <format>

namespace
{
    struct VisResolvePushData
    {
        vk::DeviceAddress frameRoot = 0;
    };
    static_assert(sizeof(VisResolvePushData) == 8);

    [[nodiscard]] uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }
} // namespace

GBuffer::GBuffer(const Device& deviceIn, const VkAllocator& allocatorIn, DescriptorManager& descriptorManagerIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn)
{
}

GBuffer::~GBuffer()
{
    destroyAllImages();
    for (HostBuffer& buf : targetsBuffers) {
        destroyHostBuffer(allocator.allocator, buf, nullptr);
    }
}

void GBuffer::destroyGuideImage(GuideImage& target) noexcept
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
    target.format = vk::Format::eUndefined;
    destroyVmaImage(allocator.allocator, target.image, target.memory);
}

void GBuffer::destroyAllImages() noexcept
{
    for (GuideSet& set : sets) {
        destroyGuideImage(set.normalRoughness);
        destroyGuideImage(set.diffuseAlbedo);
        destroyGuideImage(set.specAlbedo);
        destroyGuideImage(set.emissive);
        destroyGuideImage(set.motion);
        destroyGuideImage(set.surface);
    }
    destroyGuideImage(resolvedColor);
    extent = vk::Extent2D{0, 0};
}

void GBuffer::createGuideImage(GuideImage& target, vk::Format format, std::string_view debugName)
{
    destroyGuideImage(target);

    allocator.createImage2D(extent.width, extent.height, 1u, vk::SampleCountFlagBits::e1, format,
                            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, target.image,
                            target.memory, std::format("{}Memory", debugName));
    setDebugName(device.vkdevice, target.image, debugName);

    const vk::ImageViewCreateInfo viewInfo{
        .image = *target.image,
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                             .baseMipLevel = 0,
                             .levelCount = 1,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
    };
    target.view = vk::raii::ImageView(device.vkdevice, viewInfo);
    target.format = format;
    target.sampledHeapIndex = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eSampledImage,
                                                                     vk::ImageLayout::eShaderReadOnlyOptimal);
    target.storageHeapIndex =
        descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eStorageImage, vk::ImageLayout::eGeneral);
}

void GBuffer::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("GBuffer::init");

    // R11G11B10F preferred for emissive; fall back to RGBA16F if GPU lacks storage support
    const vk::FormatProperties emissiveProps =
        device.physicalDevice.getFormatProperties(vk::Format::eB10G11R11UfloatPack32);
    const vk::FormatFeatureFlags needed =
        vk::FormatFeatureFlagBits::eStorageImage | vk::FormatFeatureFlagBits::eSampledImage;
    emissiveFormat = (emissiveProps.optimalTilingFeatures & needed) == needed ? vk::Format::eB10G11R11UfloatPack32
                                                                              : vk::Format::eR16G16B16A16Sfloat;

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        targetsBuffers[i] = createHostBuffer(sizeof(GpuTargets), allocator.allocator, device.vkdevice,
                                             device.queueFamilyIndices, std::format("GpuTargets_{}", i), nullptr);
    }

    visResolveShader = shaderObjects.createComputeShader("vis_resolve.spv", "visResolveMain", "VisResolve");
    logInfo(std::format("GBuffer ready (emissiveFormat={})", vk::to_string(emissiveFormat)), "GBuffer");
}

void GBuffer::recreate(vk::Extent2D renderExtent)
{
    ZoneScopedN("GBuffer::recreate");
    destroyAllImages();
    if (renderExtent.width == 0 || renderExtent.height == 0) {
        return;
    }

    extent = renderExtent;
    for (uint32_t s = 0; s < 2u; ++s) {
        GuideSet& set = sets[s];
        createGuideImage(set.normalRoughness, vk::Format::eR16G16B16A16Sfloat, std::format("NormalRoughness_{}", s));
        createGuideImage(set.diffuseAlbedo, vk::Format::eR16G16B16A16Sfloat, std::format("DiffuseAlbedo_{}", s));
        createGuideImage(set.specAlbedo, vk::Format::eR16G16B16A16Sfloat, std::format("SpecAlbedo_{}", s));
        createGuideImage(set.emissive, emissiveFormat, std::format("Emissive_{}", s));
        createGuideImage(set.motion, vk::Format::eR16G16B16A16Sfloat, std::format("Motion_{}", s));
        createGuideImage(set.surface, vk::Format::eR32G32B32A32Uint, std::format("Surface_{}", s));
    }
    createGuideImage(resolvedColor, vk::Format::eR16G16B16A16Sfloat, "ResolvedColor");

    logInfo(std::format("Recreated ping-ponged GBuffer guide targets {}x{}", extent.width, extent.height), "GBuffer");
}

void GBuffer::updateTargets(uint32_t frameSlot, uint32_t frameNumber, uint32_t visBufferSampled, uint32_t depthSampled,
                            vk::Extent2D displayExtent, uint32_t denoisedColorSampled, uint32_t noisyColorSampled)
{
    const uint32_t currIdx = frameNumber & 1u;
    const uint32_t prevIdx = currIdx ^ 1u;
    const GuideSet& curr = sets[currIdx];
    const GuideSet& prev = sets[prevIdx];

    const float ratio = (displayExtent.width > 0 && extent.width > 0)
        ? (static_cast<float>(extent.width) / static_cast<float>(displayExtent.width))
        : 1.0f;

    const GpuTargets targets{
        .normalRoughnessStorage = curr.normalRoughness.storageHeapIndex,
        .diffuseAlbedoStorage = curr.diffuseAlbedo.storageHeapIndex,
        .specAlbedoStorage = curr.specAlbedo.storageHeapIndex,
        .emissiveStorage = curr.emissive.storageHeapIndex,
        .motionStorage = curr.motion.storageHeapIndex,
        .surfaceStorage = curr.surface.storageHeapIndex,
        .resolvedColorStorage = resolvedColor.storageHeapIndex,
        .visBufferSampled = visBufferSampled,
        .depthSampled = depthSampled,
        .normalRoughnessSampled = curr.normalRoughness.sampledHeapIndex,
        .diffuseAlbedoSampled = curr.diffuseAlbedo.sampledHeapIndex,
        .specAlbedoSampled = curr.specAlbedo.sampledHeapIndex,
        .emissiveSampled = curr.emissive.sampledHeapIndex,
        .motionSampled = curr.motion.sampledHeapIndex,
        .surfaceSampled = curr.surface.sampledHeapIndex,
        .resolvedColorSampled = resolvedColor.sampledHeapIndex,
        .prevNormalRoughnessSampled = prev.normalRoughness.sampledHeapIndex,
        .prevDiffuseAlbedoSampled = prev.diffuseAlbedo.sampledHeapIndex,
        .prevSpecAlbedoSampled = prev.specAlbedo.sampledHeapIndex,
        .prevEmissiveSampled = prev.emissive.sampledHeapIndex,
        .prevMotionSampled = prev.motion.sampledHeapIndex,
        .prevSurfaceSampled = prev.surface.sampledHeapIndex,
        .renderWidth = extent.width,
        .renderHeight = extent.height,
        .displayWidth = displayExtent.width,
        .displayHeight = displayExtent.height,
        .mipLodBias = std::log2(ratio),
        .denoisedColorSampled = denoisedColorSampled,
        .noisyColorSampled = noisyColorSampled,
        .pad0 = 0,
        .pad1 = 0,
        .pad2 = 0,
    };
    std::memcpy(targetsBuffers[frameSlot].mapped, &targets, sizeof(GpuTargets));
}

GBuffer::GuideView GBuffer::normalRoughness(uint32_t frameNumber) const noexcept
{
    const GuideImage& g = sets[frameNumber & 1u].normalRoughness;
    return {.image = *g.image, .view = *g.view, .format = g.format, .sampledHeapIndex = g.sampledHeapIndex};
}

GBuffer::GuideView GBuffer::diffuseAlbedo(uint32_t frameNumber) const noexcept
{
    const GuideImage& g = sets[frameNumber & 1u].diffuseAlbedo;
    return {.image = *g.image, .view = *g.view, .format = g.format, .sampledHeapIndex = g.sampledHeapIndex};
}

GBuffer::GuideView GBuffer::specAlbedo(uint32_t frameNumber) const noexcept
{
    const GuideImage& g = sets[frameNumber & 1u].specAlbedo;
    return {.image = *g.image, .view = *g.view, .format = g.format, .sampledHeapIndex = g.sampledHeapIndex};
}

GBuffer::GuideView GBuffer::emissive(uint32_t frameNumber) const noexcept
{
    const GuideImage& g = sets[frameNumber & 1u].emissive;
    return {.image = *g.image, .view = *g.view, .format = g.format, .sampledHeapIndex = g.sampledHeapIndex};
}

GBuffer::GuideView GBuffer::motion(uint32_t frameNumber) const noexcept
{
    const GuideImage& g = sets[frameNumber & 1u].motion;
    return {.image = *g.image, .view = *g.view, .format = g.format, .sampledHeapIndex = g.sampledHeapIndex};
}

void GBuffer::recordPreResolveBarriers(const vk::raii::CommandBuffer& cmd, uint32_t frameNumber, vk::Image visImage,
                                       vk::Image depthImage) const
{
    if (!isValid()) {
        return;
    }

    const GuideSet& curr = sets[frameNumber & 1u];
    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
    const vk::ImageSubresourceRange depthRange{vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1};

    const std::array<vk::Image, 7> writeTargets = {
        *curr.normalRoughness.image, *curr.diffuseAlbedo.image, *curr.specAlbedo.image, *curr.emissive.image,
        *curr.motion.image,          *curr.surface.image,       *resolvedColor.image,
    };

    // transition visBuffer + depth -> compute read, and all 7 resolve outputs -> general storage write
    std::array<vk::ImageMemoryBarrier2, 9> preBarriers{};
    preBarriers[0] = vk::ImageMemoryBarrier2{
        .srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
        .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
        .oldLayout = vk::ImageLayout::eColorAttachmentOptimal,
        .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = visImage,
        .subresourceRange = colorRange,
    };
    preBarriers[1] = vk::ImageMemoryBarrier2{
        .srcStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
            vk::PipelineStageFlagBits2::eLateFragmentTests | vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
        .oldLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
        .newLayout = vk::ImageLayout::eDepthStencilReadOnlyOptimal,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = depthImage,
        .subresourceRange = depthRange,
    };
    for (size_t i = 0; i < writeTargets.size(); ++i) {
        preBarriers[2 + i] = vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = writeTargets[i],
            .subresourceRange = colorRange,
        };
    }
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .imageMemoryBarrierCount = static_cast<uint32_t>(preBarriers.size()),
        .pImageMemoryBarriers = preBarriers.data(),
    });
}

void GBuffer::recordMonolithicResolve(const vk::raii::CommandBuffer& cmd, vk::DeviceAddress frameRootAddress) const
{
    if (!isValid()) {
        return;
    }

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *visResolveShader);

    const VisResolvePushData push{.frameRoot = frameRootAddress};
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(extent.width, 8u), divCeil(extent.height, 8u), 1u);
}

void GBuffer::recordPostResolveBarriers(const vk::raii::CommandBuffer& cmd, uint32_t frameNumber) const
{
    if (!isValid()) {
        return;
    }

    const GuideSet& curr = sets[frameNumber & 1u];
    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
    const std::array<vk::Image, 7> writeTargets = {
        *curr.normalRoughness.image, *curr.diffuseAlbedo.image, *curr.specAlbedo.image, *curr.emissive.image,
        *curr.motion.image,          *curr.surface.image,       *resolvedColor.image,
    };

    // transition all 7 guide & resolved outputs -> shader read-only for downstream / composite passes
    std::array<vk::ImageMemoryBarrier2, 7> postBarriers{};
    for (size_t i = 0; i < writeTargets.size(); ++i) {
        postBarriers[i] = vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = writeTargets[i],
            .subresourceRange = colorRange,
        };
    }
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .imageMemoryBarrierCount = static_cast<uint32_t>(postBarriers.size()),
        .pImageMemoryBarriers = postBarriers.data(),
    });
}

void GBuffer::recordResolve(const vk::raii::CommandBuffer& cmd, uint32_t frameNumber,
                            vk::DeviceAddress frameRootAddress, vk::Image visImage, vk::Image depthImage) const
{
    recordPreResolveBarriers(cmd, frameNumber, visImage, depthImage);
    recordMonolithicResolve(cmd, frameRootAddress);
    recordPostResolveBarriers(cmd, frameNumber);
}
