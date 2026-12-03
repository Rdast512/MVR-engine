#include "vk_hiz.hpp"

#include "push_data.hpp"
#include "util/debug.hpp"
#include "util/vk_tracy.hpp"
#include "util/vk_utils.hpp"

#include <algorithm>
#include <bit>
#include <format>
#include <stdexcept>

namespace
{
    constexpr vk::Format kFormat = vk::Format::eR32Sfloat;
    // matches shaders/passes/hiz_build.slang
    constexpr uint32_t kGroupSize = 8;

    constexpr uint32_t divideRoundUp(uint32_t value, uint32_t divisor) { return (value + divisor - 1) / divisor; }

    void checkFormatSupport(const Device& device)
    {
        // storage writes go through an r32f image type (passes/hiz_build.slang)
        constexpr vk::FormatFeatureFlags2 required = vk::FormatFeatureFlagBits2::eStorageImage |
            vk::FormatFeatureFlagBits2::eSampledImageFilterLinear | vk::FormatFeatureFlagBits2::eSampledImage |
            vk::FormatFeatureFlagBits2::eSampledImageFilterMinmax;
        const auto properties =
            device.physicalDevice.getFormatProperties2<vk::FormatProperties2, vk::FormatProperties3>(kFormat);
        if ((properties.get<vk::FormatProperties3>().optimalTilingFeatures & required) != required) {
            throw std::runtime_error(std::format("hi-z: {} lacks storage / min-reduction support",
                                                 vk::to_string(kFormat)));
        }
    }
} // namespace

HiZPyramid::HiZPyramid(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager,
                       const ShaderObjects& shaderObjects) :
    device(device), allocator(allocator), descriptorManager(descriptorManager), shaderObjects(shaderObjects)
{
    checkFormatSupport(device);
    // reverse Z: the farthest depth is the minimum (core/culling.slang farthestDepth)
    const vk::SamplerReductionModeCreateInfo reduction{.reductionMode = vk::SamplerReductionMode::eMin};
    farSamplerIndex = descriptorManager.writeSamplerDescriptor(vk::SamplerCreateInfo{
        .pNext = &reduction,
        .magFilter = vk::Filter::eLinear,
        .minFilter = vk::Filter::eLinear,
        .mipmapMode = vk::SamplerMipmapMode::eNearest,
        .addressModeU = vk::SamplerAddressMode::eClampToEdge,
        .addressModeV = vk::SamplerAddressMode::eClampToEdge,
        .addressModeW = vk::SamplerAddressMode::eClampToEdge,
        .maxLod = vk::LodClampNone,
    });
}

// the descriptor manager may already be gone; only the image is released
HiZPyramid::~HiZPyramid() { destroyVmaImage(allocator.allocator, image, memory); }

void HiZPyramid::freeDescriptors()
{
    for (const uint32_t index : mipIndices) {
        descriptorManager.freeImageDescriptor(index);
    }
    mipIndices.clear();
    for (uint32_t* index : {&pyramidIndex, &depthIndex}) {
        if (*index != kNoneIndex) {
            descriptorManager.freeImageDescriptor(*index);
            *index = kNoneIndex;
        }
    }
}

void HiZPyramid::recreate(const RenderTargets& targets)
{
    freeDescriptors();
    destroyVmaImage(allocator.allocator, image, memory);
    isBuilt = false;
    isLayoutInitialized = false;

    depthImage = targets.getDepthImage();
    depthExtent = targets.getExtent();
    extent = {std::bit_floor(depthExtent.width), std::bit_floor(depthExtent.height)};
    const auto mipCount = static_cast<uint32_t>(std::bit_width(std::max(extent.width, extent.height)));
    allocator.createImage2D(extent.width, extent.height, mipCount, vk::SampleCountFlagBits::e1, kFormat,
                            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, image, memory,
                            "HiZPyramidMemory");
    // recreated only on resize: not a Tracy memory pool
    setDebugName(device.vkdevice, image, "HiZPyramid");

    const auto pyramidView = [this](uint32_t baseMip, uint32_t levels) {
        return vk::ImageViewCreateInfo{.image = *image,
                                       .viewType = vk::ImageViewType::e2D,
                                       .format = kFormat,
                                       .subresourceRange = {vk::ImageAspectFlagBits::eColor, baseMip, levels, 0, 1}};
    };
    pyramidIndex = descriptorManager.writeImageDescriptor(pyramidView(0, mipCount), vk::DescriptorType::eSampledImage,
                                                          vk::ImageLayout::eGeneral);
    mipIndices.reserve(mipCount);
    for (uint32_t mip = 0; mip < mipCount; ++mip) {
        mipIndices.push_back(descriptorManager.writeImageDescriptor(
            pyramidView(mip, 1), vk::DescriptorType::eStorageImage, vk::ImageLayout::eGeneral));
    }
    depthIndex = descriptorManager.writeImageDescriptor(
        vk::ImageViewCreateInfo{.image = depthImage,
                                .viewType = vk::ImageViewType::e2D,
                                .format = targets.getDepthFormat(),
                                .subresourceRange = {vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1}},
        vk::DescriptorType::eSampledImage, vk::ImageLayout::eShaderReadOnlyOptimal);
}

vk::Extent2D HiZPyramid::mipExtent(uint32_t mip) const
{
    return {std::max(extent.width >> mip, 1u), std::max(extent.height >> mip, 1u)};
}

void HiZPyramid::recordBuild(const vk::raii::CommandBuffer& cmd, bool isFrozen)
{
    ZoneScopedN("HiZPyramid::recordBuild");
    // depth writes -> mip 0 reads; the previous build's pyramid accesses -> this build's writes
    const vk::ImageMemoryBarrier2 depthBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
            vk::PipelineStageFlagBits2::eLateFragmentTests,
        .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
        .oldLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
        .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = depthImage,
        .subresourceRange = {vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1},
    };
    // fragment: the Hi-Z debug view samples it in the late raster pass. On the first build after recreate, transition
    // the full mip chain from eUndefined -> eGeneral here instead of blocking on a separate submitAndWait
    if (!isLayoutInitialized) {
        const std::array initBarriers{
            depthBarrier,
            vk::ImageMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eNone,
                .srcAccessMask = vk::AccessFlagBits2::eNone,
                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite | vk::AccessFlagBits2::eShaderSampledRead,
                .oldLayout = vk::ImageLayout::eUndefined,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *image,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, static_cast<uint32_t>(mipIndices.size()), 0,
                                     1},
            },
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = static_cast<uint32_t>(initBarriers.size()),
                                                .pImageMemoryBarriers = initBarriers.data()});
        isLayoutInitialized = true;
    } else {
        const vk::MemoryBarrier2 previousBuildBarrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eFragmentShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1,
                                                .pMemoryBarriers = &previousBuildBarrier,
                                                .imageMemoryBarrierCount = 1,
                                                .pImageMemoryBarriers = &depthBarrier});
    }
    // the next raster pass expects depth in eShaderReadOnlyOptimal either way
    if (isFrozen) {
        return;
    }
    // single queue: every later submission sees this build
    isBuilt = true;

    // the last written mip of a dispatch -> the next dispatch reads it; the pyramid stays eGeneral
    const vk::MemoryBarrier2 levelBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
    };
    ShaderObjects::bindComputeShader(cmd, shaderObjects.hizShaders.build);
    const auto mipCount = static_cast<uint32_t>(mipIndices.size());
    for (uint32_t firstMip = 0; firstMip < mipCount; firstMip += kHiZLevelsPerDispatch) {
        const bool isFromDepth = firstMip == 0;
        if (!isFromDepth) {
            cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &levelBarrier});
        }
        HiZPushData push{
            .srcImage = isFromDepth ? depthIndex : pyramidIndex,
            .dstImages = {kNoneIndex, kNoneIndex, kNoneIndex},
            .srcMip = isFromDepth ? 0 : firstMip - 1,
            .isFromDepth = isFromDepth ? 1u : 0u,
            .levelCount = std::min(kHiZLevelsPerDispatch, mipCount - firstMip),
            .pad0 = 0,
            .srcSize = isFromDepth ? depthExtent : mipExtent(firstMip - 1),
            .dstSize = mipExtent(firstMip),
        };
        for (uint32_t level = 0; level < push.levelCount; ++level) {
            push.dstImages[level] = mipIndices[firstMip + level];
        }
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
        cmd.dispatch(divideRoundUp(push.dstSize.width, kGroupSize), divideRoundUp(push.dstSize.height, kGroupSize),
                     1);
    }
}
