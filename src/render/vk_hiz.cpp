#include "vk_hiz.hpp"

#include "static_headers/logger.hpp"
#include "util/debug.hpp"
#include "util/vk_tracy.hpp"
#include "util/vk_utils.hpp"

#include <algorithm>
#include <bit>
#include <format>

namespace
{
    [[nodiscard]] uint32_t prevPow2(uint32_t value) noexcept
    {
        if (value <= 1u) {
            return 1u;
        }
        return std::bit_floor(value);
    }

    [[nodiscard]] uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }
} // namespace

HiZPyramid::HiZPyramid(const Device& deviceIn, const VkAllocator& allocatorIn, DescriptorManager& descriptorManagerIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn)
{
    storageSlots.fill(kNoneIndex);
}

HiZPyramid::~HiZPyramid() { destroyImageResources(); }

void HiZPyramid::destroyImageResources() noexcept
{
    if (sampledSlot != kNoneIndex) {
        descriptorManager.freeImageDescriptor(sampledSlot);
        sampledSlot = kNoneIndex;
    }
    for (uint32_t& slot : storageSlots) {
        if (slot != kNoneIndex) {
            descriptorManager.freeImageDescriptor(slot);
            slot = kNoneIndex;
        }
    }
    destroyVmaImage(allocator.allocator, hizImage, hizMemory);
    hizWidth = 0;
    hizHeight = 0;
    mips = 0;
    layoutInitialized = false;
}

void HiZPyramid::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("HiZPyramid::init");

    // MIN reduction sampler for conservative reverse-Z Hi-Z occlusion queries (M1.3)
    const vk::SamplerReductionModeCreateInfo reductionInfo{
        .reductionMode = vk::SamplerReductionMode::eMin,
    };
    const vk::SamplerCreateInfo minSamplerInfo{
        .pNext = &reductionInfo,
        .magFilter = vk::Filter::eLinear,
        .minFilter = vk::Filter::eLinear,
        .mipmapMode = vk::SamplerMipmapMode::eNearest,
        .addressModeU = vk::SamplerAddressMode::eClampToEdge,
        .addressModeV = vk::SamplerAddressMode::eClampToEdge,
        .addressModeW = vk::SamplerAddressMode::eClampToEdge,
        .mipLodBias = 0.0f,
        .anisotropyEnable = vk::False,
        .maxAnisotropy = 1.0f,
        .compareEnable = vk::False,
        .compareOp = vk::CompareOp::eAlways,
        .minLod = 0.0f,
        .maxLod = vk::LodClampNone,
        .borderColor = vk::BorderColor::eFloatOpaqueBlack,
        .unnormalizedCoordinates = vk::False,
    };
    minSamplerSlot = descriptorManager.writeSamplerDescriptor(minSamplerInfo);

    // point clamp sampler for crisp per-mip DebugView::HiZPyramid inspection
    const vk::SamplerCreateInfo nearestSamplerInfo{
        .magFilter = vk::Filter::eNearest,
        .minFilter = vk::Filter::eNearest,
        .mipmapMode = vk::SamplerMipmapMode::eNearest,
        .addressModeU = vk::SamplerAddressMode::eClampToEdge,
        .addressModeV = vk::SamplerAddressMode::eClampToEdge,
        .addressModeW = vk::SamplerAddressMode::eClampToEdge,
        .mipLodBias = 0.0f,
        .anisotropyEnable = vk::False,
        .maxAnisotropy = 1.0f,
        .compareEnable = vk::False,
        .compareOp = vk::CompareOp::eAlways,
        .minLod = 0.0f,
        .maxLod = vk::LodClampNone,
        .borderColor = vk::BorderColor::eFloatOpaqueBlack,
        .unnormalizedCoordinates = vk::False,
    };
    nearestSamplerSlot = descriptorManager.writeSamplerDescriptor(nearestSamplerInfo);

    hizFirstShader = shaderObjects.createComputeShader("hiz_build.spv", "hizFirstMain", "HiZFirst");
    hizFirstMsaaShader = shaderObjects.createComputeShader("hiz_build.spv", "hizFirstMsaaMain", "HiZFirstMsaa");
    hizNextShader = shaderObjects.createComputeShader("hiz_build.spv", "hizNextMain", "HiZNext");
    debugShaders =
        shaderObjects.createFullscreenShaderPair("hiz_debug.spv", "hizDebugVertMain", "hizDebugFragMain", "HiZDebug");
}

void HiZPyramid::recreate(vk::Extent2D renderExtent)
{
    ZoneScopedN("HiZPyramid::recreate");
    destroyImageResources();

    if (renderExtent.width == 0 || renderExtent.height == 0) {
        return;
    }

    hizWidth = prevPow2(renderExtent.width);
    hizHeight = prevPow2(renderExtent.height);
    const uint32_t maxDim = std::max(hizWidth, hizHeight);
    mips = std::min(static_cast<uint32_t>(std::bit_width(maxDim)), kMaxMips);

    allocator.createImage2D(hizWidth, hizHeight, mips, vk::SampleCountFlagBits::e1, vk::Format::eR32Sfloat,
                            vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage, hizImage, hizMemory,
                            "HiZPyramid");
    setDebugName(device.vkdevice, hizImage, "HiZPyramid");
    layoutInitialized = false;

    // full mip-chain sampled descriptor for culling & debug view
    const vk::ImageViewCreateInfo fullViewInfo{
        .image = *hizImage,
        .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR32Sfloat,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                             .baseMipLevel = 0,
                             .levelCount = mips,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
    };
    sampledSlot = descriptorManager.writeImageDescriptor(fullViewInfo, vk::DescriptorType::eSampledImage,
                                                         vk::ImageLayout::eShaderReadOnlyOptimal);

    // per-mip storage image descriptors for 3-mip-per-dispatch compute writes & inter-batch loads
    for (uint32_t mip = 0; mip < mips; ++mip) {
        const vk::ImageViewCreateInfo mipViewInfo{
            .image = *hizImage,
            .viewType = vk::ImageViewType::e2D,
            .format = vk::Format::eR32Sfloat,
            .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                 .baseMipLevel = mip,
                                 .levelCount = 1,
                                 .baseArrayLayer = 0,
                                 .layerCount = 1},
        };
        storageSlots[mip] = descriptorManager.writeImageDescriptor(mipViewInfo, vk::DescriptorType::eStorageImage,
                                                                   vk::ImageLayout::eGeneral);
    }

    logInfo(std::format("HiZPyramid created: {}x{} ({} mips, render={}x{}, sampledSlot={}, minSamplerSlot={})",
                        hizWidth, hizHeight, mips, renderExtent.width, renderExtent.height, sampledSlot,
                        minSamplerSlot),
            "HiZ");
}

void HiZPyramid::build(const vk::raii::CommandBuffer& cmd, vk::Image depthImage, uint32_t depthSampledHeapIndex,
                       vk::Extent2D depthExtent, vk::SampleCountFlagBits msaaSamples) const
{
    if (!isValid() || depthSampledHeapIndex == kNoneIndex) {
        return;
    }
    ZoneScopedN("HiZPyramid::build");

    const vk::ImageSubresourceRange depthRange{vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1};
    const vk::ImageSubresourceRange hizAllRange{vk::ImageAspectFlagBits::eColor, 0, mips, 0, 1};

    const vk::ImageLayout hizOldLayout =
        layoutInitialized ? vk::ImageLayout::eShaderReadOnlyOptimal : vk::ImageLayout::eUndefined;
    const vk::PipelineStageFlags2 hizSrcStage = layoutInitialized
        ? (vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eFragmentShader)
        : vk::PipelineStageFlagBits2::eNone;
    layoutInitialized = true;

    // transition depth -> read-only and Hi-Z -> general storage in one batched sync2 barrier
    const std::array<vk::ImageMemoryBarrier2, 2> preBuildBarriers = {
        vk::ImageMemoryBarrier2{
            .srcStageMask =
                vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
            .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
            .oldLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
            .newLayout = vk::ImageLayout::eDepthStencilReadOnlyOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = depthImage,
            .subresourceRange = depthRange,
        },
        vk::ImageMemoryBarrier2{
            .srcStageMask = hizSrcStage,
            .srcAccessMask = vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .oldLayout = hizOldLayout,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *hizImage,
            .subresourceRange = hizAllRange,
        },
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .imageMemoryBarrierCount = static_cast<uint32_t>(preBuildBarriers.size()),
        .pImageMemoryBarriers = preBuildBarriers.data(),
    });

    const vk::ShaderStageFlagBits computeStage = vk::ShaderStageFlagBits::eCompute;
    // rebind heaps in case an earlier pass (e.g. ImGui legacy descriptor sets) unbound them
    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
    const bool isMsaa = msaaSamples != vk::SampleCountFlagBits::e1;
    const vk::ShaderEXT firstShader = isMsaa ? *hizFirstMsaaShader : *hizFirstShader;
    const vk::ShaderEXT nextShader = *hizNextShader;

    for (uint32_t mip = 0; mip < mips; mip += 3u) {
        if (mip == 0u) {
            cmd.bindShadersEXT(computeStage, firstShader);
        } else {
            // synchronize previous batch's last written mip before reading it as storage input
            const vk::ImageMemoryBarrier2 interBatchBarrier{
                .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *hizImage,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, mip - 1u, 1u, 0u, 1u},
            };
            cmd.pipelineBarrier2(vk::DependencyInfo{
                .imageMemoryBarrierCount = 1u,
                .pImageMemoryBarriers = &interBatchBarrier,
            });
            if (mip == 3u) {
                cmd.bindShadersEXT(computeStage, nextShader);
            }
        }

        const uint32_t batchCount = std::min(3u, mips - mip);
        const uint32_t dstW = std::max(hizWidth >> mip, 1u);
        const uint32_t dstH = std::max(hizHeight >> mip, 1u);
        const uint32_t srcW = (mip == 0u) ? depthExtent.width : std::max(hizWidth >> (mip - 1u), 1u);
        const uint32_t srcH = (mip == 0u) ? depthExtent.height : std::max(hizHeight >> (mip - 1u), 1u);

        const HiZBuildPushData push{
            .srcWidth = srcW,
            .srcHeight = srcH,
            .dstWidth = dstW,
            .dstHeight = dstH,
            .srcHeapIndex = (mip == 0u) ? depthSampledHeapIndex : storageSlots[mip - 1u],
            .dstMip0HeapIndex = storageSlots[mip],
            .dstMip1HeapIndex = (batchCount >= 2u) ? storageSlots[mip + 1u] : kNoneIndex,
            .dstMip2HeapIndex = (batchCount >= 3u) ? storageSlots[mip + 2u] : kNoneIndex,
            .mipCountInBatch = batchCount,
            .sampleCount = static_cast<uint32_t>(msaaSamples),
            .pad0 = 0,
            .pad1 = 0,
        };
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
        cmd.dispatch(divCeil(dstW, 8u), divCeil(dstH, 8u), 1u);
    }

    // transition Hi-Z -> read-only for culling/debug and restore depth -> attachment layout
    const std::array<vk::ImageMemoryBarrier2, 2> postBuildBarriers = {
        vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eFragmentShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *hizImage,
            .subresourceRange = hizAllRange,
        },
        vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eNone,
            .dstStageMask =
                vk::PipelineStageFlagBits2::eEarlyFragmentTests | vk::PipelineStageFlagBits2::eLateFragmentTests,
            .dstAccessMask =
                vk::AccessFlagBits2::eDepthStencilAttachmentRead | vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
            .oldLayout = vk::ImageLayout::eDepthStencilReadOnlyOptimal,
            .newLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = depthImage,
            .subresourceRange = depthRange,
        },
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .imageMemoryBarrierCount = static_cast<uint32_t>(postBuildBarriers.size()),
        .pImageMemoryBarriers = postBuildBarriers.data(),
    });
}

void HiZPyramid::drawDebug(const vk::raii::CommandBuffer& cmd, const ShaderObjects& shaderObjects,
                           vk::DeviceAddress frameRootAddress, vk::Extent2D viewportExtent,
                           vk::SampleCountFlagBits samples) const
{
    if (!isValid() || sampledSlot == kNoneIndex || nearestSamplerSlot == kNoneIndex) {
        return;
    }

    shaderObjects.bindFullscreenState(cmd, debugShaders, samples);
    cmd.setViewportWithCount(vk::Viewport(0.0f, 0.0f, static_cast<float>(viewportExtent.width),
                                          static_cast<float>(viewportExtent.height), 0.0f, 1.0f));
    cmd.setScissorWithCount(vk::Rect2D(vk::Offset2D(0, 0), viewportExtent));

    const HiZDebugPushData push{
        .frameRoot = frameRootAddress,
        .hizHeapIndex = sampledSlot,
        .samplerHeapIndex = nearestSamplerSlot,
        .maxMip = mips > 0 ? (mips - 1u) : 0u,
        .pad0 = 0,
    };
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.draw(3u, 1u, 0u, 0u);
}
