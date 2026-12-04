#include "vk_nrd.hpp"

#include "../static_headers/logger.hpp"
#include "util/debug.hpp"
#include "util/vk_tracy.hpp"

#include <NRD.h>

#include <algorithm>
#include <cstring>
#include <format>
#include <stdexcept>

namespace
{
    constexpr nrd::Identifier kRelaxIdentifier = 0;
    constexpr vk::ImageSubresourceRange kColorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};

    [[nodiscard]] constexpr uint32_t divideUp(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }

    [[nodiscard]] constexpr uint32_t alignUp(uint32_t value, uint32_t alignment) noexcept
    {
        return ((value + alignment - 1u) / alignment) * alignment;
    }

    [[nodiscard]] vk::Format toVkFormat(nrd::Format format)
    {
        switch (format) {
        case nrd::Format::R8_UNORM:
            return vk::Format::eR8Unorm;
        case nrd::Format::R8_SNORM:
            return vk::Format::eR8Snorm;
        case nrd::Format::R8_UINT:
            return vk::Format::eR8Uint;
        case nrd::Format::R8_SINT:
            return vk::Format::eR8Sint;
        case nrd::Format::RG8_UNORM:
            return vk::Format::eR8G8Unorm;
        case nrd::Format::RG8_SNORM:
            return vk::Format::eR8G8Snorm;
        case nrd::Format::RGBA8_UNORM:
            return vk::Format::eR8G8B8A8Unorm;
        case nrd::Format::RGBA8_SNORM:
            return vk::Format::eR8G8B8A8Snorm;
        case nrd::Format::R16_UNORM:
            return vk::Format::eR16Unorm;
        case nrd::Format::R16_SFLOAT:
            return vk::Format::eR16Sfloat;
        case nrd::Format::RG16_UNORM:
            return vk::Format::eR16G16Unorm;
        case nrd::Format::RG16_SFLOAT:
            return vk::Format::eR16G16Sfloat;
        case nrd::Format::RGBA16_UNORM:
            return vk::Format::eR16G16B16A16Unorm;
        case nrd::Format::RGBA16_SNORM:
            return vk::Format::eR16G16B16A16Snorm;
        case nrd::Format::RGBA16_SFLOAT:
            return vk::Format::eR16G16B16A16Sfloat;
        case nrd::Format::R32_UINT:
            return vk::Format::eR32Uint;
        case nrd::Format::R32_SFLOAT:
            return vk::Format::eR32Sfloat;
        case nrd::Format::RG32_SFLOAT:
            return vk::Format::eR32G32Sfloat;
        case nrd::Format::RGBA32_SFLOAT:
            return vk::Format::eR32G32B32A32Sfloat;
        case nrd::Format::R10_G10_B10_A2_UNORM:
            return vk::Format::eA2B10G10R10UnormPack32;
        case nrd::Format::R11_G11_B10_UFLOAT:
            return vk::Format::eB10G11R11UfloatPack32;
        default:
            throw std::runtime_error(std::format("NRD: unsupported format {}", static_cast<uint32_t>(format)));
        }
    }

    [[nodiscard]] nrd::RelaxSettings toNrdRelaxSettings(const NrdDenoiser::Settings& src)
    {
        nrd::RelaxSettings dst{};
        dst.diffuseMaxAccumulatedFrameNum = src.maxAccumulatedFrames;
        dst.specularMaxAccumulatedFrameNum = src.maxAccumulatedFrames;
        dst.diffuseMaxFastAccumulatedFrameNum = src.maxFastAccumulatedFrames;
        dst.specularMaxFastAccumulatedFrameNum = src.maxFastAccumulatedFrames;
        dst.spatialVarianceEstimationHistoryThreshold = 1;
        dst.diffusePrepassBlurRadius = src.diffusePrepassBlurRadius;
        dst.specularPrepassBlurRadius = src.specularPrepassBlurRadius;
        dst.minHitDistanceWeight = src.minHitDistanceWeight;
        dst.diffusePhiLuminance = src.diffusePhiLuminance;
        dst.specularPhiLuminance = src.specularPhiLuminance;
        dst.atrousIterationNum = src.atrousIterations;
        dst.depthThreshold = src.depthThreshold;
        dst.lobeAngleFraction = src.lobeAngleFraction;
        dst.roughnessFraction = src.roughnessFraction;
        dst.enableAntiFirefly = src.isAntiFireflyEnabled;
        return dst;
    }
} // namespace

NrdDenoiser::NrdDenoiser(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager) :
    device(device), allocator(allocator), descriptorManager(descriptorManager)
{
    nearestClampSampler = vk::raii::Sampler(device.vkdevice, vk::SamplerCreateInfo{
                                                                 .magFilter = vk::Filter::eNearest,
                                                                 .minFilter = vk::Filter::eNearest,
                                                                 .mipmapMode = vk::SamplerMipmapMode::eNearest,
                                                                 .addressModeU = vk::SamplerAddressMode::eClampToEdge,
                                                                 .addressModeV = vk::SamplerAddressMode::eClampToEdge,
                                                                 .addressModeW = vk::SamplerAddressMode::eClampToEdge,
                                                                 .maxLod = 0.0f,
                                                             });
    linearClampSampler = vk::raii::Sampler(device.vkdevice, vk::SamplerCreateInfo{
                                                                .magFilter = vk::Filter::eLinear,
                                                                .minFilter = vk::Filter::eLinear,
                                                                .mipmapMode = vk::SamplerMipmapMode::eNearest,
                                                                .addressModeU = vk::SamplerAddressMode::eClampToEdge,
                                                                .addressModeV = vk::SamplerAddressMode::eClampToEdge,
                                                                .addressModeW = vk::SamplerAddressMode::eClampToEdge,
                                                                .maxLod = 0.0f,
                                                            });
}

NrdDenoiser::~NrdDenoiser()
{
    // DescriptorManager may already be torn down at renderer destruction; free GPU images directly without touching heap
    if (instance != nullptr) {
        nrd::DestroyInstance(*instance);
        instance = nullptr;
    }
    pipelines.clear();
    pipelineLayout = nullptr;
    resourcesSetLayout = nullptr;
    cbSamplersSetLayout = nullptr;
    cbSamplersSet = nullptr;
    for (auto& frameSets : dispatchSets) {
        frameSets.clear();
    }
    descriptorPool = nullptr;
    destroyHostBuffer(allocator.allocator, constantBuffer, "NrdConstantBuffer");
    for (Texture& tex : poolTextures) {
        destroyTexture(tex, false);
    }
    poolTextures.clear();
    destroyTexture(viewZ, false);
    destroyTexture(normalRoughness, false);
    destroyTexture(motion, false);
    destroyTexture(diffRadianceHitDist, false);
    destroyTexture(specRadianceHitDist, false);
    destroyTexture(outDiffRadianceHitDist, false);
    destroyTexture(outSpecRadianceHitDist, false);
}

void NrdDenoiser::destroyTexture(Texture& texture, bool freeHeapSlots)
{
    if (freeHeapSlots) {
        if (texture.storageIndex != kNoneIndex) {
            descriptorManager.freeImageDescriptor(texture.storageIndex);
        }
        if (texture.sampledIndex != kNoneIndex) {
            descriptorManager.freeImageDescriptor(texture.sampledIndex);
        }
    }
    texture.storageIndex = kNoneIndex;
    texture.sampledIndex = kNoneIndex;
    texture.view = nullptr;
    destroyVmaImage(allocator.allocator, texture.image, texture.memory);
}

void NrdDenoiser::release()
{
    if (instance != nullptr) {
        nrd::DestroyInstance(*instance);
        instance = nullptr;
    }
    pipelines.clear();
    pipelineLayout = nullptr;
    resourcesSetLayout = nullptr;
    cbSamplersSetLayout = nullptr;
    cbSamplersSet = nullptr;
    for (auto& frameSets : dispatchSets) {
        frameSets.clear();
    }
    descriptorPool = nullptr;
    destroyHostBuffer(allocator.allocator, constantBuffer, "NrdConstantBuffer");
    for (Texture& tex : poolTextures) {
        destroyTexture(tex, false);
    }
    poolTextures.clear();
    destroyTexture(viewZ, true);
    destroyTexture(normalRoughness, true);
    destroyTexture(motion, true);
    destroyTexture(diffRadianceHitDist, true);
    destroyTexture(specRadianceHitDist, true);
    destroyTexture(outDiffRadianceHitDist, true);
    destroyTexture(outSpecRadianceHitDist, true);
    extent = {};
    isPendingInit = false;
    prevJitterPixels = {};
    hasHistory = false;
}

void NrdDenoiser::recreate(vk::Extent2D renderExtent)
{
    ZoneScopedN("NrdDenoiser::recreate");
    release();
    extent = renderExtent;

    const nrd::LibraryDesc* libDesc = nrd::GetLibraryDesc();
    if (libDesc->normalEncoding != nrd::NormalEncoding::RGBA16_SNORM ||
        libDesc->roughnessEncoding != nrd::RoughnessEncoding::LINEAR) {
        throw std::runtime_error("NRD built with unexpected normal/roughness encoding");
    }

    const nrd::DenoiserDesc denoiserDesc{.identifier = kRelaxIdentifier,
                                         .denoiser = nrd::Denoiser::RELAX_DIFFUSE_SPECULAR};
    nrd::InstanceCreationDesc createDesc{};
    createDesc.denoisers = &denoiserDesc;
    createDesc.denoisersNum = 1;
    if (nrd::CreateInstance(createDesc, instance) != nrd::Result::SUCCESS || instance == nullptr) {
        throw std::runtime_error("nrd::CreateInstance(RELAX_DIFFUSE_SPECULAR) failed");
    }

    createIoTextures();
    createPoolTextures();
    createPipelinesAndDescriptors();
    isPendingInit = true;
    hasHistory = false;
    logInfo(std::format("NRD RELAX initialized at {}x{}", extent.width, extent.height), "NrdDenoiser");
}

void NrdDenoiser::createIoTextures()
{
    const auto makeIo = [&](Texture& dst, vk::Format format, const char* debugName, bool registerStorage,
                            bool registerSampled) {
        allocator.createImage2D(extent.width, extent.height, 1, vk::SampleCountFlagBits::e1, format,
                                vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, dst.image,
                                dst.memory, debugName);
        setDebugName(device.vkdevice, dst.image, debugName);
        const vk::ImageViewCreateInfo viewInfo{
            .image = *dst.image,
            .viewType = vk::ImageViewType::e2D,
            .format = format,
            .subresourceRange = kColorRange,
        };
        dst.view = vk::raii::ImageView(device.vkdevice, viewInfo);
        setDebugName(device.vkdevice, dst.view, std::format("{}View", debugName));
        if (registerStorage) {
            dst.storageIndex = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eStorageImage,
                                                                      vk::ImageLayout::eGeneral);
        }
        if (registerSampled) {
            dst.sampledIndex = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eSampledImage,
                                                                      vk::ImageLayout::eGeneral);
        }
    };

    makeIo(viewZ, vk::Format::eR32Sfloat, "NrdViewZ", true, false);
    makeIo(normalRoughness, vk::Format::eR16G16B16A16Sfloat, "NrdNormalRoughness", true, false);
    makeIo(motion, vk::Format::eR16G16B16A16Sfloat, "NrdMotion", true, false);
    makeIo(diffRadianceHitDist, vk::Format::eR16G16B16A16Sfloat, "NrdInDiffRadianceHitDist", true, false);
    makeIo(specRadianceHitDist, vk::Format::eR16G16B16A16Sfloat, "NrdInSpecRadianceHitDist", true, false);
    makeIo(outDiffRadianceHitDist, vk::Format::eR16G16B16A16Sfloat, "NrdOutDiffRadianceHitDist", false, true);
    makeIo(outSpecRadianceHitDist, vk::Format::eR16G16B16A16Sfloat, "NrdOutSpecRadianceHitDist", false, true);
}

void NrdDenoiser::createPoolTextures()
{
    const nrd::InstanceDesc* instanceDesc = nrd::GetInstanceDesc(*instance);
    const uint32_t totalPool = instanceDesc->permanentPoolSize + instanceDesc->transientPoolSize;
    poolTextures.resize(totalPool);
    for (uint32_t i = 0; i < totalPool; ++i) {
        const nrd::TextureDesc& desc = i < instanceDesc->permanentPoolSize
            ? instanceDesc->permanentPool[i]
            : instanceDesc->transientPool[i - instanceDesc->permanentPoolSize];
        const vk::Format format = toVkFormat(desc.format);
        const uint32_t w = divideUp(extent.width, desc.downsampleFactor);
        const uint32_t h = divideUp(extent.height, desc.downsampleFactor);
        const std::string debugName = i < instanceDesc->permanentPoolSize
            ? std::format("NrdPerm_{}", i)
            : std::format("NrdTrans_{}", i - instanceDesc->permanentPoolSize);
        allocator.createImage2D(w, h, 1, vk::SampleCountFlagBits::e1, format,
                                vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled,
                                poolTextures[i].image, poolTextures[i].memory, debugName);
        setDebugName(device.vkdevice, poolTextures[i].image, debugName);
        poolTextures[i].view = vk::raii::ImageView(
            device.vkdevice, vk::ImageViewCreateInfo{.image = *poolTextures[i].image,
                                                     .viewType = vk::ImageViewType::e2D,
                                                     .format = format,
                                                     .subresourceRange = kColorRange});
        setDebugName(device.vkdevice, poolTextures[i].view, std::format("{}View", debugName));
    }
}

void NrdDenoiser::createPipelinesAndDescriptors()
{
    const nrd::LibraryDesc* libDesc = nrd::GetLibraryDesc();
    const nrd::InstanceDesc* instanceDesc = nrd::GetInstanceDesc(*instance);

    const uint32_t texBase = libDesc->spirvBindingOffsets.textureOffset + instanceDesc->resourcesBaseRegisterIndex;
    const uint32_t storeBase =
        libDesc->spirvBindingOffsets.storageTextureAndBufferOffset + instanceDesc->resourcesBaseRegisterIndex;
    const uint32_t maxTextures = instanceDesc->descriptorPoolDesc.perSetTexturesMaxNum;
    const uint32_t maxStorages = instanceDesc->descriptorPoolDesc.perSetStorageTexturesMaxNum;

    // Set layout for resourcesSpaceIndex: individual t0..tN-1 (SAMPLED_IMAGE) and u0..uM-1 (STORAGE_IMAGE)
    std::vector<vk::DescriptorSetLayoutBinding> resourceBindings;
    std::vector<vk::DescriptorBindingFlags> resourceFlags;
    resourceBindings.reserve(maxTextures + maxStorages);
    resourceFlags.reserve(maxTextures + maxStorages);
    for (uint32_t i = 0; i < maxTextures; ++i) {
        resourceBindings.push_back(vk::DescriptorSetLayoutBinding{
            .binding = texBase + i,
            .descriptorType = vk::DescriptorType::eSampledImage,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
        });
        resourceFlags.push_back(vk::DescriptorBindingFlagBits::ePartiallyBound);
    }
    for (uint32_t i = 0; i < maxStorages; ++i) {
        resourceBindings.push_back(vk::DescriptorSetLayoutBinding{
            .binding = storeBase + i,
            .descriptorType = vk::DescriptorType::eStorageImage,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
        });
        resourceFlags.push_back(vk::DescriptorBindingFlagBits::ePartiallyBound);
    }
    const vk::DescriptorSetLayoutBindingFlagsCreateInfo bindingFlagsInfo{
        .bindingCount = static_cast<uint32_t>(resourceFlags.size()),
        .pBindingFlags = resourceFlags.data(),
    };
    resourcesSetLayout = vk::raii::DescriptorSetLayout(
        device.vkdevice, vk::DescriptorSetLayoutCreateInfo{
                             .pNext = &bindingFlagsInfo,
                             .bindingCount = static_cast<uint32_t>(resourceBindings.size()),
                             .pBindings = resourceBindings.data(),
                         });
    setDebugName(device.vkdevice, resourcesSetLayout, "NrdResourcesSetLayout");

    // Set layout for constantBufferAndSamplersSpaceIndex: immutable samplers + 1 dynamic UBO
    const uint32_t samplerBase =
        libDesc->spirvBindingOffsets.samplerOffset + instanceDesc->samplersBaseRegisterIndex;
    const uint32_t cbBinding =
        libDesc->spirvBindingOffsets.constantBufferOffset + instanceDesc->constantBufferRegisterIndex;
    std::vector<vk::Sampler> immutableSamplers(instanceDesc->samplersNum);
    std::vector<vk::DescriptorSetLayoutBinding> cbSamplersBindings;
    cbSamplersBindings.reserve(instanceDesc->samplersNum + 1);
    for (uint32_t i = 0; i < instanceDesc->samplersNum; ++i) {
        immutableSamplers[i] =
            instanceDesc->samplers[i] == nrd::Sampler::NEAREST_CLAMP ? *nearestClampSampler : *linearClampSampler;
        cbSamplersBindings.push_back(vk::DescriptorSetLayoutBinding{
            .binding = samplerBase + i,
            .descriptorType = vk::DescriptorType::eSampler,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
            .pImmutableSamplers = &immutableSamplers[i],
        });
    }
    cbSamplersBindings.push_back(vk::DescriptorSetLayoutBinding{
        .binding = cbBinding,
        .descriptorType = vk::DescriptorType::eUniformBufferDynamic,
        .descriptorCount = 1,
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
    });
    cbSamplersSetLayout = vk::raii::DescriptorSetLayout(
        device.vkdevice, vk::DescriptorSetLayoutCreateInfo{
                             .bindingCount = static_cast<uint32_t>(cbSamplersBindings.size()),
                             .pBindings = cbSamplersBindings.data(),
                         });
    setDebugName(device.vkdevice, cbSamplersSetLayout, "NrdCbSamplersSetLayout");

    std::array<vk::DescriptorSetLayout, 2> orderedSetLayouts{};
    orderedSetLayouts[instanceDesc->resourcesSpaceIndex] = *resourcesSetLayout;
    orderedSetLayouts[instanceDesc->constantBufferAndSamplersSpaceIndex] = *cbSamplersSetLayout;
    pipelineLayout = vk::raii::PipelineLayout(
        device.vkdevice, vk::PipelineLayoutCreateInfo{
                             .setLayoutCount = static_cast<uint32_t>(orderedSetLayouts.size()),
                             .pSetLayouts = orderedSetLayouts.data(),
                         });

    // Compile one Vulkan compute pipeline per NRD SPIR-V permutation
    pipelines.reserve(instanceDesc->pipelinesNum);
    for (uint32_t i = 0; i < instanceDesc->pipelinesNum; ++i) {
        const nrd::PipelineDesc& nrdPipe = instanceDesc->pipelines[i];
        const vk::raii::ShaderModule module(
            device.vkdevice, vk::ShaderModuleCreateInfo{
                                 .codeSize = static_cast<size_t>(nrdPipe.computeShaderSPIRV.size),
                                 .pCode = static_cast<const uint32_t*>(nrdPipe.computeShaderSPIRV.bytecode),
                             });
        vk::raii::Pipeline pipe(
            device.vkdevice, nullptr,
            vk::ComputePipelineCreateInfo{
                .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                          .module = *module,
                          .pName = instanceDesc->shaderEntryPoint},
                .layout = *pipelineLayout,
            });
        setDebugName(device.vkdevice, pipe, std::format("NrdPipe_{}", i));
        pipelines.push_back(std::move(pipe));
    }

    // Constant buffer + descriptor pool for MAX_FRAMES_IN_FLIGHT frames
    const uint32_t minUboAlign = static_cast<uint32_t>(
        device.capabilities.properties2.properties.limits.minUniformBufferOffsetAlignment);
    cbSlotStride = alignUp(instanceDesc->constantBufferMaxDataSize, std::max(minUboAlign, 256u));
    setsPerFrame = std::max(instanceDesc->descriptorPoolDesc.setsMaxNum, 1u);
    const vk::DeviceSize totalCbBytes =
        static_cast<vk::DeviceSize>(cbSlotStride) * setsPerFrame * MAX_FRAMES_IN_FLIGHT;
    constantBuffer = createHostBuffer(totalCbBytes, allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                                      "NrdConstantBuffer", nullptr, vk::BufferUsageFlagBits2::eUniformBuffer);

    const uint32_t totalResourceSets = setsPerFrame * MAX_FRAMES_IN_FLIGHT;
    const std::array<vk::DescriptorPoolSize, 4> poolSizes = {{
        {.type = vk::DescriptorType::eSampledImage, .descriptorCount = totalResourceSets * std::max(maxTextures, 1u)},
        {.type = vk::DescriptorType::eStorageImage, .descriptorCount = totalResourceSets * std::max(maxStorages, 1u)},
        {.type = vk::DescriptorType::eSampler, .descriptorCount = std::max(instanceDesc->samplersNum, 1u)},
        {.type = vk::DescriptorType::eUniformBufferDynamic, .descriptorCount = 1u},
    }};
    descriptorPool = vk::raii::DescriptorPool(
        device.vkdevice,
        vk::DescriptorPoolCreateInfo{
            .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
            .maxSets = totalResourceSets + 1u,
            .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
            .pPoolSizes = poolSizes.data(),
        });

    const std::vector<vk::DescriptorSetLayout> resLayouts(totalResourceSets, *resourcesSetLayout);
    std::vector<vk::raii::DescriptorSet> allocResSets = device.vkdevice.allocateDescriptorSets(
        vk::DescriptorSetAllocateInfo{.descriptorPool = *descriptorPool,
                                      .descriptorSetCount = totalResourceSets,
                                      .pSetLayouts = resLayouts.data()});
    for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
        dispatchSets[f].clear();
        dispatchSets[f].reserve(setsPerFrame);
        for (uint32_t s = 0; s < setsPerFrame; ++s) {
            dispatchSets[f].push_back(std::move(allocResSets[f * setsPerFrame + s]));
        }
    }

    const vk::DescriptorSetLayout cbLayoutHandle = *cbSamplersSetLayout;
    cbSamplersSet = std::move(device.vkdevice.allocateDescriptorSets(
        vk::DescriptorSetAllocateInfo{.descriptorPool = *descriptorPool,
                                      .descriptorSetCount = 1u,
                                      .pSetLayouts = &cbLayoutHandle})[0]);
    const vk::DescriptorBufferInfo cbInfo{
        .buffer = *constantBuffer.buffer,
        .offset = 0,
        .range = instanceDesc->constantBufferMaxDataSize,
    };
    device.vkdevice.updateDescriptorSets(
        vk::WriteDescriptorSet{
            .dstSet = *cbSamplersSet,
            .dstBinding = cbBinding,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eUniformBufferDynamic,
            .pBufferInfo = &cbInfo,
        },
        {});
}

void NrdDenoiser::recordPendingInit(vk::raii::CommandBuffer& cmd)
{
    if (!isPendingInit || instance == nullptr) {
        return;
    }
    std::vector<vk::ImageMemoryBarrier2> barriers;
    barriers.reserve(7 + poolTextures.size());
    const auto pushBarrier = [&](vk::Image image) {
        barriers.push_back(vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eNone,
            .srcAccessMask = vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead | vk::AccessFlagBits2::eShaderStorageRead |
                vk::AccessFlagBits2::eShaderStorageWrite,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresourceRange = kColorRange,
        });
    };
    pushBarrier(*viewZ.image);
    pushBarrier(*normalRoughness.image);
    pushBarrier(*motion.image);
    pushBarrier(*diffRadianceHitDist.image);
    pushBarrier(*specRadianceHitDist.image);
    pushBarrier(*outDiffRadianceHitDist.image);
    pushBarrier(*outSpecRadianceHitDist.image);
    for (const Texture& pool : poolTextures) {
        pushBarrier(*pool.image);
    }
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
        .pImageMemoryBarriers = barriers.data(),
    });
    isPendingInit = false;
}

void NrdDenoiser::evaluate(const vk::raii::CommandBuffer& sdkCmd, const Frame& frame)
{
    if (instance == nullptr) {
        return;
    }

    // NRD RELAX expects D3D-style projection (positive proj[1][1]); un-flip Vulkan clip-Y from Camera
    glm::mat4 nrdProj = frame.proj;
    nrdProj[1][1] = -nrdProj[1][1];
    const bool isHistoryReset = frame.isReset || !hasHistory;
    const glm::mat4 effectivePrevView = isHistoryReset ? frame.view : prevView;
    const glm::mat4 effectivePrevProj = isHistoryReset ? nrdProj : prevProj;
    prevView = frame.view;
    prevProj = nrdProj;
    hasHistory = true;

    nrd::CommonSettings common{};
    std::memcpy(common.viewToClipMatrix, &nrdProj, sizeof(nrdProj));
    std::memcpy(common.viewToClipMatrixPrev, &effectivePrevProj, sizeof(effectivePrevProj));
    std::memcpy(common.worldToViewMatrix, &frame.view, sizeof(frame.view));
    std::memcpy(common.worldToViewMatrixPrev, &effectivePrevView, sizeof(effectivePrevView));
    common.motionVectorScale[0] = 1.0f;
    common.motionVectorScale[1] = 1.0f;
    common.motionVectorScale[2] = 1.0f;
    const glm::vec2 curJitter = glm::clamp(frame.jitterPixels, glm::vec2(-0.5f), glm::vec2(0.5f));
    common.cameraJitter[0] = curJitter.x;
    common.cameraJitter[1] = curJitter.y;
    common.cameraJitterPrev[0] = isHistoryReset ? curJitter.x : prevJitterPixels.x;
    common.cameraJitterPrev[1] = isHistoryReset ? curJitter.y : prevJitterPixels.y;
    prevJitterPixels = curJitter;
    common.resourceSize[0] = static_cast<uint16_t>(extent.width);
    common.resourceSize[1] = static_cast<uint16_t>(extent.height);
    common.resourceSizePrev[0] = common.resourceSize[0];
    common.resourceSizePrev[1] = common.resourceSize[1];
    common.rectSize[0] = common.resourceSize[0];
    common.rectSize[1] = common.resourceSize[1];
    common.rectSizePrev[0] = common.resourceSize[0];
    common.rectSizePrev[1] = common.resourceSize[1];
    common.viewZScale = 1.0f;
    common.timeDeltaBetweenFrames = frame.frameDeltaMs;
    common.denoisingRange = frame.farZ;
    common.disocclusionThreshold = 0.01f;
    common.frameIndex = frame.frameNumber;
    common.accumulationMode =
        isHistoryReset ? nrd::AccumulationMode::CLEAR_AND_RESTART : nrd::AccumulationMode::CONTINUE;
    nrd::SetCommonSettings(*instance, common);

    const nrd::RelaxSettings relaxSettings = toNrdRelaxSettings(settings);
    nrd::SetDenoiserSettings(*instance, kRelaxIdentifier, &relaxSettings);

    const nrd::DispatchDesc* dispatches = nullptr;
    uint32_t dispatchCount = 0;
    nrd::GetComputeDispatches(*instance, &kRelaxIdentifier, 1, dispatches, dispatchCount);

    const nrd::LibraryDesc* libDesc = nrd::GetLibraryDesc();
    const nrd::InstanceDesc* instanceDesc = nrd::GetInstanceDesc(*instance);
    const uint32_t texBase = libDesc->spirvBindingOffsets.textureOffset + instanceDesc->resourcesBaseRegisterIndex;
    const uint32_t storeBase =
        libDesc->spirvBindingOffsets.storageTextureAndBufferOffset + instanceDesc->resourcesBaseRegisterIndex;

    const auto viewFor = [&](const nrd::ResourceDesc& res) -> vk::ImageView {
        switch (res.type) {
        case nrd::ResourceType::IN_VIEWZ:
            return *viewZ.view;
        case nrd::ResourceType::IN_NORMAL_ROUGHNESS:
            return *normalRoughness.view;
        case nrd::ResourceType::IN_MV:
            return *motion.view;
        case nrd::ResourceType::IN_DIFF_RADIANCE_HITDIST:
            return *diffRadianceHitDist.view;
        case nrd::ResourceType::IN_SPEC_RADIANCE_HITDIST:
            return *specRadianceHitDist.view;
        case nrd::ResourceType::OUT_DIFF_RADIANCE_HITDIST:
            return *outDiffRadianceHitDist.view;
        case nrd::ResourceType::OUT_SPEC_RADIANCE_HITDIST:
            return *outSpecRadianceHitDist.view;
        case nrd::ResourceType::PERMANENT_POOL:
            return *poolTextures[res.indexInPool].view;
        case nrd::ResourceType::TRANSIENT_POOL:
            return *poolTextures[instanceDesc->permanentPoolSize + res.indexInPool].view;
        default:
            throw std::runtime_error(
                std::format("NRD: unmapped resource type {}", static_cast<uint32_t>(res.type)));
        }
    };

    const uint32_t frameSlot = frame.frameSlot % MAX_FRAMES_IN_FLIGHT;
    uint32_t activeCbOffset = frameSlot * setsPerFrame * cbSlotStride;
    std::vector<vk::DescriptorImageInfo> imageInfos;
    std::vector<vk::WriteDescriptorSet> writes;

    for (uint32_t d = 0; d < dispatchCount; ++d) {
        const nrd::DispatchDesc& dispatch = dispatches[d];
        const nrd::PipelineDesc& pipeDesc = instanceDesc->pipelines[dispatch.pipelineIndex];
        if (d > 0) {
            const vk::MemoryBarrier2 betweenBarrier{
                .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead | vk::AccessFlagBits2::eShaderStorageRead |
                    vk::AccessFlagBits2::eShaderStorageWrite,
            };
            sdkCmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &betweenBarrier});
        }

        if (dispatch.constantBufferDataSize > 0 && !dispatch.constantBufferDataMatchesPreviousDispatch) {
            activeCbOffset = (frameSlot * setsPerFrame + d) * cbSlotStride;
            std::memcpy(static_cast<uint8_t*>(constantBuffer.mapped) + activeCbOffset, dispatch.constantBufferData,
                        dispatch.constantBufferDataSize);
        }

        const vk::DescriptorSet resourceSet = *dispatchSets[frameSlot][d];
        imageInfos.clear();
        writes.clear();
        imageInfos.reserve(dispatch.resourcesNum);
        writes.reserve(dispatch.resourcesNum);
        uint32_t resIdx = 0;
        for (uint32_t r = 0; r < pipeDesc.resourceRangesNum; ++r) {
            const nrd::ResourceRangeDesc& range = pipeDesc.resourceRanges[r];
            const bool isStorage = range.descriptorType == nrd::DescriptorType::STORAGE_TEXTURE;
            const uint32_t baseBinding = isStorage ? storeBase : texBase;
            for (uint32_t slot = 0; slot < range.descriptorsNum; ++slot) {
                const nrd::ResourceDesc& res = dispatch.resources[resIdx++];
                imageInfos.push_back(vk::DescriptorImageInfo{
                    .imageView = viewFor(res),
                    .imageLayout = vk::ImageLayout::eGeneral,
                });
                writes.push_back(vk::WriteDescriptorSet{
                    .dstSet = resourceSet,
                    .dstBinding = baseBinding + slot,
                    .descriptorCount = 1,
                    .descriptorType =
                        isStorage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage,
                    .pImageInfo = &imageInfos.back(),
                });
            }
        }
        if (!writes.empty()) {
            device.vkdevice.updateDescriptorSets(writes, {});
        }

        std::array<vk::DescriptorSet, 2> boundSets{};
        boundSets[instanceDesc->resourcesSpaceIndex] = resourceSet;
        boundSets[instanceDesc->constantBufferAndSamplersSpaceIndex] = *cbSamplersSet;
        sdkCmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipelines[dispatch.pipelineIndex]);
        sdkCmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipelineLayout, 0, boundSets, activeCbOffset);
        sdkCmd.dispatch(dispatch.gridWidth, dispatch.gridHeight, 1);
    }
}
