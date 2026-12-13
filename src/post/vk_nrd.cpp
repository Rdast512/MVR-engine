#include "vk_nrd.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#include <NRD.h>
#include <NRDDescs.h>
#include <NRDSettings.h>

#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <stdexcept>

namespace
{
    constexpr uint32_t kGradientFactor = 3u;
    constexpr float kDefaultDenoisingRange = 500000.0f;
    constexpr nrd::Identifier kDenoiserId = 0u;

    struct NrdPackPushData
    {
        vk::DeviceAddress frameRoot = 0;
        uint32_t inRawDiffHitDistSampled = kNoneIndex;
        uint32_t inRawSpecHitDistSampled = kNoneIndex;
        uint32_t inIndirectDiffSampled = kNoneIndex;
        uint32_t inIndirectSpecSampled = kNoneIndex;
        uint32_t inNoisyColorSampled = kNoneIndex;
        uint32_t outViewZStorage = kNoneIndex;
        uint32_t outMvStorage = kNoneIndex;
        uint32_t outDiffStorage = kNoneIndex;
        uint32_t outSpecStorage = kNoneIndex;
        uint32_t variant = 0;
        float denoisingRange = kDefaultDenoisingRange;
        uint32_t pad0 = 0;
        uint32_t pad1 = 0;
        uint32_t pad2 = 0;
        glm::vec4 hitDistParams{3.0f, 0.1f, 20.0f, -25.0f};
    };
    static_assert(sizeof(NrdPackPushData) == 80);
    static_assert(offsetof(NrdPackPushData, hitDistParams) == 64);

    struct NrdRemodulatePushData
    {
        vk::DeviceAddress frameRoot = 0;
        uint32_t inDiffDenoisedSampled = kNoneIndex;
        uint32_t inSpecDenoisedSampled = kNoneIndex;
        uint32_t outColorStorage = kNoneIndex;
        uint32_t variant = 0;
        float demodExposure = 1.0f;
        uint32_t pad0 = 0;
    };

    struct ConfidencePushData
    {
        vk::DeviceAddress frameRoot = 0;
        uint32_t currLuminanceSampled = kNoneIndex;
        uint32_t prevLuminanceSampled = kNoneIndex;
        uint32_t temporalSamplePosSampled = kNoneIndex;
        uint32_t gradInputSampled = kNoneIndex;
        uint32_t gradOutputStorage = kNoneIndex;
        uint32_t prevDiffConfSampled = kNoneIndex;
        uint32_t prevSpecConfSampled = kNoneIndex;
        uint32_t outDiffConfStorage = kNoneIndex;
        uint32_t outSpecConfStorage = kNoneIndex;
        uint32_t gradWidth = 0;
        uint32_t gradHeight = 0;
        uint32_t passIndex = 0;
        uint32_t historyValid = 0;
        float darknessBias = 0.004f;
        float sensitivity = 3.0f;
        float blendFactor = 0.5f;
    };

    [[nodiscard]] uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }

    [[nodiscard]] uint32_t alignUp(uint32_t value, uint32_t alignment) noexcept
    {
        if (alignment <= 1u) {
            return value;
        }
        return (value + alignment - 1u) & ~(alignment - 1u);
    }

    [[nodiscard]] nrd::Denoiser toNrdDenoiser(NrdVariant variant) noexcept
    {
        switch (variant) {
        case NrdVariant::Reblur:
            return nrd::Denoiser::REBLUR_DIFFUSE_SPECULAR;
        case NrdVariant::Relax:
            return nrd::Denoiser::RELAX_DIFFUSE_SPECULAR;
        case NrdVariant::Reference:
            return nrd::Denoiser::REFERENCE;
        }
        return nrd::Denoiser::REBLUR_DIFFUSE_SPECULAR;
    }

    [[nodiscard]] vk::Format toVkFormat(nrd::Format fmt) noexcept
    {
        switch (fmt) {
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
        case nrd::Format::RG8_UINT:
            return vk::Format::eR8G8Uint;
        case nrd::Format::RG8_SINT:
            return vk::Format::eR8G8Sint;
        case nrd::Format::RGBA8_UNORM:
            return vk::Format::eR8G8B8A8Unorm;
        case nrd::Format::RGBA8_SNORM:
            return vk::Format::eR8G8B8A8Snorm;
        case nrd::Format::RGBA8_UINT:
            return vk::Format::eR8G8B8A8Uint;
        case nrd::Format::RGBA8_SINT:
            return vk::Format::eR8G8B8A8Sint;
        case nrd::Format::RGBA8_SRGB:
            return vk::Format::eR8G8B8A8Srgb;
        case nrd::Format::R16_UNORM:
            return vk::Format::eR16Unorm;
        case nrd::Format::R16_SNORM:
            return vk::Format::eR16Snorm;
        case nrd::Format::R16_UINT:
            return vk::Format::eR16Uint;
        case nrd::Format::R16_SINT:
            return vk::Format::eR16Sint;
        case nrd::Format::R16_SFLOAT:
            return vk::Format::eR16Sfloat;
        case nrd::Format::RG16_UNORM:
            return vk::Format::eR16G16Unorm;
        case nrd::Format::RG16_SNORM:
            return vk::Format::eR16G16Snorm;
        case nrd::Format::RG16_UINT:
            return vk::Format::eR16G16Uint;
        case nrd::Format::RG16_SINT:
            return vk::Format::eR16G16Sint;
        case nrd::Format::RG16_SFLOAT:
            return vk::Format::eR16G16Sfloat;
        case nrd::Format::RGBA16_UNORM:
            return vk::Format::eR16G16B16A16Unorm;
        case nrd::Format::RGBA16_SNORM:
            return vk::Format::eR16G16B16A16Snorm;
        case nrd::Format::RGBA16_UINT:
            return vk::Format::eR16G16B16A16Uint;
        case nrd::Format::RGBA16_SINT:
            return vk::Format::eR16G16B16A16Sint;
        case nrd::Format::RGBA16_SFLOAT:
            return vk::Format::eR16G16B16A16Sfloat;
        case nrd::Format::R32_UINT:
            return vk::Format::eR32Uint;
        case nrd::Format::R32_SINT:
            return vk::Format::eR32Sint;
        case nrd::Format::R32_SFLOAT:
            return vk::Format::eR32Sfloat;
        case nrd::Format::RG32_UINT:
            return vk::Format::eR32G32Uint;
        case nrd::Format::RG32_SINT:
            return vk::Format::eR32G32Sint;
        case nrd::Format::RG32_SFLOAT:
            return vk::Format::eR32G32Sfloat;
        case nrd::Format::RGB32_UINT:
            return vk::Format::eR32G32B32Uint;
        case nrd::Format::RGB32_SINT:
            return vk::Format::eR32G32B32Sint;
        case nrd::Format::RGB32_SFLOAT:
            return vk::Format::eR32G32B32Sfloat;
        case nrd::Format::RGBA32_UINT:
            return vk::Format::eR32G32B32A32Uint;
        case nrd::Format::RGBA32_SINT:
            return vk::Format::eR32G32B32A32Sint;
        case nrd::Format::RGBA32_SFLOAT:
            return vk::Format::eR32G32B32A32Sfloat;
        case nrd::Format::R10_G10_B10_A2_UNORM:
            return vk::Format::eA2B10G10R10UnormPack32;
        case nrd::Format::R10_G10_B10_A2_UINT:
            return vk::Format::eA2B10G10R10UintPack32;
        case nrd::Format::R11_G11_B10_UFLOAT:
            return vk::Format::eB10G11R11UfloatPack32;
        case nrd::Format::R9_G9_B9_E5_UFLOAT:
            return vk::Format::eE5B9G9R9UfloatPack32;
        case nrd::Format::MAX_NUM:
            break;
        }
        return vk::Format::eR16G16B16A16Sfloat;
    }

    // NRD DecomposeProjection uses STYLE_D3D (+Y up); un-flip our Vulkan Y-down projection row 1
    [[nodiscard]] glm::mat4 toNrdProjection(const glm::mat4& vkProj) noexcept
    {
        glm::mat4 p = vkProj;
        p[0][1] = -p[0][1];
        p[1][1] = -p[1][1];
        p[2][1] = -p[2][1];
        p[3][1] = -p[3][1];
        return p;
    }
} // namespace

NrdDenoiser::NrdDenoiser(const Device& deviceIn, const VkAllocator& allocatorIn,
                         DescriptorManager& descriptorManagerIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn)
{
}

NrdDenoiser::~NrdDenoiser() { release(); }

void NrdDenoiser::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("NrdDenoiser::init");
    nrdPackShader = shaderObjects.createComputeShader("nrd_pack.spv", "nrdPackMain", "NrdPack");
    nrdRemodulateShader = shaderObjects.createComputeShader("nrd_remodulate.spv", "nrdRemodulateMain", "NrdRemodulate");
    rtxdiGradientsShader =
        shaderObjects.createComputeShader("rtxdi_confidence.spv", "rtxdiGradientsMain", "RtxdiGradients");
    rtxdiGradientsFilterShader =
        shaderObjects.createComputeShader("rtxdi_confidence.spv", "rtxdiGradientsFilterMain", "RtxdiGradientsFilter");
    rtxdiConfidenceShader =
        shaderObjects.createComputeShader("rtxdi_confidence.spv", "rtxdiConfidenceMain", "RtxdiConfidence");

    const nrd::LibraryDesc* libDesc = nrd::GetLibraryDesc();
    if (libDesc != nullptr) {
        logInfo(
            std::format("NRD v{}.{}.{} ready (normalEncoding={}, roughnessEncoding={}, offsets s/t/b/u={}/{}/{}/{})",
                        libDesc->versionMajor, libDesc->versionMinor, libDesc->versionBuild,
                        static_cast<uint32_t>(libDesc->normalEncoding),
                        static_cast<uint32_t>(libDesc->roughnessEncoding), libDesc->spirvBindingOffsets.samplerOffset,
                        libDesc->spirvBindingOffsets.textureOffset, libDesc->spirvBindingOffsets.constantBufferOffset,
                        libDesc->spirvBindingOffsets.storageTextureAndBufferOffset),
            "NRD");
    }
}

void NrdDenoiser::destroyTexture(TextureResource& tex) noexcept
{
    if (tex.sampledHeapIndex != kNoneIndex) {
        descriptorManager.freeImageDescriptor(tex.sampledHeapIndex);
        tex.sampledHeapIndex = kNoneIndex;
    }
    if (tex.storageHeapIndex != kNoneIndex) {
        descriptorManager.freeImageDescriptor(tex.storageHeapIndex);
        tex.storageHeapIndex = kNoneIndex;
    }
    tex.view = nullptr;
    destroyVmaImage(allocator.allocator, tex.image, tex.memory);
    tex.format = vk::Format::eUndefined;
    tex.extent = vk::Extent2D{0u, 0u};
    tex.layout = vk::ImageLayout::eUndefined;
    tex.lastWasWrite = false;
}

void NrdDenoiser::createTexture(TextureResource& tex, vk::Extent2D texExtent, vk::Format format, bool registerInHeap,
                                std::string_view debugName)
{
    destroyTexture(tex);
    const vk::Extent2D safeExt{std::max(texExtent.width, 1u), std::max(texExtent.height, 1u)};
    allocator.createImage2D(safeExt.width, safeExt.height, 1u, vk::SampleCountFlagBits::e1, format,
                            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, tex.image, tex.memory,
                            std::format("{}Memory", debugName));
    setDebugName(device.vkdevice, tex.image, debugName);

    const vk::ImageViewCreateInfo viewInfo{
        .image = *tex.image,
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                             .baseMipLevel = 0u,
                             .levelCount = 1u,
                             .baseArrayLayer = 0u,
                             .layerCount = 1u},
    };
    tex.view = vk::raii::ImageView(device.vkdevice, viewInfo);
    tex.format = format;
    tex.extent = safeExt;
    tex.layout = vk::ImageLayout::eUndefined;
    tex.lastWasWrite = false;

    if (registerInHeap) {
        tex.sampledHeapIndex = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eSampledImage,
                                                                      vk::ImageLayout::eShaderReadOnlyOptimal);
        tex.storageHeapIndex = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eStorageImage,
                                                                      vk::ImageLayout::eGeneral);
    }
}

void NrdDenoiser::destroyConfidenceTargets() noexcept
{
    for (TextureResource& t : gradPingPong) {
        destroyTexture(t);
    }
    for (TextureResource& t : diffConfidence) {
        destroyTexture(t);
    }
    for (TextureResource& t : specConfidence) {
        destroyTexture(t);
    }
    gradExtent = vk::Extent2D{0u, 0u};
    confidenceEnabled = false;
    confidenceHistoryValid = false;
}

void NrdDenoiser::createConfidenceTargets()
{
    destroyConfidenceTargets();
    gradExtent = vk::Extent2D{divCeil(extent.width, kGradientFactor), divCeil(extent.height, kGradientFactor)};
    for (uint32_t i = 0; i < 2u; ++i) {
        createTexture(gradPingPong[i], gradExtent, vk::Format::eR16G16B16A16Sfloat, true,
                      std::format("RtxdiGrad_{}", i));
        createTexture(diffConfidence[i], extent, vk::Format::eR8Unorm, true, std::format("NrdDiffConf_{}", i));
        createTexture(specConfidence[i], extent, vk::Format::eR8Unorm, true, std::format("NrdSpecConf_{}", i));
    }
    confidenceEnabled = true;
    confidenceHistoryValid = false;
}

void NrdDenoiser::release() noexcept
{
    destroyConfidenceTargets();
    destroyTexture(viewZTex);
    destroyTexture(inMvTex);
    destroyTexture(inDiffTex);
    destroyTexture(inSpecTex);
    destroyTexture(outDiffTex);
    destroyTexture(outSpecTex);
    destroyTexture(denoisedOutput);

    for (TextureResource& t : permanentPool) {
        destroyTexture(t);
    }
    permanentPool.clear();
    for (TextureResource& t : transientPool) {
        destroyTexture(t);
    }
    transientPool.clear();

    pipelines.clear();
    for (auto& pool : frameResourcePools) {
        pool = nullptr;
    }
    for (auto& set : cbSamplersDescSets) {
        set = nullptr;
    }
    cbSamplersDescPool = nullptr;
    cbSamplersSetLayout = nullptr;
    immutableSamplers.clear();
    for (HostBuffer& buf : constantBuffers) {
        destroyHostBuffer(allocator.allocator, buf, nullptr);
    }
    constantBufferSlotCapacity = 0;

    if (instance != nullptr) {
        nrd::DestroyInstance(*instance);
        instance = nullptr;
    }
    extent = vk::Extent2D{0u, 0u};
    useConfidencePrepared = false;
    poolsCleared = false;
}

bool NrdDenoiser::configure(vk::Extent2D renderExtent, NrdVariant variant, bool enableConfidence)
{
    ZoneScopedN("NrdDenoiser::configure");
    if (renderExtent.width == 0u || renderExtent.height == 0u) {
        release();
        return false;
    }

    const bool wantConfidence = enableConfidence && (variant == NrdVariant::Relax);
    if (instance != nullptr && renderExtent == extent && variant == currentVariant) {
        if (wantConfidence && !confidenceEnabled) {
            createConfidenceTargets();
        } else if (!wantConfidence && confidenceEnabled) {
            destroyConfidenceTargets();
        }
        return true;
    }

    release();

    const nrd::LibraryDesc* libDesc = nrd::GetLibraryDesc();
    if (libDesc == nullptr) {
        logError("nrd::GetLibraryDesc() returned nullptr", "NRD");
        return false;
    }

    const nrd::DenoiserDesc denoiserDesc{
        .identifier = kDenoiserId,
        .denoiser = toNrdDenoiser(variant),
    };
    const nrd::InstanceCreationDesc createDesc{
        .allocationCallbacks = {},
        .denoisers = &denoiserDesc,
        .denoisersNum = 1u,
    };
    if (nrd::CreateInstance(createDesc, instance) != nrd::Result::SUCCESS || instance == nullptr) {
        logError("nrd::CreateInstance failed", "NRD");
        return false;
    }

    const nrd::InstanceDesc* instDesc = nrd::GetInstanceDesc(*instance);
    if (instDesc == nullptr) {
        release();
        return false;
    }

    extent = renderExtent;
    currentVariant = variant;

    cbSamplersSpace = instDesc->constantBufferAndSamplersSpaceIndex;
    resourcesSpace = instDesc->resourcesSpaceIndex;
    cbBinding = libDesc->spirvBindingOffsets.constantBufferOffset + instDesc->constantBufferRegisterIndex;
    textureBindingOffset = libDesc->spirvBindingOffsets.textureOffset + instDesc->resourcesBaseRegisterIndex;
    storageBindingOffset =
        libDesc->spirvBindingOffsets.storageTextureAndBufferOffset + instDesc->resourcesBaseRegisterIndex;
    cbMaxDataSize = std::max(instDesc->constantBufferMaxDataSize, 16u);

    const uint32_t minUboAlign =
        static_cast<uint32_t>(device.physicalDevice.getProperties().limits.minUniformBufferOffsetAlignment);
    cbAlignedStride = alignUp(cbMaxDataSize, std::max(minUboAlign, 256u));

    // 1. Immutable samplers + dynamic UBO set layout for constantBufferAndSamplersSpaceIndex
    immutableSamplers.reserve(instDesc->samplersNum);
    std::vector<vk::Sampler> rawSamplers;
    rawSamplers.reserve(instDesc->samplersNum);
    std::vector<vk::DescriptorSetLayoutBinding> cbSamplersBindings;
    cbSamplersBindings.reserve(instDesc->samplersNum + 1u);

    for (uint32_t i = 0; i < instDesc->samplersNum; ++i) {
        const bool isLinear = (instDesc->samplers[i] == nrd::Sampler::LINEAR_CLAMP);
        const vk::Filter filter = isLinear ? vk::Filter::eLinear : vk::Filter::eNearest;
        const vk::SamplerMipmapMode mipMode =
            isLinear ? vk::SamplerMipmapMode::eLinear : vk::SamplerMipmapMode::eNearest;
        const vk::SamplerCreateInfo sampInfo{
            .magFilter = filter,
            .minFilter = filter,
            .mipmapMode = mipMode,
            .addressModeU = vk::SamplerAddressMode::eClampToEdge,
            .addressModeV = vk::SamplerAddressMode::eClampToEdge,
            .addressModeW = vk::SamplerAddressMode::eClampToEdge,
            .maxLod = VK_LOD_CLAMP_NONE,
        };
        immutableSamplers.emplace_back(device.vkdevice, sampInfo);
        rawSamplers.push_back(*immutableSamplers.back());
        cbSamplersBindings.push_back(vk::DescriptorSetLayoutBinding{
            .binding = libDesc->spirvBindingOffsets.samplerOffset + instDesc->samplersBaseRegisterIndex + i,
            .descriptorType = vk::DescriptorType::eSampler,
            .descriptorCount = 1u,
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
            .pImmutableSamplers = &rawSamplers.back(),
        });
    }
    cbSamplersBindings.push_back(vk::DescriptorSetLayoutBinding{
        .binding = cbBinding,
        .descriptorType = vk::DescriptorType::eUniformBufferDynamic,
        .descriptorCount = 1u,
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
    });
    cbSamplersSetLayout =
        vk::raii::DescriptorSetLayout(device.vkdevice,
                                      vk::DescriptorSetLayoutCreateInfo{
                                          .bindingCount = static_cast<uint32_t>(cbSamplersBindings.size()),
                                          .pBindings = cbSamplersBindings.data(),
                                      });

    // 2. Per-frame dynamic constant buffers + static descriptor sets for CB + immutable samplers
    constantBufferSlotCapacity = std::max(instDesc->descriptorPoolDesc.setsMaxNum * 2u, 64u);
    const vk::DeviceSize cbBytes = static_cast<vk::DeviceSize>(cbAlignedStride) * constantBufferSlotCapacity;

    const std::array<vk::DescriptorPoolSize, 2> cbPoolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eUniformBufferDynamic,
                               .descriptorCount = MAX_FRAMES_IN_FLIGHT},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampler,
                               .descriptorCount = std::max(instDesc->samplersNum, 1u) * MAX_FRAMES_IN_FLIGHT},
    };
    cbSamplersDescPool = vk::raii::DescriptorPool(device.vkdevice,
                                                  vk::DescriptorPoolCreateInfo{
                                                      .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                                                      .maxSets = MAX_FRAMES_IN_FLIGHT,
                                                      .poolSizeCount = static_cast<uint32_t>(cbPoolSizes.size()),
                                                      .pPoolSizes = cbPoolSizes.data(),
                                                  });

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        constantBuffers[i] = createHostBuffer(cbBytes, allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                                              std::format("NrdConstants_{}", i), nullptr);
        const vk::DescriptorSetLayout rawLayout = *cbSamplersSetLayout;
        auto sets = vk::raii::DescriptorSets(device.vkdevice,
                                             vk::DescriptorSetAllocateInfo{
                                                 .descriptorPool = *cbSamplersDescPool,
                                                 .descriptorSetCount = 1u,
                                                 .pSetLayouts = &rawLayout,
                                             });
        cbSamplersDescSets[i] = std::move(sets.front());

        const vk::DescriptorBufferInfo bufInfo{
            .buffer = *constantBuffers[i].buffer,
            .offset = 0u,
            .range = cbMaxDataSize,
        };
        const vk::WriteDescriptorSet write{
            .dstSet = *cbSamplersDescSets[i],
            .dstBinding = cbBinding,
            .descriptorCount = 1u,
            .descriptorType = vk::DescriptorType::eUniformBufferDynamic,
            .pBufferInfo = &bufInfo,
        };
        device.vkdevice.updateDescriptorSets(write, nullptr);
    }

    // 3. Per-frame resource descriptor pools (reset once per frame before dispatching NRD passes)
    const uint32_t maxSets = std::max(instDesc->descriptorPoolDesc.setsMaxNum * 2u, 64u);
    const uint32_t maxSampled = std::max(instDesc->descriptorPoolDesc.totalTexturesNum * 2u, 256u);
    const uint32_t maxStorage = std::max(instDesc->descriptorPoolDesc.totalStorageTexturesNum * 2u, 256u);
    const std::array<vk::DescriptorPoolSize, 2> resPoolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampledImage, .descriptorCount = maxSampled},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageImage, .descriptorCount = maxStorage},
    };
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        frameResourcePools[i] =
            vk::raii::DescriptorPool(device.vkdevice,
                                     vk::DescriptorPoolCreateInfo{
                                         .maxSets = maxSets,
                                         .poolSizeCount = static_cast<uint32_t>(resPoolSizes.size()),
                                         .pPoolSizes = resPoolSizes.data(),
                                     });
    }

    // 4. NRD SPIR-V compute pipelines (tight per-pipeline resource set layouts)
    pipelines.reserve(instDesc->pipelinesNum);
    for (uint32_t p = 0; p < instDesc->pipelinesNum; ++p) {
        const nrd::PipelineDesc& pDesc = instDesc->pipelines[p];
        std::vector<vk::DescriptorSetLayoutBinding> bindings;
        uint32_t texIdx = 0u;
        uint32_t uavIdx = 0u;
        for (uint32_t r = 0; r < pDesc.resourceRangesNum; ++r) {
            const nrd::ResourceRangeDesc& range = pDesc.resourceRanges[r];
            for (uint32_t d = 0; d < range.descriptorsNum; ++d) {
                if (range.descriptorType == nrd::DescriptorType::TEXTURE) {
                    bindings.push_back(vk::DescriptorSetLayoutBinding{
                        .binding = textureBindingOffset + texIdx++,
                        .descriptorType = vk::DescriptorType::eSampledImage,
                        .descriptorCount = 1u,
                        .stageFlags = vk::ShaderStageFlagBits::eCompute,
                    });
                } else {
                    bindings.push_back(vk::DescriptorSetLayoutBinding{
                        .binding = storageBindingOffset + uavIdx++,
                        .descriptorType = vk::DescriptorType::eStorageImage,
                        .descriptorCount = 1u,
                        .stageFlags = vk::ShaderStageFlagBits::eCompute,
                    });
                }
            }
        }

        NrdPipeline pipe;
        pipe.resourceSetLayout =
            vk::raii::DescriptorSetLayout(device.vkdevice,
                                          vk::DescriptorSetLayoutCreateInfo{
                                              .bindingCount = static_cast<uint32_t>(bindings.size()),
                                              .pBindings = bindings.data(),
                                          });

        const uint32_t setCount = std::max(cbSamplersSpace, resourcesSpace) + 1u;
        std::vector<vk::DescriptorSetLayout> setLayouts(setCount, *pipe.resourceSetLayout);
        setLayouts[cbSamplersSpace] = *cbSamplersSetLayout;
        setLayouts[resourcesSpace] = *pipe.resourceSetLayout;

        pipe.pipelineLayout = vk::raii::PipelineLayout(device.vkdevice,
                                                       vk::PipelineLayoutCreateInfo{
                                                           .setLayoutCount = static_cast<uint32_t>(setLayouts.size()),
                                                           .pSetLayouts = setLayouts.data(),
                                                       });

        const vk::ShaderModuleCreateInfo moduleInfo{
            .codeSize = static_cast<size_t>(pDesc.computeShaderSPIRV.size),
            .pCode = static_cast<const uint32_t*>(pDesc.computeShaderSPIRV.bytecode),
        };
        const vk::raii::ShaderModule shaderModule(device.vkdevice, moduleInfo);
        const vk::ComputePipelineCreateInfo pipeInfo{
            .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                      .module = *shaderModule,
                      .pName = instDesc->shaderEntryPoint},
            .layout = *pipe.pipelineLayout,
        };
        pipe.pipeline = vk::raii::Pipeline(device.vkdevice, nullptr, pipeInfo);
        pipelines.push_back(std::move(pipe));
    }

    // 5. NRD permanent & transient texture pools
    permanentPool.resize(instDesc->permanentPoolSize);
    for (uint32_t i = 0; i < instDesc->permanentPoolSize; ++i) {
        const nrd::TextureDesc& td = instDesc->permanentPool[i];
        const vk::Extent2D poolExt{divCeil(extent.width, td.downsampleFactor),
                                   divCeil(extent.height, td.downsampleFactor)};
        createTexture(permanentPool[i], poolExt, toVkFormat(td.format), false, std::format("NrdPerm_{}", i));
    }

    transientPool.resize(instDesc->transientPoolSize);
    for (uint32_t i = 0; i < instDesc->transientPoolSize; ++i) {
        const nrd::TextureDesc& td = instDesc->transientPool[i];
        const vk::Extent2D poolExt{divCeil(extent.width, td.downsampleFactor),
                                   divCeil(extent.height, td.downsampleFactor)};
        createTexture(transientPool[i], poolExt, toVkFormat(td.format), false, std::format("NrdTrans_{}", i));
    }

    // 6. Packed guide & denoised I/O targets
    createTexture(viewZTex, extent, vk::Format::eR32Sfloat, true, "NrdViewZ");
    createTexture(inMvTex, extent, vk::Format::eR16G16B16A16Sfloat, true, "NrdInMv");
    createTexture(inDiffTex, extent, vk::Format::eR16G16B16A16Sfloat, true, "NrdInDiff");
    createTexture(inSpecTex, extent, vk::Format::eR16G16B16A16Sfloat, true, "NrdInSpec");
    createTexture(outDiffTex, extent, vk::Format::eR16G16B16A16Sfloat, true, "NrdOutDiff");
    createTexture(outSpecTex, extent, vk::Format::eR16G16B16A16Sfloat, true, "NrdOutSpec");
    createTexture(denoisedOutput, extent, vk::Format::eR16G16B16A16Sfloat, true, "NrdDenoisedOutput");

    if (wantConfidence) {
        createConfidenceTargets();
    }

    logInfo(std::format("Configured {} {}x{} (pipelines={}, permPool={}, transPool={}, confidence={})",
                        nrdVariantName(variant), extent.width, extent.height, pipelines.size(), permanentPool.size(),
                        transientPool.size(), confidenceEnabled),
            "NRD");
    return true;
}

void NrdDenoiser::recordPack(const vk::raii::CommandBuffer& cmd, const NrdEvalInputs& inputs,
                             [[maybe_unused]] VkTracyContext* tracyCtx)
{
    ZoneScopedN("NrdPack");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneNrdPack, *cmd, "GPU_NrdPack", gpuTrace);
#endif

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
    const std::array<TextureResource*, 4> outputs = {&viewZTex, &inMvTex, &inDiffTex, &inSpecTex};

    std::array<vk::ImageMemoryBarrier2, 4> preBarriers{};
    for (size_t i = 0; i < outputs.size(); ++i) {
        preBarriers[i] = vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask =
                outputs[i]->lastWasWrite ? vk::AccessFlagBits2::eShaderStorageWrite : vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *outputs[i]->image,
            .subresourceRange = colorRange,
        };
        outputs[i]->layout = vk::ImageLayout::eGeneral;
        outputs[i]->lastWasWrite = true;
    }
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .imageMemoryBarrierCount = static_cast<uint32_t>(preBarriers.size()),
        .pImageMemoryBarriers = preBarriers.data(),
    });

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *nrdPackShader);

    const nrd::ReblurSettings defaultReblur{};
    const NrdPackPushData push{
        .frameRoot = inputs.frameRootAddress,
        .inRawDiffHitDistSampled = inputs.rawDiffHitDistSampled,
        .inRawSpecHitDistSampled = inputs.rawSpecHitDistSampled,
        .inIndirectDiffSampled = inputs.indirectDiffHitDistSampled,
        .inIndirectSpecSampled = inputs.indirectSpecHitDistSampled,
        .inNoisyColorSampled = inputs.noisyColorSampled,
        .outViewZStorage = viewZTex.storageHeapIndex,
        .outMvStorage = inMvTex.storageHeapIndex,
        .outDiffStorage = inDiffTex.storageHeapIndex,
        .outSpecStorage = inSpecTex.storageHeapIndex,
        .variant = static_cast<uint32_t>(currentVariant),
        .denoisingRange = kDefaultDenoisingRange,
        .hitDistParams = glm::vec4(defaultReblur.hitDistanceParameters.A, defaultReblur.hitDistanceParameters.B,
                                   defaultReblur.hitDistanceParameters.C, 0.0f),
    };
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(extent.width, 8u), divCeil(extent.height, 8u), 1u);
}

void NrdDenoiser::recordConfidence(const vk::raii::CommandBuffer& cmd, const NrdEvalInputs& inputs,
                                   [[maybe_unused]] VkTracyContext* tracyCtx)
{
    if (!confidenceEnabled || inputs.currLuminanceSampled == kNoneIndex ||
        inputs.temporalSamplePosSampled == kNoneIndex) {
        return;
    }

    ZoneScopedN("RtxdiConfidence");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneRtxdiConfidence, *cmd, "GPU_RtxdiConfidence", gpuTrace);
#endif

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
    const auto barrierOne =
        [&](TextureResource& tex, vk::ImageLayout newLayout, vk::AccessFlags2 dstAccess, bool isWrite, bool discardOld)
    {
        const vk::ImageMemoryBarrier2 b{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = tex.lastWasWrite ? vk::AccessFlagBits2::eShaderStorageWrite : vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = dstAccess,
            .oldLayout = discardOld ? vk::ImageLayout::eUndefined : tex.layout,
            .newLayout = newLayout,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *tex.image,
            .subresourceRange = colorRange,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1u, .pImageMemoryBarriers = &b});
        tex.layout = newLayout;
        tex.lastWasWrite = isWrite;
    };

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);

    // 1. 1/3-res temporal luminance gradients -> gradPingPong[0]
    barrierOne(gradPingPong[0], vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite, true, true);
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *rtxdiGradientsShader);
    ConfidencePushData push{
        .frameRoot = inputs.frameRootAddress,
        .currLuminanceSampled = inputs.currLuminanceSampled,
        .prevLuminanceSampled = inputs.prevLuminanceSampled,
        .temporalSamplePosSampled = inputs.temporalSamplePosSampled,
        .gradInputSampled = kNoneIndex,
        .gradOutputStorage = gradPingPong[0].storageHeapIndex,
        .gradWidth = gradExtent.width,
        .gradHeight = gradExtent.height,
        .passIndex = 0u,
        .historyValid = (inputs.historyValid && !inputs.reset) ? 1u : 0u,
        .darknessBias = settings.darknessBias,
        .sensitivity = settings.confidenceSensitivity,
        .blendFactor = settings.confidenceBlendFactor,
    };
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(gradExtent.width, 8u), divCeil(gradExtent.height, 8u), 1u);

    // 2. 4-pass A-trous filter (0 -> 1 -> 0 -> 1 -> 0; final filtered result lands in gradPingPong[0])
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *rtxdiGradientsFilterShader);
    uint32_t readIdx = 0u;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t writeIdx = readIdx ^ 1u;
        barrierOne(gradPingPong[readIdx], vk::ImageLayout::eShaderReadOnlyOptimal,
                   vk::AccessFlagBits2::eShaderSampledRead, false, false);
        barrierOne(gradPingPong[writeIdx], vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite, true,
                   true);
        push.gradInputSampled = gradPingPong[readIdx].sampledHeapIndex;
        push.gradOutputStorage = gradPingPong[writeIdx].storageHeapIndex;
        push.passIndex = pass;
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
        cmd.dispatch(divCeil(gradExtent.width, 8u), divCeil(gradExtent.height, 8u), 1u);
        readIdx = writeIdx;
    }

    // 3. Full-res confidence generation + temporal blend -> diffConfidence[curr] / specConfidence[curr]
    const uint32_t currConf = inputs.frameNumber & 1u;
    const uint32_t prevConf = currConf ^ 1u;
    const bool usePrevConf = confidenceHistoryValid && !inputs.reset &&
        diffConfidence[prevConf].layout == vk::ImageLayout::eShaderReadOnlyOptimal &&
        specConfidence[prevConf].layout == vk::ImageLayout::eShaderReadOnlyOptimal;

    barrierOne(gradPingPong[readIdx], vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderSampledRead,
               false, false);
    barrierOne(diffConfidence[currConf], vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite, true,
               true);
    barrierOne(specConfidence[currConf], vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite, true,
               true);

    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *rtxdiConfidenceShader);
    push.gradInputSampled = gradPingPong[readIdx].sampledHeapIndex;
    push.prevDiffConfSampled = usePrevConf ? diffConfidence[prevConf].sampledHeapIndex : kNoneIndex;
    push.prevSpecConfSampled = usePrevConf ? specConfidence[prevConf].sampledHeapIndex : kNoneIndex;
    push.outDiffConfStorage = diffConfidence[currConf].storageHeapIndex;
    push.outSpecConfStorage = specConfidence[currConf].storageHeapIndex;
    push.historyValid = usePrevConf ? 1u : 0u;
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(extent.width, 8u), divCeil(extent.height, 8u), 1u);

    confidenceHistoryValid = true;
}

void NrdDenoiser::recordRemodulate(const vk::raii::CommandBuffer& cmd, const NrdEvalInputs& inputs,
                                   [[maybe_unused]] VkTracyContext* tracyCtx)
{
    if (!isReady()) {
        return;
    }
    ZoneScopedN("NrdRemodulate");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneNrdRemodulate, *cmd, "GPU_NrdRemodulate", gpuTrace);
#endif

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
    std::array<vk::ImageMemoryBarrier2, 3> preBarriers{};
    uint32_t preCount = 0u;
    const auto addReadBarrier = [&](TextureResource& tex)
    {
        if (tex.layout != vk::ImageLayout::eShaderReadOnlyOptimal || tex.lastWasWrite) {
            preBarriers[preCount++] = vk::ImageMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .srcAccessMask =
                    tex.lastWasWrite ? vk::AccessFlagBits2::eShaderStorageWrite : vk::AccessFlagBits2::eNone,
                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
                .oldLayout = tex.layout,
                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *tex.image,
                .subresourceRange = colorRange,
            };
            tex.layout = vk::ImageLayout::eShaderReadOnlyOptimal;
            tex.lastWasWrite = false;
        }
    };
    addReadBarrier(outDiffTex);
    if (currentVariant != NrdVariant::Reference) {
        addReadBarrier(outSpecTex);
    }
    preBarriers[preCount++] = vk::ImageMemoryBarrier2{
        .srcStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eNone,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .oldLayout = vk::ImageLayout::eUndefined,
        .newLayout = vk::ImageLayout::eGeneral,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = *denoisedOutput.image,
        .subresourceRange = colorRange,
    };
    denoisedOutput.layout = vk::ImageLayout::eGeneral;
    denoisedOutput.lastWasWrite = true;
    cmd.pipelineBarrier2(
        vk::DependencyInfo{.imageMemoryBarrierCount = preCount, .pImageMemoryBarriers = preBarriers.data()});

    // Rebind engine descriptor heaps right after NRD's legacy Vulkan descriptor sets
    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *nrdRemodulateShader);

    const NrdRemodulatePushData push{
        .frameRoot = inputs.frameRootAddress,
        .inDiffDenoisedSampled = outDiffTex.sampledHeapIndex,
        .inSpecDenoisedSampled = outSpecTex.sampledHeapIndex,
        .outColorStorage = denoisedOutput.storageHeapIndex,
        .variant = static_cast<uint32_t>(currentVariant),
        .demodExposure = std::max(inputs.demodExposure, 1e-4f),
        .pad0 = 0u,
    };
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(extent.width, 8u), divCeil(extent.height, 8u), 1u);

    const vk::ImageMemoryBarrier2 outToRead{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
        .oldLayout = vk::ImageLayout::eGeneral,
        .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = *denoisedOutput.image,
        .subresourceRange = colorRange,
    };
    denoisedOutput.layout = vk::ImageLayout::eShaderReadOnlyOptimal;
    denoisedOutput.lastWasWrite = false;
    cmd.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1u, .pImageMemoryBarriers = &outToRead});
}

void NrdDenoiser::recordPrepare(const vk::raii::CommandBuffer& cmd, const NrdEvalInputs& inputs,
                                VkTracyContext* tracyCtx)
{
    if (!isReady()) {
        return;
    }

    // 1. Pack viewZ + exposure-normalized demodulated diffuse/specular
    recordPack(cmd, inputs, tracyCtx);

    // 2. Optional RTXDI 1/3-res gradient confidence (ReLAX + temporal resampling only)
    useConfidencePrepared = confidenceEnabled && (currentVariant == NrdVariant::Relax) &&
        inputs.currLuminanceSampled != kNoneIndex && inputs.temporalSamplePosSampled != kNoneIndex;
    if (useConfidencePrepared) {
        recordConfidence(cmd, inputs, tracyCtx);
    } else {
        confidenceHistoryValid = false;
    }
}

void NrdDenoiser::recordDispatchIsolated(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot,
                                         const NrdEvalInputs& inputs, [[maybe_unused]] VkTracyContext* tracyCtx)
{
    if (!isReady()) {
        return;
    }

    // 3. Configure NRD CommonSettings + per-variant denoiser settings
    const glm::mat4 nrdProj = toNrdProjection(inputs.proj);
    const glm::mat4 nrdPrevProj = toNrdProjection(inputs.reset ? inputs.proj : inputs.prevProj);
    const glm::mat4 prevView = inputs.reset ? inputs.view : inputs.prevView;

    nrd::CommonSettings common{};
    std::memcpy(common.viewToClipMatrix, glm::value_ptr(nrdProj), sizeof(common.viewToClipMatrix));
    std::memcpy(common.viewToClipMatrixPrev, glm::value_ptr(nrdPrevProj), sizeof(common.viewToClipMatrixPrev));
    std::memcpy(common.worldToViewMatrix, glm::value_ptr(inputs.view), sizeof(common.worldToViewMatrix));
    std::memcpy(common.worldToViewMatrixPrev, glm::value_ptr(prevView), sizeof(common.worldToViewMatrixPrev));
    // GBuffer::motion stores (prevPx - currPx, prevViewDepth - viewDepth); scale XY to UV delta
    common.motionVectorScale[0] = 1.0f / static_cast<float>(extent.width);
    common.motionVectorScale[1] = 1.0f / static_cast<float>(extent.height);
    common.motionVectorScale[2] = 1.0f;
    common.cameraJitter[0] = inputs.jitter.x;
    common.cameraJitter[1] = inputs.jitter.y;
    common.cameraJitterPrev[0] = inputs.reset ? inputs.jitter.x : inputs.prevJitter.x;
    common.cameraJitterPrev[1] = inputs.reset ? inputs.jitter.y : inputs.prevJitter.y;
    common.resourceSize[0] = static_cast<uint16_t>(extent.width);
    common.resourceSize[1] = static_cast<uint16_t>(extent.height);
    common.resourceSizePrev[0] = static_cast<uint16_t>(extent.width);
    common.resourceSizePrev[1] = static_cast<uint16_t>(extent.height);
    common.rectSize[0] = static_cast<uint16_t>(extent.width);
    common.rectSize[1] = static_cast<uint16_t>(extent.height);
    common.rectSizePrev[0] = static_cast<uint16_t>(extent.width);
    common.rectSizePrev[1] = static_cast<uint16_t>(extent.height);
    common.viewZScale = 1.0f;
    common.denoisingRange = kDefaultDenoisingRange;
    common.frameIndex = inputs.frameNumber;
    // CLEAR_AND_RESTART only on the first frame after configure(); subsequent resets use fast RESTART
    common.accumulationMode = !poolsCleared
        ? nrd::AccumulationMode::CLEAR_AND_RESTART
        : (inputs.reset ? nrd::AccumulationMode::RESTART : nrd::AccumulationMode::CONTINUE);
    common.isMotionVectorInWorldSpace = false;
    common.isHistoryConfidenceAvailable = useConfidencePrepared;
    nrd::SetCommonSettings(*instance, common);

    if (currentVariant == NrdVariant::Reblur) {
        nrd::ReblurSettings s{};
        s.maxAccumulatedFrameNum = std::min(settings.maxAccumulatedFrames, nrd::REBLUR_MAX_HISTORY_FRAME_NUM);
        s.maxFastAccumulatedFrameNum = std::min(settings.maxFastAccumulatedFrames, s.maxAccumulatedFrameNum);
        s.enableAntiFirefly = settings.enableAntiFirefly;
        nrd::SetDenoiserSettings(*instance, kDenoiserId, &s);
    } else if (currentVariant == NrdVariant::Relax) {
        nrd::RelaxSettings s{};
        s.diffuseMaxAccumulatedFrameNum = std::min(settings.maxAccumulatedFrames, nrd::RELAX_MAX_HISTORY_FRAME_NUM);
        s.specularMaxAccumulatedFrameNum = std::min(settings.maxAccumulatedFrames, nrd::RELAX_MAX_HISTORY_FRAME_NUM);
        s.diffuseMaxFastAccumulatedFrameNum =
            std::min(settings.maxFastAccumulatedFrames, s.diffuseMaxAccumulatedFrameNum);
        s.specularMaxFastAccumulatedFrameNum =
            std::min(settings.maxFastAccumulatedFrames, s.specularMaxAccumulatedFrameNum);
        s.enableAntiFirefly = settings.enableAntiFirefly;
        nrd::SetDenoiserSettings(*instance, kDenoiserId, &s);
    } else {
        nrd::ReferenceSettings s{};
        nrd::SetDenoiserSettings(*instance, kDenoiserId, &s);
    }

    const nrd::DispatchDesc* dispatches = nullptr;
    uint32_t dispatchCount = 0u;
    if (nrd::GetComputeDispatches(*instance, &kDenoiserId, 1u, dispatches, dispatchCount) != nrd::Result::SUCCESS) {
        logError("nrd::GetComputeDispatches failed", "NRD");
        return;
    }

    // 4. Execute NRD compute dispatches with exact per-resource layout/access tracking
    {
        ZoneScopedN("NrdDenoise");
#ifdef TRACY_ENABLE
        const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
        TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
        TracyVkNamedZone(gpuCtx, gpuZoneNrdDenoise, *cmd, "GPU_NrdDenoise", gpuTrace);
#endif

        frameResourcePools[frameSlot].reset();
        const uint32_t currConf = inputs.frameNumber & 1u;
        const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};

        struct ResolvedResource
        {
            vk::Image image = nullptr;
            vk::ImageView view = nullptr;
            TextureResource* tracked = nullptr; // nullptr for external read-only guides (always eShaderReadOnlyOptimal)
        };

        const auto resolveResource = [&](const nrd::ResourceDesc& rd) -> ResolvedResource
        {
            switch (rd.type) {
            case nrd::ResourceType::IN_MV:
                return {.image = *inMvTex.image, .view = *inMvTex.view, .tracked = &inMvTex};
            case nrd::ResourceType::IN_NORMAL_ROUGHNESS:
                return {.image = inputs.normalRoughnessImage, .view = inputs.normalRoughnessView, .tracked = nullptr};
            case nrd::ResourceType::IN_VIEWZ:
                return {.image = *viewZTex.image, .view = *viewZTex.view, .tracked = &viewZTex};
            case nrd::ResourceType::IN_DIFF_RADIANCE_HITDIST:
            case nrd::ResourceType::IN_SIGNAL:
                return {.image = *inDiffTex.image, .view = *inDiffTex.view, .tracked = &inDiffTex};
            case nrd::ResourceType::IN_SPEC_RADIANCE_HITDIST:
                return {.image = *inSpecTex.image, .view = *inSpecTex.view, .tracked = &inSpecTex};
            case nrd::ResourceType::OUT_DIFF_RADIANCE_HITDIST:
            case nrd::ResourceType::OUT_SIGNAL:
                return {.image = *outDiffTex.image, .view = *outDiffTex.view, .tracked = &outDiffTex};
            case nrd::ResourceType::OUT_SPEC_RADIANCE_HITDIST:
                return {.image = *outSpecTex.image, .view = *outSpecTex.view, .tracked = &outSpecTex};
            case nrd::ResourceType::IN_DIFF_CONFIDENCE:
                return {.image = *diffConfidence[currConf].image,
                        .view = *diffConfidence[currConf].view,
                        .tracked = &diffConfidence[currConf]};
            case nrd::ResourceType::IN_SPEC_CONFIDENCE:
                return {.image = *specConfidence[currConf].image,
                        .view = *specConfidence[currConf].view,
                        .tracked = &specConfidence[currConf]};
            case nrd::ResourceType::PERMANENT_POOL:
                return {.image = *permanentPool[rd.indexInPool].image,
                        .view = *permanentPool[rd.indexInPool].view,
                        .tracked = &permanentPool[rd.indexInPool]};
            case nrd::ResourceType::TRANSIENT_POOL:
                return {.image = *transientPool[rd.indexInPool].image,
                        .view = *transientPool[rd.indexInPool].view,
                        .tracked = &transientPool[rd.indexInPool]};
            default:
                return {};
            }
        };

        uint32_t cbCursor = 0u;
        uint32_t lastDynamicOffset = 0u;
        bool hasCbOffset = false;

        std::vector<vk::ImageMemoryBarrier2> barriers;
        std::vector<vk::DescriptorImageInfo> imageInfos;
        std::vector<vk::WriteDescriptorSet> writes;
        barriers.reserve(16u);
        imageInfos.reserve(16u);
        writes.reserve(16u);

        for (uint32_t d = 0; d < dispatchCount; ++d) {
            const nrd::DispatchDesc& disp = dispatches[d];
            const NrdPipeline& pipe = pipelines[disp.pipelineIndex];

            if (disp.constantBufferDataSize > 0u && (!hasCbOffset || !disp.constantBufferDataMatchesPreviousDispatch)) {
                if (cbCursor >= constantBufferSlotCapacity) {
                    throw std::runtime_error("NRD constant buffer ring overflow");
                }
                const uint32_t offset = cbCursor * cbAlignedStride;
                std::memcpy(static_cast<uint8_t*>(constantBuffers[frameSlot].mapped) + offset, disp.constantBufferData,
                            disp.constantBufferDataSize);
                lastDynamicOffset = offset;
                hasCbOffset = true;
                ++cbCursor;
            }

            const vk::DescriptorSetLayout rawResLayout = *pipe.resourceSetLayout;
            vk::DescriptorSet resSet = nullptr;
            const vk::DescriptorSetAllocateInfo allocInfo{
                .descriptorPool = *frameResourcePools[frameSlot],
                .descriptorSetCount = 1u,
                .pSetLayouts = &rawResLayout,
            };
            const VkResult allocRes = device.vkdevice.getDispatcher()->vkAllocateDescriptorSets(
                static_cast<VkDevice>(*device.vkdevice),
                reinterpret_cast<const VkDescriptorSetAllocateInfo*>(&allocInfo),
                reinterpret_cast<VkDescriptorSet*>(&resSet));
            if (allocRes != VK_SUCCESS) {
                throw std::runtime_error("Failed to allocate NRD per-dispatch descriptor set");
            }

            barriers.clear();
            imageInfos.clear();
            writes.clear();

            uint32_t texReg = 0u;
            uint32_t uavReg = 0u;
            for (uint32_t r = 0; r < disp.resourcesNum; ++r) {
                const nrd::ResourceDesc& rd = disp.resources[r];
                const ResolvedResource rr = resolveResource(rd);
                const bool isStorage = (rd.descriptorType == nrd::DescriptorType::STORAGE_TEXTURE);
                const vk::ImageLayout neededLayout =
                    isStorage ? vk::ImageLayout::eGeneral : vk::ImageLayout::eShaderReadOnlyOptimal;

                if (rr.tracked != nullptr) {
                    const bool needBarrier =
                        (rr.tracked->layout != neededLayout) || rr.tracked->lastWasWrite || isStorage;
                    if (needBarrier) {
                        const bool discardOld = (rr.tracked->layout == vk::ImageLayout::eUndefined) && isStorage;
                        barriers.push_back(vk::ImageMemoryBarrier2{
                            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                            .srcAccessMask = rr.tracked->lastWasWrite ? vk::AccessFlagBits2::eShaderStorageWrite
                                                                      : vk::AccessFlagBits2::eNone,
                            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                            .dstAccessMask = isStorage
                                ? (vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite)
                                : vk::AccessFlagBits2::eShaderSampledRead,
                            .oldLayout = discardOld ? vk::ImageLayout::eUndefined : rr.tracked->layout,
                            .newLayout = neededLayout,
                            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                            .image = rr.image,
                            .subresourceRange = colorRange,
                        });
                    }
                    rr.tracked->layout = neededLayout;
                    rr.tracked->lastWasWrite = isStorage;
                }

                imageInfos.push_back(vk::DescriptorImageInfo{
                    .imageView = rr.view,
                    .imageLayout = neededLayout,
                });
                writes.push_back(vk::WriteDescriptorSet{
                    .dstSet = resSet,
                    .dstBinding = isStorage ? (storageBindingOffset + uavReg++) : (textureBindingOffset + texReg++),
                    .descriptorCount = 1u,
                    .descriptorType = isStorage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage,
                    .pImageInfo = nullptr, // patched below once imageInfos stops growing
                });
            }
            for (size_t i = 0; i < writes.size(); ++i) {
                writes[i].pImageInfo = &imageInfos[i];
            }
            if (!writes.empty()) {
                device.vkdevice.updateDescriptorSets(writes, nullptr);
            }
            if (!barriers.empty()) {
                cmd.pipelineBarrier2(vk::DependencyInfo{
                    .imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
                    .pImageMemoryBarriers = barriers.data(),
                });
            }

            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipe.pipeline);
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipe.pipelineLayout, cbSamplersSpace,
                                   *cbSamplersDescSets[frameSlot], lastDynamicOffset);
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipe.pipelineLayout, resourcesSpace, resSet,
                                   nullptr);
            cmd.dispatch(disp.gridWidth, disp.gridHeight, 1u);
        }
        poolsCleared = true;
    }
}
