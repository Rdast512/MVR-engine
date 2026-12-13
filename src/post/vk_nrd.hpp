#pragma once

#include "../Constants.h"
#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../render/vk_shader_objects.hpp"
#include "../util/vk_utils.hpp"

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

class VkTracyContext;

namespace nrd
{
    struct Instance;
}

enum class NrdVariant : uint32_t
{
    Reblur = 0,
    Relax = 1,
    Reference = 2,
};

[[nodiscard]] constexpr std::string_view nrdVariantName(NrdVariant variant) noexcept
{
    switch (variant) {
    case NrdVariant::Reblur:
        return "NRD ReBLUR";
    case NrdVariant::Relax:
        return "NRD ReLAX";
    case NrdVariant::Reference:
        return "NRD Reference";
    }
    return "NRD ReBLUR";
}

struct NrdSettings
{
    bool enableGradientConfidence = true;
    bool enableAntiFirefly = true;
    uint32_t maxAccumulatedFrames = 30u;
    uint32_t maxFastAccumulatedFrames = 6u;
    float darknessBias = 0.004f;
    float confidenceSensitivity = 3.0f;
    float confidenceBlendFactor = 0.5f;
};

struct NrdEvalInputs
{
    vk::DeviceAddress frameRootAddress = 0;

    // Raw demodulated RTXDI direct + optional indirect diffuse/specular + hit distance (renderExtent, RGBA16F)
    uint32_t rawDiffHitDistSampled = kNoneIndex;
    uint32_t rawSpecHitDistSampled = kNoneIndex;
    uint32_t indirectDiffHitDistSampled = kNoneIndex;
    uint32_t indirectSpecHitDistSampled = kNoneIndex;
    uint32_t noisyColorSampled = kNoneIndex;

    // §9.2 guide views (renderExtent, eShaderReadOnlyOptimal)
    vk::Image normalRoughnessImage = nullptr;
    vk::ImageView normalRoughnessView = nullptr;
    vk::Image motionImage = nullptr;
    vk::ImageView motionView = nullptr;

    // Optional RTXDI confidence inputs (renderExtent, eShaderReadOnlyOptimal)
    uint32_t currLuminanceSampled = kNoneIndex;
    uint32_t prevLuminanceSampled = kNoneIndex;
    uint32_t temporalSamplePosSampled = kNoneIndex;

    // Camera matrices (unjittered, GLM column-major; Vulkan Y-flip is un-flipped internally for NRD STYLE_D3D)
    glm::mat4 view{1.0f};
    glm::mat4 prevView{1.0f};
    glm::mat4 proj{1.0f};
    glm::mat4 prevProj{1.0f};
    glm::vec2 jitter{0.0f, 0.0f};
    glm::vec2 prevJitter{0.0f, 0.0f};

    float demodExposure = 1.0f;
    uint32_t frameNumber = 0;
    bool historyValid = false;
    bool reset = false;
};

// NVIDIA NRD (ReBLUR / ReLAX / Reference) + RTXDI gradient confidence + exposure-normalized remodulation.
// All NRD Vulkan pools and pipelines are allocated lazily when active and released cleanly when switched off.
class NrdDenoiser
{
public:
    NrdDenoiser(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager);
    ~NrdDenoiser();

    NrdDenoiser(const NrdDenoiser&) = delete;
    NrdDenoiser& operator=(const NrdDenoiser&) = delete;
    NrdDenoiser(NrdDenoiser&&) = delete;
    NrdDenoiser& operator=(NrdDenoiser&&) = delete;

    void init(const ShaderObjects& shaderObjects);

    // Lazily allocates/rebuilds NRD instance, pipelines, pools, and guide/output targets for renderExtent + variant.
    bool configure(vk::Extent2D renderExtent, NrdVariant variant, bool enableConfidence);

    // Releases every NRD GPU allocation (0 MB VRAM, 0.00 ms when switched to DLSS-RR or Off).
    void release() noexcept;

    // Stage 1 (engine descriptor-heap cmdbuf): runs nrd_pack + optional rtxdi_confidence.
    void recordPrepare(const vk::raii::CommandBuffer& cmd, const NrdEvalInputs& inputs, VkTracyContext* tracyCtx);

    // Stage 2 (isolated legacy cmdbuf): runs NRD's Vulkan compute pipelines & descriptor sets with no heap commands.
    void recordDispatchIsolated(const vk::raii::CommandBuffer& isolatedCmd, uint32_t frameSlot,
                                const NrdEvalInputs& inputs, VkTracyContext* tracyCtx);

    // Stage 3 (fresh post-NRD descriptor-heap cmdbuf): rebinds heaps and remodulates into denoisedOutput.
    void recordRemodulate(const vk::raii::CommandBuffer& cmd, const NrdEvalInputs& inputs, VkTracyContext* tracyCtx);

    [[nodiscard]] bool isReady() const noexcept { return instance != nullptr && denoisedOutput.image != nullptr; }
    [[nodiscard]] vk::Extent2D activeExtent() const noexcept { return extent; }
    [[nodiscard]] NrdVariant activeVariant() const noexcept { return currentVariant; }
    [[nodiscard]] bool confidenceAllocated() const noexcept { return confidenceEnabled; }
    [[nodiscard]] uint32_t outputSampledHeapIndex() const noexcept { return denoisedOutput.sampledHeapIndex; }

    NrdSettings settings{};

private:
    struct TextureResource
    {
        vk::raii::Image image = nullptr;
        VmaAllocation memory = nullptr;
        vk::raii::ImageView view = nullptr;
        vk::Format format = vk::Format::eUndefined;
        vk::Extent2D extent{};
        vk::ImageLayout layout = vk::ImageLayout::eUndefined;
        bool lastWasWrite = false;
        uint32_t sampledHeapIndex = kNoneIndex;
        uint32_t storageHeapIndex = kNoneIndex;
    };

    struct NrdPipeline
    {
        vk::raii::DescriptorSetLayout resourceSetLayout = nullptr;
        vk::raii::PipelineLayout pipelineLayout = nullptr;
        vk::raii::Pipeline pipeline = nullptr;
    };

    void createTexture(TextureResource& tex, vk::Extent2D texExtent, vk::Format format, bool registerInHeap,
                       std::string_view debugName);
    void destroyTexture(TextureResource& tex) noexcept;
    void createConfidenceTargets();
    void destroyConfidenceTargets() noexcept;

    void recordPack(const vk::raii::CommandBuffer& cmd, const NrdEvalInputs& inputs, VkTracyContext* tracyCtx);
    void recordConfidence(const vk::raii::CommandBuffer& cmd, const NrdEvalInputs& inputs, VkTracyContext* tracyCtx);

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;

    // Engine shader objects (loaded once at init, tiny cost)
    vk::raii::ShaderEXT nrdPackShader = nullptr;
    vk::raii::ShaderEXT nrdRemodulateShader = nullptr;
    vk::raii::ShaderEXT rtxdiGradientsShader = nullptr;
    vk::raii::ShaderEXT rtxdiGradientsFilterShader = nullptr;
    vk::raii::ShaderEXT rtxdiConfidenceShader = nullptr;

    // Active NRD instance state (lazily created in configure(), freed in release())
    nrd::Instance* instance = nullptr;
    vk::Extent2D extent{};
    NrdVariant currentVariant = NrdVariant::Reblur;
    bool confidenceEnabled = false;
    bool confidenceHistoryValid = false;
    bool useConfidencePrepared = false;
    bool poolsCleared = false;

    uint32_t cbSamplersSpace = 0;
    uint32_t resourcesSpace = 1;
    uint32_t cbBinding = 0;
    uint32_t textureBindingOffset = 0;
    uint32_t storageBindingOffset = 0;
    uint32_t cbMaxDataSize = 0;
    uint32_t cbAlignedStride = 256;

    std::vector<vk::raii::Sampler> immutableSamplers;
    vk::raii::DescriptorSetLayout cbSamplersSetLayout = nullptr;
    vk::raii::DescriptorPool cbSamplersDescPool = nullptr;
    std::array<vk::raii::DescriptorSet, MAX_FRAMES_IN_FLIGHT> cbSamplersDescSets = {nullptr, nullptr};
    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> constantBuffers;
    uint32_t constantBufferSlotCapacity = 0;

    std::array<vk::raii::DescriptorPool, MAX_FRAMES_IN_FLIGHT> frameResourcePools = {nullptr, nullptr};
    std::vector<NrdPipeline> pipelines;

    // NRD permanent + transient texture pools
    std::vector<TextureResource> permanentPool;
    std::vector<TextureResource> transientPool;

    // Packed NRD I/O images (owned by NrdDenoiser)
    TextureResource viewZTex; // R32_SFLOAT
    TextureResource inMvTex; // RGBA16F (NRD modifies IN_MV in-place via gInOut_Mv)
    TextureResource inDiffTex; // RGBA16F (or IN_SIGNAL for Reference)
    TextureResource inSpecTex; // RGBA16F
    TextureResource outDiffTex; // RGBA16F (or OUT_SIGNAL for Reference)
    TextureResource outSpecTex; // RGBA16F
    TextureResource denoisedOutput; // RGBA16F display HDR output

    // Optional RTXDI gradient confidence targets (lazy when confidenceEnabled)
    vk::Extent2D gradExtent{};
    std::array<TextureResource, 2> gradPingPong; // RGBA16F (1/3 res)
    std::array<TextureResource, 2> diffConfidence; // R8_UNORM (full res, ping-ponged)
    std::array<TextureResource, 2> specConfidence; // R8_UNORM (full res, ping-ponged)
};
