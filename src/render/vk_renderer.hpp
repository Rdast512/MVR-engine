#pragma once
#include "../gi/vk_nrc.hpp"
#include "../gi/vk_sharc.hpp"
#include "../lighting/vk_combine.hpp"
#include "../lighting/vk_indirect_pt.hpp"
#include "../lighting/vk_restir_gi.hpp"
#include "../lighting/vk_rtxdi.hpp"
#include "../post/vk_dlss_rr.hpp"
#include "../post/vk_nrd.hpp"
#include "../post/vk_post.hpp"
#include "../rt/vk_ptlas.hpp"
#include "core/vk_allocator.hpp"
#include "core/vk_asset_buffers.hpp"
#include "core/vk_descriptors.hpp"
#include "core/vk_frame_data.hpp"
#include "core/vk_frame_sync.hpp"
#include "core/vk_retire_queue.hpp"
#include "core/vk_swapchain.hpp"
#include "scene/vk_camera.hpp"
#include "scene/vk_scene.hpp"
#include "vk_culling.hpp"
#include "vk_dgc.hpp"
#include "vk_gbuffer.hpp"
#include "vk_hiz.hpp"
#include "vk_material_bins.hpp"
#include "vk_shader_objects.hpp"

#include <chrono>
#include <string_view>

class VkTracyContext;

struct AsyncComputeSettings
{
    bool enabled = true;
    float occupancyPriority = VK_COMPUTE_OCCUPANCY_PRIORITY_LOW_NV;
};

struct AsyncComputeStatus
{
    bool dedicatedQueueAvailable = false;
    uint32_t computeQueueFamily = 0;
    bool occupancyPrioritySupported = false;
    bool activeThisFrame = false;
    uint64_t timelineValue = 0;
};

enum class LightingPreset : uint32_t
{
    OurDefault = 0, // Streaming RIS + Raw 1-Bounce PT + DLSS-RR (preserves active Radiance Cache)
    RtxdiDiGi = 1, // ReSTIR DI (T+S, Pairwise) + ReSTIR GI (T+S) + DLSS-RR w/ boiling+perm (preserves Cache)
    SolisLike = 2, // ReSTIR DI (H=20, S=1/R=32, Pairwise) + Raw 1-Bounce PT + NRD ReLAX + conf (preserves Cache)
    Custom = 3,
};

[[nodiscard]] constexpr std::string_view lightingPresetName(LightingPreset preset) noexcept
{
    switch (preset) {
    case LightingPreset::OurDefault:
        return "Our Default (Streaming RIS)";
    case LightingPreset::RtxdiDiGi:
        return "RTXDI (DI + GI)";
    case LightingPreset::SolisLike:
        return "Solis-Like (ReSTIR DI + NRD ReLAX)";
    case LightingPreset::Custom:
        return "Custom";
    }
    return "Custom";
}

enum class DenoiserMode : uint32_t
{
    DlssRR = 0,
    NrdReblur = 1,
    NrdRelax = 2,
    NrdReference = 3,
    OffNoAA = 4,
    OffAccumulation = 5,
};

[[nodiscard]] constexpr std::string_view denoiserModeName(DenoiserMode mode) noexcept
{
    switch (mode) {
    case DenoiserMode::DlssRR:
        return "DLSS-RR";
    case DenoiserMode::NrdReblur:
        return "NRD ReBLUR";
    case DenoiserMode::NrdRelax:
        return "NRD ReLAX";
    case DenoiserMode::NrdReference:
        return "NRD Reference";
    case DenoiserMode::OffNoAA:
        return "Off - No AA";
    case DenoiserMode::OffAccumulation:
        return "Off - Accumulation";
    }
    return "Off - No AA";
}

[[nodiscard]] constexpr bool isNrdDenoiserMode(DenoiserMode mode) noexcept
{
    return mode == DenoiserMode::NrdReblur || mode == DenoiserMode::NrdRelax || mode == DenoiserMode::NrdReference;
}

struct DenoiserSettings
{
    DenoiserMode mode = DenoiserMode::DlssRR;
    DlssQuality dlssQuality = DlssQuality::Quality;
    bool autoApplyNrdRestirDefaults = true;
    bool forceResetHistory = false;
};

struct DenoiserStatus
{
    DenoiserMode activeMode = DenoiserMode::OffNoAA;
    bool dlssAvailable = false;
    vk::Extent2D renderExtent{};
    vk::Extent2D displayExtent{};
    uint32_t jitterPhaseCount = 8u;
    bool jitterActive = false;
    uint32_t accumulationSamples = 0u;
    bool nrdAllocated = false;
};

class Renderer
{
public:
    Renderer(Device& device, SwapChain& swapChain, const VkAllocator& allocator, FrameSync& frameSync,
             RetireQueue& retireQueue, const Scene& scene, const AssetBuffers& assetBuffers, FrameData& frameData,
             DescriptorManager& descriptorManager, ShaderObjects& shaderObjects, Camera& camera,
             VkTracyContext* tracyContext = nullptr, VkTracyContext* tracyComputeContext = nullptr,
             bool imguiEnabled = false);
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    Renderer(Renderer&&) = delete;
    Renderer& operator=(Renderer&&) = delete;

    void setTracyContext(VkTracyContext* tracyContextIn);
    void setTracyComputeContext(VkTracyContext* tracyComputeContextIn);
    void rebuildSwapchainResources();
    void drawFrame();
    void waitIdle() const;
    // M7.4: registers a one-shot GPU timeline dependency from frame-boundary async asset commits (zero CPU wait).
    void queueUploadDependency(vk::Semaphore uploadSemaphore, uint64_t timelineValue,
                               std::vector<vk::ImageMemoryBarrier2> textureAcquireBarriers = {});
    [[nodiscard]] vk::Format getDepthFormat() const noexcept { return depthFormat; }
    [[nodiscard]] uint32_t getLastSwapchainImageIndex() const noexcept { return lastSwapchainImageIndex; }
    [[nodiscard]] const HiZPyramid& getHiZPyramid() const noexcept { return hizPyramid; }
    [[nodiscard]] const GBuffer& getGBuffer() const noexcept { return gbuffer; }
    [[nodiscard]] uint32_t visBufferSampledHeapIndex() const noexcept { return visBuffer.sampledHeapIndex; }
    [[nodiscard]] uint32_t depthSampledHeapIndex() const noexcept { return depthAttachment.sampledHeapIndex; }
    [[nodiscard]] CullingSettings& cullingSettings() noexcept { return gpuCulling.settings; }
    [[nodiscard]] const CullingStats& cullingStats() const noexcept { return gpuCulling.stats(); }
    [[nodiscard]] MaterialBinSettings& materialBinSettings() noexcept { return materialBins.settings; }
    [[nodiscard]] const MaterialBinStats& materialBinStats() const noexcept { return materialBins.stats(); }
    [[nodiscard]] AsyncComputeSettings& asyncComputeSettings() noexcept { return asyncSettings; }
    [[nodiscard]] AsyncComputeStatus asyncComputeStatus() const noexcept;
    [[nodiscard]] const PtlasStats& ptlasStats() const noexcept { return ptlas.stats(); }
    [[nodiscard]] vk::DeviceAddress tlasAddress() const noexcept { return ptlas.tlasAddress(); }
    [[nodiscard]] DirectLightingSettings& directLightingSettings() noexcept { return rtxdi.settings; }
    [[nodiscard]] const DirectLightingStats& directLightingStats() const noexcept { return rtxdi.stats(); }
    [[nodiscard]] const RtxdiDirectLighting& getDirectLighting() const noexcept { return rtxdi; }
    [[nodiscard]] IndirectLightingSettings& indirectLightingSettings() noexcept { return indirectPt.settings; }
    [[nodiscard]] const IndirectLightingStats& indirectLightingStats() const noexcept { return indirectPt.stats(); }
    [[nodiscard]] const IndirectPathTracer& getIndirectPathTracer() const noexcept { return indirectPt; }
    [[nodiscard]] RestirGiSettings& restirGiSettings() noexcept { return restirGi.settings; }
    [[nodiscard]] const RestirGiStats& restirGiStats() const noexcept { return restirGi.stats(); }
    [[nodiscard]] const RestirGi& getRestirGi() const noexcept { return restirGi; }
    [[nodiscard]] NrcSettings& nrcSettings() noexcept { return nrc.settings; }
    [[nodiscard]] const NrcStats& nrcStats() const noexcept { return nrc.stats(); }
    [[nodiscard]] const NrcRadianceCache& getNrc() const noexcept { return nrc; }
    [[nodiscard]] SharcSettings& sharcSettings() noexcept { return sharc.settings; }
    [[nodiscard]] const SharcStats& sharcStats() const noexcept { return sharc.stats(); }
    [[nodiscard]] const SharcRadianceCache& getSharc() const noexcept { return sharc; }
    void applyLightingPreset(LightingPreset preset) noexcept;
    [[nodiscard]] LightingPreset activeLightingPreset() const noexcept;
    [[nodiscard]] DenoiserSettings& denoiserSettings() noexcept { return denoiseSettings; }
    [[nodiscard]] NrdSettings& nrdSettings() noexcept { return nrd.settings; }
    [[nodiscard]] DenoiserStatus denoiserStatus() const noexcept;
    [[nodiscard]] PostProcessSettings& postProcessSettings() noexcept { return postProcessor.settings; }
    [[nodiscard]] const PostProcessStats& postProcessStats() const noexcept { return postProcessor.stats(); }
    [[nodiscard]] vk::Extent2D activeRenderExtent() const noexcept { return renderExtent; }
    // one-shot copy of the next frame's resolved swapchain image into dstBuffer before present
    void requestSwapchainCopy(vk::Buffer dstBuffer) noexcept { pendingSwapchainCopyBuffer = dstBuffer; }
    // live bitmask of DebugViewFeature::* subsystems currently active
    [[nodiscard]] uint32_t availableDebugFeatures() const noexcept;

    uint32_t currentFrame = 0;
    // read once per recorded frame; the UI changes it between frames
    DebugViewSettings debugView;

private:
    struct AttachmentImage
    {
        vk::raii::Image image = nullptr;
        VmaAllocation memory = nullptr;
        vk::raii::ImageView view = nullptr;
        uint32_t sampledHeapIndex = kNoneIndex;
        uint32_t storageHeapIndex = kNoneIndex;
    };

    struct AttachmentDesc
    {
        vk::Extent2D extent;
        vk::Format format;
        vk::ImageUsageFlags usage;
        vk::ImageAspectFlags viewAspect;
        // packed depth/stencil barriers need both aspects (VUID-VkImageMemoryBarrier2-image-03320)
        vk::ImageAspectFlags barrierAspect;
        vk::ImageLayout layout;
        const char* debugName;
    };

    void updateDenoiserState();
    void recreateRenderResolutionResources(vk::Extent2D newRenderExtent);
    void createAccumResources(vk::Extent2D extent);
    void destroyAccumResources() noexcept;
    void recordAccumulate(const vk::raii::CommandBuffer& cmd);
    void recordPreRtPasses(const vk::raii::CommandBuffer& cmd);
    void recordAsyncComputePasses(const vk::raii::CommandBuffer& cmd, bool onAsyncQueue);
    void recordPostRtLightingAndDenoise(const vk::raii::CommandBuffer& cmd);
    void recordPostRtPreNrcTrain(const vk::raii::CommandBuffer& cmd);
    void recordPostNrcResolveAndDenoise(const vk::raii::CommandBuffer& cmd);
    void recordCombineAndDenoise(const vk::raii::CommandBuffer& cmd);
    void recordCompositeAndPresent(vk::raii::CommandBuffer& cmd, uint32_t imageIndex);
    [[nodiscard]] NrdEvalInputs buildNrdEvalInputs() const noexcept;
    void computeSceneBounds(glm::vec3& outMin, glm::vec3& outMax) const noexcept;
    void createVisResources();
    void createDepthResources();
    void createAttachment(AttachmentImage& target, const AttachmentDesc& desc);
    void destroyAttachment(AttachmentImage& target);
    [[nodiscard]] vk::Format findDepthFormat() const;
    [[nodiscard]] static bool hasStencilComponent(vk::Format format) noexcept;
    [[nodiscard]] uint64_t computeLightingStateHash() const noexcept;

    Device& device;
    SwapChain& swapChain;
    const VkAllocator& allocator;
    FrameSync& frameSync;
    RetireQueue& retireQueue;
    const Scene& scene;
    const AssetBuffers& assetBuffers;
    FrameData& frameData;
    DescriptorManager& descriptorManager;
    ShaderObjects& shaderObjects;
    Camera& camera;
    DeviceGeneratedCommands dgc;
    HiZPyramid hizPyramid;
    GpuCulling gpuCulling;
    GBuffer gbuffer;
    MaterialBins materialBins;
    PtlasScene ptlas;
    RtxdiDirectLighting rtxdi;
    IndirectPathTracer indirectPt;
    RestirGi restirGi;
    CombinePass combinePass;
    NrcRadianceCache nrc;
    SharcRadianceCache sharc;
    DlssRayReconstruction dlssRR;
    NrdDenoiser nrd;
    PostProcessor postProcessor;
    vk::raii::ShaderEXT rtDebugShader = nullptr;
    vk::raii::ShaderEXT accumulateShader = nullptr;
    VkTracyContext* tracyContext = nullptr;
    VkTracyContext* tracyComputeContext = nullptr;
    // unused when imgui is compiled out
    [[maybe_unused]] bool imguiEnabled = false;

    AsyncComputeSettings asyncSettings;
    bool asyncActiveThisFrame = false;
    bool wasAsyncActive = false;

    DenoiserSettings denoiseSettings;
    DenoiserMode activeDenoiserMode = DenoiserMode::OffNoAA;
    vk::Extent2D renderExtent{};
    vk::Extent2D accumExtent{};
    AttachmentImage accumBuffer; // RGBA32F running average (lazy, OffAccumulation)
    AttachmentImage accumOutput; // RGBA16F display HDR output (lazy, OffAccumulation)
    uint32_t accumSampleCount = 0u;
    uint32_t jitterFrameCounter = 0u;
    bool denoiserResetNextFrame = true;
    bool runDlssThisFrame = false;
    bool runNrdThisFrame = false;
    bool runAccumThisFrame = false;
    bool directRunsThisFrame = false;
    bool indirectRunsThisFrame = false;
    bool restirGiRunsThisFrame = false;
    bool runNrcThisFrame = false;
    bool nrcDirectCacheOnlyThisFrame = false;
    bool nrcPrimaryCacheRunsThisFrame = false;
    bool runSharcThisFrame = false;
    bool sharcDebugOnlyThisFrame = false;
    bool jitterActiveThisFrame = false;
    uint32_t activeDenoisedSampledIdx = kNoneIndex;
    uint32_t activeNoisySampledIdx = kNoneIndex;
    float lastFrameDeltaSec = 1.0f / 60.0f;
    bool hasLastFrameTime = false;
    std::chrono::steady_clock::time_point lastFrameTime{};
    uint64_t lastLightingHash = 0ull;

    uint32_t frameNumber = 0;
    uint32_t lastSwapchainImageIndex = 0;
    vk::Buffer pendingSwapchainCopyBuffer{};
    vk::Semaphore pendingUploadSemaphore{};
    uint64_t pendingUploadWaitValue = 0u;
    std::vector<vk::ImageMemoryBarrier2> pendingTextureAcquireBarriers;
    vk::Format depthFormat = vk::Format::eUndefined;
    AttachmentImage visBuffer;
    AttachmentImage depthAttachment;
};
