#pragma once
#include "../lighting/vk_rtxdi.hpp"
#include "../rt/vk_ptlas.hpp"
#include "core/vk_allocator.hpp"
#include "core/vk_asset_buffers.hpp"
#include "core/vk_descriptors.hpp"
#include "core/vk_frame_data.hpp"
#include "core/vk_frame_sync.hpp"
#include "core/vk_swapchain.hpp"
#include "scene/vk_camera.hpp"
#include "scene/vk_scene.hpp"
#include "vk_culling.hpp"
#include "vk_dgc.hpp"
#include "vk_gbuffer.hpp"
#include "vk_hiz.hpp"
#include "vk_shader_objects.hpp"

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

class Renderer
{
public:
    Renderer(Device& device, SwapChain& swapChain, const VkAllocator& allocator, FrameSync& frameSync,
             const Scene& scene, const AssetBuffers& assetBuffers, FrameData& frameData,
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
    [[nodiscard]] vk::Format getDepthFormat() const noexcept { return depthFormat; }
    [[nodiscard]] uint32_t getLastSwapchainImageIndex() const noexcept { return lastSwapchainImageIndex; }
    [[nodiscard]] const HiZPyramid& getHiZPyramid() const noexcept { return hizPyramid; }
    [[nodiscard]] const GBuffer& getGBuffer() const noexcept { return gbuffer; }
    [[nodiscard]] uint32_t visBufferSampledHeapIndex() const noexcept { return visBuffer.sampledHeapIndex; }
    [[nodiscard]] uint32_t depthSampledHeapIndex() const noexcept { return depthAttachment.sampledHeapIndex; }
    [[nodiscard]] CullingSettings& cullingSettings() noexcept { return gpuCulling.settings; }
    [[nodiscard]] const CullingStats& cullingStats() const noexcept { return gpuCulling.stats(); }
    [[nodiscard]] AsyncComputeSettings& asyncComputeSettings() noexcept { return asyncSettings; }
    [[nodiscard]] AsyncComputeStatus asyncComputeStatus() const noexcept;
    [[nodiscard]] const PtlasStats& ptlasStats() const noexcept { return ptlas.stats(); }
    [[nodiscard]] vk::DeviceAddress tlasAddress() const noexcept { return ptlas.tlasAddress(); }
    [[nodiscard]] DirectLightingSettings& directLightingSettings() noexcept { return rtxdi.settings; }
    [[nodiscard]] const DirectLightingStats& directLightingStats() const noexcept { return rtxdi.stats(); }
    [[nodiscard]] const RtxdiDirectLighting& getDirectLighting() const noexcept { return rtxdi; }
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
        vk::Format format;
        vk::ImageUsageFlags usage;
        vk::ImageAspectFlags viewAspect;
        // packed depth/stencil barriers need both aspects (VUID-VkImageMemoryBarrier2-image-03320)
        vk::ImageAspectFlags barrierAspect;
        vk::ImageLayout layout;
        const char* debugName;
    };

    void recordPreRtPasses(const vk::raii::CommandBuffer& cmd);
    void recordAsyncComputePasses(const vk::raii::CommandBuffer& cmd, bool onAsyncQueue);
    void recordPostRtPasses(vk::raii::CommandBuffer& cmd, uint32_t imageIndex);
    void createVisResources();
    void createDepthResources();
    void createAttachment(AttachmentImage& target, const AttachmentDesc& desc);
    void destroyAttachment(AttachmentImage& target);
    [[nodiscard]] vk::Format findDepthFormat() const;
    [[nodiscard]] static bool hasStencilComponent(vk::Format format) noexcept;

    Device& device;
    SwapChain& swapChain;
    const VkAllocator& allocator;
    FrameSync& frameSync;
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
    PtlasScene ptlas;
    RtxdiDirectLighting rtxdi;
    vk::raii::ShaderEXT rtDebugShader = nullptr;
    VkTracyContext* tracyContext = nullptr;
    VkTracyContext* tracyComputeContext = nullptr;
    // unused when imgui is compiled out
    [[maybe_unused]] bool imguiEnabled = false;

    AsyncComputeSettings asyncSettings;
    bool asyncActiveThisFrame = false;
    bool wasAsyncActive = false;

    uint32_t frameNumber = 0;
    uint32_t lastSwapchainImageIndex = 0;
    vk::Buffer pendingSwapchainCopyBuffer{};
    vk::Format depthFormat = vk::Format::eUndefined;
    AttachmentImage visBuffer;
    AttachmentImage depthAttachment;
};
