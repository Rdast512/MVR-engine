#pragma once

#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../util/vk_utils.hpp"

#include <glm/glm.hpp>

#include <cstdint>
#include <string_view>

class VkTracyContext;

struct NVSDK_NGX_Parameter;
struct NVSDK_NGX_Handle;

enum class DlssQuality : uint32_t
{
    Dlaa = 0,
    Quality = 1,
    Balanced = 2,
    Performance = 3,
    UltraPerformance = 4,
};

[[nodiscard]] constexpr std::string_view dlssQualityName(DlssQuality quality) noexcept
{
    switch (quality) {
    case DlssQuality::Dlaa:
        return "DLAA (100%)";
    case DlssQuality::Quality:
        return "Quality (67%)";
    case DlssQuality::Balanced:
        return "Balanced (58%)";
    case DlssQuality::Performance:
        return "Performance (50%)";
    case DlssQuality::UltraPerformance:
        return "Ultra Performance (33%)";
    }
    return "Quality (67%)";
}

struct DlssEvalInputs
{
    vk::Image noisyColorImage = nullptr;
    vk::ImageView noisyColorView = nullptr;
    vk::Format noisyColorFormat = vk::Format::eR16G16B16A16Sfloat;

    vk::Image depthImage = nullptr;
    vk::ImageView depthView = nullptr;
    vk::Format depthFormat = vk::Format::eD32Sfloat;

    vk::Image diffuseAlbedoImage = nullptr;
    vk::ImageView diffuseAlbedoView = nullptr;
    vk::Format diffuseAlbedoFormat = vk::Format::eR16G16B16A16Sfloat;

    vk::Image specAlbedoImage = nullptr;
    vk::ImageView specAlbedoView = nullptr;
    vk::Format specAlbedoFormat = vk::Format::eR16G16B16A16Sfloat;

    vk::Image normalRoughnessImage = nullptr;
    vk::ImageView normalRoughnessView = nullptr;
    vk::Format normalRoughnessFormat = vk::Format::eR16G16B16A16Sfloat;

    vk::Image motionImage = nullptr;
    vk::ImageView motionView = nullptr;
    vk::Format motionFormat = vk::Format::eR16G16B16A16Sfloat;

    // Optional full-render-res bounce-1 specular hit distance (R16_SFLOAT, eShaderReadOnlyOptimal)
    vk::Image specHitDistImage = nullptr;
    vk::ImageView specHitDistView = nullptr;
    vk::Format specHitDistFormat = vk::Format::eR16Sfloat;

    glm::vec2 jitterOffset{0.0f, 0.0f};
    glm::mat4 worldToView{1.0f};
    glm::mat4 viewToClip{1.0f};
    bool reset = false;
};

// Direct NGX Vulkan DLSS-RR wrapper with driver-heap isolation (M3 §4).
class DlssRayReconstruction
{
public:
    DlssRayReconstruction(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager);
    ~DlssRayReconstruction();

    DlssRayReconstruction(const DlssRayReconstruction&) = delete;
    DlssRayReconstruction& operator=(const DlssRayReconstruction&) = delete;
    DlssRayReconstruction(DlssRayReconstruction&&) = delete;
    DlssRayReconstruction& operator=(DlssRayReconstruction&&) = delete;

    // Initializes NGX Vulkan context and checks DLSS-RR availability; never throws if unsupported.
    bool init();

    // Queries optimal render resolution for displayExtent + quality without recreating feature.
    [[nodiscard]] vk::Extent2D queryOptimalRenderExtent(vk::Extent2D displayExtent, DlssQuality quality) const;

    // Lazily creates/recreates the NGX DLSSD handle and display-res RGBA16F output image.
    bool configure(vk::Extent2D displayExtent, DlssQuality quality, vk::raii::CommandBuffer& oneTimeCmd);

    // Releases the NGX feature handle and output image while keeping NGX initialized for cheap re-enable.
    void releaseFeature();

    // Evaluates DLSS-RR inside its own isolated primary command buffer (binds empty legacy descriptor set first).
    void recordEvaluate(const vk::raii::CommandBuffer& isolatedCmd, const DlssEvalInputs& inputs,
                        VkTracyContext* tracyCtx) const;

    [[nodiscard]] bool isAvailable() const noexcept { return available; }
    [[nodiscard]] bool isReady() const noexcept { return dlssdHandle != nullptr && outputImage != nullptr; }
    [[nodiscard]] vk::Extent2D renderExtent() const noexcept { return activeRenderExtent; }
    [[nodiscard]] vk::Extent2D displayExtent() const noexcept { return activeDisplayExtent; }
    [[nodiscard]] DlssQuality activeQuality() const noexcept { return currentQuality; }
    [[nodiscard]] vk::Image outputImageHandle() const noexcept { return *outputImage; }
    [[nodiscard]] uint32_t outputSampledHeapIndex() const noexcept { return outputSampledIdx; }

private:
    void createIsolationState();
    void createOutputImage(vk::Extent2D extent);
    void destroyOutputImage() noexcept;
    void shutdownNgx() noexcept;

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;

    bool ngxInitialized = false;
    bool available = false;
    NVSDK_NGX_Parameter* ngxParams = nullptr;
    NVSDK_NGX_Handle* dlssdHandle = nullptr;

    vk::Extent2D activeRenderExtent{};
    vk::Extent2D activeDisplayExtent{};
    DlssQuality currentQuality = DlssQuality::Quality;

    // Empty legacy descriptor set with a real 1-set pipeline layout switches NVIDIA driver off VK_EXT_descriptor_heap
    vk::raii::DescriptorSetLayout emptySetLayout = nullptr;
    vk::raii::PipelineLayout emptyPipelineLayout = nullptr;
    vk::raii::DescriptorPool emptyDescPool = nullptr;
    vk::raii::DescriptorSet emptyDescSet = nullptr;

    // Display-resolution linear HDR denoised output (RGBA16F)
    vk::raii::Image outputImage = nullptr;
    VmaAllocation outputMemory = nullptr;
    vk::raii::ImageView outputView = nullptr;
    uint32_t outputSampledIdx = kNoneIndex;
};
