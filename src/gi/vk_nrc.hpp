#pragma once

#include "../Constants.h"
#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../render/debug_view.hpp"
#include "../render/vk_shader_objects.hpp"
#include "../util/vk_utils.hpp"

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <string_view>

class VkTracyContext;

enum class RadianceCacheMode : uint32_t
{
    Off = 0,
    Nrc = 1,
    Sharc = 2,
    Count,
};

[[nodiscard]] constexpr std::string_view radianceCacheModeName(RadianceCacheMode mode) noexcept
{
    switch (mode) {
    case RadianceCacheMode::Off:
        return "Off (0 ms)";
    case RadianceCacheMode::Nrc:
        return "NRC (Neural)";
    case RadianceCacheMode::Sharc:
        return "SHaRC (Spatial Hash)";
    case RadianceCacheMode::Count:
        break;
    }
    return "Unknown";
}

struct NrcSettings
{
    RadianceCacheMode mode = RadianceCacheMode::Nrc;
    bool trainCache = true;
    uint32_t trainingIterations = 4u; // 1..8 (16K records/iteration; default 4 = 64K)
    float learningRate = 1e-2f;
    float maxExpectedAverageRadiance = 2.0f;
    float terminationHeuristicThreshold = 0.0f; // 0 forces bounce-1 query at X2
    float trainingTerminationHeuristicThreshold = 0.1f;
    float selfTrainingAttenuation = 1.0f;
    bool skipDeltaVertices = false;
    uint32_t maxTrainingPathVertices = 8u; // 7 real bounces + 1 sentinel slot
    float smallestResolvableFeatureSize = 0.01f;
    bool primaryCacheWhenIndirectOff = false; // 0-bounce primary NRC query (modulated by Material AO in combine)
    bool requestResetNextFrame = false;
};

struct NrcStats
{
    bool available = false;
    bool configured = false;
    bool activeThisFrame = false;
    bool paused = false;
    vk::Extent2D configuredFrameExtent{};
    vk::Extent2D configuredTrainingExtent{};
    vk::Extent2D usedTrainingExtent{};
    uint64_t allocatedBufferBytes = 0;
    uint32_t configureCount = 0;
    uint32_t trainedFrames = 0;
};

struct NrcUpdateInputs
{
    vk::DeviceAddress frameRootAddress = 0;
    vk::DeviceAddress worldLightsAddress = 0;
    vk::DeviceAddress lightPresampleAddress = 0;
    uint32_t totalLightCount = 0;
    glm::vec3 sunToLight{0.0f, 1.0f, 0.0f};
    glm::vec3 sunRadiance{0.0f, 0.0f, 0.0f};
    glm::vec3 skyZenithColor{0.18f, 0.42f, 0.85f};
    glm::vec3 skyHorizonColor{0.68f, 0.78f, 0.92f};
    float skyIntensity = 0.85f;
    float maxBounceRadiance = 20.0f;
    bool skyEnabled = true;
    bool enableFireflyClamp = true;
};

struct NrcResolveInputs
{
    vk::DeviceAddress frameRootAddress = 0;
    vk::DeviceAddress giConstantsAddress = 0;
    vk::Extent2D renderExtent{};
    vk::Image indirectRadianceImage = nullptr;
    uint32_t indirectRadianceStorage = kNoneIndex;
    vk::Image primaryCacheImage = nullptr;
    uint32_t primaryCacheStorage = kNoneIndex;
    vk::Image indirectDemodDiffImage = nullptr;
    uint32_t indirectDemodDiffStorage = kNoneIndex;
    vk::Image indirectDemodSpecImage = nullptr;
    uint32_t indirectDemodSpecStorage = kNoneIndex;
    uint32_t indirectDiffFracSampled = kNoneIndex;
    vk::Image resolvedColorImage = nullptr;
    float demodExposure = 1.0f;
    float maxBounceRadiance = 20.0f;
    bool writeNrdDemod = false;
    bool writeDebugView = false;
    bool directCacheView = false;
    bool writeGiReservoir = false;
    bool enableFireflyClamp = true;
};

// M4.2 Neural Radiance Cache (NRC 0.16 via VK_NVX_binary_import, runtime-loaded DLL).
// Owns VMA-allocated NRC buffers (grow-only Configure) and supports pause-not-destroy (0.00 ms when Off).
class NrcRadianceCache
{
public:
    NrcRadianceCache(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager);
    ~NrcRadianceCache();

    NrcRadianceCache(const NrcRadianceCache&) = delete;
    NrcRadianceCache& operator=(const NrcRadianceCache&) = delete;
    NrcRadianceCache(NrcRadianceCache&&) = delete;
    NrcRadianceCache& operator=(NrcRadianceCache&&) = delete;

    // loads NRC_Vulkan.dll, initializes SDK + Vulkan context, and creates update/resolve compute shaders
    [[nodiscard]] bool init(const ShaderObjects& shaderObjects);

    // evaluates per-frame activation (pause-not-destroy), grow-only Configure, and training extent
    void beginFrame(uint32_t frameSlot, vk::Extent2D renderExtent, const glm::vec3& sceneBoundsMin,
                    const glm::vec3& sceneBoundsMax, DebugView activeDebugView, uint32_t debugParam,
                    bool indirectEnabled, bool unbiasedAccumulation);

    // isolated primary command buffer: binds empty legacy descriptor set, calls NRC BeginFrame, uploads GpuNrcData
    void recordBeginFrame(const vk::raii::CommandBuffer& isolatedCmd, uint32_t frameSlot, VkTracyContext* tracyCtx);

    // engine command buffer: sparse screen-space multi-bounce training pass into NRC BDA buffers
    void recordUpdate(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, const NrcUpdateInputs& inputs,
                      VkTracyContext* tracyCtx) const;

    // isolated primary command buffer: binds empty legacy descriptor set, calls NRC QueryAndTrain (lossPtr = nullptr)
    void recordQueryAndTrain(const vk::raii::CommandBuffer& isolatedCmd, VkTracyContext* tracyCtx);

    // engine command buffer: adds inferred multi-bounce radiance into indirect/combined/NRD targets or NrcCache debug
    void recordResolve(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, const NrcResolveInputs& inputs,
                       VkTracyContext* tracyCtx) const;

    // must be called on the graphics queue immediately after graphicsQueue.submit2()
    void endFrame(vk::Queue graphicsQueue);

    // releases NRC context, SDK, and VMA buffers (waitIdle required beforehand)
    void shutdown() noexcept;

    [[nodiscard]] bool isAvailable() const noexcept { return available; }
    [[nodiscard]] bool isActiveThisFrame() const noexcept { return activeThisFrame; }
    [[nodiscard]] bool isDirectCacheViewThisFrame() const noexcept { return directCacheViewThisFrame; }
    [[nodiscard]] bool isPrimaryCacheModeThisFrame() const noexcept { return primaryCacheModeThisFrame; }
    [[nodiscard]] bool hostWaitFallbackEnabled() const noexcept { return hostWaitFallback; }
    [[nodiscard]] vk::DeviceAddress nrcDataAddress(uint32_t frameSlot) const noexcept
    {
        return nrcDataBuffers[frameSlot].address;
    }
    [[nodiscard]] const NrcStats& stats() const noexcept { return lastStats; }

    NrcSettings settings{};

private:
    struct Impl;
    struct OwnedBuffer
    {
        vk::raii::Buffer buffer = nullptr;
        VmaAllocation memory = nullptr;
        vk::DeviceAddress address = 0;
        vk::DeviceSize size = 0;
        VkDeviceMemory rawMemory = VK_NULL_HANDLE;
        vk::DeviceSize rawOffset = 0;
    };

    void createIsolationState();
    [[nodiscard]] bool ensureSdkContext();
    [[nodiscard]] bool ensureConfigured(vk::Extent2D renderExtent, const glm::vec3& sceneBoundsMin,
                                        const glm::vec3& sceneBoundsMax, bool forceReset);
    void destroyOwnedBuffers() noexcept;
    void uploadGpuNrcData(uint32_t frameSlot);

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;

    Impl* impl = nullptr;

    // empty legacy descriptor set for isolated NRC SDK command buffers (M4 §4)
    vk::raii::DescriptorSetLayout emptySetLayout = nullptr;
    vk::raii::PipelineLayout emptyPipelineLayout = nullptr;
    vk::raii::DescriptorPool emptyDescPool = nullptr;
    vk::raii::DescriptorSet emptyDescSet = nullptr;

    vk::raii::ShaderEXT updateShader = nullptr;
    vk::raii::ShaderEXT resolveShader = nullptr;

    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> nrcDataBuffers{};
    std::array<OwnedBuffer, 9> ownedBuffers{};

    bool available = false;
    bool configured = false;
    bool activeThisFrame = false;
    bool directCacheViewThisFrame = false;
    bool primaryCacheModeThisFrame = false;
    bool hostWaitFallback = false;
    vk::Extent2D configuredFrameExtent{};
    vk::Extent2D configuredTrainingExtent{};
    vk::Extent2D usedTrainingExtent{};
    glm::vec3 configuredBoundsMin{0.0f};
    glm::vec3 configuredBoundsMax{0.0f};
    uint32_t configuredMaxPathVertices = 8u;
    uint32_t maxQueryCount = 0u;
    uint32_t maxTrainingVertices = 0u;
    NrcStats lastStats{};
};
