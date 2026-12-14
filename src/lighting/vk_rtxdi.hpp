#pragma once

#include "../Constants.h"
#include "../core/light_store.hpp"
#include "../core/types.hpp"
#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../core/vk_retire_queue.hpp"
#include "../render/debug_view.hpp"
#include "../render/vk_shader_objects.hpp"
#include "../util/vk_utils.hpp"
#include "vk_light_presample.hpp"

#include <Rtxdi/DI/ReSTIRDI.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>

class AssetBuffers;
class Scene;
class VkTracyContext;

enum class DirectLightingMode : uint32_t
{
    Off = 0,
    StreamingRis,
    RestirDiTemporal,
    RestirDiSpatial,
    RestirDiTemporalSpatial,
    Reference,
    Count,
};

[[nodiscard]] constexpr const char* directLightingModeName(DirectLightingMode mode) noexcept
{
    switch (mode) {
    case DirectLightingMode::Off:
        return "Off (0 ms)";
    case DirectLightingMode::StreamingRis:
        return "Streaming RIS";
    case DirectLightingMode::RestirDiTemporal:
        return "ReSTIR DI Temporal";
    case DirectLightingMode::RestirDiSpatial:
        return "ReSTIR DI Spatial";
    case DirectLightingMode::RestirDiTemporalSpatial:
        return "ReSTIR DI Temporal + Spatial";
    case DirectLightingMode::Reference:
        return "Reference (unbiased)";
    case DirectLightingMode::Count:
        break;
    }
    return "Unknown";
}

enum class DirectOutputMode : uint32_t
{
    Combined = 0, // DLSS-RR / Off: combined modulated directRadiance (RGBA16F)
    DemodulatedNrd = 1, // NRD: demodulated diffuse + specular with hit distance
};

enum class DirectBiasCorrection : uint32_t
{
    Off = 0,
    Basic = 1,
    Pairwise = 2, // spatial only; temporal clamps Pairwise -> Basic
    Raytraced = 3,
};

struct FallbackSunSettings
{
    bool autoWhenNoSceneLights = true;
    bool forceEnabled = false;
    float elevationDeg = 76.0f;
    float azimuthDeg = 75.0f;
    glm::vec3 color{1.0f, 0.96f, 0.90f};
    float intensity = 6.0f;
    float angularRadiusDeg = 0.27f;
};

struct DirectLightingSettings
{
    DirectLightingMode mode = DirectLightingMode::RestirDiTemporal;
    DirectOutputMode outputMode = DirectOutputMode::Combined;
    bool enableConfidenceOutputs = false;

    uint32_t initialLocalSamples = 8;
    uint32_t initialInfiniteSamples = 1;
    bool enableInitialVisibility = false;

    uint32_t maxHistoryLength = 6;
    DirectBiasCorrection biasCorrection = DirectBiasCorrection::Basic;
    float depthThreshold = 0.1f;
    float normalThreshold = 0.5f;
    bool enableVisibilityShortcut = false;
    bool enablePermutationSampling = true;
    bool enableBoilingFilter = true;
    float boilingFilterStrength = 0.2f;

    uint32_t spatialSamples = 2;
    uint32_t disocclusionBoostSamples = 6;
    float spatialRadius = 24.0f;
    bool enableMaterialSimilarity = true;
    bool discountNaiveSamples = false;

    bool enableFinalVisibility = true;
    bool reuseFinalVisibility = false;

    float previewExposure = 0.6f;
    float demodExposure = 1.0f;
    FallbackSunSettings fallbackSun{};
    LightPresamplingSettings presampling{};
};

struct DirectLightingStats
{
    DirectLightingMode activeMode = DirectLightingMode::Off;
    uint32_t sceneLightCount = 0;
    uint32_t punctualLightCount = 0;
    uint32_t emissiveLightCount = 0;
    uint32_t localLightCount = 0;
    uint32_t infiniteLightCount = 0;
    uint32_t totalLightCount = 0;
    bool fallbackSunActive = false;
    bool historyValid = false;
    vk::DeviceSize reservoirBytes = 0;
    LightPresamplingStats presampling{};
};

// Async world-light preparation (light_world.slang) + NVIDIA RTXDI 3.2 direct lighting passes.
class RtxdiDirectLighting
{
public:
    RtxdiDirectLighting(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager,
                        RetireQueue& retireQueue);
    ~RtxdiDirectLighting();

    RtxdiDirectLighting(const RtxdiDirectLighting&) = delete;
    RtxdiDirectLighting& operator=(const RtxdiDirectLighting&) = delete;
    RtxdiDirectLighting(RtxdiDirectLighting&&) = delete;
    RtxdiDirectLighting& operator=(RtxdiDirectLighting&&) = delete;

    void init(const ShaderObjects& shaderObjects);
    void recreate(vk::Extent2D renderExtent);
    void invalidateHistory() noexcept;

    void beginFrame(uint32_t frameSlot, uint32_t frameNumber, vk::Extent2D renderExtent, const Scene& scene,
                    const AssetBuffers& assetBuffers, uint64_t sceneVersion, glm::vec3 cameraPos,
                    DebugView activeDebugView, bool needWorldLights = false);

    // Async compute passes: light_world -> light_pdf_mips -> rtxdi_presample (overlaps graphics stages 1-9).
    void recordLightWorld(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t frameNumber,
                          vk::DeviceAddress frameRootAddress, bool onAsyncQueue, VkTracyContext* tracyCtx) const;

    // Graphics post-RT pass (after rtTimelineSemaphore join, before composite).
    void recordDirectLighting(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t frameNumber,
                              vk::DeviceAddress frameRootAddress, vk::Image resolvedColorImage,
                              VkTracyContext* tracyCtx);

    [[nodiscard]] bool isActiveThisFrame() const noexcept { return activeThisFrame; }
    [[nodiscard]] bool isValid() const noexcept { return extent.width > 0 && extent.height > 0; }
    [[nodiscard]] const DirectLightingStats& stats() const noexcept { return lastStats; }

    [[nodiscard]] vk::Image directRadianceImage() const noexcept { return *directRadiance.image; }
    [[nodiscard]] vk::ImageView directRadianceView() const noexcept { return *directRadiance.view; }
    [[nodiscard]] uint32_t directRadianceSampledHeapIndex() const noexcept { return directRadiance.sampledHeapIndex; }
    [[nodiscard]] vk::Image diffuseHitDistImage() const noexcept { return *diffuseHitDist.image; }
    [[nodiscard]] vk::Image specularHitDistImage() const noexcept { return *specularHitDist.image; }
    [[nodiscard]] uint32_t diffuseHitDistSampledHeapIndex() const noexcept { return diffuseHitDist.sampledHeapIndex; }
    [[nodiscard]] uint32_t specularHitDistSampledHeapIndex() const noexcept { return specularHitDist.sampledHeapIndex; }
    [[nodiscard]] uint32_t temporalSamplePosSampledHeapIndex() const noexcept
    {
        return temporalSamplePos.sampledHeapIndex;
    }
    [[nodiscard]] uint32_t luminanceSampledHeapIndex(uint32_t frameNumber) const noexcept
    {
        return luminance[frameNumber & 1u].sampledHeapIndex;
    }
    [[nodiscard]] uint32_t prevLuminanceSampledHeapIndex(uint32_t frameNumber) const noexcept
    {
        return luminance[(frameNumber & 1u) ^ 1u].sampledHeapIndex;
    }
    [[nodiscard]] vk::DeviceAddress constantsAddress(uint32_t frameSlot) const noexcept
    {
        return constantsBuffers[frameSlot].address;
    }
    [[nodiscard]] vk::DeviceAddress worldLightsAddress(uint32_t frameNumber) const noexcept
    {
        return worldLightAddresses[frameNumber & 1u];
    }
    [[nodiscard]] vk::DeviceAddress neighborOffsetsAddress() const noexcept { return neighborOffsetsBuffer.address; }
    [[nodiscard]] uint32_t neighborOffsetCapacity() const noexcept { return neighborOffsetCount; }
    [[nodiscard]] uint32_t totalLightCount() const noexcept { return currTotalLightCount; }
    [[nodiscard]] uint32_t emissiveLightCount() const noexcept { return sceneEmissiveCount; }
    [[nodiscard]] vk::DeviceAddress presampleParamsAddress(uint32_t frameSlot) const noexcept
    {
        return presampler.presampleParamsAddress(frameSlot);
    }
    [[nodiscard]] glm::vec3 activeSunToLightDir() const noexcept;
    [[nodiscard]] glm::vec3 activeSunRadiance() const noexcept;
    [[nodiscard]] bool hasValidHistory() const noexcept { return historyValid; }
    [[nodiscard]] bool hasConfidenceInputsThisFrame() const noexcept { return confidenceWrittenThisFrame; }
    [[nodiscard]] bool hasConfidenceHistoryThisFrame() const noexcept { return confidenceHistoryValidThisFrame; }

    [[nodiscard]] static constexpr bool usesTemporalResampling(DirectLightingMode mode) noexcept
    {
        return mode == DirectLightingMode::RestirDiTemporal || mode == DirectLightingMode::RestirDiTemporalSpatial;
    }

    // Applies the M3.3 NRD-recommended ReSTIR DI settings so stale shadowed reservoirs never leak into NRD
    void applyNrdRecommendedRestirDefaults() noexcept;

    DirectLightingSettings settings{};

private:
    struct TargetImage
    {
        vk::raii::Image image = nullptr;
        VmaAllocation memory = nullptr;
        vk::raii::ImageView view = nullptr;
        uint32_t sampledHeapIndex = kNoneIndex;
        uint32_t storageHeapIndex = kNoneIndex;
    };

    void createTargetImage(TargetImage& target, vk::Format format, std::string_view debugName);
    void retireTargetImage(TargetImage& target) noexcept;
    void destroyTargetImage(TargetImage& target) noexcept;
    void destroyAllImages() noexcept;
    void ensureNrdTargets();
    void retireNrdTargets() noexcept;
    void destroyNrdTargets() noexcept;
    void ensureConfidenceTargets();
    void retireConfidenceTargets() noexcept;
    void destroyConfidenceTargets() noexcept;
    void ensureWorldLightCapacity(uint32_t requiredLights);
    void ensureReservoirResources(vk::Extent2D renderExtent);
    void destroyReservoirResources() noexcept;
    void rebuildLightMapIfNeeded(const Scene& scene, const AssetBuffers& assetBuffers, uint64_t sceneVersion);

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;
    RetireQueue& retireQueue;

    vk::Extent2D extent{};
    std::unique_ptr<rtxdi::ReSTIRDIContext> rtxdiContext;
    LightPresampler presampler;
    LocalLightPresamplingMode prevPresampleMode = LocalLightPresamplingMode::Uniform;

    // Shaders
    vk::raii::ShaderEXT lightWorldShader = nullptr;
    vk::raii::ShaderEXT streamingRisShader = nullptr;
    vk::raii::ShaderEXT initialSampleShader = nullptr;
    vk::raii::ShaderEXT temporalShader = nullptr;
    vk::raii::ShaderEXT spatialShader = nullptr;
    vk::raii::ShaderEXT shadeShader = nullptr;
    vk::raii::ShaderEXT referenceShader = nullptr;

    // Buffers
    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> constantsBuffers;
    HostBuffer sourceIndexMapBuffer;
    HostBuffer emissiveBatchesBuffer;
    uint32_t emissiveBatchCount = 0;

    std::array<vk::raii::Buffer, 2> worldLightBuffers{nullptr, nullptr};
    std::array<VmaAllocation, 2> worldLightMemories{};
    std::array<vk::DeviceAddress, 2> worldLightAddresses{};
    uint32_t worldLightCapacity = 0;

    vk::raii::Buffer reservoirBuffer = nullptr;
    VmaAllocation reservoirMemory = nullptr;
    vk::DeviceAddress reservoirAddress = 0;
    uint32_t reservoirCapacity = 0;
    vk::DeviceSize reservoirBytes = 0;
    bool reservoirNeedsClear = false;

    HostBuffer neighborOffsetsBuffer;
    uint32_t neighborOffsetCount = 0;

    // Output targets
    TargetImage directRadiance; // RGBA16F
    TargetImage rayCount; // R16_UINT
    TargetImage diffuseHitDist; // RGBA16F (lazy, DemodulatedNrd)
    TargetImage specularHitDist; // RGBA16F (lazy, DemodulatedNrd)
    TargetImage temporalSamplePos; // RG16_SINT (lazy, NRD confidence)
    std::array<TargetImage, 2> luminance; // RG16F ping-ponged (lazy, NRD confidence)

    // Light layout & history tracking
    uint64_t cachedSceneVersion = ~0ull;
    uint32_t cachedSceneLightCount = ~0u;
    uint32_t sceneLocalCount = 0;
    uint32_t sceneEmissiveCount = 0;
    uint32_t sceneInfiniteCount = 0;
    uint32_t currTotalLightCount = 0;
    uint32_t prevTotalLightCount = 0;
    bool fallbackSunActive = false;
    bool prevFallbackSunActive = false;
    bool historyValid = false;
    bool activeThisFrame = false;
    bool worldLightsActiveThisFrame = false;
    bool writeResolvedColorThisFrame = false;
    bool writeRayCountThisFrame = false;
    bool confidenceWrittenThisFrame = false;
    bool confidenceHistoryValidThisFrame = false;
    std::array<bool, 2> luminanceInitialized{false, false};
    DirectLightingMode prevMode = DirectLightingMode::Off;
    DirectLightingStats lastStats{};
};
