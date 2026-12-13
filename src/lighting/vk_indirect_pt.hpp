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

enum class IndirectLightingMode : uint32_t
{
    Off = 0,
    RawOneBouncePt = 1,
    RestirGi = 2,
    Count,
};

[[nodiscard]] constexpr std::string_view indirectLightingModeName(IndirectLightingMode mode) noexcept
{
    switch (mode) {
    case IndirectLightingMode::Off:
        return "Off (0 ms)";
    case IndirectLightingMode::RawOneBouncePt:
        return "Raw 1-Bounce PT";
    case IndirectLightingMode::RestirGi:
        return "ReSTIR GI";
    case IndirectLightingMode::Count:
        break;
    }
    return "Unknown";
}

struct IndirectSkySettings
{
    bool enabled = true;
    float intensity = 0.85f;
    glm::vec3 zenithColor{0.18f, 0.42f, 0.85f};
    glm::vec3 horizonColor{0.68f, 0.78f, 0.92f};
};

struct IndirectLightingSettings
{
    IndirectLightingMode mode = IndirectLightingMode::RawOneBouncePt;
    uint32_t maxBounces = 1u; // 1 in real-time; 1..8 for multi-bounce Accumulation ground truth
    uint32_t rrStartBounce = 2u;
    bool enableFireflyClamp = true;
    float maxBounceRadiance = 20.0f;
    IndirectSkySettings sky{};
};

struct IndirectLightingStats
{
    IndirectLightingMode activeMode = IndirectLightingMode::Off;
    uint32_t activeBounces = 0u;
    bool allocated = false;
    bool nrdDemodAllocated = false;
};

struct IndirectTraceInputs
{
    vk::DeviceAddress frameRootAddress = 0;
    vk::DeviceAddress worldLightsAddress = 0;
    vk::DeviceAddress cacheDataAddress = 0; // GpuNrcData* when nrcActive, GpuSharcData* when sharcActive
    vk::DeviceAddress giConstantsAddress = 0; // RtxdiGiGpuConstants* when restirGiActive
    vk::DeviceAddress lightPresampleAddress = 0; // GpuLightPresampleParams* (0 when Uniform / inactive)
    vk::Extent2D renderExtent{};
    uint32_t frameSlot = 0;
    uint32_t totalLightCount = 0;
    uint32_t emissiveLightCount = 0;
    vk::Image resolvedColorImage = nullptr;
    glm::vec3 sunToLight{0.0f, 1.0f, 0.0f};
    glm::vec3 sunRadiance{0.0f, 0.0f, 0.0f};
    float demodExposure = 1.0f;
    bool writeNrdDemod = false;
    bool writeDebugView = false;
    bool unbiasedAccumulation = false;
    bool nrcActive = false;
    bool nrcDirectCacheView = false;
    bool sharcActive = false;
    bool sharcMaterialDemod = true;
    bool sharcDebugView = false;
    bool restirGiActive = false;
    bool directLightingActive = false;
};

// M4.1/M4.4 Full-resolution bounce-1 indirect path tracer (raw uncorrelated PT or ReSTIR GI initial sample trace).
// Lazily allocates GPU targets only when active and releases them cleanly when switched Off (0.00 ms).
class IndirectPathTracer
{
public:
    IndirectPathTracer(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager);
    ~IndirectPathTracer();

    IndirectPathTracer(const IndirectPathTracer&) = delete;
    IndirectPathTracer& operator=(const IndirectPathTracer&) = delete;
    IndirectPathTracer(IndirectPathTracer&&) = delete;
    IndirectPathTracer& operator=(IndirectPathTracer&&) = delete;

    void init(const ShaderObjects& shaderObjects);
    void recreate(vk::Extent2D renderExtent);
    void release() noexcept;

    void beginFrame(vk::Extent2D renderExtent, bool needNrdDemod, DebugView activeDebugView);

    void recordTrace(const vk::raii::CommandBuffer& cmd, const IndirectTraceInputs& inputs,
                     VkTracyContext* tracyCtx) const;

    [[nodiscard]] bool isActiveThisFrame() const noexcept { return activeThisFrame; }
    [[nodiscard]] bool isAllocated() const noexcept { return indirectRadiance.image != nullptr; }
    [[nodiscard]] const IndirectLightingStats& stats() const noexcept { return lastStats; }

    [[nodiscard]] vk::Image indirectRadianceImage() const noexcept { return *indirectRadiance.image; }
    [[nodiscard]] uint32_t indirectRadianceSampledHeapIndex() const noexcept
    {
        return indirectRadiance.sampledHeapIndex;
    }
    [[nodiscard]] uint32_t indirectRadianceStorageHeapIndex() const noexcept
    {
        return indirectRadiance.storageHeapIndex;
    }

    [[nodiscard]] vk::Image specHitDistImage() const noexcept { return *specHitDist.image; }
    [[nodiscard]] vk::ImageView specHitDistView() const noexcept { return *specHitDist.view; }
    [[nodiscard]] uint32_t specHitDistStorageHeapIndex() const noexcept { return specHitDist.storageHeapIndex; }
    [[nodiscard]] vk::Format specHitDistFormat() const noexcept { return vk::Format::eR16Sfloat; }

    [[nodiscard]] vk::Image indirectDemodDiffImage() const noexcept { return *indirectDemodDiff.image; }
    [[nodiscard]] uint32_t indirectDemodDiffSampledHeapIndex() const noexcept
    {
        return indirectDemodDiff.sampledHeapIndex;
    }
    [[nodiscard]] uint32_t indirectDemodDiffStorageHeapIndex() const noexcept
    {
        return indirectDemodDiff.storageHeapIndex;
    }
    [[nodiscard]] vk::Image indirectDemodSpecImage() const noexcept { return *indirectDemodSpec.image; }
    [[nodiscard]] uint32_t indirectDemodSpecSampledHeapIndex() const noexcept
    {
        return indirectDemodSpec.sampledHeapIndex;
    }
    [[nodiscard]] uint32_t indirectDemodSpecStorageHeapIndex() const noexcept
    {
        return indirectDemodSpec.storageHeapIndex;
    }
    [[nodiscard]] uint32_t indirectDiffFracSampledHeapIndex() const noexcept
    {
        return indirectDiffFrac.sampledHeapIndex;
    }

    IndirectLightingSettings settings{};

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
    void destroyTargetImage(TargetImage& target) noexcept;
    void ensureCoreTargets(vk::Extent2D renderExtent);
    void ensureNrdDemodTargets();
    void destroyNrdDemodTargets() noexcept;

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;

    vk::Extent2D extent{};
    vk::raii::ShaderEXT pathtraceShader = nullptr;
    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> paramsBuffers;

    // Core targets (lazy while IndirectLightingMode != Off)
    TargetImage indirectRadiance; // RGBA16F (pure indirect + bounce-1 hitDist)
    TargetImage specHitDist; // R16_SFLOAT (DLSS-RR pInSpecularHitDistance)

    // Lazy NRD demodulated indirect targets (allocated only while NRD DemodulatedNrd is active)
    TargetImage indirectDemodDiff; // RGBA16F
    TargetImage indirectDemodSpec; // RGBA16F
    TargetImage indirectDiffFrac; // R8G8B8A8_UNORM (diffuse fraction for NRC resolve split)

    bool activeThisFrame = false;
    bool writeNrdDemodThisFrame = false;
    bool writeDebugViewThisFrame = false;
    IndirectLightingStats lastStats{};
};
