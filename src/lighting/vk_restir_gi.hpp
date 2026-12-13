#pragma once

#include "../Constants.h"
#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../render/debug_view.hpp"
#include "../render/vk_shader_objects.hpp"
#include "../util/vk_utils.hpp"

#include <Rtxdi/GI/ReSTIRGI.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>

class VkTracyContext;

enum class RestirGiResamplingMode : uint32_t
{
    None = 0,
    Temporal = 1,
    Spatial = 2,
    TemporalAndSpatial = 3,
    Count,
};

[[nodiscard]] constexpr std::string_view restirGiResamplingModeName(RestirGiResamplingMode mode) noexcept
{
    switch (mode) {
    case RestirGiResamplingMode::None:
        return "None (1-sample)";
    case RestirGiResamplingMode::Temporal:
        return "Temporal";
    case RestirGiResamplingMode::Spatial:
        return "Spatial";
    case RestirGiResamplingMode::TemporalAndSpatial:
        return "Temporal + Spatial";
    case RestirGiResamplingMode::Count:
        break;
    }
    return "Unknown";
}

enum class RestirGiBiasCorrection : uint32_t
{
    Off = 0,
    Basic = 1,
    Raytraced = 2,
    Count,
};

[[nodiscard]] constexpr std::string_view restirGiBiasCorrectionName(RestirGiBiasCorrection mode) noexcept
{
    switch (mode) {
    case RestirGiBiasCorrection::Off:
        return "Off";
    case RestirGiBiasCorrection::Basic:
        return "Basic";
    case RestirGiBiasCorrection::Raytraced:
        return "Raytraced";
    case RestirGiBiasCorrection::Count:
        break;
    }
    return "Unknown";
}

struct RestirGiSettings
{
    RestirGiResamplingMode resamplingMode = RestirGiResamplingMode::TemporalAndSpatial;
    uint32_t maxHistoryLength = 8u;
    uint32_t maxReservoirAge = 30u;
    float depthThreshold = 0.1f;
    float normalThreshold = 0.6f;
    RestirGiBiasCorrection biasCorrection = RestirGiBiasCorrection::Basic;
    bool enableFallbackSampling = true;
    bool enablePermutationSampling = true;
    bool enableBoilingFilter = true;
    float boilingFilterStrength = 0.2f;
    uint32_t spatialSamples = 2u;
    float spatialRadius = 32.0f;
    bool enableFinalVisibility = true;
};

struct RestirGiStats
{
    bool activeThisFrame = false;
    bool allocated = false;
    bool historyValid = false;
    vk::DeviceSize reservoirBytes = 0;
};

struct RestirGiFrameInputs
{
    vk::Extent2D renderExtent{};
    uint32_t frameNumber = 0;
    vk::DeviceAddress neighborOffsetsAddress = 0;
    uint32_t neighborOffsetCapacity = 0;
    uint32_t indirectRadianceStorage = kNoneIndex;
    uint32_t specHitDistStorage = kNoneIndex;
    uint32_t indirectDemodDiffStorage = kNoneIndex;
    uint32_t indirectDemodSpecStorage = kNoneIndex;
    float demodExposure = 1.0f;
    float maxBounceRadiance = 20.0f;
    bool enabled = false;
    bool writeNrdDemod = false;
    bool writeDebugView = false;
    bool enableFireflyClamp = true;
};

struct RestirGiShadeTargets
{
    vk::DeviceAddress frameRootAddress = 0;
    vk::Image indirectRadianceImage = nullptr;
    vk::Image specHitDistImage = nullptr;
    vk::Image indirectDemodDiffImage = nullptr;
    vk::Image indirectDemodSpecImage = nullptr;
    vk::Image resolvedColorImage = nullptr;
    bool writeNrdDemod = false;
    bool writeDebugView = false;
};

// M4.4 Optional RTXDI 3.2 ReSTIR GI toggle (off by default in 1.0).
// Lazily allocates 2x RTXDI_PackedGIReservoir (64 B/px) DeviceOnly buffer only while active, and retires to 0 MiB /
// 0.00 ms when off.
class RestirGi
{
public:
    RestirGi(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager);
    ~RestirGi();

    RestirGi(const RestirGi&) = delete;
    RestirGi& operator=(const RestirGi&) = delete;
    RestirGi(RestirGi&&) = delete;
    RestirGi& operator=(RestirGi&&) = delete;

    void init(const ShaderObjects& shaderObjects);
    void recreate(vk::Extent2D renderExtent);
    void release() noexcept;
    void invalidateHistory() noexcept;

    void beginFrame(uint32_t frameSlot, const RestirGiFrameInputs& inputs);

    // Zero-clears newly allocated GI reservoir buffer before pathtrace writes initial bounce-1 reservoirs
    void recordClearIfNeeded(const vk::raii::CommandBuffer& cmd);

    // Runs optional temporal (+ boiling filter) -> optional spatial -> final GI shading into indirectRadiance + NRD
    // demod
    void recordResampleAndShade(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot,
                                const RestirGiShadeTargets& targets, VkTracyContext* tracyCtx);

    [[nodiscard]] bool isActiveThisFrame() const noexcept { return activeThisFrame; }
    [[nodiscard]] bool isAllocated() const noexcept { return reservoirBuffer != nullptr; }
    [[nodiscard]] const RestirGiStats& stats() const noexcept { return lastStats; }
    [[nodiscard]] vk::DeviceAddress constantsAddress(uint32_t frameSlot) const noexcept
    {
        return constantsBuffers[frameSlot].address;
    }

    RestirGiSettings settings{};

private:
    void ensureReservoirResources(vk::Extent2D renderExtent);
    void destroyReservoirResources() noexcept;

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;

    vk::Extent2D extent{};
    std::unique_ptr<rtxdi::ReSTIRGIContext> giContext;

    vk::raii::ShaderEXT temporalShader = nullptr;
    vk::raii::ShaderEXT spatialShader = nullptr;
    vk::raii::ShaderEXT shadeShader = nullptr;

    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> constantsBuffers;
    vk::raii::Buffer reservoirBuffer = nullptr;
    VmaAllocation reservoirMemory = nullptr;
    vk::DeviceAddress reservoirAddress = 0;
    vk::DeviceSize reservoirBytes = 0;
    uint32_t reservoirCapacity = 0;

    bool activeThisFrame = false;
    bool historyValid = false;
    bool needsClear = false;
    RestirGiResamplingMode lastResamplingMode = RestirGiResamplingMode::TemporalAndSpatial;
    RestirGiStats lastStats{};
};
