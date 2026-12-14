#pragma once

#include "../Constants.h"
#include "../core/types.hpp"
#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../core/vk_retire_queue.hpp"
#include "../render/vk_shader_objects.hpp"
#include "../util/vk_utils.hpp"

#include <Rtxdi/DI/ReSTIRDIParameters.h>
#include <Rtxdi/LightSampling/RISBufferSegmentAllocator.h>
#include <Rtxdi/ReGIR/ReGIR.h>

#include <glm/vec3.hpp>

#include <array>
#include <cstdint>
#include <memory>

class VkTracyContext;

enum class LocalLightPresamplingMode : uint32_t
{
    Uniform = LightPresampleMode::Uniform,
    PowerRis = LightPresampleMode::PowerRis,
    RegirRis = LightPresampleMode::RegirRis,
    Count,
};

[[nodiscard]] constexpr const char* localLightPresamplingModeName(LocalLightPresamplingMode mode) noexcept
{
    switch (mode) {
    case LocalLightPresamplingMode::Uniform:
        return "Uniform";
    case LocalLightPresamplingMode::PowerRis:
        return "Power_RIS";
    case LocalLightPresamplingMode::RegirRis:
        return "ReGIR_RIS";
    default:
        return "Unknown";
    }
}

struct LightPresamplingSettings
{
    LocalLightPresamplingMode mode = LocalLightPresamplingMode::PowerRis;
    uint32_t localTileSize = 1024u;
    uint32_t localTileCount = 128u;
    uint32_t regirLightsPerCell = 256u;
    uint32_t regirDetailLayers = 3u;
    uint32_t regirCoverageLayers = 6u;
    float regirCellSize = 2.0f;
    float regirSamplingJitter = 1.0f;
    uint32_t regirNumBuildSamples = 8u;
};

struct LightPresamplingStats
{
    LocalLightPresamplingMode effectiveMode = LocalLightPresamplingMode::Uniform;
    uint32_t pdfWidth = 0;
    uint32_t pdfHeight = 0;
    uint32_t pdfMipLevels = 0;
    uint32_t risBufferElements = 0;
    uint32_t regirCellCount = 0;
    uint32_t regirLightSlots = 0;
    vk::DeviceSize risBufferBytes = 0;
    bool active = false;
};

// M6.3 Async-compute local light PDF mip hierarchy (light_pdf_mips.slang) + RTXDI 3.2 presampling
// (rtxdi_presample.slang: Power_RIS tiles and optional ReGIR Onion spatial grid).
// Feeds both RTXDI direct lighting and bounce-1+ path-tracing / cache-update NEE.
class LightPresampler
{
public:
    LightPresampler(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager,
                    RetireQueue& retireQueue);
    ~LightPresampler();

    LightPresampler(const LightPresampler&) = delete;
    LightPresampler& operator=(const LightPresampler&) = delete;
    LightPresampler(LightPresampler&&) = delete;
    LightPresampler& operator=(LightPresampler&&) = delete;

    void init(const ShaderObjects& shaderObjects);

    // Prepares PDF mip texture, RIS buffer, ReGIR_Parameters, and GpuLightPresampleParams for this frame.
    void beginFrame(uint32_t frameSlot, uint32_t localLightCount, uint32_t totalLightCount, glm::vec3 gridCenter);

    // Records light_pdf_mips -> rtxdi_presample right after light_world on async compute (or serial graphics fallback).
    void recordPresample(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t frameNumber,
                         vk::DeviceAddress worldLightsAddress, bool onAsyncQueue, VkTracyContext* tracyCtx) const;

    [[nodiscard]] bool isActiveThisFrame() const noexcept { return activeThisFrame; }
    [[nodiscard]] LocalLightPresamplingMode effectiveMode() const noexcept { return activeMode; }
    [[nodiscard]] ReSTIRDI_LocalLightSamplingMode rtxdiLocalSamplingMode() const noexcept;
    [[nodiscard]] vk::DeviceAddress risBufferAddress() const noexcept { return risBufferAddr; }
    [[nodiscard]] uint32_t risBufferCapacity() const noexcept { return risCapacity; }
    [[nodiscard]] vk::DeviceAddress regirParamsAddress(uint32_t frameSlot) const noexcept
    {
        return (activeMode == LocalLightPresamplingMode::RegirRis)
            ? regirParamsBuffers[frameSlot % MAX_FRAMES_IN_FLIGHT].address
            : 0u;
    }
    [[nodiscard]] vk::DeviceAddress presampleParamsAddress(uint32_t frameSlot) const noexcept
    {
        return presampleParamsBuffers[frameSlot % MAX_FRAMES_IN_FLIGHT].address;
    }
    [[nodiscard]] RTXDI_RISBufferSegmentParameters localRisSegment() const noexcept { return localSegment; }
    [[nodiscard]] const LightPresamplingStats& stats() const noexcept { return lastStats; }

    LightPresamplingSettings settings{};

private:
    static constexpr uint32_t kMaxPdfMips = 16u;

    void retirePdfTexture() noexcept;
    void retireRisBuffer() noexcept;
    void destroyPdfTexture() noexcept;
    void destroyRisBuffer() noexcept;
    void ensurePdfTexture(uint32_t localLightCount);
    void ensureRisResources(bool needRegir);
    void fillRegirParameters(ReGIR_Parameters& outParams, glm::vec3 gridCenter) const noexcept;

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;
    RetireQueue& retireQueue;

    vk::raii::ShaderEXT pdfInitShader = nullptr;
    vk::raii::ShaderEXT pdfDownsampleShader = nullptr;
    vk::raii::ShaderEXT presampleLocalShader = nullptr;
    vk::raii::ShaderEXT presampleRegirShader = nullptr;

    // R32_SFLOAT Z-curve local light PDF mip chain (CONCURRENT across graphics & async compute)
    vk::raii::Image pdfImage = nullptr;
    VmaAllocation pdfMemory = nullptr;
    uint32_t pdfWidth = 0;
    uint32_t pdfHeight = 0;
    uint32_t pdfMips = 0;
    uint32_t pdfSampledSlot = kNoneIndex;
    std::array<uint32_t, kMaxPdfMips> pdfStorageSlots{};

    // DeviceOnly uint2[risCapacity] RIS buffer (segment 0 = Power_RIS tiles, segment 1 = optional ReGIR Onion cells)
    vk::raii::Buffer risBuffer = nullptr;
    VmaAllocation risMemory = nullptr;
    vk::DeviceAddress risBufferAddr = 0;
    uint32_t risCapacity = 0;
    RTXDI_RISBufferSegmentParameters localSegment{};

    std::unique_ptr<rtxdi::ReGIRContext> regirContext;
    uint32_t builtTileSize = 0;
    uint32_t builtTileCount = 0;
    uint32_t builtRegirLightsPerCell = 0;
    uint32_t builtRegirDetailLayers = 0;
    uint32_t builtRegirCoverageLayers = 0;
    bool builtWithRegir = false;

    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> regirParamsBuffers;
    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> presampleParamsBuffers;

    uint32_t currLocalCount = 0;
    uint32_t currTotalCount = 0;
    LocalLightPresamplingMode activeMode = LocalLightPresamplingMode::Uniform;
    bool activeThisFrame = false;
    LightPresamplingStats lastStats{};
};
