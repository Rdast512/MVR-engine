#pragma once

#include "../Constants.h"
#include "../core/types.hpp"
#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../render/vk_shader_objects.hpp"
#include "../util/vk_utils.hpp"

#include <array>
#include <cstdint>
#include <string_view>

class VkTracyContext;

enum class TonemapOperator : uint32_t
{
    AgX = 0,
    Aces = 1,
    None = 2,
};

[[nodiscard]] constexpr std::string_view tonemapOperatorName(TonemapOperator op) noexcept
{
    switch (op) {
    case TonemapOperator::AgX:
        return "AgX";
    case TonemapOperator::Aces:
        return "ACES";
    case TonemapOperator::None:
        return "None (Linear)";
    }
    return "AgX";
}

struct PostProcessSettings
{
    TonemapOperator tonemap = TonemapOperator::AgX;
    bool autoExposure = true;
    float manualEv = 0.0f;
    float evBias = 0.0f;
    float keyValue = 0.18f;
    float minLogLum = -10.0f;
    float maxLogLum = 12.0f;
    float lowPercentile = 0.10f;
    float highPercentile = 0.95f;
    float speedUp = 3.0f;
    float speedDown = 1.5f;
    float minExposure = 0.02f;
    float maxExposure = 64.0f;
    bool agxPunchy = false;
    bool forceResetAdaptation = false;
};

struct PostProcessStats
{
    float exposure = 1.0f;
    float avgLuminance = 0.18f;
    float targetExposure = 1.0f;
    float ev100 = 0.0f;
    uint32_t validPixelCount = 0u;
    bool hasGpuReadback = false;
};

// M3.4 Compute Auto Exposure (256-bin log2 histogram + temporal eye adaptation) + AgX/ACES composite shader object.
class PostProcessor
{
public:
    PostProcessor(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager);
    ~PostProcessor();

    PostProcessor(const PostProcessor&) = delete;
    PostProcessor& operator=(const PostProcessor&) = delete;
    PostProcessor(PostProcessor&&) = delete;
    PostProcessor& operator=(PostProcessor&&) = delete;

    void init(const ShaderObjects& shaderObjects, vk::raii::CommandBuffer& oneTimeCmd);

    // Reads back completed GPU exposure from frameSlot (call after FenceWait).
    void beginFrame(uint32_t frameSlot);

    // Runs 256-bin histogram + temporal adaptation into DeviceOnly exposureBuffer and schedules 32 B readback.
    void recordAutoExposure(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t hdrInputSampled,
                            vk::Extent2D displayExtent, float deltaTime, bool cameraCut, VkTracyContext* tracyCtx);

    // Draws display-resolution fullscreen composite (exposure + AgX/ACES tonemap or debug view) inside beginRendering.
    void recordComposite(const vk::raii::CommandBuffer& cmd, const ShaderObjects& shaderObjects,
                         vk::DeviceAddress frameRootAddress, vk::Extent2D displayExtent,
                         VkTracyContext* tracyCtx) const;

    [[nodiscard]] vk::DeviceAddress exposureBufferAddress() const noexcept { return exposureAddress; }
    [[nodiscard]] const PostProcessStats& stats() const noexcept { return lastStats; }

    PostProcessSettings settings{};

private:
    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;

    vk::raii::ShaderEXT histogramShader = nullptr;
    vk::raii::ShaderEXT adaptShader = nullptr;
    ShaderObjects::FullscreenShaderPair compositeShaders;

    // DeviceOnly 256-bin uint32 histogram (self-cleared by exposureAdaptMain each frame)
    vk::raii::Buffer histogramBuffer = nullptr;
    VmaAllocation histogramMemory = nullptr;
    vk::DeviceAddress histogramAddress = 0;

    // DeviceOnly GpuExposure (32 B, referenced via GpuFrameRoot::exposureBuffer)
    vk::raii::Buffer exposureBuffer = nullptr;
    VmaAllocation exposureMemory = nullptr;
    vk::DeviceAddress exposureAddress = 0;

    // Per-frame 32 B host readback for ImGui stats & NRD exposure-normalized demodulation
    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> exposureReadbacks;
    std::array<bool, MAX_FRAMES_IN_FLIGHT> readbackWritten{};
    bool needsInitialReset = true;
    PostProcessStats lastStats{};
};
