#pragma once

#include "core/vk_allocator.hpp"
#include "core/vk_device.hpp"
#include "core/vk_frame_sync.hpp"

#include <cstdint>
#include <filesystem>
#include <vector>

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

struct ImageStats
{
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t pixelCount = 0;
    uint64_t nonBlackPixels = 0;
    uint64_t nanCount = 0;
    uint64_t infCount = 0;
    double meanLuminance = 0.0;
    double minLuminance = 0.0;
    double maxLuminance = 0.0;
    glm::vec3 meanRgb{0.0f};
};

struct CapturedImage
{
    uint32_t width = 0;
    uint32_t height = 0;
    vk::Format format = vk::Format::eUndefined;
    // linear float RGBA [0..1] for UNORM/SRGB or raw HDR for float formats
    std::vector<glm::vec4> linearRgba;
    // 8-bit sRGB/LDR RGBA ready for PNG output
    std::vector<uint8_t> rgba8;
    ImageStats stats{};
};

// Reusable HOST_CACHED GPU->CPU readback buffer and PNG writer isolated to engine_checks.
class CheckReadback
{
public:
    CheckReadback(const Device& device, const VkAllocator& allocator);
    ~CheckReadback();

    CheckReadback(const CheckReadback&) = delete;
    CheckReadback& operator=(const CheckReadback&) = delete;
    CheckReadback(CheckReadback&&) = delete;
    CheckReadback& operator=(CheckReadback&&) = delete;

    // Ensures staging capacity for a 2D image of given dimensions/format and returns the VkBuffer handle.
    [[nodiscard]] vk::Buffer prepareBuffer(vk::Extent2D extent, vk::Format format);

    // Invalidates the mapped HOST_CACHED staging buffer after GPU copy completion and decodes pixels + stats.
    [[nodiscard]] CapturedImage readPreparedBuffer(vk::Extent2D extent, vk::Format format) const;

    // Synchronously copies an engine-owned GPU image (not an already-presented swapchain image) to CPU memory.
    [[nodiscard]] CapturedImage captureOwnedImage(const FrameSync& frameSync, vk::Image image, vk::Extent2D extent,
                                                  vk::Format format, vk::ImageLayout currentLayout);

    // Writes 8-bit RGBA PNG, creating parent directories automatically.
    [[nodiscard]] static bool savePng(const std::filesystem::path& outputPath, const CapturedImage& image);

    [[nodiscard]] static uint32_t bytesPerPixel(vk::Format format);

private:
    void releaseBuffer() noexcept;

    const Device& device;
    const VkAllocator& allocator;
    vk::raii::Buffer stagingBuffer = nullptr;
    VmaAllocation stagingMemory = nullptr;
    void* mappedData = nullptr;
    vk::DeviceSize bufferCapacity = 0;
};
