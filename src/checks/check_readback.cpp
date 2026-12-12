#include "check_readback.hpp"

#include "static_headers/logger.hpp"
#include "util/vk_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace
{
    [[nodiscard]] float halfToFloat(uint16_t bits) noexcept
    {
        const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16u;
        const uint32_t exp = (bits >> 10u) & 0x1Fu;
        const uint32_t mant = bits & 0x03FFu;

        uint32_t out = 0;
        if (exp == 0u) {
            if (mant == 0u) {
                out = sign;
            } else {
                // subnormal half -> normalized float
                uint32_t m = mant;
                int32_t e = -14;
                while ((m & 0x0400u) == 0u) {
                    m <<= 1u;
                    --e;
                }
                m &= 0x03FFu;
                out = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
            }
        } else if (exp == 31u) {
            out = sign | 0x7F800000u | (mant << 13u);
        } else {
            out = sign | ((exp + 112u) << 23u) | (mant << 13u);
        }

        float result = 0.0f;
        std::memcpy(&result, &out, sizeof(result));
        return result;
    }

    [[nodiscard]] float srgbToLinear(float c) noexcept
    {
        if (c <= 0.04045f) {
            return c / 12.92f;
        }
        return std::pow((c + 0.055f) / 1.055f, 2.4f);
    }

    [[nodiscard]] uint8_t linearToSrgbByte(float c) noexcept
    {
        if (!std::isfinite(c)) {
            return 0;
        }
        const float clamped = std::clamp(c, 0.0f, 1.0f);
        const float srgb =
            (clamped <= 0.0031308f) ? (clamped * 12.92f) : (1.055f * std::pow(clamped, 1.0f / 2.4f) - 0.055f);
        return static_cast<uint8_t>(std::lround(std::clamp(srgb, 0.0f, 1.0f) * 255.0f));
    }

    [[nodiscard]] bool isSrgbFormat(vk::Format format) noexcept
    {
        return format == vk::Format::eB8G8R8A8Srgb || format == vk::Format::eR8G8B8A8Srgb;
    }

    [[nodiscard]] bool isBgraFormat(vk::Format format) noexcept
    {
        return format == vk::Format::eB8G8R8A8Srgb || format == vk::Format::eB8G8R8A8Unorm;
    }
} // namespace

CheckReadback::CheckReadback(const Device& deviceIn, const VkAllocator& allocatorIn) :
    device(deviceIn), allocator(allocatorIn)
{
}

CheckReadback::~CheckReadback() { releaseBuffer(); }

void CheckReadback::releaseBuffer() noexcept
{
    if (*stagingBuffer != nullptr || stagingMemory != nullptr) {
        // mapped persistently via VMA_ALLOCATION_CREATE_MAPPED_BIT; vmaDestroyBuffer unmaps automatically
        destroyVmaBuffer(allocator.allocator, stagingBuffer, stagingMemory);
    }
    mappedData = nullptr;
    bufferCapacity = 0;
}

uint32_t CheckReadback::bytesPerPixel(vk::Format format)
{
    switch (format) {
    case vk::Format::eB8G8R8A8Srgb:
    case vk::Format::eB8G8R8A8Unorm:
    case vk::Format::eR8G8B8A8Srgb:
    case vk::Format::eR8G8B8A8Unorm:
        return 4;
    case vk::Format::eR16G16B16A16Sfloat:
        return 8;
    case vk::Format::eR32G32B32A32Sfloat:
        return 16;
    default:
        throw std::runtime_error(std::format("CheckReadback unsupported format: {}", vk::to_string(format)));
    }
}

vk::Buffer CheckReadback::prepareBuffer(vk::Extent2D extent, vk::Format format)
{
    const vk::DeviceSize requiredBytes =
        static_cast<vk::DeviceSize>(extent.width) * extent.height * bytesPerPixel(format);
    if (requiredBytes == 0) {
        throw std::runtime_error("CheckReadback::prepareBuffer called with empty extent");
    }
    if (requiredBytes <= bufferCapacity && *stagingBuffer != nullptr) {
        return *stagingBuffer;
    }

    releaseBuffer();

    const vk::BufferCreateInfo bufferInfo{.size = requiredBytes,
                                          .usage = vk::BufferUsageFlagBits::eTransferDst,
                                          .sharingMode = vk::SharingMode::eExclusive};
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    // random host access requests HOST_CACHED memory for fast CPU readback
    allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    allocInfo.priority = 0.25f;

    VkBuffer rawBuffer{};
    VmaAllocationInfo outInfo{};
    if (vmaCreateBuffer(allocator.allocator, bufferInfo, &allocInfo, &rawBuffer, &stagingMemory, &outInfo) !=
        VK_SUCCESS) {
        throw std::runtime_error("CheckReadback failed to allocate HOST_CACHED staging buffer");
    }
    stagingBuffer = vk::raii::Buffer(device.vkdevice, rawBuffer);
    setDebugName(device.vkdevice, stagingBuffer, "CheckReadbackBuffer");
    mappedData = outInfo.pMappedData;
    bufferCapacity = requiredBytes;
    return *stagingBuffer;
}

CapturedImage CheckReadback::readPreparedBuffer(vk::Extent2D extent, vk::Format format) const
{
    const uint64_t pixelCount = static_cast<uint64_t>(extent.width) * extent.height;
    const vk::DeviceSize byteSize = pixelCount * bytesPerPixel(format);
    if (mappedData == nullptr || byteSize > bufferCapacity) {
        throw std::runtime_error("CheckReadback::readPreparedBuffer called before prepareBuffer");
    }

    vmaInvalidateAllocation(allocator.allocator, stagingMemory, 0, byteSize);

    CapturedImage out{};
    out.width = extent.width;
    out.height = extent.height;
    out.format = format;
    out.linearRgba.resize(pixelCount);
    out.rgba8.resize(pixelCount * 4);
    out.stats.width = extent.width;
    out.stats.height = extent.height;
    out.stats.pixelCount = pixelCount;

    double sumR = 0.0;
    double sumG = 0.0;
    double sumB = 0.0;
    double sumLum = 0.0;
    double minLum = std::numeric_limits<double>::infinity();
    double maxLum = -std::numeric_limits<double>::infinity();
    uint64_t finitePixels = 0;

    const auto* bytes = static_cast<const uint8_t*>(mappedData);
    const bool bgra = isBgraFormat(format);
    const bool srgb = isSrgbFormat(format);

    for (uint64_t i = 0; i < pixelCount; ++i) {
        glm::vec4 linear{0.0f};
        uint8_t r8 = 0;
        uint8_t g8 = 0;
        uint8_t b8 = 0;
        uint8_t a8 = 255;

        if (format == vk::Format::eB8G8R8A8Srgb || format == vk::Format::eB8G8R8A8Unorm ||
            format == vk::Format::eR8G8B8A8Srgb || format == vk::Format::eR8G8B8A8Unorm) {
            const uint8_t c0 = bytes[i * 4 + 0];
            const uint8_t c1 = bytes[i * 4 + 1];
            const uint8_t c2 = bytes[i * 4 + 2];
            const uint8_t c3 = bytes[i * 4 + 3];
            r8 = bgra ? c2 : c0;
            g8 = c1;
            b8 = bgra ? c0 : c2;
            a8 = c3;
            const float rf = static_cast<float>(r8) / 255.0f;
            const float gf = static_cast<float>(g8) / 255.0f;
            const float bf = static_cast<float>(b8) / 255.0f;
            const float af = static_cast<float>(a8) / 255.0f;
            linear =
                srgb ? glm::vec4(srgbToLinear(rf), srgbToLinear(gf), srgbToLinear(bf), af) : glm::vec4(rf, gf, bf, af);
        } else if (format == vk::Format::eR16G16B16A16Sfloat) {
            uint16_t h[4]{};
            std::memcpy(h, bytes + i * 8, sizeof(h));
            linear = glm::vec4(halfToFloat(h[0]), halfToFloat(h[1]), halfToFloat(h[2]), halfToFloat(h[3]));
            r8 = linearToSrgbByte(linear.r);
            g8 = linearToSrgbByte(linear.g);
            b8 = linearToSrgbByte(linear.b);
            a8 = static_cast<uint8_t>(std::lround(std::clamp(linear.a, 0.0f, 1.0f) * 255.0f));
        } else if (format == vk::Format::eR32G32B32A32Sfloat) {
            std::memcpy(&linear, bytes + i * 16, sizeof(linear));
            r8 = linearToSrgbByte(linear.r);
            g8 = linearToSrgbByte(linear.g);
            b8 = linearToSrgbByte(linear.b);
            a8 = static_cast<uint8_t>(std::lround(std::clamp(linear.a, 0.0f, 1.0f) * 255.0f));
        }

        out.linearRgba[i] = linear;
        out.rgba8[i * 4 + 0] = r8;
        out.rgba8[i * 4 + 1] = g8;
        out.rgba8[i * 4 + 2] = b8;
        out.rgba8[i * 4 + 3] = a8;

        bool hasNan = false;
        bool hasInf = false;
        for (int c = 0; c < 3; ++c) {
            if (std::isnan(linear[c])) {
                hasNan = true;
            } else if (std::isinf(linear[c])) {
                hasInf = true;
            }
        }
        if (hasNan) {
            ++out.stats.nanCount;
            continue;
        }
        if (hasInf) {
            ++out.stats.infCount;
            continue;
        }

        // Rec.709 luminance in linear RGB
        const double lum = 0.2126 * linear.r + 0.7152 * linear.g + 0.0722 * linear.b;
        if (linear.r > 1e-4f || linear.g > 1e-4f || linear.b > 1e-4f) {
            ++out.stats.nonBlackPixels;
        }
        sumR += linear.r;
        sumG += linear.g;
        sumB += linear.b;
        sumLum += lum;
        minLum = std::min(minLum, lum);
        maxLum = std::max(maxLum, lum);
        ++finitePixels;
    }

    if (finitePixels > 0) {
        const double inv = 1.0 / static_cast<double>(finitePixels);
        out.stats.meanLuminance = sumLum * inv;
        out.stats.minLuminance = minLum;
        out.stats.maxLuminance = maxLum;
        out.stats.meanRgb =
            glm::vec3(static_cast<float>(sumR * inv), static_cast<float>(sumG * inv), static_cast<float>(sumB * inv));
    }

    return out;
}

CapturedImage CheckReadback::captureOwnedImage(const FrameSync& frameSync, vk::Image image, vk::Extent2D extent,
                                               vk::Format format, vk::ImageLayout currentLayout)
{
    const vk::Buffer dstBuffer = prepareBuffer(extent, format);

    const vk::CommandBufferAllocateInfo allocInfo{
        .commandPool = *frameSync.commandPool, .level = vk::CommandBufferLevel::ePrimary, .commandBufferCount = 1};
    vk::raii::CommandBuffers cmds(device.vkdevice, allocInfo);
    vk::raii::CommandBuffer& cmd = cmds.front();

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
    cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});

    transitionImageLayout(&cmd, image, currentLayout, vk::ImageLayout::eTransferSrcOptimal, colorRange,
                          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vk::PipelineStageFlagBits2::eAllCommands,
                          vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eMemoryWrite,
                          vk::AccessFlagBits2::eTransferRead);

    const vk::BufferImageCopy region{.bufferOffset = 0,
                                     .bufferRowLength = 0,
                                     .bufferImageHeight = 0,
                                     .imageSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                                          .mipLevel = 0,
                                                          .baseArrayLayer = 0,
                                                          .layerCount = 1},
                                     .imageOffset = {0, 0, 0},
                                     .imageExtent = {extent.width, extent.height, 1}};
    cmd.copyImageToBuffer(image, vk::ImageLayout::eTransferSrcOptimal, dstBuffer, region);

    transitionImageLayout(&cmd, image, vk::ImageLayout::eTransferSrcOptimal, currentLayout, colorRange,
                          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vk::PipelineStageFlagBits2::eCopy,
                          vk::PipelineStageFlagBits2::eAllCommands, vk::AccessFlagBits2::eTransferRead,
                          vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite);

    submitAndWait(cmd, device.graphicsQueue);
    return readPreparedBuffer(extent, format);
}

bool CheckReadback::savePng(const std::filesystem::path& outputPath, const CapturedImage& image)
{
    if (image.width == 0 || image.height == 0 ||
        image.rgba8.size() < static_cast<size_t>(image.width) * image.height * 4) {
        logError("CheckReadback::savePng called with empty image", "Checks");
        return false;
    }

    std::error_code ec;
    if (outputPath.has_parent_path()) {
        std::filesystem::create_directories(outputPath.parent_path(), ec);
        if (ec) {
            logError(std::format("Failed to create check output directory '{}': {}", outputPath.parent_path().string(),
                                 ec.message()),
                     "Checks");
            return false;
        }
    }

    const int stride = static_cast<int>(image.width * 4);
    const int ok = stbi_write_png(outputPath.string().c_str(), static_cast<int>(image.width),
                                  static_cast<int>(image.height), 4, image.rgba8.data(), stride);
    if (ok == 0) {
        logError(std::format("stbi_write_png failed for '{}'", outputPath.string()), "Checks");
        return false;
    }
    return true;
}
