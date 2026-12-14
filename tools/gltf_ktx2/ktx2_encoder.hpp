#pragma once

#include "core/texture_color_space.hpp"

#include <ktx.h>
#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

// Shared KTX2 BC7 (sRGB/linear) and BC5 (normal map) encoder callable offline (gltf_ktx2) and at runtime (AssetCache).
enum class Ktx2EncodeTarget : uint8_t
{
    Bc7Srgb = 0,
    Bc7Unorm = 1,
    Bc5Normal = 2,
};

struct Ktx2EncodeOptions
{
    uint32_t uastcLevel = KTX_PACK_UASTC_LEVEL_DEFAULT;
    uint32_t zstdLevel = 0;
};

struct RgbaMipLevel
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba;
};

struct Ktx2MipSlice
{
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
};

// Raw GPU-ready block-compressed mip chain (suitable for GDeflate paging and Vulkan hostImageCopy / buffer-to-image).
struct EncodedBcTexture
{
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<Ktx2MipSlice> mips;
    std::vector<uint8_t> data;

    [[nodiscard]] bool isValid() const noexcept
    {
        return format != VK_FORMAT_UNDEFINED && width > 0u && height > 0u && !mips.empty() && !data.empty();
    }
};

struct Ktx2Deleter
{
    void operator()(ktxTexture2* texture) const noexcept;
};
using Ktx2Ptr = std::unique_ptr<ktxTexture2, Ktx2Deleter>;

// Thread-safe one-time Basis encoder/transcoder warmup (libktx init guard is a plain static bool).
void warmUpKtx2BasisEncoder();

// Returns the expected Vulkan block-compressed format for a target.
[[nodiscard]] constexpr VkFormat ktx2TargetVkFormat(Ktx2EncodeTarget target) noexcept
{
    switch (target) {
    case Ktx2EncodeTarget::Bc7Srgb:
        return VK_FORMAT_BC7_SRGB_BLOCK;
    case Ktx2EncodeTarget::Bc7Unorm:
        return VK_FORMAT_BC7_UNORM_BLOCK;
    case Ktx2EncodeTarget::Bc5Normal:
        return VK_FORMAT_BC5_UNORM_BLOCK;
    }
    return VK_FORMAT_BC7_UNORM_BLOCK;
}

// 2x2 box-filter mip chain: sRGB color averaged in linear light, normal maps renormalized per level.
[[nodiscard]] std::vector<RgbaMipLevel> buildRgba8MipChain(std::span<const uint8_t> rgba0, uint32_t width,
                                                           uint32_t height, TextureColorSpace space, bool normalMap);

// Encodes an already-built RGBA8 mip chain into a KTX2 texture (UASTC -> BC7 or BC5 -> optional zstd).
[[nodiscard]] Ktx2Ptr encodeKtx2FromMipChain(std::span<const RgbaMipLevel> levels, Ktx2EncodeTarget target,
                                             const Ktx2EncodeOptions& options = {});

// Convenience wrapper: generates mips from RGBA8 level 0 and encodes to KTX2.
[[nodiscard]] Ktx2Ptr encodeKtx2FromRgba8(std::span<const uint8_t> rgba0, uint32_t width, uint32_t height,
                                          Ktx2EncodeTarget target, const Ktx2EncodeOptions& options = {});

// Encodes RGBA8 level 0 directly into raw GPU-ready BC7/BC5 mip bytes (no zstd; ready for GDeflate 1.0 paging).
[[nodiscard]] EncodedBcTexture encodeBcMipChainFromRgba8(std::span<const uint8_t> rgba0, uint32_t width,
                                                         uint32_t height, Ktx2EncodeTarget target,
                                                         uint32_t uastcLevel = KTX_PACK_UASTC_LEVEL_FASTEST);

// Extracts raw GPU-ready mip bytes from an already-compressed 2D KTX2 file (inflating zstd if present).
[[nodiscard]] EncodedBcTexture extractBcMipChainFromKtx2File(const std::filesystem::path& ktxPath);
