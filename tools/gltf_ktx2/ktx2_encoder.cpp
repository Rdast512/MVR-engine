#include "ktx2_encoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <mutex>
#include <stdexcept>
#include <string_view>

namespace
{
    void checkKtx(KTX_error_code code, std::string_view what)
    {
        if (code != KTX_SUCCESS) {
            throw std::runtime_error(std::format("{} failed: {}", what, ktxErrorString(code)));
        }
    }

    float srgbToLinear(float c) noexcept { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }

    uint8_t linearToSrgb8(float c) noexcept
    {
        c = std::clamp(c, 0.0f, 1.0f);
        const float s = c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
        return static_cast<uint8_t>(std::lround(s * 255.0f));
    }

    uint8_t toUnorm8(float c) noexcept { return static_cast<uint8_t>(std::lround(std::clamp(c, 0.0f, 1.0f) * 255.0f)); }

    RgbaMipLevel downsampleLevel(const RgbaMipLevel& src, TextureColorSpace space, bool normalMap)
    {
        static const std::array<float, 256> kSrgbLut = []
        {
            std::array<float, 256> lut{};
            for (int i = 0; i < 256; ++i) {
                lut[static_cast<size_t>(i)] = srgbToLinear(static_cast<float>(i) / 255.0f);
            }
            return lut;
        }();

        RgbaMipLevel dst{.width = std::max(1u, src.width / 2u), .height = std::max(1u, src.height / 2u), .rgba = {}};
        dst.rgba.resize(static_cast<size_t>(dst.width) * dst.height * 4u);
        for (uint32_t y = 0; y < dst.height; ++y) {
            for (uint32_t x = 0; x < dst.width; ++x) {
                const uint32_t x0 = std::min(2u * x, src.width - 1u);
                const uint32_t x1 = std::min(2u * x + 1u, src.width - 1u);
                const uint32_t y0 = std::min(2u * y, src.height - 1u);
                const uint32_t y1 = std::min(2u * y + 1u, src.height - 1u);
                const std::array<const uint8_t*, 4> taps = {
                    &src.rgba[(static_cast<size_t>(y0) * src.width + x0) * 4u],
                    &src.rgba[(static_cast<size_t>(y0) * src.width + x1) * 4u],
                    &src.rgba[(static_cast<size_t>(y1) * src.width + x0) * 4u],
                    &src.rgba[(static_cast<size_t>(y1) * src.width + x1) * 4u],
                };
                std::array<float, 4> sum{};
                for (const uint8_t* tap : taps) {
                    for (int c = 0; c < 4; ++c) {
                        const bool srgbChannel = (space == TextureColorSpace::Srgb) && c < 3;
                        const float unorm = static_cast<float>(tap[c]) / 255.0f;
                        sum[static_cast<size_t>(c)] +=
                            srgbChannel ? kSrgbLut[tap[c]] : (normalMap && c < 3 ? unorm * 2.0f - 1.0f : unorm);
                    }
                }
                uint8_t* out = &dst.rgba[(static_cast<size_t>(y) * dst.width + x) * 4u];
                if (normalMap) {
                    const float len = std::sqrt(sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]);
                    const float inv = len > 0.0f ? 1.0f / len : 0.0f;
                    for (int c = 0; c < 3; ++c) {
                        out[c] = toUnorm8(sum[static_cast<size_t>(c)] * inv * 0.5f + 0.5f);
                    }
                } else {
                    for (int c = 0; c < 3; ++c) {
                        out[c] = (space == TextureColorSpace::Srgb) ? linearToSrgb8(sum[static_cast<size_t>(c)] * 0.25f)
                                                                    : toUnorm8(sum[static_cast<size_t>(c)] * 0.25f);
                    }
                }
                out[3] = toUnorm8(sum[3] * 0.25f);
            }
        }
        return dst;
    }

    Ktx2Ptr createKtx2(VkFormat format, uint32_t width, uint32_t height, uint32_t levels)
    {
        ktxTextureCreateInfo createInfo{};
        createInfo.vkFormat = format;
        createInfo.baseWidth = width;
        createInfo.baseHeight = height;
        createInfo.baseDepth = 1u;
        createInfo.numDimensions = 2u;
        createInfo.numLevels = levels;
        createInfo.numLayers = 1u;
        createInfo.numFaces = 1u;
        createInfo.isArray = KTX_FALSE;
        createInfo.generateMipmaps = KTX_FALSE;

        ktxTexture2* raw = nullptr;
        checkKtx(ktxTexture2_Create(&createInfo, KTX_TEXTURE_CREATE_ALLOC_STORAGE, &raw), "ktxTexture2_Create");
        return Ktx2Ptr(raw);
    }

    EncodedBcTexture extractMipChain(ktxTexture2* texture)
    {
        EncodedBcTexture out{};
        out.format = static_cast<VkFormat>(texture->vkFormat);
        out.width = texture->baseWidth;
        out.height = texture->baseHeight;
        out.mips.reserve(texture->numLevels);

        const uint8_t* srcData = ktxTexture_GetData(ktxTexture(texture));
        uint64_t totalBytes = 0;
        for (uint32_t level = 0; level < texture->numLevels; ++level) {
            const ktx_size_t levelSize = ktxTexture_GetImageSize(ktxTexture(texture), level);
            out.mips.push_back(Ktx2MipSlice{
                .width = std::max(1u, out.width >> level),
                .height = std::max(1u, out.height >> level),
                .offset = totalBytes,
                .size = static_cast<uint64_t>(levelSize),
            });
            totalBytes += static_cast<uint64_t>(levelSize);
        }

        out.data.resize(static_cast<size_t>(totalBytes));
        for (uint32_t level = 0; level < texture->numLevels; ++level) {
            ktx_size_t srcOffset = 0;
            checkKtx(ktxTexture2_GetImageOffset(texture, level, 0u, 0u, &srcOffset), "ktxTexture2_GetImageOffset");
            std::memcpy(out.data.data() + out.mips[level].offset, srcData + srcOffset,
                        static_cast<size_t>(out.mips[level].size));
        }
        return out;
    }
} // namespace

void Ktx2Deleter::operator()(ktxTexture2* texture) const noexcept
{
    if (texture != nullptr) {
        ktxTexture_Destroy(ktxTexture(texture));
    }
}

void warmUpKtx2BasisEncoder()
{
    static std::once_flag once;
    std::call_once(once,
                   []
                   {
                       const std::vector<uint8_t> tiny(4u * 4u * 4u, 128u);
                       const std::array<RgbaMipLevel, 1> level{RgbaMipLevel{.width = 4u, .height = 4u, .rgba = tiny}};
                       const Ktx2EncodeOptions opts{.uastcLevel = KTX_PACK_UASTC_LEVEL_FASTEST, .zstdLevel = 0u};
                       (void)encodeKtx2FromMipChain(level, Ktx2EncodeTarget::Bc7Unorm, opts);
                   });
}

std::vector<RgbaMipLevel> buildRgba8MipChain(std::span<const uint8_t> rgba0, uint32_t width, uint32_t height,
                                             TextureColorSpace space, bool normalMap)
{
    const size_t expected = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    if (width == 0u || height == 0u || rgba0.size() < expected) {
        throw std::invalid_argument("buildRgba8MipChain: invalid RGBA8 dimensions or buffer size");
    }
    std::vector<RgbaMipLevel> levels;
    levels.push_back(RgbaMipLevel{
        .width = width,
        .height = height,
        .rgba = std::vector<uint8_t>(rgba0.begin(), rgba0.begin() + static_cast<std::ptrdiff_t>(expected)),
    });
    while (levels.back().width > 1u || levels.back().height > 1u) {
        levels.push_back(downsampleLevel(levels.back(), space, normalMap));
    }
    return levels;
}

Ktx2Ptr encodeKtx2FromMipChain(std::span<const RgbaMipLevel> levels, Ktx2EncodeTarget target,
                               const Ktx2EncodeOptions& options)
{
    if (levels.empty()) {
        throw std::invalid_argument("encodeKtx2FromMipChain: empty mip chain");
    }

    const bool isSrgb = (target == Ktx2EncodeTarget::Bc7Srgb);
    const bool isBc5Normal = (target == Ktx2EncodeTarget::Bc5Normal);
    Ktx2Ptr texture = createKtx2(isSrgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, levels[0].width,
                                 levels[0].height, static_cast<uint32_t>(levels.size()));
    for (uint32_t level = 0; level < levels.size(); ++level) {
        checkKtx(ktxTexture_SetImageFromMemory(ktxTexture(texture.get()), level, 0u, 0u, levels[level].rgba.data(),
                                               levels[level].rgba.size()),
                 "ktxTexture_SetImageFromMemory");
    }

    ktxBasisParams params{};
    params.structSize = sizeof(params);
    params.uastc = KTX_TRUE;
    params.threadCount = 1u; // parallelism is across images
    params.uastcFlags = options.uastcLevel;
    // normalMap applies RRRG swizzle + disables RDO so KTX_TTF_BC5_RG emits exact (X, Y) in (R, G)
    params.normalMap = isBc5Normal ? KTX_TRUE : KTX_FALSE;
    checkKtx(ktxTexture2_CompressBasisEx(texture.get(), &params), "ktxTexture2_CompressBasisEx");

    const ktx_transcode_fmt_e transcodeFmt = isBc5Normal ? KTX_TTF_BC5_RG : KTX_TTF_BC7_RGBA;
    checkKtx(ktxTexture2_TranscodeBasis(texture.get(), transcodeFmt, KTX_TF_HIGH_QUALITY),
             "ktxTexture2_TranscodeBasis");

    if (options.zstdLevel > 0u) {
        checkKtx(ktxTexture2_DeflateZstd(texture.get(), options.zstdLevel), "ktxTexture2_DeflateZstd");
    }

    const VkFormat expected = ktx2TargetVkFormat(target);
    if (texture->vkFormat != static_cast<uint32_t>(expected)) {
        throw std::runtime_error(std::format("unexpected KTX2 output vkFormat {} (expected {})", texture->vkFormat,
                                             static_cast<uint32_t>(expected)));
    }
    return texture;
}

Ktx2Ptr encodeKtx2FromRgba8(std::span<const uint8_t> rgba0, uint32_t width, uint32_t height, Ktx2EncodeTarget target,
                            const Ktx2EncodeOptions& options)
{
    const TextureColorSpace space =
        (target == Ktx2EncodeTarget::Bc7Srgb) ? TextureColorSpace::Srgb : TextureColorSpace::Linear;
    const bool normalMap = (target == Ktx2EncodeTarget::Bc5Normal);
    const std::vector<RgbaMipLevel> levels = buildRgba8MipChain(rgba0, width, height, space, normalMap);
    return encodeKtx2FromMipChain(levels, target, options);
}

EncodedBcTexture encodeBcMipChainFromRgba8(std::span<const uint8_t> rgba0, uint32_t width, uint32_t height,
                                           Ktx2EncodeTarget target, uint32_t uastcLevel)
{
    const Ktx2EncodeOptions opts{.uastcLevel = uastcLevel, .zstdLevel = 0u};
    const Ktx2Ptr texture = encodeKtx2FromRgba8(rgba0, width, height, target, opts);
    return extractMipChain(texture.get());
}

EncodedBcTexture extractBcMipChainFromKtx2File(const std::filesystem::path& ktxPath)
{
    ktxTexture2* raw = nullptr;
    checkKtx(ktxTexture2_CreateFromNamedFile(ktxPath.string().c_str(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &raw),
             "ktxTexture2_CreateFromNamedFile");
    const Ktx2Ptr texture(raw);
    if (texture->numDimensions != 2u || texture->numLayers != 1u || texture->numFaces != 1u ||
        ktxTexture2_NeedsTranscoding(texture.get())) {
        throw std::runtime_error(std::format("unsupported KTX2 file '{}'", ktxPath.string()));
    }
    return extractMipChain(texture.get());
}
