#include "texture_manager.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <stdexcept>
#include "stb_image.h"
#include "tiny_gltf_v3.h"

TextureManager::TextureManager(Device& deviceWrapper, const VkAllocator& allocator,
                               DescriptorManager& descriptorManager, RetireQueue& retireQueue) :
    deviceWrapper(deviceWrapper), allocator(allocator), descriptorManager(descriptorManager), retireQueue(retireQueue),
    physicalDevice(deviceWrapper.physicalDevice), device(deviceWrapper.vkdevice),
    graphicsQueue(deviceWrapper.graphicsQueue), graphicsQueueFamilyIndex(deviceWrapper.graphicsIndex)
{
    logInfo("Constructor started", "TextureManager");
    vk::CommandPoolCreateInfo poolInfo{.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                       .queueFamilyIndex = graphicsQueueFamilyIndex};
    commandPool = vk::raii::CommandPool(device, poolInfo);
}

std::string TextureManager::resolvePath(std::string_view path)
{
    std::filesystem::path fsPath(path);

    if (fsPath.is_absolute()) {
        return fsPath.string();
    }

    // CWD, not the exe dir: assets are addressed relative to the launch directory
    const std::filesystem::path resolved = std::filesystem::current_path() / fsPath;

    if (std::filesystem::exists(resolved)) {
        logDebug(std::format("Resolved path: {} -> {}", path, resolved.string()), "TextureManager");
        return resolved.string();
    }

    // let the loader fail with a more informative error
    logInfo(std::format("Path not found relative to CWD: {}; trying original", path), "TextureManager");
    return std::string(path);
}

// heap slots are not freed: the DescriptorManager is destroyed first
TextureManager::~TextureManager()
{
    logInfo("Destructor called", "TextureManager");

    for (auto& [heapIndex, entry] : heapEntries) {
        destroyImage(loadedTextures.at(entry.cacheKey));
    }
    heapEntries.clear();
    loadedTextures.clear();
    logInfo("Resources destroyed", "TextureManager");
}

// ── format-detecting texture loader ─────────────────────────

namespace
{

    enum class TextureFormat
    {
        Ktx,
        Png,
        Unknown
    };

    // KTX images are host-copied straight into the layout their heap descriptor declares
    constexpr vk::ImageLayout kKtxSampledLayout = vk::ImageLayout::eShaderReadOnlyOptimal;

    // clamps sampling to level 0 for non-mipmapped min filters
    constexpr float kNoMipMaxLod = 0.25f;

    TextureFormat detectFormat(std::string_view path)
    {
        const auto dot = path.rfind('.');
        if (dot == std::string_view::npos) {
            return TextureFormat::Unknown;
        }

        const std::string_view ext = path.substr(dot);
        if (ext == ".ktx" || ext == ".ktx2") {
            return TextureFormat::Ktx;
        }
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp") {
            return TextureFormat::Png;
        }
        return TextureFormat::Unknown;
    }

    bool containsImageLayout(const std::vector<vk::ImageLayout>& layouts, vk::ImageLayout layout)
    {
        return std::ranges::find(layouts, layout) != layouts.end();
    }

    // HOST_TRANSFER makes GENERAL as cheap as OPTIMAL for host copies / later sample.
    // other host-transition dests (TRANSFER_DST, SHADER_READ_ONLY) add no benefit.
    vk::ImageLayout stbHostCopyDstLayout(const vk::raii::PhysicalDevice& physicalDevice,
                                         const HardwareCapabilities& capabilities, vk::Format format)
    {
        const auto formatChain =
            physicalDevice.getFormatProperties2<vk::FormatProperties2, vk::FormatProperties3>(format);
        if (!(formatChain.get<vk::FormatProperties3>().optimalTilingFeatures &
              vk::FormatFeatureFlagBits2::eHostImageTransfer)) {
            throw std::runtime_error("RGBA8 format lacks HOST_IMAGE_TRANSFER");
        }

        if (!containsImageLayout(capabilities.hostImageCopyDstLayouts, vk::ImageLayout::eGeneral)) {
            throw std::runtime_error("host image copy dest layouts missing GENERAL");
        }

        const vk::PhysicalDeviceImageFormatInfo2 formatInfo{
            .format = format,
            .type = vk::ImageType::e2D,
            .tiling = vk::ImageTiling::eOptimal,
            .usage = vk::ImageUsageFlagBits::eHostTransfer | vk::ImageUsageFlagBits::eTransferSrc |
                vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
        };
        const auto perfChain =
            physicalDevice
                .getImageFormatProperties2<vk::ImageFormatProperties2, vk::HostImageCopyDevicePerformanceQuery>(
                    formatInfo);
        const auto& perf = perfChain.get<vk::HostImageCopyDevicePerformanceQuery>();
        logInfo(std::format("hostImageCopy perf ({}): optimalDeviceAccess={} identicalMemoryLayout={}",
                            vk::to_string(format), static_cast<bool>(perf.optimalDeviceAccess),
                            static_cast<bool>(perf.identicalMemoryLayout)),
                "TextureManager");
        if (!perf.optimalDeviceAccess) {
            logInfo("HOST_TRANSFER may be slower to sample than a non-host-transfer image", "TextureManager");
        }

        // mip chain is built with linear blits
        const vk::FormatProperties formatProperties = physicalDevice.getFormatProperties2(format).formatProperties;
        if (!(formatProperties.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImageFilterLinear)) {
            throw std::runtime_error("Texture image format does not support linear blitting!");
        }

        return vk::ImageLayout::eGeneral;
    }

    using KtxTexturePtr = std::unique_ptr<ktxTexture2, decltype(&ktxTexture2_Destroy)>;

    // typed ktxTexture2 API: the generic ktxTexture_* vtable calls trip UBSan function-type checks
    // zstd levels are inflated on load
    KtxTexturePtr openKtx2(const std::string& path)
    {
        ktxTexture2* rawTexture = nullptr;
        if (ktxTexture2_CreateFromNamedFile(path.c_str(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &rawTexture) !=
                KTX_SUCCESS ||
            !rawTexture) {
            throw std::runtime_error("Failed to load KTX2 texture: " + path);
        }
        KtxTexturePtr texture(rawTexture, &ktxTexture2_Destroy);

        if (texture->numDimensions != 2 || texture->numLayers != 1 || texture->numFaces != 1 ||
            ktxTexture2_NeedsTranscoding(texture.get())) {
            throw std::runtime_error("Unsupported KTX2 texture (expected 2D, single layer, not Basis): " + path);
        }
        return texture;
    }

    constexpr std::array<uint16_t, 64> kBc7Partition2Mask = {
        0xccccu, 0x8888u, 0xeeeeu, 0xecc8u, 0xc880u, 0xfeecu, 0xfec8u, 0xec80u, 0xc800u, 0xffecu, 0xfe80u,
        0xe800u, 0xffe8u, 0xff00u, 0xfff0u, 0xf000u, 0xf710u, 0x008eu, 0x7100u, 0x08ceu, 0x008cu, 0x7310u,
        0x3100u, 0x8cceu, 0x088cu, 0x3110u, 0x6666u, 0x366cu, 0x17e8u, 0x0ff0u, 0x718eu, 0x399cu, 0xaaaau,
        0xf0f0u, 0x5a5au, 0x33ccu, 0x3c3cu, 0x55aau, 0x9696u, 0xa55au, 0x73ceu, 0x13c8u, 0x324cu, 0x3bdcu,
        0x6996u, 0xc33cu, 0x9966u, 0x0660u, 0x0272u, 0x04e4u, 0x4e40u, 0x2720u, 0xc936u, 0x936cu, 0x39c6u,
        0x639cu, 0x9336u, 0x9cc6u, 0x817eu, 0xe718u, 0xccf0u, 0x0fccu, 0x7744u, 0xee22u,
    };

    constexpr std::array<uint8_t, 64> kBc7AnchorIndex2 = {
        15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2,  8, 2,  2, 8,
        8,  15, 2,  8,  2,  2,  8,  8,  2,  2,  15, 15, 6,  8,  2,  8,  15, 15, 2, 8,  2, 2,
        2,  15, 15, 6,  6,  2,  6,  8,  15, 15, 2,  2,  15, 15, 15, 15, 15, 2,  2, 15,
    };

    constexpr std::array<uint32_t, 4> kBc7Weights2 = {0u, 21u, 43u, 64u};
    constexpr std::array<uint32_t, 8> kBc7Weights3 = {0u, 9u, 18u, 27u, 37u, 46u, 55u, 64u};
    constexpr std::array<uint32_t, 16> kBc7Weights4 = {0u,  4u,  9u,  13u, 17u, 21u, 26u, 30u,
                                                       34u, 38u, 43u, 47u, 51u, 55u, 60u, 64u};

    [[nodiscard]] uint32_t bc7ReadBits(uint64_t lo, uint64_t hi, uint32_t& pos, uint32_t count) noexcept
    {
        uint32_t value = 0;
        if (pos < 64u) {
            value = static_cast<uint32_t>((lo >> pos) & ((1ULL << count) - 1ULL));
            if (pos + count > 64u) {
                const uint32_t lowBits = 64u - pos;
                value |= static_cast<uint32_t>((hi & ((1ULL << (count - lowBits)) - 1ULL)) << lowBits);
            }
        } else {
            value = static_cast<uint32_t>((hi >> (pos - 64u)) & ((1ULL << count) - 1ULL));
        }
        pos += count;
        return value;
    }

    [[nodiscard]] uint8_t bc7Interpolate(uint32_t e0, uint32_t e1, uint32_t weight) noexcept
    {
        return static_cast<uint8_t>(((64u - weight) * e0 + weight * e1 + 32u) >> 6u);
    }

    // Khronos Data Format Spec §22: extracts 4x4 UNORM8 alpha values from a 16-byte BC7 block.
    void decodeBc7AlphaBlock(const uint8_t* block, std::array<uint8_t, 16>& outAlpha) noexcept
    {
        uint64_t lo = 0;
        uint64_t hi = 0;
        std::memcpy(&lo, block, sizeof(uint64_t));
        std::memcpy(&hi, block + sizeof(uint64_t), sizeof(uint64_t));

        const uint8_t modeByte = static_cast<uint8_t>(lo & 0xffu);
        if (modeByte == 0u) {
            outAlpha.fill(0u);
            return;
        }
        const uint32_t mode = static_cast<uint32_t>(std::countr_zero(modeByte));
        if (mode <= 3u) {
            outAlpha.fill(255u);
            return;
        }

        uint32_t pos = mode + 1u;
        if (mode == 4u) {
            const uint32_t rotation = bc7ReadBits(lo, hi, pos, 2u);
            const uint32_t idxMode = bc7ReadBits(lo, hi, pos, 1u);
            std::array<uint32_t, 6> rgb{};
            for (uint32_t& c : rgb) {
                const uint32_t v = bc7ReadBits(lo, hi, pos, 5u);
                c = (v << 3u) | (v >> 2u);
            }
            const uint32_t a0Raw = bc7ReadBits(lo, hi, pos, 6u);
            const uint32_t a1Raw = bc7ReadBits(lo, hi, pos, 6u);
            const uint32_t a0 = (a0Raw << 2u) | (a0Raw >> 4u);
            const uint32_t a1 = (a1Raw << 2u) | (a1Raw >> 4u);

            std::array<uint8_t, 16> idx2{};
            for (uint32_t t = 0; t < 16u; ++t) {
                idx2[t] = static_cast<uint8_t>(bc7ReadBits(lo, hi, pos, t == 0u ? 1u : 2u));
            }
            std::array<uint8_t, 16> idx3{};
            for (uint32_t t = 0; t < 16u; ++t) {
                idx3[t] = static_cast<uint8_t>(bc7ReadBits(lo, hi, pos, t == 0u ? 2u : 3u));
            }

            const bool useRotatedColor = rotation != 0u;
            const uint32_t e0 = useRotatedColor ? rgb[(rotation - 1u) * 2u] : a0;
            const uint32_t e1 = useRotatedColor ? rgb[(rotation - 1u) * 2u + 1u] : a1;
            const bool use3Bit = useRotatedColor ? (idxMode != 0u) : (idxMode == 0u);
            for (uint32_t t = 0; t < 16u; ++t) {
                const uint32_t w = use3Bit ? kBc7Weights3[idx3[t]] : kBc7Weights2[idx2[t]];
                outAlpha[t] = bc7Interpolate(e0, e1, w);
            }
            return;
        }

        if (mode == 5u) {
            const uint32_t rotation = bc7ReadBits(lo, hi, pos, 2u);
            std::array<uint32_t, 6> rgb{};
            for (uint32_t& c : rgb) {
                const uint32_t v = bc7ReadBits(lo, hi, pos, 7u);
                c = (v << 1u) | (v >> 6u);
            }
            const uint32_t a0 = bc7ReadBits(lo, hi, pos, 8u);
            const uint32_t a1 = bc7ReadBits(lo, hi, pos, 8u);

            std::array<uint8_t, 16> colorIdx{};
            for (uint32_t t = 0; t < 16u; ++t) {
                colorIdx[t] = static_cast<uint8_t>(bc7ReadBits(lo, hi, pos, t == 0u ? 1u : 2u));
            }
            std::array<uint8_t, 16> alphaIdx{};
            for (uint32_t t = 0; t < 16u; ++t) {
                alphaIdx[t] = static_cast<uint8_t>(bc7ReadBits(lo, hi, pos, t == 0u ? 1u : 2u));
            }

            const bool useRotatedColor = rotation != 0u;
            const uint32_t e0 = useRotatedColor ? rgb[(rotation - 1u) * 2u] : a0;
            const uint32_t e1 = useRotatedColor ? rgb[(rotation - 1u) * 2u + 1u] : a1;
            const auto& idx = useRotatedColor ? colorIdx : alphaIdx;
            for (uint32_t t = 0; t < 16u; ++t) {
                outAlpha[t] = bc7Interpolate(e0, e1, kBc7Weights2[idx[t]]);
            }
            return;
        }

        if (mode == 6u) {
            pos += 42u; // skip RGB endpoints (6 x 7 bits)
            const uint32_t a0 = bc7ReadBits(lo, hi, pos, 7u);
            const uint32_t a1 = bc7ReadBits(lo, hi, pos, 7u);
            const uint32_t p0 = bc7ReadBits(lo, hi, pos, 1u);
            const uint32_t p1 = bc7ReadBits(lo, hi, pos, 1u);
            const uint32_t e0 = (a0 << 1u) | p0;
            const uint32_t e1 = (a1 << 1u) | p1;
            for (uint32_t t = 0; t < 16u; ++t) {
                const uint32_t idx = bc7ReadBits(lo, hi, pos, t == 0u ? 3u : 4u);
                outAlpha[t] = bc7Interpolate(e0, e1, kBc7Weights4[idx]);
            }
            return;
        }

        // mode 7: 2 subsets, 5-bit alpha endpoints + 1 p-bit each, 2-bit indices
        const uint32_t partition = bc7ReadBits(lo, hi, pos, 6u);
        pos += 60u; // skip RGB endpoints (12 x 5 bits)
        std::array<uint32_t, 4> aRaw{};
        for (uint32_t& v : aRaw) {
            v = bc7ReadBits(lo, hi, pos, 5u);
        }
        std::array<uint32_t, 4> endpoints{};
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t pBit = bc7ReadBits(lo, hi, pos, 1u);
            const uint32_t v6 = (aRaw[i] << 1u) | pBit;
            endpoints[i] = (v6 << 2u) | (v6 >> 4u);
        }
        const uint16_t partMask = kBc7Partition2Mask[partition];
        const uint32_t anchor2 = kBc7AnchorIndex2[partition];
        for (uint32_t t = 0; t < 16u; ++t) {
            const uint32_t idx = bc7ReadBits(lo, hi, pos, (t == 0u || t == anchor2) ? 1u : 2u);
            const uint32_t subset = (partMask >> t) & 1u;
            outAlpha[t] = bc7Interpolate(endpoints[subset * 2u], endpoints[subset * 2u + 1u], kBc7Weights2[idx]);
        }
    }

    void decodeBc3AlphaBlock(const uint8_t* block, std::array<uint8_t, 16>& outAlpha) noexcept
    {
        std::array<uint8_t, 8> palette{};
        palette[0] = block[0];
        palette[1] = block[1];
        if (palette[0] > palette[1]) {
            for (uint32_t i = 1; i <= 6u; ++i) {
                palette[i + 1u] = static_cast<uint8_t>(((7u - i) * palette[0] + i * palette[1] + 3u) / 7u);
            }
        } else {
            for (uint32_t i = 1; i <= 4u; ++i) {
                palette[i + 1u] = static_cast<uint8_t>(((5u - i) * palette[0] + i * palette[1] + 2u) / 5u);
            }
            palette[6] = 0u;
            palette[7] = 255u;
        }
        uint64_t bits = 0;
        for (uint32_t i = 0; i < 6u; ++i) {
            bits |= static_cast<uint64_t>(block[2u + i]) << (i * 8u);
        }
        for (uint32_t t = 0; t < 16u; ++t) {
            outAlpha[t] = palette[(bits >> (t * 3u)) & 7u];
        }
    }

    void decodeBc2AlphaBlock(const uint8_t* block, std::array<uint8_t, 16>& outAlpha) noexcept
    {
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint8_t loNibble = block[i] & 0x0fu;
            const uint8_t hiNibble = block[i] >> 4u;
            outAlpha[i * 2u] = static_cast<uint8_t>(loNibble | (loNibble << 4u));
            outAlpha[i * 2u + 1u] = static_cast<uint8_t>(hiNibble | (hiNibble << 4u));
        }
    }

    void decodeBc1RgbaAlphaBlock(const uint8_t* block, std::array<uint8_t, 16>& outAlpha) noexcept
    {
        const uint16_t c0 = static_cast<uint16_t>(block[0]) | (static_cast<uint16_t>(block[1]) << 8u);
        const uint16_t c1 = static_cast<uint16_t>(block[2]) | (static_cast<uint16_t>(block[3]) << 8u);
        if (c0 > c1) {
            outAlpha.fill(255u);
            return;
        }
        uint32_t indices = 0;
        std::memcpy(&indices, block + 4u, sizeof(uint32_t));
        for (uint32_t t = 0; t < 16u; ++t) {
            outAlpha[t] = ((indices >> (t * 2u)) & 3u) == 3u ? 0u : 255u;
        }
    }

    vk::Format rgbaFormat(TextureColorSpace colorSpace)
    {
        return colorSpace == TextureColorSpace::Srgb ? vk::Format::eR8G8B8A8Srgb : vk::Format::eR8G8B8A8Unorm;
    }

    const char* colorSpaceSuffix(TextureColorSpace colorSpace)
    {
        return colorSpace == TextureColorSpace::Srgb ? "|srgb" : "|linear";
    }

    uint64_t packSamplerKey(int32_t minFilter, int32_t magFilter, int32_t wrapS, int32_t wrapT)
    {
        const auto u16 = [](int32_t v) { return static_cast<uint16_t>(v); };
        return static_cast<uint64_t>(u16(minFilter)) | (static_cast<uint64_t>(u16(magFilter)) << 16) |
            (static_cast<uint64_t>(u16(wrapS)) << 32) | (static_cast<uint64_t>(u16(wrapT)) << 48);
    }

    vk::SamplerAddressMode wrapToVk(int32_t wrap)
    {
        switch (wrap) {
        case TG3_TEXTURE_WRAP_CLAMP_TO_EDGE:
            return vk::SamplerAddressMode::eClampToEdge;
        case TG3_TEXTURE_WRAP_MIRRORED_REPEAT:
            return vk::SamplerAddressMode::eMirroredRepeat;
        default:
            return vk::SamplerAddressMode::eRepeat;
        }
    }

    vk::SamplerCreateInfo samplerInfoFromGltf(int32_t minFilter, int32_t magFilter, int32_t wrapS, int32_t wrapT,
                                              float maxSamplerAnisotropy)
    {
        const vk::Filter mag = magFilter == TG3_TEXTURE_FILTER_NEAREST ? vk::Filter::eNearest : vk::Filter::eLinear;
        vk::Filter min = vk::Filter::eLinear;
        vk::SamplerMipmapMode mip = vk::SamplerMipmapMode::eLinear;
        float maxLod = vk::LodClampNone;
        switch (minFilter) {
        case TG3_TEXTURE_FILTER_NEAREST:
            min = vk::Filter::eNearest;
            mip = vk::SamplerMipmapMode::eNearest;
            maxLod = kNoMipMaxLod;
            break;
        case TG3_TEXTURE_FILTER_LINEAR:
            mip = vk::SamplerMipmapMode::eNearest;
            maxLod = kNoMipMaxLod;
            break;
        case TG3_TEXTURE_FILTER_NEAREST_MIPMAP_NEAREST:
            min = vk::Filter::eNearest;
            mip = vk::SamplerMipmapMode::eNearest;
            break;
        case TG3_TEXTURE_FILTER_LINEAR_MIPMAP_NEAREST:
            mip = vk::SamplerMipmapMode::eNearest;
            break;
        case TG3_TEXTURE_FILTER_NEAREST_MIPMAP_LINEAR:
            min = vk::Filter::eNearest;
            mip = vk::SamplerMipmapMode::eLinear;
            break;
        default:
            break;
        }

        const vk::SamplerAddressMode addressS = wrapToVk(wrapS);
        const vk::SamplerAddressMode addressT = wrapToVk(wrapT);
        const bool anisotropy =
            mag == vk::Filter::eLinear && min == vk::Filter::eLinear && mip == vk::SamplerMipmapMode::eLinear;

        return vk::SamplerCreateInfo{
            .magFilter = mag,
            .minFilter = min,
            .mipmapMode = mip,
            .addressModeU = addressS,
            .addressModeV = addressT,
            .addressModeW = vk::SamplerAddressMode::eRepeat,
            .mipLodBias = 0.0f,
            .anisotropyEnable = anisotropy ? vk::True : vk::False,
            .maxAnisotropy = anisotropy ? maxSamplerAnisotropy : 1.0f,
            .compareEnable = vk::False,
            .compareOp = vk::CompareOp::eAlways,
            .minLod = 0.0f,
            .maxLod = maxLod,
        };
    }

} // anonymous namespace

void TextureManager::init()
{
    logInfo("init() started", "TextureManager");
    // descriptor manager's default sampler serves the glTF default (trilinear, repeat)
    const uint32_t defaultSamplerIdx = descriptorManager.getSamplerDescriptorIndex();
    samplerKeyToIndex[packSamplerKey(TG3_TEXTURE_FILTER_LINEAR_MIPMAP_LINEAR, TG3_TEXTURE_FILTER_LINEAR,
                                     TG3_TEXTURE_WRAP_REPEAT, TG3_TEXTURE_WRAP_REPEAT)] = defaultSamplerIdx;
    samplerIndexToParams[defaultSamplerIdx] = SamplerOmmParams{
        .minFilter = TG3_TEXTURE_FILTER_LINEAR_MIPMAP_LINEAR,
        .magFilter = TG3_TEXTURE_FILTER_LINEAR,
        .wrapS = TG3_TEXTURE_WRAP_REPEAT,
        .wrapT = TG3_TEXTURE_WRAP_REPEAT,
    };

    // checks both formats; one layout member serves both color spaces, so they must agree
    for (const TextureColorSpace colorSpace : {TextureColorSpace::Srgb, TextureColorSpace::Linear}) {
        const vk::ImageLayout layout =
            stbHostCopyDstLayout(physicalDevice, deviceWrapper.capabilities, rgbaFormat(colorSpace));
        if (hostCopyDstLayout != vk::ImageLayout::eUndefined && layout != hostCopyDstLayout) {
            throw std::runtime_error(std::format("host image copy layouts differ between color spaces: {} vs {}",
                                                 vk::to_string(hostCopyDstLayout), vk::to_string(layout)));
        }
        hostCopyDstLayout = layout;
    }

    if (!containsImageLayout(deviceWrapper.capabilities.hostImageCopyDstLayouts, kKtxSampledLayout)) {
        throw std::runtime_error("host image copy dest layouts missing SHADER_READ_ONLY_OPTIMAL");
    }

    constexpr std::array<uint8_t, 4> kWhite{255, 255, 255, 255};
    defaultTextureIndex = loadTextureFromPixels("engine:default-white", kWhite, 1, 1, TextureColorSpace::Srgb);
    retain(std::span(&defaultTextureIndex, 1));
    const TextureAsset& white = loadedTextures.at(heapEntries.at(defaultTextureIndex).cacheKey);
    descriptorManager.setFallbackImage(
        vk::ImageViewCreateInfo{.image = *white.textureImage,
                                .viewType = vk::ImageViewType::e2D,
                                .format = rgbaFormat(TextureColorSpace::Srgb),
                                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}});
    logInfo("Initialized", "TextureManager");
}

std::optional<uint32_t> TextureManager::cachedHeapIndex(const std::string& key) const
{
    const auto it = loadedTextures.find(key);
    if (it == loadedTextures.end()) {
        return std::nullopt;
    }
    return it->second.descriptorHeapIndex;
}

std::optional<TextureManager::TextureInfo> TextureManager::textureInfo(uint32_t heapIndex) const
{
    const auto entry = heapEntries.find(heapIndex);
    if (entry == heapEntries.end()) {
        return std::nullopt;
    }
    const std::string& cacheKey = entry->second.cacheKey;
    VmaAllocationInfo allocationInfo{};
    vmaGetAllocationInfo(allocator.allocator, loadedTextures.at(cacheKey).textureImageMemory, &allocationInfo);
    // KTX keys carry no color space suffix; npos keeps the whole key
    const std::string_view path = std::string_view(cacheKey).substr(0, cacheKey.rfind('|'));
    return TextureInfo{.name = std::filesystem::path(path).filename().string(), .bytes = allocationInfo.size};
}

glm::uvec2 TextureManager::textureExtent(uint32_t heapIndex) const
{
    const auto entry = heapEntries.find(heapIndex);
    if (entry == heapEntries.end()) {
        return {0u, 0u};
    }
    const auto asset = loadedTextures.find(entry->second.cacheKey);
    if (asset == loadedTextures.end()) {
        return {0u, 0u};
    }
    return {asset->second.width, asset->second.height};
}

bool TextureManager::isCached(std::string cacheKey, TextureColorSpace colorSpace) const
{
    cacheKey += colorSpaceSuffix(colorSpace);
    return loadedTextures.contains(cacheKey);
}

void TextureManager::StbFree::operator()(unsigned char* pixels) const { stbi_image_free(pixels); }

TextureManager::DecodedImage TextureManager::decodeRgba8(std::span<const uint8_t> bytes)
{
    ZoneScopedN("TextureManager::decodeRgba8");
    DecodedImage image{};
    int channels = 0;
    image.pixels.reset(stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &image.width, &image.height,
                                             &channels, STBI_rgb_alpha));
    return image;
}

TextureManager::DecodedImage TextureManager::decodeRgba8File(const std::string& path)
{
    ZoneScopedN("TextureManager::decodeRgba8File");
    DecodedImage image{};
    int channels = 0;
    image.pixels.reset(stbi_load(path.c_str(), &image.width, &image.height, &channels, STBI_rgb_alpha));
    return image;
}

size_t TextureManager::decodedRgba8Bytes(std::span<const uint8_t> bytes)
{
    int width = 0;
    int height = 0;
    int channels = 0;
    if (stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &width, &height, &channels) == 0) {
        return 0;
    }
    return static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
}

size_t TextureManager::decodedRgba8FileBytes(const std::string& path)
{
    int width = 0;
    int height = 0;
    int channels = 0;
    if (stbi_info(path.c_str(), &width, &height, &channels) == 0) {
        return 0;
    }
    return static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
}

bool TextureManager::isKtxPath(std::string_view path) { return detectFormat(path) == TextureFormat::Ktx; }

bool TextureManager::decodeAlphaPlaneFromKtx(const std::string& path, uint32_t& outWidth, uint32_t& outHeight,
                                             std::vector<uint8_t>& outAlpha)
{
    ZoneScopedN("TextureManager::decodeAlphaPlaneFromKtx");
    try {
        const std::string resolved = resolvePath(path);
        ktxTexture2* rawTexture = nullptr;
        if (ktxTexture2_CreateFromNamedFile(resolved.c_str(), KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &rawTexture) !=
                KTX_SUCCESS ||
            rawTexture == nullptr) {
            return false;
        }
        KtxTexturePtr kTexture(rawTexture, &ktxTexture2_Destroy);
        if (kTexture->numDimensions != 2 || kTexture->numLayers != 1 || kTexture->numFaces != 1) {
            return false;
        }
        if (ktxTexture2_NeedsTranscoding(kTexture.get())) {
            if (ktxTexture2_TranscodeBasis(kTexture.get(), KTX_TTF_RGBA32, 0) != KTX_SUCCESS) {
                return false;
            }
        }

        const uint32_t width = kTexture->baseWidth;
        const uint32_t height = kTexture->baseHeight;
        if (width == 0u || height == 0u) {
            return false;
        }
        ktx_size_t offset = 0;
        if (ktxTexture2_GetImageOffset(kTexture.get(), 0, 0, 0, &offset) != KTX_SUCCESS) {
            return false;
        }
        const uint8_t* mipData = kTexture->pData + offset;
        const auto fmt = static_cast<vk::Format>(kTexture->vkFormat);

        outWidth = width;
        outHeight = height;
        outAlpha.resize(static_cast<size_t>(width) * static_cast<size_t>(height));

        const auto decodeBlocks = [&](uint32_t blockBytes, auto&& blockFn)
        {
            const uint32_t blocksX = (width + 3u) / 4u;
            const uint32_t blocksY = (height + 3u) / 4u;
            std::array<uint8_t, 16> tile{};
            for (uint32_t by = 0; by < blocksY; ++by) {
                for (uint32_t bx = 0; bx < blocksX; ++bx) {
                    const uint8_t* block =
                        mipData + (static_cast<size_t>(by) * blocksX + bx) * static_cast<size_t>(blockBytes);
                    blockFn(block, tile);
                    const uint32_t yMax = std::min(4u, height - by * 4u);
                    const uint32_t xMax = std::min(4u, width - bx * 4u);
                    for (uint32_t y = 0; y < yMax; ++y) {
                        uint8_t* dstRow = outAlpha.data() + static_cast<size_t>(by * 4u + y) * width + bx * 4u;
                        std::memcpy(dstRow, tile.data() + static_cast<size_t>(y) * 4u, xMax);
                    }
                }
            }
        };

        switch (fmt) {
        case vk::Format::eR8G8B8A8Unorm:
        case vk::Format::eR8G8B8A8Srgb:
        case vk::Format::eB8G8R8A8Unorm:
        case vk::Format::eB8G8R8A8Srgb:
            for (size_t i = 0; i < outAlpha.size(); ++i) {
                outAlpha[i] = mipData[i * 4u + 3u];
            }
            return true;
        case vk::Format::eBc7UnormBlock:
        case vk::Format::eBc7SrgbBlock:
            decodeBlocks(16u, decodeBc7AlphaBlock);
            return true;
        case vk::Format::eBc3UnormBlock:
        case vk::Format::eBc3SrgbBlock:
            decodeBlocks(16u, decodeBc3AlphaBlock);
            return true;
        case vk::Format::eBc2UnormBlock:
        case vk::Format::eBc2SrgbBlock:
            decodeBlocks(16u, decodeBc2AlphaBlock);
            return true;
        case vk::Format::eBc1RgbaUnormBlock:
        case vk::Format::eBc1RgbaSrgbBlock:
            decodeBlocks(8u, decodeBc1RgbaAlphaBlock);
            return true;
        case vk::Format::eBc1RgbUnormBlock:
        case vk::Format::eBc1RgbSrgbBlock:
        case vk::Format::eR8G8B8Unorm:
        case vk::Format::eR8G8B8Srgb:
            std::ranges::fill(outAlpha, uint8_t{255u});
            return true;
        default:
            logWarn(std::format("Unsupported KTX2 format {} for OMM alpha decode: {}", vk::to_string(fmt), path),
                    "TextureManager");
            outAlpha.clear();
            return false;
        }
    } catch (const std::exception& error) {
        logWarn(std::format("Failed to decode KTX2 alpha plane '{}': {}", path, error.what()), "TextureManager");
        outAlpha.clear();
        return false;
    }
}

uint32_t TextureManager::loadTexture(std::string texturePath, TextureColorSpace colorSpace)
{
    ZoneScopedN("TextureManager::loadTexture");
    const std::string path = resolvePath(texturePath);
    const TextureFormat fmt = detectFormat(path);
    // KTX carries its own format, so both color spaces share one entry
    const std::string cacheKey = fmt == TextureFormat::Ktx ? path : path + colorSpaceSuffix(colorSpace);
    if (const auto cached = cachedHeapIndex(cacheKey)) {
        logDebug(std::format("Texture already loaded: {}", cacheKey), "TextureManager");
        return *cached;
    }
    logDebug(std::format("loadTexture: {} → {}", path,
                         fmt == TextureFormat::Ktx       ? "KTX/KTX2"
                             : fmt == TextureFormat::Png ? "PNG/STB"
                                                         : "Unknown"),
             "TextureManager");

    if (fmt == TextureFormat::Ktx) {
        return uploadKtx(path);
    }

    DecodedImage image = decodeRgba8File(path);
    return uploadDecoded(cacheKey, std::move(image.pixels), image.width, image.height, colorSpace, "file");
}

uint32_t TextureManager::loadTextureFromMemory(std::string cacheKey, std::span<const uint8_t> bytes,
                                               std::string_view mime, TextureColorSpace colorSpace)
{
    ZoneScopedN("TextureManager::loadTextureFromMemory");
    cacheKey += colorSpaceSuffix(colorSpace);
    if (const auto cached = cachedHeapIndex(cacheKey)) {
        return *cached;
    }
    if (bytes.empty()) {
        throw std::runtime_error("Empty texture blob: " + cacheKey);
    }

    DecodedImage image = decodeRgba8(bytes);
    return uploadDecoded(cacheKey, std::move(image.pixels), image.width, image.height, colorSpace, mime);
}

uint32_t TextureManager::loadTextureFromPixels(std::string cacheKey, std::span<const uint8_t> rgba, uint32_t width,
                                               uint32_t height, TextureColorSpace colorSpace)
{
    ZoneScopedN("TextureManager::loadTextureFromPixels");
    cacheKey += colorSpaceSuffix(colorSpace);
    if (const auto cached = cachedHeapIndex(cacheKey)) {
        return *cached;
    }
    const size_t expected = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    if (rgba.size() < expected) {
        throw std::runtime_error("Pixel blob too small: " + cacheKey);
    }
    return uploadRgba8(cacheKey, rgba.data(), static_cast<int>(width), static_cast<int>(height),
                       rgbaFormat(colorSpace));
}

uint32_t TextureManager::getOrCreateSampler(int32_t minFilter, int32_t magFilter, int32_t wrapS, int32_t wrapT)
{
    // glTF: undefined filters are implementation-defined, undefined wrap is REPEAT
    if (minFilter < 0) {
        minFilter = TG3_TEXTURE_FILTER_LINEAR_MIPMAP_LINEAR;
    }
    if (magFilter < 0) {
        magFilter = TG3_TEXTURE_FILTER_LINEAR;
    }
    if (wrapS == 0) {
        wrapS = TG3_TEXTURE_WRAP_REPEAT;
    }
    if (wrapT == 0) {
        wrapT = TG3_TEXTURE_WRAP_REPEAT;
    }

    const uint64_t key = packSamplerKey(minFilter, magFilter, wrapS, wrapT);
    if (const auto it = samplerKeyToIndex.find(key); it != samplerKeyToIndex.end()) {
        return it->second;
    }

    const auto maxAniso = descriptorManager.capabilities.properties2.properties.limits.maxSamplerAnisotropy;
    const vk::SamplerCreateInfo samplerInfo = samplerInfoFromGltf(minFilter, magFilter, wrapS, wrapT, maxAniso);
    const uint32_t heapIndex = descriptorManager.writeSamplerDescriptor(samplerInfo);
    samplerKeyToIndex[key] = heapIndex;
    samplerIndexToParams[heapIndex] = SamplerOmmParams{
        .minFilter = minFilter,
        .magFilter = magFilter,
        .wrapS = wrapS,
        .wrapT = wrapT,
    };
    return heapIndex;
}

std::optional<SamplerOmmParams> TextureManager::samplerParams(uint32_t heapIndex) const
{
    if (const auto it = samplerIndexToParams.find(heapIndex); it != samplerIndexToParams.end()) {
        return it->second;
    }
    return std::nullopt;
}

uint32_t TextureManager::loadTextureFromCompressedBc(std::string cacheKey, vk::Format format, uint32_t width,
                                                     uint32_t height, std::span<const Ktx2MipSlice> mips,
                                                     std::span<const uint8_t> data, TextureColorSpace colorSpace)
{
    ZoneScopedN("TextureManager::loadTextureFromCompressedBc");
    std::string key = std::move(cacheKey);
    key += colorSpaceSuffix(colorSpace);
    if (const std::optional<uint32_t> cached = cachedHeapIndex(key)) {
        return *cached;
    }
    if (width == 0u || height == 0u || mips.empty() || data.empty()) {
        return defaultTextureIndex;
    }

    const auto formatChain = physicalDevice.getFormatProperties2<vk::FormatProperties2, vk::FormatProperties3>(format);
    if (!(formatChain.get<vk::FormatProperties3>().optimalTilingFeatures &
          vk::FormatFeatureFlagBits2::eHostImageTransfer)) {
        throw std::runtime_error(
            std::format("Cached BC format {} lacks HOST_IMAGE_TRANSFER: {}", vk::to_string(format), cacheKey));
    }

    const uint32_t mipLevels = static_cast<uint32_t>(mips.size());
    TextureAsset asset{};
    asset.width = width;
    asset.height = height;
    allocator.createImage2D(width, height, mipLevels, vk::SampleCountFlagBits::e1, format,
                            vk::ImageUsageFlagBits::eHostTransfer | vk::ImageUsageFlagBits::eSampled,
                            asset.textureImage, asset.textureImageMemory, "CachedBcTextureMemory");
    setDebugName(device, asset.textureImage, "CachedBcTexture");
    tracyResourceAlloc(static_cast<VkImage>(*asset.textureImage), data.size(), "GPU/Textures");

    const vk::ImageSubresourceRange allLevels{vk::ImageAspectFlagBits::eColor, 0, mipLevels, 0, 1};
    {
        ZoneScopedN("TextureManager::copyMemoryToImage");
        const vk::HostImageLayoutTransitionInfo hostTransition{
            .image = *asset.textureImage,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = kKtxSampledLayout,
            .subresourceRange = allLevels,
        };
        device.transitionImageLayout({hostTransition});

        std::vector<vk::MemoryToImageCopy> regions;
        regions.reserve(mipLevels);
        for (uint32_t level = 0; level < mipLevels; ++level) {
            const Ktx2MipSlice& mip = mips[level];
            if (mip.offset + mip.size > data.size()) {
                throw std::out_of_range(std::format("Cached BC mip {} out of bounds for '{}'", level, cacheKey));
            }
            regions.push_back({
                .pHostPointer = data.data() + mip.offset,
                .imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0, 1},
                .imageExtent = {std::max(1u, mip.width), std::max(1u, mip.height), 1},
            });
        }
        device.copyMemoryToImage({
            .dstImage = *asset.textureImage,
            .dstImageLayout = kKtxSampledLayout,
            .regionCount = static_cast<uint32_t>(regions.size()),
            .pRegions = regions.data(),
        });
    }

    const vk::ImageViewCreateInfo viewInfo{
        .image = asset.textureImage,
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange = allLevels,
    };
    asset.textureImageView = vk::raii::ImageView(device, viewInfo);
    descriptorManager.writeImageDescriptor(asset, viewInfo);

    logDebug(std::format("Cached BC texture uploaded: {}x{}, {} mips, format={} key={}", width, height, mipLevels,
                         vk::to_string(format), key),
             "TextureManager");
    return registerTexture(key, std::move(asset));
}

std::vector<uint32_t> TextureManager::loadTexturesFromGDeflate(std::span<const GDeflateTextureUpload> requests,
                                                               RebarUploadRing& uploadRing, FrameSync& frameSync)
{
    ZoneScopedN("TextureManager::loadTexturesFromGDeflate");
    std::vector<uint32_t> results(requests.size(), defaultTextureIndex);
    if (requests.empty()) {
        return results;
    }

    struct PendingTex
    {
        size_t reqIndex = 0;
        std::string fullKey;
        vk::DeviceSize scratchOffset = 0;
        TextureAsset asset;
    };

    // Deduplicate against already-loaded textures and repeated keys inside this batch
    std::vector<PendingTex> uncached;
    uncached.reserve(requests.size());
    std::unordered_map<std::string, size_t> batchFirstIndex;
    std::vector<std::pair<size_t, size_t>> duplicateLinks; // (dupReqIdx, firstPendingIdx)

    for (size_t i = 0; i < requests.size(); ++i) {
        const GDeflateTextureUpload& req = requests[i];
        std::string fullKey(req.cacheKey);
        fullKey += colorSpaceSuffix(req.colorSpace);
        if (const std::optional<uint32_t> cached = cachedHeapIndex(fullKey)) {
            results[i] = *cached;
            continue;
        }
        if (req.width == 0u || req.height == 0u || req.mips.empty() || req.uncompressedSize == 0u ||
            req.compressedPages.empty()) {
            continue;
        }
        if (const auto it = batchFirstIndex.find(fullKey); it != batchFirstIndex.end()) {
            duplicateLinks.emplace_back(i, it->second);
            continue;
        }
        batchFirstIndex.emplace(fullKey, uncached.size());
        uncached.push_back(PendingTex{.reqIndex = i, .fullKey = std::move(fullKey), .scratchOffset = 0u, .asset = {}});
    }

    if (uncached.empty()) {
        return results;
    }

    constexpr vk::DeviceSize kMaxScratchChunkBytes = vk::DeviceSize{32u} * 1024u * 1024u;
    const vk::DeviceSize maxRingBatchBytes =
        std::max<vk::DeviceSize>(uploadRing.capacityBytes() / 2u, vk::DeviceSize{4u} << 20);
    // VK_KHR_maintenance9 eliminates QFOT for sampled-only optimal images when destination family bit is set
    bool needsQfot =
        uploadRing.usesAsyncComputeQueue() && (uploadRing.uploadQueueFamilyIndex() != graphicsQueueFamilyIndex);
    if (needsQfot) {
        const auto qfProps = physicalDevice.getQueueFamilyProperties2<
            vk::StructureChain<vk::QueueFamilyProperties2, vk::QueueFamilyOwnershipTransferPropertiesKHR>>();
        const uint32_t srcFam = uploadRing.uploadQueueFamilyIndex();
        if (srcFam < qfProps.size()) {
            const uint32_t transferMask = qfProps[srcFam]
                                              .get<vk::QueueFamilyOwnershipTransferPropertiesKHR>()
                                              .optimalImageTransferToQueueFamilies;
            if ((transferMask & (1u << graphicsQueueFamilyIndex)) != 0u) {
                needsQfot = false;
            }
        }
    }

    const auto alignUp16 = [](vk::DeviceSize v) noexcept -> vk::DeviceSize { return (v + 15u) & ~vk::DeviceSize{15u}; };

    size_t chunkStart = 0u;
    while (chunkStart < uncached.size()) {
        const auto chunkTimeStart = std::chrono::steady_clock::now();
        vk::DeviceSize chunkScratchBytes = 0u;
        size_t chunkEnd = chunkStart;
        while (chunkEnd < uncached.size()) {
            const GDeflateTextureUpload& req = requests[uncached[chunkEnd].reqIndex];
            const vk::DeviceSize alignedSize = alignUp16(req.uncompressedSize);
            if (chunkEnd > chunkStart && chunkScratchBytes + alignedSize > kMaxScratchChunkBytes) {
                break;
            }
            uncached[chunkEnd].scratchOffset = chunkScratchBytes;
            chunkScratchBytes += alignedSize;
            ++chunkEnd;
        }

        // Allocate one transient DeviceOnly linear scratch buffer for this chunk's decompressed BC mip chains
        vk::raii::Buffer scratchBuf = nullptr;
        VmaAllocation scratchMem = nullptr;
        createBuffer(std::max<vk::DeviceSize>(chunkScratchBytes, 16u),
                     vk::BufferUsageFlagBits2::eTransferSrc | vk::BufferUsageFlagBits2::eShaderDeviceAddress |
                         vk::BufferUsageFlagBits2::eMemoryDecompressionEXT,
                     vk::MemoryPropertyFlagBits::eDeviceLocal, scratchBuf, scratchMem, allocator.allocator, device,
                     deviceWrapper.queueFamilyIndices, "GDeflateTexScratch", 0, 16u);
        const vk::DeviceAddress scratchAddr = device.getBufferAddress({.buffer = *scratchBuf});

        // Cleanup guard for transient scratch buffer even if an exception occurs
        struct ScratchGuard
        {
            VmaAllocator vma;
            vk::raii::Buffer& buf;
            VmaAllocation& mem;
            ~ScratchGuard() { destroyVmaBuffer(vma, buf, mem); }
        } scratchGuard{allocator.allocator, scratchBuf, scratchMem};

        // Create optimal eExclusive VkImages and gather all GDeflate page uploads for this chunk
        std::vector<GDeflatePageUpload> pageUploads;
        vk::DeviceSize totalCompressedAligned = 0u;
        uint64_t totalCompressedBytes = 0u;
        uint64_t totalDecompressedBytes = 0u;

        for (size_t k = chunkStart; k < chunkEnd; ++k) {
            PendingTex& pt = uncached[k];
            const GDeflateTextureUpload& req = requests[pt.reqIndex];
            const uint32_t mipLevels = static_cast<uint32_t>(req.mips.size());

            pt.asset.width = req.width;
            pt.asset.height = req.height;
            allocator.createImage2D(req.width, req.height, mipLevels, vk::SampleCountFlagBits::e1, req.format,
                                    vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
                                    pt.asset.textureImage, pt.asset.textureImageMemory, "GDeflateBcTextureMemory");
            setDebugName(device, pt.asset.textureImage, "GDeflateBcTexture");
            tracyResourceAlloc(static_cast<VkImage>(*pt.asset.textureImage), static_cast<size_t>(req.uncompressedSize),
                               "GPU/Textures");

            vk::DeviceSize dstOffset = 0u;
            for (size_t p = 0; p < req.compressedPages.size(); ++p) {
                pageUploads.push_back(GDeflatePageUpload{
                    .compressedBytes = req.compressedPages[p],
                    .dstAddress = scratchAddr + pt.scratchOffset + dstOffset,
                    .uncompressedSize = req.pageUncompressedSizes[p],
                });
                totalCompressedAligned += alignUp16(req.compressedPages[p].size());
                totalCompressedBytes += req.compressedPages[p].size();
                totalDecompressedBytes += req.pageUncompressedSizes[p];
                dstOffset += req.pageUncompressedSizes[p];
            }
        }

        // Fast single-submit path when all compressed pages fit in one RebarUploadRing slice
        const bool singleSubmit = (totalCompressedAligned > 0u) && (totalCompressedAligned <= maxRingBatchBytes);
        std::vector<vk::DecompressMemoryRegionEXT> inlineRegions;
        if (singleSubmit) {
            const RebarUploadRing::Slice ringSlice = uploadRing.allocate(totalCompressedAligned, 16u);
            auto* dstPtr = static_cast<uint8_t*>(ringSlice.mapped);
            vk::DeviceSize cursor = 0u;
            inlineRegions.reserve(pageUploads.size());
            for (const GDeflatePageUpload& p : pageUploads) {
                std::memcpy(dstPtr + cursor, p.compressedBytes.data(), p.compressedBytes.size());
                inlineRegions.push_back(vk::DecompressMemoryRegionEXT{
                    .srcAddress = ringSlice.address + cursor,
                    .dstAddress = p.dstAddress,
                    .compressedSize = p.compressedBytes.size(),
                    .decompressedSize = p.uncompressedSize,
                });
                cursor += alignUp16(p.compressedBytes.size());
            }
        } else if (!pageUploads.empty()) {
            (void)uploadRing.decompressPagesToDevice(pageUploads, true);
        }

        // Record decompression (if inline) + buffer-to-image copies + layout transition / QFOT release on async compute
        vk::raii::CommandBuffer& cmd = uploadRing.beginCommandBuffer();
        const auto beginLabelFn = device.getDispatcher()->vkCmdBeginDebugUtilsLabelEXT;
        const auto endLabelFn = device.getDispatcher()->vkCmdEndDebugUtilsLabelEXT;
        if (beginLabelFn != nullptr) {
            cmd.beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{.pLabelName = "GPU_DecompressTextures"});
        }

        if (singleSubmit && !inlineRegions.empty()) {
            cmd.decompressMemoryEXT(vk::DecompressMemoryInfoEXT{
                .decompressionMethod = vk::MemoryDecompressionMethodFlagBitsEXT::eGdeflate10,
                .regionCount = static_cast<uint32_t>(inlineRegions.size()),
                .pRegions = inlineRegions.data(),
            });
            const vk::MemoryBarrier2 decompToCopy{
                .srcStageMask = vk::PipelineStageFlagBits2::eMemoryDecompressionEXT,
                .srcAccessMask = vk::AccessFlagBits2::eMemoryDecompressionWriteEXT,
                .dstStageMask = vk::PipelineStageFlagBits2::eCopy,
                .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
            };
            cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &decompToCopy});
        }

        const size_t chunkCount = chunkEnd - chunkStart;
        std::vector<vk::ImageMemoryBarrier2> preBarriers;
        preBarriers.reserve(chunkCount);
        for (size_t k = chunkStart; k < chunkEnd; ++k) {
            const GDeflateTextureUpload& req = requests[uncached[k].reqIndex];
            preBarriers.push_back(vk::ImageMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eNone,
                .srcAccessMask = vk::AccessFlagBits2::eNone,
                .dstStageMask = vk::PipelineStageFlagBits2::eCopy,
                .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .oldLayout = vk::ImageLayout::eUndefined,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *uncached[k].asset.textureImage,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0u, static_cast<uint32_t>(req.mips.size()), 0u,
                                     1u},
            });
        }
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .imageMemoryBarrierCount = static_cast<uint32_t>(preBarriers.size()),
            .pImageMemoryBarriers = preBarriers.data(),
        });

        for (size_t k = chunkStart; k < chunkEnd; ++k) {
            const PendingTex& pt = uncached[k];
            const GDeflateTextureUpload& req = requests[pt.reqIndex];
            std::vector<vk::DeviceMemoryImageCopyKHR> regions;
            regions.reserve(req.mips.size());
            for (uint32_t level = 0; level < req.mips.size(); ++level) {
                const Ktx2MipSlice& mip = req.mips[level];
                regions.push_back(vk::DeviceMemoryImageCopyKHR{
                    .addressRange = {.address = scratchAddr + pt.scratchOffset + mip.offset, .size = mip.size},
                    .addressFlags = {},
                    .addressRowLength = 0u,
                    .addressImageHeight = 0u,
                    .imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0u, 1u},
                    .imageLayout = vk::ImageLayout::eTransferDstOptimal,
                    .imageOffset = {0, 0, 0},
                    .imageExtent = {std::max(1u, mip.width), std::max(1u, mip.height), 1u},
                });
            }
            cmd.copyMemoryToImageKHR(vk::CopyDeviceMemoryImageInfoKHR{
                .image = *pt.asset.textureImage,
                .regionCount = static_cast<uint32_t>(regions.size()),
                .pRegions = regions.data(),
            });
        }

        std::vector<vk::ImageMemoryBarrier2> postBarriers;
        postBarriers.reserve(chunkCount);
        const bool onDedicatedCompute = uploadRing.usesAsyncComputeQueue();
        for (size_t k = chunkStart; k < chunkEnd; ++k) {
            const GDeflateTextureUpload& req = requests[uncached[k].reqIndex];
            // On a compute-only queue without QFOT (maintenance9), dstStageMask cannot reference eFragmentShader;
            // eNone + timeline semaphore signal provides the execution/memory dependency for subsequent graphics reads.
            const vk::PipelineStageFlags2 dstStage = (needsQfot || onDedicatedCompute)
                ? vk::PipelineStageFlags2{vk::PipelineStageFlagBits2::eNone}
                : (vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader);
            const vk::AccessFlags2 dstAccess = (needsQfot || onDedicatedCompute)
                ? vk::AccessFlags2{vk::AccessFlagBits2::eNone}
                : vk::AccessFlags2{vk::AccessFlagBits2::eShaderSampledRead};
            postBarriers.push_back(vk::ImageMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
                .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .dstStageMask = dstStage,
                .dstAccessMask = dstAccess,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = kKtxSampledLayout,
                .srcQueueFamilyIndex = needsQfot ? uploadRing.uploadQueueFamilyIndex() : VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = needsQfot ? graphicsQueueFamilyIndex : VK_QUEUE_FAMILY_IGNORED,
                .image = *uncached[k].asset.textureImage,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0u, static_cast<uint32_t>(req.mips.size()), 0u,
                                     1u},
            });
        }
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .imageMemoryBarrierCount = static_cast<uint32_t>(postBarriers.size()),
            .pImageMemoryBarriers = postBarriers.data(),
        });
        if (endLabelFn != nullptr) {
            cmd.endDebugUtilsLabelEXT();
        }
        const uint64_t computeDone = uploadRing.submitCommandBuffer(cmd);

        if (needsQfot) {
            // Matching graphics-queue QFOT acquire waiting on async compute's uploadTimelineSemaphore
            vk::raii::CommandBuffer& gfxCmd = frameSync.oneTimeGraphicsCommandBuffer;
            gfxCmd.reset();
            gfxCmd.begin(vk::CommandBufferBeginInfo{.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
            std::vector<vk::ImageMemoryBarrier2> acquireBarriers;
            acquireBarriers.reserve(chunkCount);
            for (size_t k = chunkStart; k < chunkEnd; ++k) {
                const GDeflateTextureUpload& req = requests[uncached[k].reqIndex];
                acquireBarriers.push_back(vk::ImageMemoryBarrier2{
                    .srcStageMask = vk::PipelineStageFlagBits2::eNone,
                    .srcAccessMask = vk::AccessFlagBits2::eNone,
                    .dstStageMask =
                        vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
                    .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
                    .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                    .newLayout = kKtxSampledLayout,
                    .srcQueueFamilyIndex = uploadRing.uploadQueueFamilyIndex(),
                    .dstQueueFamilyIndex = graphicsQueueFamilyIndex,
                    .image = *uncached[k].asset.textureImage,
                    .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0u, static_cast<uint32_t>(req.mips.size()),
                                         0u, 1u},
                });
            }
            gfxCmd.pipelineBarrier2(vk::DependencyInfo{
                .imageMemoryBarrierCount = static_cast<uint32_t>(acquireBarriers.size()),
                .pImageMemoryBarriers = acquireBarriers.data(),
            });
            gfxCmd.end();

            const vk::SemaphoreSubmitInfo waitInfo{
                .semaphore = uploadRing.timelineSemaphore(),
                .value = computeDone,
                .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
            };
            const vk::CommandBufferSubmitInfo gfxCmdInfo{.commandBuffer = *gfxCmd};
            const vk::SubmitInfo2 gfxSubmit{
                .waitSemaphoreInfoCount = 1u,
                .pWaitSemaphoreInfos = &waitInfo,
                .commandBufferInfoCount = 1u,
                .pCommandBufferInfos = &gfxCmdInfo,
            };
            const vk::raii::Fence fence(device, vk::FenceCreateInfo{});
            graphicsQueue.submit2(gfxSubmit, *fence);
            while (vk::Result::eTimeout == device.waitForFences(*fence, vk::True, UINT64_MAX))
                ;
            uploadRing.reclaimCompleted();
        } else {
            uploadRing.waitTimeline(computeDone);
        }

        if (singleSubmit) {
            const double elapsedMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - chunkTimeStart).count();
            uploadRing.recordDecompressStats(totalCompressedBytes, totalDecompressedBytes, pageUploads.size(),
                                             elapsedMs);
        }

        // Create ImageViews, write descriptor heap slots, and register textures
        for (size_t k = chunkStart; k < chunkEnd; ++k) {
            PendingTex& pt = uncached[k];
            const GDeflateTextureUpload& req = requests[pt.reqIndex];
            const vk::ImageViewCreateInfo viewInfo{
                .image = *pt.asset.textureImage,
                .viewType = vk::ImageViewType::e2D,
                .format = req.format,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0u, static_cast<uint32_t>(req.mips.size()), 0u,
                                     1u},
            };
            pt.asset.textureImageView = vk::raii::ImageView(device, viewInfo);
            descriptorManager.writeImageDescriptor(pt.asset, viewInfo);
            results[pt.reqIndex] = registerTexture(pt.fullKey, std::move(pt.asset));
        }

        chunkStart = chunkEnd;
    }

    for (const auto& [dupReqIdx, firstPendingIdx] : duplicateLinks) {
        results[dupReqIdx] = results[uncached[firstPendingIdx].reqIndex];
    }

    logDebug(std::format("GPU GDeflate uploaded {} BC textures ({} unique) via {}", requests.size(), uncached.size(),
                         needsQfot ? "async-compute + QFOT" : "unified queue"),
             "TextureManager");
    return results;
}

TextureManager::PreparedTexture::~PreparedTexture() { destroy(); }

TextureManager::PreparedTexture::PreparedTexture(PreparedTexture&& other) noexcept :
    allocator(std::exchange(other.allocator, nullptr)), cacheKey(std::move(other.cacheKey)),
    colorSpace(other.colorSpace), format(other.format), mipLevels(other.mipLevels), asset(std::move(other.asset)),
    needsGraphicsAcquire(other.needsGraphicsAcquire), valid(std::exchange(other.valid, false))
{
    other.asset.textureImageMemory = nullptr;
}

TextureManager::PreparedTexture& TextureManager::PreparedTexture::operator=(PreparedTexture&& other) noexcept
{
    if (this != &other) {
        destroy();
        allocator = std::exchange(other.allocator, nullptr);
        cacheKey = std::move(other.cacheKey);
        colorSpace = other.colorSpace;
        format = other.format;
        mipLevels = other.mipLevels;
        asset = std::move(other.asset);
        needsGraphicsAcquire = other.needsGraphicsAcquire;
        valid = std::exchange(other.valid, false);
        other.asset.textureImageMemory = nullptr;
    }
    return *this;
}

void TextureManager::PreparedTexture::destroy() noexcept
{
    asset.textureImageView = nullptr;
    if (allocator != nullptr && asset.textureImageMemory != nullptr) {
        tracyResourceFree(static_cast<VkImage>(*asset.textureImage), "GPU/Textures");
        const VkImage rawImage = asset.textureImage.release();
        vmaDestroyImage(allocator, rawImage, asset.textureImageMemory);
        asset.textureImageMemory = nullptr;
    } else {
        asset.textureImage = nullptr;
    }
    allocator = nullptr;
    valid = false;
}

TextureManager::PreparedTexture
TextureManager::prepareBcTextureHostCopy(const Device& deviceWrapper, const VkAllocator& allocatorIn,
                                         std::string cacheKey, vk::Format format, uint32_t width, uint32_t height,
                                         std::span<const Ktx2MipSlice> mips, std::span<const uint8_t> data,
                                         TextureColorSpace colorSpace)
{
    ZoneScopedN("TextureManager::prepareBcTextureHostCopy");
    PreparedTexture out{};
    out.cacheKey = std::move(cacheKey);
    out.colorSpace = colorSpace;
    out.format = format;
    if (width == 0u || height == 0u || mips.empty() || data.empty()) {
        return out;
    }

    const auto formatChain =
        deviceWrapper.physicalDevice.getFormatProperties2<vk::FormatProperties2, vk::FormatProperties3>(format);
    if (!(formatChain.get<vk::FormatProperties3>().optimalTilingFeatures &
          vk::FormatFeatureFlagBits2::eHostImageTransfer)) {
        throw std::runtime_error(
            std::format("Cached BC format {} lacks HOST_IMAGE_TRANSFER: {}", vk::to_string(format), out.cacheKey));
    }

    const uint32_t mipLevels = static_cast<uint32_t>(mips.size());
    out.allocator = allocatorIn.allocator;
    out.mipLevels = mipLevels;
    out.asset.width = width;
    out.asset.height = height;

    allocatorIn.createImage2D(width, height, mipLevels, vk::SampleCountFlagBits::e1, format,
                              vk::ImageUsageFlagBits::eHostTransfer | vk::ImageUsageFlagBits::eSampled,
                              out.asset.textureImage, out.asset.textureImageMemory, "AsyncBcTextureMemory");
    setDebugName(deviceWrapper.vkdevice, out.asset.textureImage, "AsyncBcTexture");
    tracyResourceAlloc(static_cast<VkImage>(*out.asset.textureImage), data.size(), "GPU/Textures");

    const vk::ImageSubresourceRange allLevels{vk::ImageAspectFlagBits::eColor, 0u, mipLevels, 0u, 1u};
    const vk::HostImageLayoutTransitionInfo hostTransition{
        .image = *out.asset.textureImage,
        .oldLayout = vk::ImageLayout::eUndefined,
        .newLayout = kKtxSampledLayout,
        .subresourceRange = allLevels,
    };
    deviceWrapper.vkdevice.transitionImageLayout({hostTransition});

    std::vector<vk::MemoryToImageCopy> regions;
    regions.reserve(mipLevels);
    for (uint32_t level = 0; level < mipLevels; ++level) {
        const Ktx2MipSlice& mip = mips[level];
        if (mip.offset + mip.size > data.size()) {
            throw std::out_of_range(std::format("Async BC mip {} out of bounds for '{}'", level, out.cacheKey));
        }
        regions.push_back({
            .pHostPointer = data.data() + mip.offset,
            .imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0u, 1u},
            .imageExtent = {std::max(1u, mip.width), std::max(1u, mip.height), 1u},
        });
    }
    deviceWrapper.vkdevice.copyMemoryToImage({
        .dstImage = *out.asset.textureImage,
        .dstImageLayout = kKtxSampledLayout,
        .regionCount = static_cast<uint32_t>(regions.size()),
        .pRegions = regions.data(),
    });

    const vk::ImageViewCreateInfo viewInfo{
        .image = *out.asset.textureImage,
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange = allLevels,
    };
    out.asset.textureImageView = vk::raii::ImageView(deviceWrapper.vkdevice, viewInfo);
    out.valid = true;
    return out;
}

std::vector<TextureManager::PreparedTexture>
TextureManager::prepareGDeflateTexturesAsync(const Device& deviceWrapper, const VkAllocator& allocatorIn,
                                             RebarUploadRing& uploadRing,
                                             std::span<const GDeflateTextureUpload> requests)
{
    ZoneScopedN("TextureManager::prepareGDeflateTexturesAsync");
    std::vector<PreparedTexture> results(requests.size());
    if (requests.empty()) {
        return results;
    }

    struct PendingTex
    {
        size_t reqIndex = 0;
        vk::DeviceSize scratchOffset = 0;
    };
    std::vector<PendingTex> uniqueReqs;
    uniqueReqs.reserve(requests.size());
    std::unordered_map<std::string, size_t> seenKeys;
    for (size_t i = 0; i < requests.size(); ++i) {
        const GDeflateTextureUpload& req = requests[i];
        results[i].cacheKey = std::string(req.cacheKey);
        results[i].colorSpace = req.colorSpace;
        results[i].format = req.format;
        if (req.width == 0u || req.height == 0u || req.mips.empty() || req.uncompressedSize == 0u ||
            req.compressedPages.empty()) {
            continue;
        }
        std::string fullKey(req.cacheKey);
        fullKey += colorSpaceSuffix(req.colorSpace);
        if (seenKeys.contains(fullKey)) {
            continue;
        }
        seenKeys.emplace(std::move(fullKey), i);
        uniqueReqs.push_back(PendingTex{.reqIndex = i, .scratchOffset = 0u});
    }
    if (uniqueReqs.empty()) {
        return results;
    }

    const uint32_t gfxFamily = deviceWrapper.graphicsIndex;
    bool needsQfot = uploadRing.usesAsyncComputeQueue() && (uploadRing.uploadQueueFamilyIndex() != gfxFamily);
    if (needsQfot) {
        const auto qfProps = deviceWrapper.physicalDevice.getQueueFamilyProperties2<
            vk::StructureChain<vk::QueueFamilyProperties2, vk::QueueFamilyOwnershipTransferPropertiesKHR>>();
        const uint32_t srcFam = uploadRing.uploadQueueFamilyIndex();
        if (srcFam < qfProps.size()) {
            const uint32_t transferMask = qfProps[srcFam]
                                              .get<vk::QueueFamilyOwnershipTransferPropertiesKHR>()
                                              .optimalImageTransferToQueueFamilies;
            if ((transferMask & (1u << gfxFamily)) != 0u) {
                needsQfot = false;
            }
        }
    }

    constexpr vk::DeviceSize kMaxScratchChunkBytes = vk::DeviceSize{32u} * 1024u * 1024u;
    const vk::DeviceSize maxRingBatchBytes =
        std::max<vk::DeviceSize>(uploadRing.capacityBytes() / 2u, vk::DeviceSize{4u} << 20);
    const auto alignUp16 = [](vk::DeviceSize v) noexcept -> vk::DeviceSize { return (v + 15u) & ~vk::DeviceSize{15u}; };

    size_t chunkStart = 0u;
    while (chunkStart < uniqueReqs.size()) {
        const auto chunkTimeStart = std::chrono::steady_clock::now();
        vk::DeviceSize chunkScratchBytes = 0u;
        size_t chunkEnd = chunkStart;
        while (chunkEnd < uniqueReqs.size()) {
            const GDeflateTextureUpload& req = requests[uniqueReqs[chunkEnd].reqIndex];
            const vk::DeviceSize alignedSize = alignUp16(req.uncompressedSize);
            if (chunkEnd > chunkStart && chunkScratchBytes + alignedSize > kMaxScratchChunkBytes) {
                break;
            }
            uniqueReqs[chunkEnd].scratchOffset = chunkScratchBytes;
            chunkScratchBytes += alignedSize;
            ++chunkEnd;
        }

        vk::raii::Buffer scratchBuf = nullptr;
        VmaAllocation scratchMem = nullptr;
        createBuffer(std::max<vk::DeviceSize>(chunkScratchBytes, 16u),
                     vk::BufferUsageFlagBits2::eTransferSrc | vk::BufferUsageFlagBits2::eShaderDeviceAddress |
                         vk::BufferUsageFlagBits2::eMemoryDecompressionEXT,
                     vk::MemoryPropertyFlagBits::eDeviceLocal, scratchBuf, scratchMem, allocatorIn.allocator,
                     deviceWrapper.vkdevice, deviceWrapper.queueFamilyIndices, "AsyncGDeflateTexScratch", 0, 16u);
        const vk::DeviceAddress scratchAddr = deviceWrapper.vkdevice.getBufferAddress({.buffer = *scratchBuf});
        struct ScratchGuard
        {
            VmaAllocator vma;
            vk::raii::Buffer& buf;
            VmaAllocation& mem;
            ~ScratchGuard() { destroyVmaBuffer(vma, buf, mem); }
        } scratchGuard{allocatorIn.allocator, scratchBuf, scratchMem};

        std::vector<GDeflatePageUpload> pageUploads;
        vk::DeviceSize totalCompressedAligned = 0u;
        uint64_t totalCompressedBytes = 0u;
        uint64_t totalDecompressedBytes = 0u;

        for (size_t k = chunkStart; k < chunkEnd; ++k) {
            const PendingTex& pt = uniqueReqs[k];
            const GDeflateTextureUpload& req = requests[pt.reqIndex];
            PreparedTexture& out = results[pt.reqIndex];
            const uint32_t mipLevels = static_cast<uint32_t>(req.mips.size());

            out.allocator = allocatorIn.allocator;
            out.mipLevels = mipLevels;
            out.needsGraphicsAcquire = needsQfot;
            out.asset.width = req.width;
            out.asset.height = req.height;
            allocatorIn.createImage2D(req.width, req.height, mipLevels, vk::SampleCountFlagBits::e1, req.format,
                                      vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
                                      out.asset.textureImage, out.asset.textureImageMemory, "AsyncGDeflateBcTexMem");
            setDebugName(deviceWrapper.vkdevice, out.asset.textureImage, "AsyncGDeflateBcTexture");
            tracyResourceAlloc(static_cast<VkImage>(*out.asset.textureImage), static_cast<size_t>(req.uncompressedSize),
                               "GPU/Textures");

            vk::DeviceSize dstOffset = 0u;
            for (size_t p = 0; p < req.compressedPages.size(); ++p) {
                pageUploads.push_back(GDeflatePageUpload{
                    .compressedBytes = req.compressedPages[p],
                    .dstAddress = scratchAddr + pt.scratchOffset + dstOffset,
                    .uncompressedSize = req.pageUncompressedSizes[p],
                });
                totalCompressedAligned += alignUp16(req.compressedPages[p].size());
                totalCompressedBytes += req.compressedPages[p].size();
                totalDecompressedBytes += req.pageUncompressedSizes[p];
                dstOffset += req.pageUncompressedSizes[p];
            }
        }

        const bool singleSubmit = (totalCompressedAligned > 0u) && (totalCompressedAligned <= maxRingBatchBytes);
        std::vector<vk::DecompressMemoryRegionEXT> inlineRegions;
        if (singleSubmit) {
            const RebarUploadRing::Slice ringSlice = uploadRing.allocate(totalCompressedAligned, 16u);
            auto* dstPtr = static_cast<uint8_t*>(ringSlice.mapped);
            vk::DeviceSize cursor = 0u;
            inlineRegions.reserve(pageUploads.size());
            for (const GDeflatePageUpload& p : pageUploads) {
                std::memcpy(dstPtr + cursor, p.compressedBytes.data(), p.compressedBytes.size());
                inlineRegions.push_back(vk::DecompressMemoryRegionEXT{
                    .srcAddress = ringSlice.address + cursor,
                    .dstAddress = p.dstAddress,
                    .compressedSize = p.compressedBytes.size(),
                    .decompressedSize = p.uncompressedSize,
                });
                cursor += alignUp16(p.compressedBytes.size());
            }
        } else if (!pageUploads.empty()) {
            (void)uploadRing.decompressPagesToDevice(pageUploads, true);
        }

        vk::raii::CommandBuffer& cmd = uploadRing.beginCommandBuffer();
        const auto beginLabelFn = deviceWrapper.vkdevice.getDispatcher()->vkCmdBeginDebugUtilsLabelEXT;
        const auto endLabelFn = deviceWrapper.vkdevice.getDispatcher()->vkCmdEndDebugUtilsLabelEXT;
        if (beginLabelFn != nullptr) {
            cmd.beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{.pLabelName = "GPU_DecompressTexturesAsync"});
        }

        if (singleSubmit && !inlineRegions.empty()) {
            cmd.decompressMemoryEXT(vk::DecompressMemoryInfoEXT{
                .decompressionMethod = vk::MemoryDecompressionMethodFlagBitsEXT::eGdeflate10,
                .regionCount = static_cast<uint32_t>(inlineRegions.size()),
                .pRegions = inlineRegions.data(),
            });
            const vk::MemoryBarrier2 decompToCopy{
                .srcStageMask = vk::PipelineStageFlagBits2::eMemoryDecompressionEXT,
                .srcAccessMask = vk::AccessFlagBits2::eMemoryDecompressionWriteEXT,
                .dstStageMask = vk::PipelineStageFlagBits2::eCopy,
                .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
            };
            cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &decompToCopy});
        }

        const size_t chunkCount = chunkEnd - chunkStart;
        std::vector<vk::ImageMemoryBarrier2> preBarriers;
        preBarriers.reserve(chunkCount);
        for (size_t k = chunkStart; k < chunkEnd; ++k) {
            const PendingTex& pt = uniqueReqs[k];
            const GDeflateTextureUpload& req = requests[pt.reqIndex];
            preBarriers.push_back(vk::ImageMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eNone,
                .srcAccessMask = vk::AccessFlagBits2::eNone,
                .dstStageMask = vk::PipelineStageFlagBits2::eCopy,
                .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .oldLayout = vk::ImageLayout::eUndefined,
                .newLayout = vk::ImageLayout::eTransferDstOptimal,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *results[pt.reqIndex].asset.textureImage,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0u, static_cast<uint32_t>(req.mips.size()), 0u,
                                     1u},
            });
        }
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .imageMemoryBarrierCount = static_cast<uint32_t>(preBarriers.size()),
            .pImageMemoryBarriers = preBarriers.data(),
        });

        for (size_t k = chunkStart; k < chunkEnd; ++k) {
            const PendingTex& pt = uniqueReqs[k];
            const GDeflateTextureUpload& req = requests[pt.reqIndex];
            std::vector<vk::DeviceMemoryImageCopyKHR> regions;
            regions.reserve(req.mips.size());
            for (uint32_t level = 0; level < req.mips.size(); ++level) {
                const Ktx2MipSlice& mip = req.mips[level];
                regions.push_back(vk::DeviceMemoryImageCopyKHR{
                    .addressRange = {.address = scratchAddr + pt.scratchOffset + mip.offset, .size = mip.size},
                    .addressFlags = {},
                    .addressRowLength = 0u,
                    .addressImageHeight = 0u,
                    .imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0u, 1u},
                    .imageLayout = vk::ImageLayout::eTransferDstOptimal,
                    .imageOffset = {0, 0, 0},
                    .imageExtent = {std::max(1u, mip.width), std::max(1u, mip.height), 1u},
                });
            }
            cmd.copyMemoryToImageKHR(vk::CopyDeviceMemoryImageInfoKHR{
                .image = *results[pt.reqIndex].asset.textureImage,
                .regionCount = static_cast<uint32_t>(regions.size()),
                .pRegions = regions.data(),
            });
        }

        std::vector<vk::ImageMemoryBarrier2> postBarriers;
        postBarriers.reserve(chunkCount);
        const bool onDedicatedCompute = uploadRing.usesAsyncComputeQueue();
        for (size_t k = chunkStart; k < chunkEnd; ++k) {
            const PendingTex& pt = uniqueReqs[k];
            const GDeflateTextureUpload& req = requests[pt.reqIndex];
            const vk::PipelineStageFlags2 dstStage = (needsQfot || onDedicatedCompute)
                ? vk::PipelineStageFlags2{vk::PipelineStageFlagBits2::eNone}
                : (vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader);
            const vk::AccessFlags2 dstAccess = (needsQfot || onDedicatedCompute)
                ? vk::AccessFlags2{vk::AccessFlagBits2::eNone}
                : vk::AccessFlags2{vk::AccessFlagBits2::eShaderSampledRead};
            postBarriers.push_back(vk::ImageMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
                .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .dstStageMask = dstStage,
                .dstAccessMask = dstAccess,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = kKtxSampledLayout,
                .srcQueueFamilyIndex = needsQfot ? uploadRing.uploadQueueFamilyIndex() : VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = needsQfot ? gfxFamily : VK_QUEUE_FAMILY_IGNORED,
                .image = *results[pt.reqIndex].asset.textureImage,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0u, static_cast<uint32_t>(req.mips.size()), 0u,
                                     1u},
            });
        }
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .imageMemoryBarrierCount = static_cast<uint32_t>(postBarriers.size()),
            .pImageMemoryBarriers = postBarriers.data(),
        });
        if (endLabelFn != nullptr) {
            cmd.endDebugUtilsLabelEXT();
        }
        const uint64_t computeDone = uploadRing.submitCommandBuffer(cmd);
        uploadRing.waitTimeline(computeDone);

        if (singleSubmit) {
            const double elapsedMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - chunkTimeStart).count();
            uploadRing.recordDecompressStats(totalCompressedBytes, totalDecompressedBytes, pageUploads.size(),
                                             elapsedMs);
        }

        for (size_t k = chunkStart; k < chunkEnd; ++k) {
            const PendingTex& pt = uniqueReqs[k];
            const GDeflateTextureUpload& req = requests[pt.reqIndex];
            PreparedTexture& out = results[pt.reqIndex];
            const vk::ImageViewCreateInfo viewInfo{
                .image = *out.asset.textureImage,
                .viewType = vk::ImageViewType::e2D,
                .format = req.format,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0u, out.mipLevels, 0u, 1u},
            };
            out.asset.textureImageView = vk::raii::ImageView(deviceWrapper.vkdevice, viewInfo);
            out.valid = true;
        }

        chunkStart = chunkEnd;
    }

    return results;
}

std::vector<uint32_t> TextureManager::adoptPreparedTextures(std::vector<PreparedTexture>&& prepared,
                                                            uint32_t uploadQueueFamilyIndex,
                                                            std::vector<vk::ImageMemoryBarrier2>& outAcquireBarriers)
{
    ZoneScopedN("TextureManager::adoptPreparedTextures");
    std::vector<uint32_t> results(prepared.size(), defaultTextureIndex);
    for (size_t i = 0; i < prepared.size(); ++i) {
        PreparedTexture& pt = prepared[i];
        std::string fullKey = pt.cacheKey;
        fullKey += colorSpaceSuffix(pt.colorSpace);
        if (const std::optional<uint32_t> cached = cachedHeapIndex(fullKey)) {
            results[i] = *cached;
            pt.destroy();
            continue;
        }
        if (!pt.valid || *pt.asset.textureImage == nullptr || *pt.asset.textureImageView == nullptr) {
            pt.destroy();
            continue;
        }

        if (pt.needsGraphicsAcquire) {
            outAcquireBarriers.push_back(vk::ImageMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eNone,
                .srcAccessMask = vk::AccessFlagBits2::eNone,
                .dstStageMask =
                    vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                .newLayout = kKtxSampledLayout,
                .srcQueueFamilyIndex = uploadQueueFamilyIndex,
                .dstQueueFamilyIndex = graphicsQueueFamilyIndex,
                .image = *pt.asset.textureImage,
                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0u, pt.mipLevels, 0u, 1u},
            });
        }

        const vk::ImageViewCreateInfo viewInfo{
            .image = *pt.asset.textureImage,
            .viewType = vk::ImageViewType::e2D,
            .format = pt.format,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0u, pt.mipLevels, 0u, 1u},
        };
        TextureAsset adopted = std::move(pt.asset);
        pt.asset.textureImageMemory = nullptr;
        pt.allocator = nullptr;
        pt.valid = false;
        descriptorManager.writeImageDescriptor(adopted, viewInfo);
        results[i] = registerTexture(fullKey, std::move(adopted));
    }
    return results;
}

uint32_t TextureManager::uploadKtx(const std::string& path)
{
    ZoneScopedN("TextureManager::uploadKtx");
    // typed ktxTexture2 API: the generic ktxTexture_* vtable calls trip UBSan function-type checks
    // zstd levels are inflated on load
    const KtxTexturePtr kTexture = openKtx2(path);
    const auto format = static_cast<vk::Format>(kTexture->vkFormat);
    const auto formatChain = physicalDevice.getFormatProperties2<vk::FormatProperties2, vk::FormatProperties3>(format);
    if (!(formatChain.get<vk::FormatProperties3>().optimalTilingFeatures &
          vk::FormatFeatureFlagBits2::eHostImageTransfer)) {
        throw std::runtime_error(
            std::format("KTX format {} lacks HOST_IMAGE_TRANSFER: {}", vk::to_string(format), path));
    }

    const uint32_t width = kTexture->baseWidth;
    const uint32_t height = kTexture->baseHeight;
    const uint32_t mipLevels = kTexture->numLevels;
    TextureAsset asset{};
    asset.width = width;
    asset.height = height;
    allocator.createImage2D(width, height, mipLevels, vk::SampleCountFlagBits::e1, format,
                            vk::ImageUsageFlagBits::eHostTransfer | vk::ImageUsageFlagBits::eSampled,
                            asset.textureImage, asset.textureImageMemory, "KtxTextureImageMemory");
    setDebugName(device, asset.textureImage, "KtxTextureImage");
    tracyResourceAlloc(static_cast<VkImage>(*asset.textureImage), kTexture->dataSize, "GPU/Textures");

    // host image copy: no command buffer or queue submit per texture
    const vk::ImageSubresourceRange allLevels{vk::ImageAspectFlagBits::eColor, 0, mipLevels, 0, 1};
    {
        ZoneScopedN("TextureManager::copyMemoryToImage");
        const vk::HostImageLayoutTransitionInfo hostTransition{
            .image = *asset.textureImage,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = kKtxSampledLayout,
            .subresourceRange = allLevels,
        };
        device.transitionImageLayout({hostTransition});

        const ktx_uint8_t* data = ktxTexture_GetData(ktxTexture(kTexture.get()));
        std::vector<vk::MemoryToImageCopy> regions;
        regions.reserve(mipLevels);
        for (uint32_t level = 0; level < mipLevels; ++level) {
            ktx_size_t offset = 0;
            ktxTexture2_GetImageOffset(kTexture.get(), level, 0, 0, &offset);
            regions.push_back({
                .pHostPointer = data + offset,
                .imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0, 1},
                .imageExtent = {std::max(1u, width >> level), std::max(1u, height >> level), 1},
            });
        }
        device.copyMemoryToImage({
            .dstImage = *asset.textureImage,
            .dstImageLayout = kKtxSampledLayout,
            .regionCount = static_cast<uint32_t>(regions.size()),
            .pRegions = regions.data(),
        });
    }
    logDebug(
        std::format("KTX texture uploaded: {}×{}, {} mips, format={}", width, height, mipLevels, vk::to_string(format)),
        "TextureManager");

    const vk::ImageViewCreateInfo viewInfo{.image = asset.textureImage,
                                           .viewType = vk::ImageViewType::e2D,
                                           .format = format,
                                           .subresourceRange = allLevels};
    asset.textureImageView = vk::raii::ImageView(device, viewInfo);

    descriptorManager.writeImageDescriptor(asset, viewInfo);
    return registerTexture(path, std::move(asset));
}

uint32_t TextureManager::uploadDecoded(const std::string& cacheKey, StbPixels pixels, int texWidth, int texHeight,
                                       TextureColorSpace colorSpace, std::string_view origin)
{
    if (!pixels) {
        throw std::runtime_error(std::format("Failed to decode texture '{}' from {}", cacheKey, origin));
    }
    return uploadRgba8(cacheKey, pixels.get(), texWidth, texHeight, rgbaFormat(colorSpace));
}

uint32_t TextureManager::uploadRgba8(const std::string& cacheKey, const void* pixels, int texWidth, int texHeight,
                                     vk::Format format)
{
    const vk::DeviceSize imageSize = static_cast<vk::DeviceSize>(texWidth) * static_cast<vk::DeviceSize>(texHeight) * 4;
    const uint32_t mipLevels = static_cast<uint32_t>(std::floor(std::log2(std::max(texWidth, texHeight)))) + 1;

    TextureAsset asset{};
    allocator.createImage2D(static_cast<uint32_t>(texWidth), static_cast<uint32_t>(texHeight), mipLevels,
                            vk::SampleCountFlagBits::e1, format,
                            vk::ImageUsageFlagBits::eHostTransfer | vk::ImageUsageFlagBits::eTransferSrc |
                                vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled,
                            asset.textureImage, asset.textureImageMemory, "TextureImageMemory");
    setDebugName(device, asset.textureImage, "TextureImage");
    const size_t texBytes = static_cast<size_t>(imageSize) + static_cast<size_t>(imageSize) / 3u;
    tracyResourceAlloc(static_cast<VkImage>(*asset.textureImage), texBytes, "GPU/Textures");
#ifdef TRACY_ENABLE
    {
        const std::string texMsg = std::format("Texture '{}' {}x{} mips={}", cacheKey, texWidth, texHeight, mipLevels);
        TracyMessage(texMsg.c_str(), texMsg.size());
    }
    TracyPlot("Vulkan/HostImageCopyBytes", static_cast<double>(imageSize));
#endif

    {
        ZoneScopedN("TextureManager::copyMemoryToImage");
        const vk::HostImageLayoutTransitionInfo hostTransition{
            .image = *asset.textureImage,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = hostCopyDstLayout,
            .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, mipLevels, 0, 1},
        };
        device.transitionImageLayout({hostTransition});

        const vk::MemoryToImageCopy region{
            .pHostPointer = pixels,
            .memoryRowLength = 0,
            .memoryImageHeight = 0,
            .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
            .imageOffset = {0, 0, 0},
            .imageExtent = {static_cast<uint32_t>(texWidth), static_cast<uint32_t>(texHeight), 1},
        };
        const vk::CopyMemoryToImageInfo copyInfo{
            .dstImage = *asset.textureImage,
            .dstImageLayout = hostCopyDstLayout,
            .regionCount = 1,
            .pRegions = &region,
        };
        device.copyMemoryToImage(copyInfo);
    }

    // host-written level 0 → TransferDst, then the blit chain; outside a batch this texture is its own batch
    const bool ownsBatch = !uploadBatch;
    if (ownsBatch) {
        beginUploadBatch();
    }
    vk::raii::CommandBuffer& commandBuffer = *uploadBatch;
    transitionImageLayout(&commandBuffer, *asset.textureImage, hostCopyDstLayout, vk::ImageLayout::eTransferDstOptimal,
                          {vk::ImageAspectFlagBits::eColor, 0, mipLevels, 0, 1}, VK_QUEUE_FAMILY_IGNORED,
                          VK_QUEUE_FAMILY_IGNORED, vk::PipelineStageFlagBits2::eHost,
                          vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eHostWrite,
                          vk::AccessFlagBits2::eTransferWrite);
    generateMipmaps(commandBuffer, asset.textureImage, texWidth, texHeight, mipLevels);
    if (ownsBatch) {
        flushUploadBatch();
    }

    const vk::ImageViewCreateInfo viewInfo{.image = asset.textureImage,
                                           .viewType = vk::ImageViewType::e2D,
                                           .format = format,
                                           .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, mipLevels, 0, 1}};
    asset.textureImageView = vk::raii::ImageView(device, viewInfo);
    asset.width = static_cast<uint32_t>(texWidth);
    asset.height = static_cast<uint32_t>(texHeight);

    descriptorManager.writeImageDescriptor(asset, viewInfo);

    logDebug(std::format("STB texture loaded: {}×{}, {} mips (hostImageCopy) key={}", texWidth, texHeight, mipLevels,
                         cacheKey),
             "TextureManager");
    return registerTexture(cacheKey, std::move(asset));
}

uint32_t TextureManager::registerTexture(const std::string& cacheKey, TextureAsset&& asset)
{
    const uint32_t heapIndex = asset.descriptorHeapIndex;
    loadedTextures.insert_or_assign(cacheKey, std::move(asset));
    heapEntries.insert_or_assign(heapIndex, HeapEntry{.cacheKey = cacheKey, .refCount = 0});
    return heapIndex;
}

void TextureManager::destroyImage(TextureAsset& asset) const
{
    // view before its image
    asset.textureImageView = nullptr;
    destroyVmaImage(allocator.allocator, asset.textureImage, asset.textureImageMemory, "GPU/Textures");
}

void TextureManager::destroyTexture(uint32_t heapIndex)
{
    const auto entry = heapEntries.find(heapIndex);
    if (entry == heapEntries.end()) {
        return;
    }
    const std::string key = entry->second.cacheKey;
    heapEntries.erase(entry);

    // Defer both GPU image destruction and descriptor-heap slot return until in-flight frames finish (M7.1 / R5)
    if (const auto asset = loadedTextures.find(key); asset != loadedTextures.end()) {
        TextureAsset retired = std::move(asset->second);
        loadedTextures.erase(asset);
        retireQueue.retire(std::move(retired), descriptorManager);
    } else {
        logError(std::format("Texture heap={} has no image for key {}", heapIndex, key), "TextureManager");
        retireQueue.retireImageDescriptor(descriptorManager, heapIndex);
    }
    logDebug(std::format("Texture retired: heap={} key={}", heapIndex, key), "TextureManager");
}

void TextureManager::retain(std::span<const uint32_t> heapIndices)
{
    for (const uint32_t heapIndex : heapIndices) {
        if (const auto entry = heapEntries.find(heapIndex); entry != heapEntries.end()) {
            ++entry->second.refCount;
        }
    }
}

void TextureManager::release(std::span<const uint32_t> heapIndices)
{
    ZoneScopedN("TextureManager::release");
    for (const uint32_t heapIndex : heapIndices) {
        const auto entry = heapEntries.find(heapIndex);
        if (entry == heapEntries.end() || entry->second.refCount == 0) {
            continue;
        }
        if (--entry->second.refCount == 0) {
            destroyTexture(heapIndex);
        }
    }
}

void TextureManager::releaseUnreferenced(std::span<const uint32_t> heapIndices)
{
    for (const uint32_t heapIndex : heapIndices) {
        if (const auto entry = heapEntries.find(heapIndex); entry != heapEntries.end() && entry->second.refCount == 0) {
            destroyTexture(heapIndex);
        }
    }
}

void TextureManager::beginUploadBatch()
{
    ZoneScopedN("TextureManager::beginUploadBatch");
    if (uploadBatch) {
        throw std::runtime_error("Texture upload batch already open");
    }
    const vk::CommandBufferAllocateInfo allocInfo{
        .commandPool = commandPool, .level = vk::CommandBufferLevel::ePrimary, .commandBufferCount = 1};
    auto commandBuffers = device.allocateCommandBuffers(allocInfo);
    uploadBatch.emplace(std::move(commandBuffers[0]));
    uploadBatch->begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
}

// One submit for every texture recorded since beginUploadBatch; waits on a fence, not the whole queue.
void TextureManager::flushUploadBatch()
{
    ZoneScopedN("TextureManager::flushUploadBatch");
    if (!uploadBatch) {
        return;
    }
    // close the batch first so a failed submit cannot leave it half-open
    vk::raii::CommandBuffer commandBuffer = std::move(*uploadBatch);
    uploadBatch.reset();
    commandBuffer.end();

    const vk::raii::Fence fence(device, vk::FenceCreateInfo{});
    const vk::CommandBufferSubmitInfo commandBufferInfo{.commandBuffer = *commandBuffer};
    const vk::SubmitInfo2 submitInfo{.commandBufferInfoCount = 1, .pCommandBufferInfos = &commandBufferInfo};
    graphicsQueue.submit2(submitInfo, *fence);
    if (device.waitForFences({*fence}, vk::True, std::numeric_limits<uint64_t>::max()) != vk::Result::eSuccess) {
        throw std::runtime_error("Texture upload fence wait failed");
    }
}

// Blit chain; all levels must be in TransferDst on entry, all end in ShaderReadOnly.
// A level is promoted to TransferSrc only right before it is blitted from (avoids
// BestPractices-PipelineBarrier-readToReadBarrier). Linear-blit support is checked in init().
void TextureManager::generateMipmaps(vk::raii::CommandBuffer& commandBuffer, vk::raii::Image& image, int32_t texWidth,
                                     int32_t texHeight, uint32_t mipLevelsIn)
{
    ZoneScopedN("TextureManager::generateMipmaps");

    int32_t mipWidth = texWidth;
    int32_t mipHeight = texHeight;

    for (uint32_t i = 1; i < mipLevelsIn; ++i) {
        const vk::ImageMemoryBarrier2 toSrc{.srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                            .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                            .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                            .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
                                            .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                                            .newLayout = vk::ImageLayout::eTransferSrcOptimal,
                                            .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                                            .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                                            .image = image,
                                            .subresourceRange = {vk::ImageAspectFlagBits::eColor, i - 1, 1, 0, 1}};
        const vk::DependencyInfo toSrcDep{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &toSrc};
        commandBuffer.pipelineBarrier2(toSrcDep);

        vk::ImageBlit blit{};
        blit.srcSubresource = {vk::ImageAspectFlagBits::eColor, i - 1, 0, 1};
        blit.srcOffsets[0] = vk::Offset3D(0, 0, 0);
        blit.srcOffsets[1] = vk::Offset3D(mipWidth, mipHeight, 1);
        blit.dstSubresource = {vk::ImageAspectFlagBits::eColor, i, 0, 1};
        blit.dstOffsets[0] = vk::Offset3D(0, 0, 0);
        blit.dstOffsets[1] = vk::Offset3D(std::max(mipWidth / 2, 1), std::max(mipHeight / 2, 1), 1);

        commandBuffer.blitImage(image, vk::ImageLayout::eTransferSrcOptimal, image,
                                vk::ImageLayout::eTransferDstOptimal, {blit}, vk::Filter::eLinear);

        mipWidth = std::max(mipWidth / 2, 1);
        mipHeight = std::max(mipHeight / 2, 1);
    }

    // blit sources leave TransferSrc, the last level leaves TransferDst
    if (mipLevelsIn == 1) {
        const vk::ImageMemoryBarrier2 toSampled{.srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
                                                .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                                                .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader,
                                                .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
                                                .oldLayout = vk::ImageLayout::eTransferDstOptimal,
                                                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
                                                .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                                                .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                                                .image = image,
                                                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
        const vk::DependencyInfo dep{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &toSampled};
        commandBuffer.pipelineBarrier2(dep);
    } else {
        const std::array<vk::ImageMemoryBarrier2, 2> barriers{{
            // blit sources [0, last)
            {.srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
             .srcAccessMask = vk::AccessFlagBits2::eTransferRead,
             .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader,
             .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
             .oldLayout = vk::ImageLayout::eTransferSrcOptimal,
             .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
             .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
             .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
             .image = image,
             .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, mipLevelsIn - 1, 0, 1}},
            // last mip is still TransferDst
            {.srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
             .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
             .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader,
             .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
             .oldLayout = vk::ImageLayout::eTransferDstOptimal,
             .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
             .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
             .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
             .image = image,
             .subresourceRange = {vk::ImageAspectFlagBits::eColor, mipLevelsIn - 1, 1, 0, 1}},
        }};
        const vk::DependencyInfo dep{.imageMemoryBarrierCount = 2, .pImageMemoryBarriers = barriers.data()};
        commandBuffer.pipelineBarrier2(dep);
    }
}
