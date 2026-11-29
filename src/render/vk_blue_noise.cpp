#include "vk_blue_noise.hpp"
#include "static_headers/logger.hpp"
#include "util/debug.hpp"
#include "util/vk_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace
{
    constexpr uint32_t kN = BlueNoiseTexture::kTileSize;
    constexpr uint32_t kPixels = kN * kN;
    constexpr float kSigma = 1.9f;

    // Fast deterministic xorshift32 for initial binary pattern seeding
    uint32_t nextRand(uint32_t& state) noexcept
    {
        state ^= state << 13u;
        state ^= state >> 17u;
        state ^= state << 5u;
        return state;
    }

    // Builds a 2D toroidal Void-and-Cluster blue-noise rank mask in [0, 1) (Ulichney 1993).
    // Uses a precomputed toroidal Gaussian kernel table (radius 6) for < 8 ms startup generation.
    std::vector<float> generateVoidAndClusterMask(uint32_t seed)
    {
        constexpr int kRadius = 6;
        constexpr int kSpan = 2 * kRadius + 1;
        std::array<float, static_cast<size_t>(kSpan * kSpan)> kernel{};
        const float invTwoSigma2 = 1.0f / (2.0f * kSigma * kSigma);
        for (int dy = -kRadius; dy <= kRadius; ++dy) {
            for (int dx = -kRadius; dx <= kRadius; ++dx) {
                const float d2 = static_cast<float>(dx * dx + dy * dy);
                kernel[static_cast<size_t>((dy + kRadius) * kSpan + (dx + kRadius))] = std::exp(-d2 * invTwoSigma2);
            }
        }

        const auto addPoint = [&](std::vector<float>& energy, uint32_t px, uint32_t py, float sign) {
            for (int dy = -kRadius; dy <= kRadius; ++dy) {
                const uint32_t y = (py + kN + static_cast<uint32_t>(dy)) & (kN - 1u);
                const uint32_t row = y * kN;
                const size_t kRow = static_cast<size_t>((dy + kRadius) * kSpan);
                for (int dx = -kRadius; dx <= kRadius; ++dx) {
                    const uint32_t x = (px + kN + static_cast<uint32_t>(dx)) & (kN - 1u);
                    energy[row + x] += sign * kernel[kRow + static_cast<size_t>(dx + kRadius)];
                }
            }
        };

        // Initial random binary pattern (~10% density = 410 ones), then relax clusters into voids
        constexpr uint32_t kInitialOnes = kPixels / 10u;
        std::vector<uint8_t> binary(kPixels, 0u);
        std::vector<float> energy(kPixels, 0.0f);
        uint32_t rng = seed;
        uint32_t onesPlaced = 0;
        while (onesPlaced < kInitialOnes) {
            const uint32_t idx = nextRand(rng) & (kPixels - 1u);
            if (binary[idx] == 0u) {
                binary[idx] = 1u;
                addPoint(energy, idx & (kN - 1u), idx >> 6u, 1.0f);
                ++onesPlaced;
            }
        }

        const auto findTightestCluster = [&](const std::vector<uint8_t>& pat, const std::vector<float>& eng) {
            uint32_t best = 0;
            float bestVal = -1.0f;
            for (uint32_t i = 0; i < kPixels; ++i) {
                if (pat[i] != 0u && eng[i] > bestVal) {
                    bestVal = eng[i];
                    best = i;
                }
            }
            return best;
        };
        const auto findLargestVoid = [&](const std::vector<uint8_t>& pat, const std::vector<float>& eng) {
            uint32_t best = 0;
            float bestVal = 1.0e30f;
            for (uint32_t i = 0; i < kPixels; ++i) {
                if (pat[i] == 0u && eng[i] < bestVal) {
                    bestVal = eng[i];
                    best = i;
                }
            }
            return best;
        };

        // Relax initial prototype (bounded iterations for fast deterministic convergence)
        for (uint32_t iter = 0; iter < 1024u; ++iter) {
            const uint32_t cluster = findTightestCluster(binary, energy);
            binary[cluster] = 0u;
            addPoint(energy, cluster & (kN - 1u), cluster >> 6u, -1.0f);
            const uint32_t voidIdx = findLargestVoid(binary, energy);
            binary[voidIdx] = 1u;
            addPoint(energy, voidIdx & (kN - 1u), voidIdx >> 6u, 1.0f);
            if (cluster == voidIdx) {
                break;
            }
        }

        std::vector<uint32_t> rank(kPixels, 0u);
        // Phase 1: remove tightest clusters down to 0
        {
            std::vector<uint8_t> pat = binary;
            std::vector<float> eng = energy;
            for (int r = static_cast<int>(kInitialOnes) - 1; r >= 0; --r) {
                const uint32_t c = findTightestCluster(pat, eng);
                pat[c] = 0u;
                addPoint(eng, c & (kN - 1u), c >> 6u, -1.0f);
                rank[c] = static_cast<uint32_t>(r);
            }
        }
        // Phase 2: fill largest voids up to half density
        std::vector<uint8_t> pat = binary;
        std::vector<float> eng = energy;
        constexpr uint32_t kHalf = kPixels / 2u;
        for (uint32_t r = kInitialOnes; r < kHalf; ++r) {
            const uint32_t v = findLargestVoid(pat, eng);
            pat[v] = 1u;
            addPoint(eng, v & (kN - 1u), v >> 6u, 1.0f);
            rank[v] = r;
        }
        // Phase 3: invert pattern (zeros become minority) and remove tightest zero-clusters
        std::vector<uint8_t> invPat(kPixels, 0u);
        std::vector<float> invEng(kPixels, 0.0f);
        for (uint32_t i = 0; i < kPixels; ++i) {
            if (pat[i] == 0u) {
                invPat[i] = 1u;
                addPoint(invEng, i & (kN - 1u), i >> 6u, 1.0f);
            }
        }
        for (uint32_t r = kHalf; r < kPixels; ++r) {
            const uint32_t c = findTightestCluster(invPat, invEng);
            invPat[c] = 0u;
            addPoint(invEng, c & (kN - 1u), c >> 6u, -1.0f);
            rank[c] = r;
        }

        std::vector<float> mask(kPixels, 0.0f);
        constexpr float kInvPixels = 1.0f / static_cast<float>(kPixels);
        for (uint32_t i = 0; i < kPixels; ++i) {
            mask[i] = (static_cast<float>(rank[i]) + 0.5f) * kInvPixels;
        }
        return mask;
    }
} // namespace

BlueNoiseTexture::BlueNoiseTexture(const Device& device, const VkAllocator& allocator, FrameSync& /*frameSync*/,
                                   DescriptorManager& descriptorManager) :
    allocator(allocator), descriptorManager(descriptorManager)
{
    ZoneScopedN("BlueNoiseTexture::init");
    // 4 independent 64x64 Void-and-Cluster spatial blue-noise masks (RGBA channels, 16 KiB total -> L1 cache resident)
    const std::vector<float> mask0 = generateVoidAndClusterMask(0x9e3779b9u);
    const std::vector<float> mask1 = generateVoidAndClusterMask(0x243f6a88u);
    const std::vector<float> mask2 = generateVoidAndClusterMask(0xb7e15163u);
    const std::vector<float> mask3 = generateVoidAndClusterMask(0x85ebca6bu);

    constexpr vk::DeviceSize kImageBytes = static_cast<vk::DeviceSize>(kTileSize) * kTileSize * 4u;
    std::vector<uint8_t> texels(static_cast<size_t>(kImageBytes));
    for (uint32_t i = 0; i < kPixels; ++i) {
        const std::array<float, 4> values = {mask0[i], mask1[i], mask2[i], mask3[i]};
        const size_t dst = static_cast<size_t>(i) * 4u;
        for (size_t c = 0; c < 4u; ++c) {
            texels[dst + c] = static_cast<uint8_t>(std::clamp(values[c] * 255.0f + 0.5f, 0.0f, 255.0f));
        }
    }

    allocator.createImage2D(kTileSize, kTileSize, 1, vk::SampleCountFlagBits::e1, vk::Format::eR8G8B8A8Unorm,
                            vk::ImageUsageFlagBits::eHostTransfer | vk::ImageUsageFlagBits::eSampled, image, memory,
                            "StbnBlueNoiseMemory");
    setDebugName(device.vkdevice, image, "StbnBlueNoise64x64");
    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
    // Vulkan 1.4 host image copy (matches TextureManager: zero staging buffer, zero command buffer, queue-independent)
    const vk::HostImageLayoutTransitionInfo hostTransition{
        .image = *image,
        .oldLayout = vk::ImageLayout::eUndefined,
        .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
        .subresourceRange = colorRange,
    };
    device.vkdevice.transitionImageLayout({hostTransition});
    const vk::MemoryToImageCopy region{
        .pHostPointer = texels.data(),
        .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
        .imageExtent = {kTileSize, kTileSize, 1},
    };
    device.vkdevice.copyMemoryToImage({
        .dstImage = *image,
        .dstImageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
        .regionCount = 1,
        .pRegions = &region,
    });

    const vk::ImageViewCreateInfo viewInfo{
        .image = *image,
        .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR8G8B8A8Unorm,
        .subresourceRange = colorRange,
    };
    view = vk::raii::ImageView(device.vkdevice, viewInfo);
    setDebugName(device.vkdevice, view, "StbnBlueNoiseView");
    sampledIndex = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eSampledImage,
                                                          vk::ImageLayout::eShaderReadOnlyOptimal);
    logInfo("STBN 64x64 RGBA8 Void-and-Cluster blue noise initialized (16 KiB, hostImageCopy)", "BlueNoise");
}

BlueNoiseTexture::~BlueNoiseTexture()
{
    if (sampledIndex != kNoneIndex) {
        descriptorManager.freeImageDescriptor(sampledIndex);
        sampledIndex = kNoneIndex;
    }
    view = nullptr;
    destroyVmaImage(allocator.allocator, image, memory);
}
