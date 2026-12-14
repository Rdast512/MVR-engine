#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "../Constants.h"
#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"
#include "../util/vk_utils.hpp"
#include "geometry_store.hpp"
#include "ktx2_encoder.hpp"
#include "ktxvulkan.h"
#include "object_storage.hpp"
#include "texture_color_space.hpp"
#include "types.hpp"
#include "vk_allocator.hpp"
#include "vk_descriptors.hpp"
#include "vk_device.hpp"
#include "vk_frame_sync.hpp"
#include "vk_retire_queue.hpp"
#include "vk_upload_ring.hpp"

// Loads textures into GPU images and registers SampledImage descriptors on the
// resource heap. Sampling state comes from the DescriptorManager sampler heap
// (not a VkSampler object).
class TextureManager
{
public:
    struct StbFree
    {
        void operator()(unsigned char* pixels) const;
    };
    // stb RGBA8 pixels, freed on scope exit even when the upload throws
    using StbPixels = std::unique_ptr<unsigned char, StbFree>;

    // CPU-only decode result; pixels is null when decoding failed
    struct DecodedImage
    {
        StbPixels pixels;
        int width = 0;
        int height = 0;

        [[nodiscard]] std::span<const uint8_t> rgba() const
        {
            return {pixels.get(), static_cast<size_t>(width) * static_cast<size_t>(height) * 4u};
        }
    };

    explicit TextureManager(Device& deviceWrapper, const VkAllocator& allocator, DescriptorManager& descriptorManager,
                            RetireQueue& retireQueue);
    ~TextureManager();

    void init();

    // routes by file extension to the KTX or stb pipeline
    [[nodiscard]] uint32_t loadTexture(std::string texturePath, TextureColorSpace colorSpace = TextureColorSpace::Srgb);
    [[nodiscard]] uint32_t loadTextureFromMemory(std::string cacheKey, std::span<const uint8_t> bytes,
                                                 std::string_view mime, TextureColorSpace colorSpace);
    [[nodiscard]] uint32_t loadTextureFromPixels(std::string cacheKey, std::span<const uint8_t> rgba, uint32_t width,
                                                 uint32_t height, TextureColorSpace colorSpace);
    // Uploads a pre-encoded BC7/BC5/BCn mip chain (from .ecache) via Vulkan 1.4 hostImageCopy (zero staging/submit).
    [[nodiscard]] uint32_t loadTextureFromCompressedBc(std::string cacheKey, vk::Format format, uint32_t width,
                                                       uint32_t height, std::span<const Ktx2MipSlice> mips,
                                                       std::span<const uint8_t> data, TextureColorSpace colorSpace);

    struct GDeflateTextureUpload
    {
        std::string_view cacheKey;
        vk::Format format = vk::Format::eUndefined;
        uint32_t width = 0;
        uint32_t height = 0;
        std::span<const Ktx2MipSlice> mips;
        TextureColorSpace colorSpace = TextureColorSpace::Srgb;
        uint64_t uncompressedSize = 0;
        std::vector<std::span<const uint8_t>> compressedPages;
        std::vector<uint32_t> pageUncompressedSizes;
    };

    // RAII move-only GPU texture prepared on a background worker thread before render-thread adoption (M7.4).
    struct PreparedTexture
    {
        VmaAllocator allocator = nullptr;
        std::string cacheKey;
        TextureColorSpace colorSpace = TextureColorSpace::Srgb;
        vk::Format format = vk::Format::eUndefined;
        uint32_t mipLevels = 1u;
        TextureAsset asset;
        bool needsGraphicsAcquire = false;
        bool valid = false;

        PreparedTexture() = default;
        ~PreparedTexture();
        PreparedTexture(const PreparedTexture&) = delete;
        PreparedTexture& operator=(const PreparedTexture&) = delete;
        PreparedTexture(PreparedTexture&& other) noexcept;
        PreparedTexture& operator=(PreparedTexture&& other) noexcept;
        void destroy() noexcept;
    };

    // M7.3: Streams GDeflate BC7/BC5 mip chains through RebarUploadRing -> vkCmdDecompressMemoryEXT into transient
    // DeviceOnly scratch, copies to optimal images via vkCmdCopyMemoryToImageKHR, and performs graphics QFOT if needed.
    [[nodiscard]] std::vector<uint32_t> loadTexturesFromGDeflate(std::span<const GDeflateTextureUpload> requests,
                                                                 RebarUploadRing& uploadRing, FrameSync& frameSync);

    // M7.4 thread-safe worker helpers (never touch TextureManager maps or DescriptorManager):
    // Streams GDeflate BC7/BC5 mip chains on uploadRing's asset compute queue (caller holds uploadRing.lockUpload()).
    [[nodiscard]] static std::vector<PreparedTexture>
    prepareGDeflateTexturesAsync(const Device& deviceWrapper, const VkAllocator& allocator, RebarUploadRing& uploadRing,
                                 std::span<const GDeflateTextureUpload> requests);

    // Pure-device Vulkan 1.4 hostImageCopy into optimal VkImage (100% thread-safe for distinct images, no queue
    // submit).
    [[nodiscard]] static PreparedTexture
    prepareBcTextureHostCopy(const Device& deviceWrapper, const VkAllocator& allocator, std::string cacheKey,
                             vk::Format format, uint32_t width, uint32_t height, std::span<const Ktx2MipSlice> mips,
                             std::span<const uint8_t> data, TextureColorSpace colorSpace);

    // Render-thread adoption (<0.05 ms): deduplicates against loadedTextures and writes bindless descriptor heap slots.
    [[nodiscard]] std::vector<uint32_t> adoptPreparedTextures(std::vector<PreparedTexture>&& prepared,
                                                              uint32_t uploadQueueFamilyIndex,
                                                              std::vector<vk::ImageMemoryBarrier2>& outAcquireBarriers);
    [[nodiscard]] uint32_t getOrCreateSampler(int32_t minFilter, int32_t magFilter, int32_t wrapS, int32_t wrapT);
    [[nodiscard]] std::optional<SamplerOmmParams> samplerParams(uint32_t heapIndex) const;
    [[nodiscard]] bool isCached(std::string cacheKey, TextureColorSpace colorSpace) const;

    // 1x1 white, never released; freed heap slots are rewritten to it
    [[nodiscard]] uint32_t getDefaultTextureIndex() const noexcept { return defaultTextureIndex; }

    // Load calls never change reference counts; owners retain what they keep.
    // release destroys a texture and frees its heap slot when its count reaches 0 (GPU must be idle).
    void retain(std::span<const uint32_t> heapIndices);
    void release(std::span<const uint32_t> heapIndices);
    // destroys the textures in heapIndices that nobody retained (failed load cleanup)
    void releaseUnreferenced(std::span<const uint32_t> heapIndices);
    [[nodiscard]] uint32_t size() const noexcept { return static_cast<uint32_t>(heapEntries.size()); }

    struct TextureInfo
    {
        std::string name; // cache key without folder and color space
        vk::DeviceSize bytes = 0;
    };
    [[nodiscard]] std::optional<TextureInfo> textureInfo(uint32_t heapIndex) const;
    // base mip dimensions of an uploaded texture, or {0, 0} when unknown
    [[nodiscard]] glm::uvec2 textureExtent(uint32_t heapIndex) const;

    // Thread-safe decoders (no Vulkan); upload the result with loadTextureFromPixels
    [[nodiscard]] static DecodedImage decodeRgba8(std::span<const uint8_t> bytes);
    [[nodiscard]] static DecodedImage decodeRgba8File(const std::string& path);
    // RGBA8 bytes a decode would produce, read from the image header only; 0 when unreadable
    [[nodiscard]] static size_t decodedRgba8Bytes(std::span<const uint8_t> bytes);
    [[nodiscard]] static size_t decodedRgba8FileBytes(const std::string& path);
    [[nodiscard]] static bool isKtxPath(std::string_view path);
    // Decodes mip 0 of a KTX2 texture into a 1-byte-per-texel UNORM8 alpha plane for OMM baking (thread-safe).
    [[nodiscard]] static bool decodeAlphaPlaneFromKtx(const std::string& path, uint32_t& outWidth, uint32_t& outHeight,
                                                      std::vector<uint8_t>& outAlpha);

    // Uploads between begin and flush share one command buffer and one submit + fence wait.
    // Heap indices returned in between are valid, but the images are not sampleable until flush.
    void beginUploadBatch();
    void flushUploadBatch();

    // Stable handles / cached data — direct access
    Device& deviceWrapper;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;
    RetireQueue& retireQueue;
    const vk::raii::PhysicalDevice& physicalDevice;
    const vk::raii::Device& device;
    const vk::raii::Queue& graphicsQueue;
    uint32_t graphicsQueueFamilyIndex;

    std::unordered_map<std::string, TextureAsset> loadedTextures;
    vk::raii::CommandPool commandPool = nullptr;

private:
    // Resolve a relative path against the current working directory
    [[nodiscard]] static std::string resolvePath(std::string_view path);
    [[nodiscard]] std::optional<uint32_t> cachedHeapIndex(const std::string& key) const;

    void generateMipmaps(vk::raii::CommandBuffer& commandBuffer, vk::raii::Image& image, int32_t texWidth,
                         int32_t texHeight, uint32_t mipLevels);

    [[nodiscard]] uint32_t uploadKtx(const std::string& path);
    // origin names the source in the decode error (file / mime type)
    [[nodiscard]] uint32_t uploadDecoded(const std::string& cacheKey, StbPixels pixels, int texWidth, int texHeight,
                                         TextureColorSpace colorSpace, std::string_view origin);
    [[nodiscard]] uint32_t uploadRgba8(const std::string& cacheKey, const void* pixels, int texWidth, int texHeight,
                                       vk::Format format);
    // adds the texture to the cache and the heap-index table
    [[nodiscard]] uint32_t registerTexture(const std::string& cacheKey, TextureAsset&& asset);
    void destroyTexture(uint32_t heapIndex);
    void destroyImage(TextureAsset& asset) const;

    struct HeapEntry
    {
        std::string cacheKey; // into loadedTextures
        uint32_t refCount = 0;
    };
    std::unordered_map<uint64_t, uint32_t> samplerKeyToIndex;
    std::unordered_map<uint32_t, SamplerOmmParams> samplerIndexToParams;
    // validated once in init() for both RGBA8 formats
    vk::ImageLayout hostCopyDstLayout = vk::ImageLayout::eUndefined;
    std::optional<vk::raii::CommandBuffer> uploadBatch;

    std::unordered_map<uint32_t, HeapEntry> heapEntries;
    uint32_t defaultTextureIndex = 0;
};
