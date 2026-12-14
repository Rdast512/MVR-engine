#pragma once

#include "../rt/vk_omm.hpp"
#include "geometry_store.hpp"
#include "ktx2_encoder.hpp"
#include "pbr.hpp"
#include "texture_color_space.hpp"
#include "types.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

inline constexpr std::array<char, 8> kAssetCacheMagic = {'E', 'C', 'C', 'H', '0', '0', '0', '1'};
// Bump whenever quantized geometry, OMM, material, or BC7/BC5 texture layouts change (invalidates stale .ecache files)
inline constexpr uint32_t kAssetCacheVersion = 1u;
inline constexpr uint32_t kAssetCacheGDeflatePageSize = 65536u; // 64 KiB tiles for VK_EXT_memory_decompression
inline constexpr size_t kCachedGeometryStreamCount = 18u; // matches kAssetBufferCount

enum class CacheBlobKind : uint32_t
{
    GeometryBuffer = 0, // subId = AssetBuffer index
    OmmIndexBytes = 1, // subId = baked OMM primitive index
    OmmArrayData = 2, // subId = baked OMM primitive index
    OmmDescArray = 3, // subId = baked OMM primitive index
    TextureMipChain = 4, // subId = model-local texture index (all mips concatenated; per-mip slices in metadata)
};

// Fixed-size binary header at offset 0 of every .ecache file.
struct AssetCacheHeader
{
    std::array<char, 8> magic = kAssetCacheMagic;
    uint32_t version = kAssetCacheVersion;
    uint32_t flags = 0;

    uint64_t sourceHash = 0;
    int64_t sourceMtimeNs = 0;
    uint64_t sourceFileSize = 0;
    uint64_t ommConfigHash = 0;

    uint32_t presentStreams = 0;
    uint32_t extraAttributeMask = 0;
    glm::vec4 localBounds{0.0f};
    MeshletDraw unionMeshletDraw{};

    uint64_t metadataOffset = 0;
    uint64_t metadataBytes = 0;
    uint32_t blobCount = 0;
    uint32_t pageCount = 0;
    uint64_t blobTableOffset = 0;
    uint64_t pageTableOffset = 0;
    uint64_t payloadBaseOffset = 0;
};

struct AssetCacheBlobDesc
{
    uint32_t kind = 0;
    uint32_t subId = 0;
    uint32_t firstPage = 0;
    uint32_t pageCount = 0;
    uint64_t uncompressedSize = 0;
    uint32_t crc32 = 0;
    uint32_t pad0 = 0;
};
static_assert(sizeof(AssetCacheBlobDesc) == 32);

struct AssetCachePageDesc
{
    uint64_t fileOffset = 0; // 16-byte aligned for VK_EXT_memory_decompression BDA
    uint32_t compressedSize = 0;
    uint32_t uncompressedSize = 0; // <= kAssetCacheGDeflatePageSize
};
static_assert(sizeof(AssetCachePageDesc) == 16);

struct CachedRange
{
    uint32_t first = 0;
    uint32_t count = 0;
};

struct CachedMaterialRecord
{
    std::string name;
    GpuMaterial material{}; // texture/sampler fields store model-local indices or kNoneIndex
    MaterialPbrExtension extension{}; // texture/sampler fields store model-local indices or kNoneIndex
};

struct CachedTextureRecord
{
    std::string cacheKey;
    TextureColorSpace colorSpace = TextureColorSpace::Srgb;
    bool isNormalMap = false;
    EncodedBcTexture texture; // format, width, height, mips[], raw BC7/BC5/BCn bytes
};

// Self-contained finalized model snapshot reconstructed from .ecache (all indices model-local).
struct CachedModelData
{
    std::string sourceKey;
    uint32_t presentStreams = 0;
    uint32_t extraAttributeMask = 0;
    glm::vec4 localBounds{0.0f};
    MeshletDraw unionMeshletDraw{};

    std::vector<SamplerOmmParams> samplers;
    std::vector<CachedTextureRecord> textures;
    std::vector<CachedMaterialRecord> materials;
    std::vector<PrimitiveDraw> primitiveDraws; // model-relative offsets, local materialId
    std::vector<NodeDraw> nodeDraws; // model-relative firstPrimitive
    std::vector<GpuLight> lights;
    std::vector<CachedRange> emissivePrimRanges;

    // Finalized quantized GPU streams indexed by AssetBuffer (empty for Materials/PbrExt/Lights)
    std::array<std::vector<std::byte>, kCachedGeometryStreamCount> geometryStreams;
    BakedModelOmm bakedOmm;

    // Diagnostics
    double diskReadMs = 0.0;
    double decompressMs = 0.0;
    uint64_t compressedFileBytes = 0;
    uint64_t uncompressedPayloadBytes = 0;
};

// M7.3 GPU-decompression cache snapshot: keeps bulk geometry, OMM, and BC7/BC5 texture blobs GDeflate-compressed
// for direct RebarUploadRing -> vkCmdDecompressMemoryEXT streaming on async compute.
struct CompressedCachedModelData
{
    std::string sourceKey;
    uint32_t presentStreams = 0;
    uint32_t extraAttributeMask = 0;
    glm::vec4 localBounds{0.0f};
    MeshletDraw unionMeshletDraw{};

    std::vector<SamplerOmmParams> samplers;
    std::vector<CachedTextureRecord> textures; // metadata + mip slices only (texture.data stays empty)
    std::vector<CachedMaterialRecord> materials;
    std::vector<PrimitiveDraw> primitiveDraws;
    std::vector<NodeDraw> nodeDraws;
    std::vector<GpuLight> lights;
    std::vector<CachedRange> emissivePrimRanges;
    BakedModelOmm bakedOmm; // metadata + usages only (indexBytes/arrayData/descArray stay compressed)

    // Raw .ecache file bytes + blob/page tables streamed directly into RebarUploadRing
    std::vector<uint8_t> rawFileBytes;
    std::vector<AssetCacheBlobDesc> blobs;
    std::vector<AssetCachePageDesc> pages;

    // Small CPU-only streams needed for CLAS build & live MaterialStore ID remapping
    std::vector<glm::vec3> cpuPositions;
    std::vector<GpuMeshletDesc> cpuMeshlets;
    std::vector<uint32_t> cpuMeshletVertices;
    std::vector<GpuPrimitive> cpuPrimitives;
    std::vector<GpuEmissiveTriangle> cpuEmissiveTriangles;

    double diskReadMs = 0.0;
    double cpuMetaDecompressMs = 0.0;
    uint64_t compressedFileBytes = 0;
    uint64_t uncompressedPayloadBytes = 0;

    [[nodiscard]] const AssetCacheBlobDesc* findBlob(CacheBlobKind kind, uint32_t subId) const noexcept
    {
        const uint32_t k = static_cast<uint32_t>(kind);
        for (const AssetCacheBlobDesc& b : blobs) {
            if (b.kind == k && b.subId == subId) {
                return &b;
            }
        }
        return nullptr;
    }
};

// Payload captured after a cold glTF load and handed to AssetCache's background encoder/writer thread.
struct AssetCacheWriteJob
{
    std::filesystem::path sourcePath;
    uint64_t ommConfigHash = 0;
    uint32_t presentStreams = 0;
    uint32_t extraAttributeMask = 0;
    glm::vec4 localBounds{0.0f};
    MeshletDraw unionMeshletDraw{};

    std::vector<SamplerOmmParams> samplers;
    std::vector<CacheTextureSource> textureSources;
    // Optional pre-encoded BC7/BC5 mip chains (populated by M7.4 AssetStreamer so AssetCache skips re-encoding)
    std::vector<EncodedBcTexture> preEncodedTextures;
    std::vector<CachedMaterialRecord> materials;
    std::vector<PrimitiveDraw> primitiveDraws;
    std::vector<NodeDraw> nodeDraws;
    std::vector<GpuLight> lights;
    std::vector<CachedRange> emissivePrimRanges;

    std::array<std::vector<std::byte>, kCachedGeometryStreamCount> geometryStreams;
    BakedModelOmm bakedOmm;
};

// Remaps every texture and sampler slot across GpuMaterial + MaterialPbrExtension.
template <typename MapTex, typename MapSamp>
void remapMaterialSlots(GpuMaterial& mat, MaterialPbrExtension& ext, MapTex&& mapTex, MapSamp&& mapSamp)
{
    const auto remapPair = [&](uint32_t& tex, uint32_t& samp)
    {
        if (tex != kNoneIndex) {
            tex = mapTex(tex);
        }
        if (samp != kNoneIndex) {
            samp = mapSamp(samp);
        }
    };
    remapPair(mat.baseColorTex, mat.baseColorSamp);
    remapPair(mat.metalRoughTex, mat.metalRoughSamp);
    remapPair(mat.normalTex, mat.normalSamp);
    remapPair(mat.occlusionTex, mat.occlusionSamp);
    remapPair(mat.emissiveTex, mat.emissiveSamp);

    const auto remapRef = [&](MaterialTextureRef& ref) { remapPair(ref.tex, ref.samp); };
    remapRef(ext.specular);
    remapRef(ext.specularColor);
    remapRef(ext.clearcoat);
    remapRef(ext.clearcoatRoughness);
    remapRef(ext.clearcoatNormal);
    remapRef(ext.sheenColor);
    remapRef(ext.sheenRoughness);
    remapRef(ext.transmission);
    remapRef(ext.thickness);
    remapRef(ext.iridescence);
    remapRef(ext.iridescenceThickness);
    remapRef(ext.anisotropy);
    remapRef(ext.diffuseTransmission);
    remapRef(ext.diffuseTransmissionColor);
}

// Versioned GDeflate 1.0 disk cache (.ecache) with background KTX2 BC7/BC5 encoding & atomic file writes (M7.2).
class AssetCache
{
public:
    AssetCache();
    ~AssetCache();

    AssetCache(const AssetCache&) = delete;
    AssetCache& operator=(const AssetCache&) = delete;
    AssetCache(AssetCache&&) = delete;
    AssetCache& operator=(AssetCache&&) = delete;

    [[nodiscard]] bool isEnabled() const noexcept { return enabled; }
    [[nodiscard]] const std::filesystem::path& cacheDirectory() const noexcept { return cacheDir; }
    [[nodiscard]] std::filesystem::path cachePathFor(const std::filesystem::path& sourcePath) const;

    // Attempts to load and validate a cached model from disk (CPU GDeflate decompression fallback / A/B mode).
    [[nodiscard]] std::optional<CachedModelData> tryLoad(const std::filesystem::path& sourcePath,
                                                         uint64_t ommConfigHash) const;

    // Attempts to load and validate a cached model keeping bulk blobs GDeflate-compressed for GPU decompression (M7.3).
    [[nodiscard]] std::optional<CompressedCachedModelData> tryLoadCompressed(const std::filesystem::path& sourcePath,
                                                                             uint64_t ommConfigHash) const;

    // Encodes one CacheTextureSource to a BC7/BC5 mip chain (thread-safe, reusable by AssetStreamer M7.4).
    [[nodiscard]] static std::optional<EncodedBcTexture> encodeTextureSource(const CacheTextureSource& src);

    // Enqueues asynchronous BC7/BC5 encoding + GDeflate 1.0 compression + atomic .ecache write.
    void enqueueWrite(AssetCacheWriteJob&& job);

    // Blocks until all currently queued background cache writes finish.
    void waitForPendingWrites();

    [[nodiscard]] size_t pendingWriteCount() const;

private:
    void workerLoop();
    bool writeJobToDisk(const AssetCacheWriteJob& job) const;

    bool enabled = true;
    bool waitOnShutdown = false;
    uint32_t compressionLevel = 6u;
    std::filesystem::path cacheDir;

    mutable std::mutex mutex;
    std::condition_variable workCv;
    std::condition_variable idleCv;
    std::deque<AssetCacheWriteJob> queue;
    std::unordered_set<std::string> pendingFiles;
    bool workerBusy = false;
    std::atomic<bool> stopRequested{false};
    std::thread worker;
};
