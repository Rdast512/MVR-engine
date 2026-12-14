#include "asset_cache.hpp"

#include "../static_headers/logger.hpp"
#include "../util/vk_tracy.hpp"
#include "texture_manager.hpp"
#include "vk_asset_buffers.hpp"

#include <libdeflate.h>
#include <taskflow/algorithm/for_each.hpp>
#include <taskflow/taskflow.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace
{
    constexpr uint64_t kPayloadPageAlignment = 16u;

    [[nodiscard]] constexpr uint64_t alignUp64(uint64_t value, uint64_t align) noexcept
    {
        return (value + align - 1u) & ~(align - 1u);
    }

    [[nodiscard]] uint64_t fnv1a64(std::string_view text) noexcept
    {
        uint64_t h = 14695981039346656037ull;
        for (const unsigned char c : text) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ull;
        }
        return h;
    }

    [[nodiscard]] std::string normalizedSourceKey(const std::filesystem::path& path)
    {
        std::error_code ec;
        std::filesystem::path p = std::filesystem::weakly_canonical(path, ec);
        if (ec) {
            p = path;
        }
        return p.generic_string();
    }

    struct SourceFingerprint
    {
        uint64_t pathHash = 0;
        int64_t mtimeNs = 0;
        uint64_t fileSize = 0;
        bool valid = false;
    };

    [[nodiscard]] SourceFingerprint fingerprintFile(const std::filesystem::path& path)
    {
        SourceFingerprint fp{};
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec) || ec) {
            return fp;
        }
        const auto mtime = std::filesystem::last_write_time(path, ec);
        if (ec) {
            return fp;
        }
        const uint64_t fsize = std::filesystem::file_size(path, ec);
        if (ec) {
            return fp;
        }
        fp.pathHash = fnv1a64(normalizedSourceKey(path));
        fp.mtimeNs = std::chrono::duration_cast<std::chrono::nanoseconds>(mtime.time_since_epoch()).count();
        fp.fileSize = fsize;
        fp.valid = true;
        return fp;
    }

    [[nodiscard]] std::string safeStem(std::string_view in)
    {
        std::string out;
        out.reserve(in.size());
        for (const unsigned char c : in) {
            out += (std::isalnum(c) != 0 || c == '-' || c == '_') ? static_cast<char>(c) : '_';
        }
        return out.empty() ? std::string("model") : out;
    }

    class BinaryWriter
    {
    public:
        template <typename T>
            requires std::is_trivially_copyable_v<T>
        void writePod(const T& value)
        {
            const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
            buf.insert(buf.end(), bytes, bytes + sizeof(T));
        }

        template <typename T>
            requires std::is_trivially_copyable_v<T>
        void writeSpan(std::span<const T> items)
        {
            const auto count = static_cast<uint32_t>(items.size());
            writePod(count);
            if (!items.empty()) {
                const auto* bytes = reinterpret_cast<const uint8_t*>(items.data());
                buf.insert(buf.end(), bytes, bytes + items.size_bytes());
            }
        }

        void writeString(std::string_view text)
        {
            const auto len = static_cast<uint32_t>(text.size());
            writePod(len);
            if (!text.empty()) {
                const auto* bytes = reinterpret_cast<const uint8_t*>(text.data());
                buf.insert(buf.end(), bytes, bytes + text.size());
            }
        }

        [[nodiscard]] const std::vector<uint8_t>& bytes() const noexcept { return buf; }

    private:
        std::vector<uint8_t> buf;
    };

    class BinaryReader
    {
    public:
        explicit BinaryReader(std::span<const uint8_t> dataIn) : data(dataIn) {}

        template <typename T>
            requires std::is_trivially_copyable_v<T>
        [[nodiscard]] bool readPod(T& out)
        {
            if (pos + sizeof(T) > data.size()) {
                return false;
            }
            std::memcpy(&out, data.data() + pos, sizeof(T));
            pos += sizeof(T);
            return true;
        }

        template <typename T>
            requires std::is_trivially_copyable_v<T>
        [[nodiscard]] bool readVec(std::vector<T>& out)
        {
            uint32_t count = 0;
            if (!readPod(count)) {
                return false;
            }
            const uint64_t byteCount = static_cast<uint64_t>(count) * sizeof(T);
            if (pos + byteCount > data.size()) {
                return false;
            }
            out.resize(count);
            if (byteCount > 0u) {
                std::memcpy(out.data(), data.data() + pos, static_cast<size_t>(byteCount));
                pos += static_cast<size_t>(byteCount);
            }
            return true;
        }

        [[nodiscard]] bool readString(std::string& out)
        {
            uint32_t len = 0;
            if (!readPod(len) || pos + len > data.size()) {
                return false;
            }
            out.assign(reinterpret_cast<const char*>(data.data() + pos), len);
            pos += len;
            return true;
        }

    private:
        std::span<const uint8_t> data;
        size_t pos = 0;
    };

    struct CompressedBlob
    {
        CacheBlobKind kind = CacheBlobKind::GeometryBuffer;
        uint32_t subId = 0;
        uint64_t uncompressedSize = 0;
        uint32_t crc32 = 0;
        std::vector<std::vector<uint8_t>> pages;
        std::vector<uint32_t> pageUncompressedSizes;
    };

    [[nodiscard]] bool compressGDeflateBlob(std::span<const uint8_t> src, uint32_t level, CompressedBlob& out,
                                            const std::atomic<bool>& stopFlag)
    {
        out.uncompressedSize = src.size();
        out.crc32 = src.empty() ? 0u : libdeflate_crc32(0u, src.data(), src.size());
        out.pages.clear();
        out.pageUncompressedSizes.clear();
        if (src.empty()) {
            return true;
        }

        const int clampedLevel = std::clamp(static_cast<int>(level), 1, 12);
        libdeflate_gdeflate_compressor* comp = libdeflate_alloc_gdeflate_compressor(clampedLevel);
        if (comp == nullptr) {
            return false;
        }
        struct CompGuard
        {
            libdeflate_gdeflate_compressor* ptr;
            ~CompGuard() { libdeflate_free_gdeflate_compressor(ptr); }
        } guard{comp};

        const size_t pageCount = (src.size() + kAssetCacheGDeflatePageSize - 1u) / kAssetCacheGDeflatePageSize;
        out.pages.resize(pageCount);
        out.pageUncompressedSizes.resize(pageCount);

        for (size_t p = 0; p < pageCount; ++p) {
            if (stopFlag.load(std::memory_order_relaxed)) {
                return false;
            }
            const size_t offset = p * kAssetCacheGDeflatePageSize;
            const size_t chunkSize = std::min<size_t>(kAssetCacheGDeflatePageSize, src.size() - offset);
            size_t npages = 0;
            const size_t bound = libdeflate_gdeflate_compress_bound(comp, chunkSize, &npages);
            if (npages != 1u || bound == 0u) {
                return false;
            }
            out.pages[p].resize(bound);
            libdeflate_gdeflate_out_page outPage{
                .data = out.pages[p].data(),
                .nbytes = bound,
            };
            const size_t written = libdeflate_gdeflate_compress(comp, src.data() + offset, chunkSize, &outPage, 1u);
            if (written == 0u || outPage.nbytes == 0u) {
                return false;
            }
            out.pages[p].resize(outPage.nbytes);
            out.pageUncompressedSizes[p] = static_cast<uint32_t>(chunkSize);
        }
        return true;
    }

    [[nodiscard]] bool decompressGDeflateBlob(std::span<const uint8_t> fileBytes, const AssetCacheBlobDesc& desc,
                                              std::span<const AssetCachePageDesc> allPages, std::vector<uint8_t>& out)
    {
        out.resize(static_cast<size_t>(desc.uncompressedSize));
        if (desc.uncompressedSize == 0u) {
            return true;
        }
        if (desc.firstPage + desc.pageCount > allPages.size()) {
            return false;
        }

        libdeflate_gdeflate_decompressor* decomp = libdeflate_alloc_gdeflate_decompressor();
        if (decomp == nullptr) {
            return false;
        }
        struct DecompGuard
        {
            libdeflate_gdeflate_decompressor* ptr;
            ~DecompGuard() { libdeflate_free_gdeflate_decompressor(ptr); }
        } guard{decomp};

        size_t dstOffset = 0;
        for (uint32_t i = 0; i < desc.pageCount; ++i) {
            const AssetCachePageDesc& page = allPages[desc.firstPage + i];
            if (page.fileOffset + page.compressedSize > fileBytes.size() ||
                dstOffset + page.uncompressedSize > out.size()) {
                return false;
            }
            libdeflate_gdeflate_in_page inPage{
                .data = fileBytes.data() + page.fileOffset,
                .nbytes = page.compressedSize,
            };
            size_t actualOut = 0;
            const libdeflate_result res = libdeflate_gdeflate_decompress(decomp, &inPage, 1u, out.data() + dstOffset,
                                                                         page.uncompressedSize, &actualOut);
            if (res != LIBDEFLATE_SUCCESS || actualOut != page.uncompressedSize) {
                return false;
            }
            dstOffset += actualOut;
        }
        if (dstOffset != out.size()) {
            return false;
        }
        const uint32_t crc = libdeflate_crc32(0u, out.data(), out.size());
        return crc == desc.crc32;
    }

    [[nodiscard]] std::optional<EncodedBcTexture> encodeTextureSource(const CacheTextureSource& src)
    {
        if (!src.filePath.empty() && TextureManager::isKtxPath(src.filePath)) {
            return extractBcMipChainFromKtx2File(src.filePath);
        }

        const Ktx2EncodeTarget target = (src.colorSpace == TextureColorSpace::Srgb)
            ? Ktx2EncodeTarget::Bc7Srgb
            : (src.isNormalMap ? Ktx2EncodeTarget::Bc5Normal : Ktx2EncodeTarget::Bc7Unorm);

        if (!src.decodedRgba.empty() && src.width > 0u && src.height > 0u) {
            return encodeBcMipChainFromRgba8(src.decodedRgba, src.width, src.height, target,
                                             KTX_PACK_UASTC_LEVEL_FASTEST);
        }

        TextureManager::DecodedImage decoded{};
        if (!src.encodedBytes.empty()) {
            decoded = TextureManager::decodeRgba8(src.encodedBytes);
        } else if (!src.filePath.empty()) {
            decoded = TextureManager::decodeRgba8File(src.filePath);
        }
        if (!decoded.pixels || decoded.width <= 0 || decoded.height <= 0) {
            return std::nullopt;
        }
        return encodeBcMipChainFromRgba8(decoded.rgba(), static_cast<uint32_t>(decoded.width),
                                         static_cast<uint32_t>(decoded.height), target, KTX_PACK_UASTC_LEVEL_FASTEST);
    }

    // Minimal POD header per OMM primitive inside metadata (vectors serialized right after)
    struct CachedOmmPrimHeader
    {
        uint32_t primitiveIndex = 0;
        uint32_t triangleCount = 0;
        uint32_t indexStride = 0;
        uint32_t format = 0;
        uint32_t specialTransparent = 0;
        uint32_t specialOpaque = 0;
        uint32_t specialUnknownTransparent = 0;
        uint32_t specialUnknownOpaque = 0;
        std::array<uint32_t, 13> subdivHistogram{};
        uint32_t valid = 0;
    };
    struct ParsedCacheContainer
    {
        AssetCacheHeader header{};
        std::filesystem::path cachePath;
        std::vector<uint8_t> fileBytes;
        std::vector<AssetCacheBlobDesc> blobs;
        std::vector<AssetCachePageDesc> pages;
        double diskReadMs = 0.0;

        std::vector<SamplerOmmParams> samplers;
        std::vector<CachedTextureRecord> textures;
        std::vector<CachedMaterialRecord> materials;
        std::vector<PrimitiveDraw> primitiveDraws;
        std::vector<NodeDraw> nodeDraws;
        std::vector<GpuLight> lights;
        std::vector<CachedRange> emissivePrimRanges;
        BakedModelOmm bakedOmm;
    };

    [[nodiscard]] std::optional<ParsedCacheContainer> loadCacheContainer(const std::filesystem::path& cachePath,
                                                                         const std::filesystem::path& sourcePath,
                                                                         uint64_t ommConfigHash)
    {
        const SourceFingerprint fp = fingerprintFile(sourcePath);
        if (!fp.valid) {
            return std::nullopt;
        }
        std::error_code ec;
        if (!std::filesystem::is_regular_file(cachePath, ec) || ec) {
            return std::nullopt;
        }

        const auto readStart = std::chrono::steady_clock::now();
        std::ifstream in(cachePath, std::ios::binary | std::ios::ate);
        if (!in) {
            return std::nullopt;
        }
        const std::streamoff fileSize = in.tellg();
        if (fileSize < static_cast<std::streamoff>(sizeof(AssetCacheHeader))) {
            return std::nullopt;
        }
        in.seekg(0, std::ios::beg);
        ParsedCacheContainer c{};
        c.cachePath = cachePath;
        c.fileBytes.resize(static_cast<size_t>(fileSize));
        if (!in.read(reinterpret_cast<char*>(c.fileBytes.data()), fileSize)) {
            return std::nullopt;
        }
        c.diskReadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - readStart).count();

        std::memcpy(&c.header, c.fileBytes.data(), sizeof(c.header));
        if (c.header.magic != kAssetCacheMagic) {
            logWarn(std::format("AssetCache invalid magic in '{}'; rebuilding", cachePath.filename().string()),
                    "AssetCache");
            return std::nullopt;
        }
        if (c.header.version != kAssetCacheVersion) {
            logInfo(std::format("AssetCache stale version in '{}' (file={} current={}); invalidating",
                                cachePath.filename().string(), c.header.version, kAssetCacheVersion),
                    "AssetCache");
            return std::nullopt;
        }
        if (c.header.sourceHash != fp.pathHash || c.header.sourceMtimeNs != fp.mtimeNs ||
            c.header.sourceFileSize != fp.fileSize || c.header.ommConfigHash != ommConfigHash) {
            logInfo(
                std::format("AssetCache stale source/config for '{}'; invalidating", sourcePath.filename().string()),
                "AssetCache");
            return std::nullopt;
        }

        const uint64_t totalFileSize = c.fileBytes.size();
        const uint64_t blobTableBytes = static_cast<uint64_t>(c.header.blobCount) * sizeof(AssetCacheBlobDesc);
        const uint64_t pageTableBytes = static_cast<uint64_t>(c.header.pageCount) * sizeof(AssetCachePageDesc);
        if (c.header.metadataOffset + c.header.metadataBytes > totalFileSize ||
            c.header.blobTableOffset + blobTableBytes > totalFileSize ||
            c.header.pageTableOffset + pageTableBytes > totalFileSize) {
            logWarn(std::format("AssetCache truncated tables in '{}'; rebuilding", cachePath.filename().string()),
                    "AssetCache");
            return std::nullopt;
        }

        c.blobs.resize(c.header.blobCount);
        if (blobTableBytes > 0u) {
            std::memcpy(c.blobs.data(), c.fileBytes.data() + c.header.blobTableOffset,
                        static_cast<size_t>(blobTableBytes));
        }
        c.pages.resize(c.header.pageCount);
        if (pageTableBytes > 0u) {
            std::memcpy(c.pages.data(), c.fileBytes.data() + c.header.pageTableOffset,
                        static_cast<size_t>(pageTableBytes));
        }
        for (const AssetCachePageDesc& p : c.pages) {
            if (p.fileOffset + p.compressedSize > totalFileSize || p.uncompressedSize > kAssetCacheGDeflatePageSize) {
                logWarn(std::format("AssetCache out-of-bounds page in '{}'; rebuilding", cachePath.filename().string()),
                        "AssetCache");
                return std::nullopt;
            }
        }

        BinaryReader meta({c.fileBytes.data() + c.header.metadataOffset, static_cast<size_t>(c.header.metadataBytes)});
        if (!meta.readVec(c.samplers)) {
            return std::nullopt;
        }
        uint32_t texCount = 0;
        if (!meta.readPod(texCount)) {
            return std::nullopt;
        }
        c.textures.resize(texCount);
        for (uint32_t i = 0; i < texCount; ++i) {
            CachedTextureRecord& rec = c.textures[i];
            uint32_t vkFmt = 0;
            uint8_t spaceByte = 0;
            uint8_t normalByte = 0;
            if (!meta.readString(rec.cacheKey) || !meta.readPod(vkFmt) || !meta.readPod(rec.texture.width) ||
                !meta.readPod(rec.texture.height) || !meta.readPod(spaceByte) || !meta.readPod(normalByte) ||
                !meta.readVec(rec.texture.mips)) {
                return std::nullopt;
            }
            rec.texture.format = static_cast<VkFormat>(vkFmt);
            rec.colorSpace = static_cast<TextureColorSpace>(spaceByte);
            rec.isNormalMap = (normalByte != 0u);
        }

        uint32_t matCount = 0;
        if (!meta.readPod(matCount)) {
            return std::nullopt;
        }
        c.materials.resize(matCount);
        for (uint32_t i = 0; i < matCount; ++i) {
            if (!meta.readString(c.materials[i].name) || !meta.readPod(c.materials[i].material) ||
                !meta.readPod(c.materials[i].extension)) {
                return std::nullopt;
            }
        }

        if (!meta.readVec(c.primitiveDraws) || !meta.readVec(c.nodeDraws) || !meta.readVec(c.lights) ||
            !meta.readVec(c.emissivePrimRanges)) {
            return std::nullopt;
        }

        uint32_t ommCount = 0;
        if (!meta.readPod(ommCount)) {
            return std::nullopt;
        }
        c.bakedOmm.primitives.resize(ommCount);
        for (uint32_t i = 0; i < ommCount; ++i) {
            CachedOmmPrimHeader hdr{};
            BakedPrimitiveOmm& bp = c.bakedOmm.primitives[i];
            if (!meta.readPod(hdr) || !meta.readVec(bp.clusterFirstTriangle) || !meta.readVec(bp.usages)) {
                return std::nullopt;
            }
            bp.primitiveIndex = hdr.primitiveIndex;
            bp.triangleCount = hdr.triangleCount;
            bp.indexStride = hdr.indexStride;
            bp.format = hdr.format;
            bp.specialTransparent = hdr.specialTransparent;
            bp.specialOpaque = hdr.specialOpaque;
            bp.specialUnknownTransparent = hdr.specialUnknownTransparent;
            bp.specialUnknownOpaque = hdr.specialUnknownOpaque;
            bp.subdivHistogram = hdr.subdivHistogram;
            bp.valid = (hdr.valid != 0u);
        }
        return c;
    }
} // namespace

AssetCache::AssetCache()
{
    if (const char* envEnable = std::getenv("ENGINE_ASSET_CACHE"); envEnable != nullptr && envEnable[0] != '\0') {
        const std::string_view sv(envEnable);
        if (sv == "0" || sv == "false" || sv == "off") {
            enabled = false;
        }
    }
    if (const char* envWait = std::getenv("ENGINE_ASSET_CACHE_WAIT"); envWait != nullptr && envWait[0] != '\0') {
        const std::string_view sv(envWait);
        waitOnShutdown = (sv != "0" && sv != "false" && sv != "off");
    }
    if (const char* envLevel = std::getenv("ENGINE_ASSET_CACHE_LEVEL"); envLevel != nullptr && envLevel[0] != '\0') {
        const int parsed = std::atoi(envLevel);
        if (parsed >= 1 && parsed <= 12) {
            compressionLevel = static_cast<uint32_t>(parsed);
        }
    }
    if (const char* envDir = std::getenv("ENGINE_CACHE_DIR"); envDir != nullptr && envDir[0] != '\0') {
        cacheDir = std::filesystem::path(envDir);
    } else {
        cacheDir = std::filesystem::current_path() / ".cache" / "assets";
    }

    if (enabled) {
        std::error_code ec;
        std::filesystem::create_directories(cacheDir, ec);
        if (ec) {
            logWarn(
                std::format("AssetCache could not create '{}': {}; caching disabled", cacheDir.string(), ec.message()),
                "AssetCache");
            enabled = false;
        } else {
            worker = std::thread([this]() { workerLoop(); });
            logInfo(std::format("AssetCache enabled: dir='{}' version={} gdeflateLevel={} waitOnShutdown={}",
                                cacheDir.string(), kAssetCacheVersion, compressionLevel, waitOnShutdown),
                    "AssetCache");
        }
    } else {
        logInfo("AssetCache disabled via ENGINE_ASSET_CACHE=0", "AssetCache");
    }
}

AssetCache::~AssetCache()
{
    if (waitOnShutdown) {
        waitForPendingWrites();
    }
    {
        const std::lock_guard lock(mutex);
        stopRequested.store(true, std::memory_order_release);
        queue.clear();
    }
    workCv.notify_all();
    if (worker.joinable()) {
        worker.join();
    }
}

std::filesystem::path AssetCache::cachePathFor(const std::filesystem::path& sourcePath) const
{
    const std::string key = normalizedSourceKey(sourcePath);
    const uint64_t hash = fnv1a64(key);
    const std::string stem = safeStem(sourcePath.stem().string());
    return cacheDir / std::format("{}_{:016x}.ecache", stem, hash);
}

size_t AssetCache::pendingWriteCount() const
{
    const std::lock_guard lock(mutex);
    return queue.size() + (workerBusy ? 1u : 0u);
}

void AssetCache::waitForPendingWrites()
{
    std::unique_lock lock(mutex);
    idleCv.wait(lock, [this]() { return queue.empty() && !workerBusy; });
}

std::optional<EncodedBcTexture> AssetCache::encodeTextureSource(const CacheTextureSource& src)
{
    return ::encodeTextureSource(src);
}

void AssetCache::enqueueWrite(AssetCacheWriteJob&& job)
{
    if (!enabled) {
        return;
    }
    const std::string outKey = cachePathFor(job.sourcePath).string();
    {
        const std::lock_guard lock(mutex);
        if (stopRequested.load(std::memory_order_acquire) || pendingFiles.contains(outKey)) {
            return;
        }
        pendingFiles.insert(outKey);
        queue.push_back(std::move(job));
    }
    workCv.notify_one();
}

void AssetCache::workerLoop()
{
#ifdef TRACY_ENABLE
    tracy::SetThreadName("AssetCacheWriter");
#endif
    while (true) {
        AssetCacheWriteJob job{};
        std::string outKey;
        {
            std::unique_lock lock(mutex);
            workCv.wait(lock, [this]() { return stopRequested.load(std::memory_order_acquire) || !queue.empty(); });
            if (stopRequested.load(std::memory_order_acquire) && queue.empty()) {
                return;
            }
            job = std::move(queue.front());
            queue.pop_front();
            outKey = cachePathFor(job.sourcePath).string();
            workerBusy = true;
        }

        try {
            (void)writeJobToDisk(job);
        } catch (const std::exception& error) {
            logWarn(std::format("AssetCache write failed for '{}': {}", job.sourcePath.string(), error.what()),
                    "AssetCache");
        }

        {
            const std::lock_guard lock(mutex);
            pendingFiles.erase(outKey);
            workerBusy = false;
        }
        idleCv.notify_all();
    }
}

bool AssetCache::writeJobToDisk(const AssetCacheWriteJob& job) const
{
    ZoneScopedN("AssetCache::writeJobToDisk");
    const auto start = std::chrono::steady_clock::now();

    const SourceFingerprint fp = fingerprintFile(job.sourcePath);
    if (!fp.valid) {
        return false;
    }

    // 1. Encode all model textures to BC7 (sRGB/linear) / BC5 (pure normal maps) in parallel (or reuse pre-encoded).
    const size_t texCount = job.textureSources.size();
    std::vector<std::optional<EncodedBcTexture>> encodedTextures(texCount);
    const bool usePreEncoded = (job.preEncodedTextures.size() == texCount && texCount > 0u);
    if (usePreEncoded) {
        for (size_t i = 0; i < texCount; ++i) {
            encodedTextures[i] = job.preEncodedTextures[i];
        }
    } else if (texCount > 0u) {
        warmUpKtx2BasisEncoder();
        const auto encodeOne = [&](size_t i)
        {
            ZoneScopedN("Job_KtxEncode");
            if (stopRequested.load(std::memory_order_relaxed)) {
                return;
            }
            try {
                encodedTextures[i] = encodeTextureSource(job.textureSources[i]);
            } catch (const std::exception& error) {
                logWarn(std::format("AssetCache texture encode failed for '{}': {}", job.textureSources[i].cacheKey,
                                    error.what()),
                        "AssetCache");
            }
        };
        if (texCount == 1u) {
            encodeOne(0u);
        } else {
            tf::Executor executor(
                std::min<size_t>(texCount, std::max<size_t>(1u, std::thread::hardware_concurrency() / 2u)));
            tf::Taskflow taskflow;
            taskflow.for_each_index(size_t{0}, texCount, size_t{1}, encodeOne);
            executor.run(taskflow).wait();
        }
    }
    if (stopRequested.load(std::memory_order_relaxed)) {
        return false;
    }
    for (size_t i = 0; i < texCount; ++i) {
        if (!encodedTextures[i] || !encodedTextures[i]->isValid()) {
            logWarn(std::format("AssetCache skipping '{}' because texture[{}] failed BC encode",
                                job.sourcePath.filename().string(), i),
                    "AssetCache");
            return false;
        }
    }

    // 2. Serialize uncompressed metadata section (samplers, textures, materials, catalog draws, lights, OMM headers).
    BinaryWriter meta;
    meta.writeSpan(std::span<const SamplerOmmParams>(job.samplers));

    meta.writePod(static_cast<uint32_t>(texCount));
    for (size_t i = 0; i < texCount; ++i) {
        const CacheTextureSource& src = job.textureSources[i];
        const EncodedBcTexture& enc = *encodedTextures[i];
        meta.writeString(src.cacheKey);
        meta.writePod(static_cast<uint32_t>(enc.format));
        meta.writePod(enc.width);
        meta.writePod(enc.height);
        meta.writePod(static_cast<uint8_t>(src.colorSpace));
        meta.writePod(static_cast<uint8_t>(src.isNormalMap ? 1u : 0u));
        meta.writeSpan(std::span<const Ktx2MipSlice>(enc.mips));
    }

    meta.writePod(static_cast<uint32_t>(job.materials.size()));
    for (const CachedMaterialRecord& rec : job.materials) {
        meta.writeString(rec.name);
        meta.writePod(rec.material);
        meta.writePod(rec.extension);
    }

    meta.writeSpan(std::span<const PrimitiveDraw>(job.primitiveDraws));
    meta.writeSpan(std::span<const NodeDraw>(job.nodeDraws));
    meta.writeSpan(std::span<const GpuLight>(job.lights));
    meta.writeSpan(std::span<const CachedRange>(job.emissivePrimRanges));

    meta.writePod(static_cast<uint32_t>(job.bakedOmm.primitives.size()));
    for (const BakedPrimitiveOmm& bp : job.bakedOmm.primitives) {
        const CachedOmmPrimHeader hdr{
            .primitiveIndex = bp.primitiveIndex,
            .triangleCount = bp.triangleCount,
            .indexStride = bp.indexStride,
            .format = bp.format,
            .specialTransparent = bp.specialTransparent,
            .specialOpaque = bp.specialOpaque,
            .specialUnknownTransparent = bp.specialUnknownTransparent,
            .specialUnknownOpaque = bp.specialUnknownOpaque,
            .subdivHistogram = bp.subdivHistogram,
            .valid = bp.valid ? 1u : 0u,
        };
        meta.writePod(hdr);
        meta.writeSpan(std::span<const uint32_t>(bp.clusterFirstTriangle));
        meta.writeSpan(std::span<const vk::MicromapUsageEXT>(bp.usages));
    }

    // 3. Collect all bulk GPU blobs for parallel GDeflate 1.0 64 KiB page compression.
    struct BlobInput
    {
        CacheBlobKind kind = CacheBlobKind::GeometryBuffer;
        uint32_t subId = 0;
        std::span<const uint8_t> data;
    };
    std::vector<BlobInput> blobInputs;
    for (size_t i = 0; i < job.geometryStreams.size(); ++i) {
        if (!job.geometryStreams[i].empty()) {
            blobInputs.push_back(BlobInput{
                .kind = CacheBlobKind::GeometryBuffer,
                .subId = static_cast<uint32_t>(i),
                .data = {reinterpret_cast<const uint8_t*>(job.geometryStreams[i].data()),
                         job.geometryStreams[i].size()},
            });
        }
    }
    for (size_t i = 0; i < job.bakedOmm.primitives.size(); ++i) {
        const BakedPrimitiveOmm& bp = job.bakedOmm.primitives[i];
        if (!bp.valid) {
            continue;
        }
        if (!bp.indexBytes.empty()) {
            blobInputs.push_back(BlobInput{
                .kind = CacheBlobKind::OmmIndexBytes,
                .subId = static_cast<uint32_t>(i),
                .data = bp.indexBytes,
            });
        }
        if (!bp.arrayData.empty()) {
            blobInputs.push_back(BlobInput{
                .kind = CacheBlobKind::OmmArrayData,
                .subId = static_cast<uint32_t>(i),
                .data = bp.arrayData,
            });
        }
        if (!bp.descArray.empty()) {
            blobInputs.push_back(BlobInput{
                .kind = CacheBlobKind::OmmDescArray,
                .subId = static_cast<uint32_t>(i),
                .data = {reinterpret_cast<const uint8_t*>(bp.descArray.data()),
                         bp.descArray.size() * sizeof(vk::MicromapTriangleEXT)},
            });
        }
    }
    for (size_t i = 0; i < texCount; ++i) {
        blobInputs.push_back(BlobInput{
            .kind = CacheBlobKind::TextureMipChain,
            .subId = static_cast<uint32_t>(i),
            .data = encodedTextures[i]->data,
        });
    }

    std::vector<CompressedBlob> compressedBlobs(blobInputs.size());
    std::atomic<bool> anyCompressFailed{false};
    const auto compressOne = [&](size_t i)
    {
        ZoneScopedN("AssetCache::compressBlob");
        compressedBlobs[i].kind = blobInputs[i].kind;
        compressedBlobs[i].subId = blobInputs[i].subId;
        if (!compressGDeflateBlob(blobInputs[i].data, compressionLevel, compressedBlobs[i], stopRequested)) {
            anyCompressFailed.store(true, std::memory_order_relaxed);
        }
    };
    if (blobInputs.size() <= 1u) {
        for (size_t i = 0; i < blobInputs.size(); ++i) {
            compressOne(i);
        }
    } else {
        tf::Executor executor(
            std::min<size_t>(blobInputs.size(), std::max<size_t>(1u, std::thread::hardware_concurrency() / 2u)));
        tf::Taskflow taskflow;
        taskflow.for_each_index(size_t{0}, blobInputs.size(), size_t{1}, compressOne);
        executor.run(taskflow).wait();
    }
    if (anyCompressFailed.load(std::memory_order_relaxed) || stopRequested.load(std::memory_order_relaxed)) {
        return false;
    }

    // 4. Layout header, metadata, blob table, page table, and 16-byte-aligned GDeflate page payloads.
    std::vector<AssetCacheBlobDesc> blobDescs;
    std::vector<AssetCachePageDesc> pageDescs;
    blobDescs.reserve(compressedBlobs.size());
    uint64_t totalUncompressed = 0;
    for (const CompressedBlob& cb : compressedBlobs) {
        const auto firstPage = static_cast<uint32_t>(pageDescs.size());
        const auto pageCount = static_cast<uint32_t>(cb.pages.size());
        blobDescs.push_back(AssetCacheBlobDesc{
            .kind = static_cast<uint32_t>(cb.kind),
            .subId = cb.subId,
            .firstPage = firstPage,
            .pageCount = pageCount,
            .uncompressedSize = cb.uncompressedSize,
            .crc32 = cb.crc32,
            .pad0 = 0u,
        });
        totalUncompressed += cb.uncompressedSize;
        for (size_t p = 0; p < cb.pages.size(); ++p) {
            pageDescs.push_back(AssetCachePageDesc{
                .fileOffset = 0u,
                .compressedSize = static_cast<uint32_t>(cb.pages[p].size()),
                .uncompressedSize = cb.pageUncompressedSizes[p],
            });
        }
    }

    const uint64_t metadataOffset = alignUp64(sizeof(AssetCacheHeader), kPayloadPageAlignment);
    const uint64_t metadataBytes = meta.bytes().size();
    const uint64_t blobTableOffset = alignUp64(metadataOffset + metadataBytes, kPayloadPageAlignment);
    const uint64_t blobTableBytes = static_cast<uint64_t>(blobDescs.size()) * sizeof(AssetCacheBlobDesc);
    const uint64_t pageTableOffset = alignUp64(blobTableOffset + blobTableBytes, kPayloadPageAlignment);
    const uint64_t pageTableBytes = static_cast<uint64_t>(pageDescs.size()) * sizeof(AssetCachePageDesc);
    const uint64_t payloadBaseOffset = alignUp64(pageTableOffset + pageTableBytes, kPayloadPageAlignment);

    uint64_t cursor = payloadBaseOffset;
    for (AssetCachePageDesc& page : pageDescs) {
        cursor = alignUp64(cursor, kPayloadPageAlignment);
        page.fileOffset = cursor;
        cursor += page.compressedSize;
    }

    AssetCacheHeader header{};
    header.magic = kAssetCacheMagic;
    header.version = kAssetCacheVersion;
    header.flags = 0u;
    header.sourceHash = fp.pathHash;
    header.sourceMtimeNs = fp.mtimeNs;
    header.sourceFileSize = fp.fileSize;
    header.ommConfigHash = job.ommConfigHash;
    header.presentStreams = job.presentStreams;
    header.extraAttributeMask = job.extraAttributeMask;
    header.localBounds = job.localBounds;
    header.unionMeshletDraw = job.unionMeshletDraw;
    header.metadataOffset = metadataOffset;
    header.metadataBytes = metadataBytes;
    header.blobCount = static_cast<uint32_t>(blobDescs.size());
    header.pageCount = static_cast<uint32_t>(pageDescs.size());
    header.blobTableOffset = blobTableOffset;
    header.pageTableOffset = pageTableOffset;
    header.payloadBaseOffset = payloadBaseOffset;

    // 5. Write atomically via .tmp -> rename so a crash or shutdown can never leave a partial .ecache.
    const std::filesystem::path finalPath = cachePathFor(job.sourcePath);
    const std::filesystem::path tmpPath = std::filesystem::path(finalPath).concat(".tmp");
    const std::array<char, kPayloadPageAlignment> zeros{};

    const auto padTo = [&](std::ofstream& out, uint64_t targetOffset)
    {
        const auto cur = static_cast<uint64_t>(out.tellp());
        if (targetOffset > cur) {
            uint64_t rem = targetOffset - cur;
            while (rem > 0u) {
                const uint64_t n = std::min<uint64_t>(rem, zeros.size());
                out.write(zeros.data(), static_cast<std::streamsize>(n));
                rem -= n;
            }
        }
    };

    {
        std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
        if (!out) {
            return false;
        }
        out.write(reinterpret_cast<const char*>(&header), sizeof(header));
        padTo(out, metadataOffset);
        if (!meta.bytes().empty()) {
            out.write(reinterpret_cast<const char*>(meta.bytes().data()),
                      static_cast<std::streamsize>(meta.bytes().size()));
        }
        padTo(out, blobTableOffset);
        if (!blobDescs.empty()) {
            out.write(reinterpret_cast<const char*>(blobDescs.data()), static_cast<std::streamsize>(blobTableBytes));
        }
        padTo(out, pageTableOffset);
        if (!pageDescs.empty()) {
            out.write(reinterpret_cast<const char*>(pageDescs.data()), static_cast<std::streamsize>(pageTableBytes));
        }
        size_t pageIndex = 0;
        for (const CompressedBlob& cb : compressedBlobs) {
            for (const std::vector<uint8_t>& pageBytes : cb.pages) {
                padTo(out, pageDescs[pageIndex].fileOffset);
                out.write(reinterpret_cast<const char*>(pageBytes.data()),
                          static_cast<std::streamsize>(pageBytes.size()));
                ++pageIndex;
            }
        }
        out.flush();
        if (!out.good()) {
            out.close();
            std::error_code ec;
            std::filesystem::remove(tmpPath, ec);
            return false;
        }
    }

    std::error_code ec;
    std::filesystem::remove(finalPath, ec);
    ec.clear();
    std::filesystem::rename(tmpPath, finalPath, ec);
    if (ec) {
        std::filesystem::remove(tmpPath, ec);
        return false;
    }

    const double elapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const double ratio =
        totalUncompressed > 0u ? (100.0 * static_cast<double>(cursor) / static_cast<double>(totalUncompressed)) : 100.0;
    logInfo(std::format("AssetCache wrote '{}' ({} blobs, {} GDeflate pages, {} textures): {:.2f} MiB -> {:.2f} MiB "
                        "({:.1f}%) in {:.1f} ms",
                        finalPath.filename().string(), blobDescs.size(), pageDescs.size(), texCount,
                        static_cast<double>(totalUncompressed) / (1024.0 * 1024.0),
                        static_cast<double>(cursor) / (1024.0 * 1024.0), ratio, elapsedMs),
            "AssetCache");
    return true;
}

std::optional<CachedModelData> AssetCache::tryLoad(const std::filesystem::path& sourcePath,
                                                   uint64_t ommConfigHash) const
{
    ZoneScopedN("AssetCache::tryLoad");
    if (!enabled) {
        return std::nullopt;
    }

    std::optional<ParsedCacheContainer> container =
        loadCacheContainer(cachePathFor(sourcePath), sourcePath, ommConfigHash);
    if (!container) {
        return std::nullopt;
    }

    const std::filesystem::path& path = container->cachePath;
    const std::vector<uint8_t>& fileBytes = container->fileBytes;
    const std::vector<AssetCacheBlobDesc>& blobDescs = container->blobs;
    const std::vector<AssetCachePageDesc>& pageDescs = container->pages;

    CachedModelData out{};
    out.sourceKey = sourcePath.string();
    out.presentStreams = container->header.presentStreams;
    out.extraAttributeMask = container->header.extraAttributeMask;
    out.localBounds = container->header.localBounds;
    out.unionMeshletDraw = container->header.unionMeshletDraw;
    out.diskReadMs = container->diskReadMs;
    out.compressedFileBytes = fileBytes.size();
    out.samplers = std::move(container->samplers);
    out.textures = std::move(container->textures);
    out.materials = std::move(container->materials);
    out.primitiveDraws = std::move(container->primitiveDraws);
    out.nodeDraws = std::move(container->nodeDraws);
    out.lights = std::move(container->lights);
    out.emissivePrimRanges = std::move(container->emissivePrimRanges);
    out.bakedOmm = std::move(container->bakedOmm);

    // Parallel GDeflate 1.0 decompression across all blobs with CRC32 verification
    const auto decompStart = std::chrono::steady_clock::now();
    std::vector<std::vector<uint8_t>> decodedBlobs(blobDescs.size());
    std::atomic<bool> anyDecompFailed{false};
    const auto decompOne = [&](size_t i)
    {
        ZoneScopedN("AssetCache::decompressBlob");
        if (!decompressGDeflateBlob(fileBytes, blobDescs[i], pageDescs, decodedBlobs[i])) {
            anyDecompFailed.store(true, std::memory_order_relaxed);
        }
    };
    if (blobDescs.size() <= 1u) {
        for (size_t i = 0; i < blobDescs.size(); ++i) {
            decompOne(i);
        }
    } else {
        tf::Executor executor(
            std::min<size_t>(blobDescs.size(), std::max<size_t>(1u, std::thread::hardware_concurrency())));
        tf::Taskflow taskflow;
        taskflow.for_each_index(size_t{0}, blobDescs.size(), size_t{1}, decompOne);
        executor.run(taskflow).wait();
    }
    if (anyDecompFailed.load(std::memory_order_relaxed)) {
        logWarn(
            std::format("AssetCache GDeflate/CRC verification failed for '{}'; rebuilding", path.filename().string()),
            "AssetCache");
        return std::nullopt;
    }

    uint64_t totalUncompressed = 0;
    for (size_t i = 0; i < blobDescs.size(); ++i) {
        const AssetCacheBlobDesc& desc = blobDescs[i];
        std::vector<uint8_t>& bytes = decodedBlobs[i];
        totalUncompressed += bytes.size();
        switch (static_cast<CacheBlobKind>(desc.kind)) {
        case CacheBlobKind::GeometryBuffer:
            if (desc.subId >= out.geometryStreams.size()) {
                return std::nullopt;
            }
            out.geometryStreams[desc.subId].resize(bytes.size());
            if (!bytes.empty()) {
                std::memcpy(out.geometryStreams[desc.subId].data(), bytes.data(), bytes.size());
            }
            break;
        case CacheBlobKind::OmmIndexBytes:
            if (desc.subId >= out.bakedOmm.primitives.size()) {
                return std::nullopt;
            }
            out.bakedOmm.primitives[desc.subId].indexBytes = std::move(bytes);
            break;
        case CacheBlobKind::OmmArrayData:
            if (desc.subId >= out.bakedOmm.primitives.size()) {
                return std::nullopt;
            }
            out.bakedOmm.primitives[desc.subId].arrayData = std::move(bytes);
            break;
        case CacheBlobKind::OmmDescArray:
            if (desc.subId >= out.bakedOmm.primitives.size() ||
                (bytes.size() % sizeof(vk::MicromapTriangleEXT)) != 0u) {
                return std::nullopt;
            }
            out.bakedOmm.primitives[desc.subId].descArray.resize(bytes.size() / sizeof(vk::MicromapTriangleEXT));
            if (!bytes.empty()) {
                std::memcpy(out.bakedOmm.primitives[desc.subId].descArray.data(), bytes.data(), bytes.size());
            }
            break;
        case CacheBlobKind::TextureMipChain:
            if (desc.subId >= out.textures.size()) {
                return std::nullopt;
            }
            out.textures[desc.subId].texture.data = std::move(bytes);
            break;
        default:
            return std::nullopt;
        }
    }

    out.decompressMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - decompStart).count();
    out.uncompressedPayloadBytes = totalUncompressed;

    logInfo(std::format("AssetCache HIT (CPU) '{}': {} blobs, {} GDeflate pages, {} BC textures | {:.2f} MiB -> {:.2f} "
                        "MiB (disk {:.1f} ms, decompress {:.1f} ms)",
                        path.filename().string(), blobDescs.size(), pageDescs.size(), out.textures.size(),
                        static_cast<double>(fileBytes.size()) / (1024.0 * 1024.0),
                        static_cast<double>(totalUncompressed) / (1024.0 * 1024.0), out.diskReadMs, out.decompressMs),
            "AssetCache");
    return out;
}

std::optional<CompressedCachedModelData> AssetCache::tryLoadCompressed(const std::filesystem::path& sourcePath,
                                                                       uint64_t ommConfigHash) const
{
    ZoneScopedN("AssetCache::tryLoadCompressed");
    if (!enabled) {
        return std::nullopt;
    }

    std::optional<ParsedCacheContainer> container =
        loadCacheContainer(cachePathFor(sourcePath), sourcePath, ommConfigHash);
    if (!container) {
        return std::nullopt;
    }

    CompressedCachedModelData out{};
    out.sourceKey = sourcePath.string();
    out.presentStreams = container->header.presentStreams;
    out.extraAttributeMask = container->header.extraAttributeMask;
    out.localBounds = container->header.localBounds;
    out.unionMeshletDraw = container->header.unionMeshletDraw;
    out.samplers = std::move(container->samplers);
    out.textures = std::move(container->textures);
    out.materials = std::move(container->materials);
    out.primitiveDraws = std::move(container->primitiveDraws);
    out.nodeDraws = std::move(container->nodeDraws);
    out.lights = std::move(container->lights);
    out.emissivePrimRanges = std::move(container->emissivePrimRanges);
    out.bakedOmm = std::move(container->bakedOmm);
    out.rawFileBytes = std::move(container->fileBytes);
    out.blobs = std::move(container->blobs);
    out.pages = std::move(container->pages);
    out.diskReadMs = container->diskReadMs;
    out.compressedFileBytes = out.rawFileBytes.size();

    for (const AssetCacheBlobDesc& b : out.blobs) {
        out.uncompressedPayloadBytes += b.uncompressedSize;
    }

    // Decompress ONLY the small CPU-consumed blobs (CLAS build inputs + MaterialStore ID remap slices) on CPU;
    // all bulk GPU geometry, OMM payloads, and BC7/BC5 texture mip chains stream directly to GPU decompression.
    const auto decompStart = std::chrono::steady_clock::now();
    const auto decodeTyped = [&]<typename T>(AssetBuffer bufId, std::vector<T>& dst) -> bool
    {
        const AssetCacheBlobDesc* desc = out.findBlob(CacheBlobKind::GeometryBuffer, std::to_underlying(bufId));
        if (desc == nullptr || desc->uncompressedSize == 0u) {
            return true;
        }
        if ((desc->uncompressedSize % sizeof(T)) != 0u) {
            return false;
        }
        std::vector<uint8_t> tmp;
        if (!decompressGDeflateBlob(out.rawFileBytes, *desc, out.pages, tmp)) {
            return false;
        }
        dst.resize(tmp.size() / sizeof(T));
        if (!tmp.empty()) {
            std::memcpy(dst.data(), tmp.data(), tmp.size());
        }
        return true;
    };

    if (!decodeTyped(AssetBuffer::Positions, out.cpuPositions) ||
        !decodeTyped(AssetBuffer::Meshlets, out.cpuMeshlets) ||
        !decodeTyped(AssetBuffer::MeshletVertices, out.cpuMeshletVertices) ||
        !decodeTyped(AssetBuffer::Primitives, out.cpuPrimitives) ||
        !decodeTyped(AssetBuffer::EmissiveTriangles, out.cpuEmissiveTriangles)) {
        logWarn(std::format("AssetCache compressed metadata decode failed for '{}'; rebuilding",
                            container->cachePath.filename().string()),
                "AssetCache");
        return std::nullopt;
    }

    out.cpuMetaDecompressMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - decompStart).count();

    logInfo(std::format("AssetCache HIT (GPU GDeflate) '{}': {} blobs, {} pages, {} BC textures | {:.2f} MiB -> {:.2f} "
                        "MiB (disk {:.1f} ms, cpuMeta {:.1f} ms)",
                        container->cachePath.filename().string(), out.blobs.size(), out.pages.size(),
                        out.textures.size(), static_cast<double>(out.compressedFileBytes) / (1024.0 * 1024.0),
                        static_cast<double>(out.uncompressedPayloadBytes) / (1024.0 * 1024.0), out.diskReadMs,
                        out.cpuMetaDecompressMs),
            "AssetCache");
    return out;
}
