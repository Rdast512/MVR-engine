#include "asset_streamer.hpp"

#include "../static_headers/logger.hpp"
#include "../util/vk_tracy.hpp"
#include "assets_loader.hpp"
#include "vk_asset_buffers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <stdexcept>
#include <taskflow/algorithm/for_each.hpp>
#include <taskflow/taskflow.hpp>
#include <thread>
#include <utility>

namespace
{
    constexpr const char* kGeometrySlabTracyName = "GPU/AsyncGeometrySlab";

    [[nodiscard]] constexpr vk::DeviceSize alignUp16(vk::DeviceSize value) noexcept
    {
        return (value + 15u) & ~vk::DeviceSize{15u};
    }

    [[nodiscard]] std::array<glm::vec4, 3> affineRows(const glm::mat4& matrix)
    {
        std::array<glm::vec4, 3> rows{};
        for (int row = 0; row < 3; ++row) {
            rows[row] = {matrix[0][row], matrix[1][row], matrix[2][row], matrix[3][row]};
        }
        return rows;
    }

    class TracyWorkerInterface final : public tf::WorkerInterface
    {
    public:
        void scheduler_prologue(tf::Worker& worker) override
        {
#ifdef TRACY_ENABLE
            const std::string name = std::format("AssetWorker_{}", worker.id());
            tracy::SetThreadName(name.c_str());
#else
            (void)worker;
#endif
        }

        void scheduler_epilogue(tf::Worker&, std::exception_ptr) override {}
    };

    [[nodiscard]] bool isBulkGeometryStream(size_t idx) noexcept
    {
        const auto id = static_cast<AssetBuffer>(idx);
        return isModelSliced(id) && id != AssetBuffer::Primitives && id != AssetBuffer::EmissiveTriangles;
    }

    [[nodiscard]] std::vector<uint32_t> buildPrimitiveMaterialFlags(std::span<const GpuPrimitive> primitives,
                                                                    std::span<const CachedMaterialRecord> materials)
    {
        std::vector<uint32_t> flags(primitives.size(), 0u);
        for (size_t i = 0; i < primitives.size(); ++i) {
            const uint32_t localMat = primitives[i].materialId;
            if (localMat < materials.size()) {
                flags[i] = materials[localMat].material.flags;
            }
        }
        return flags;
    }

    // Uploads uncompressed model-sliced geometry streams into one 16B-aligned DeviceOnly slab on uploadRing.
    void uploadGeometryStreamsToSlab(const Device& device, const VkAllocator& allocator, RebarUploadRing& uploadRing,
                                     const std::array<std::vector<std::byte>, kCachedGeometryStreamCount>& streams,
                                     PreparedAsset& out)
    {
        vk::DeviceSize totalBytes = 0u;
        for (size_t i = 0; i < kCachedGeometryStreamCount; ++i) {
            if (!isBulkGeometryStream(i) || streams[i].empty()) {
                continue;
            }
            out.geometrySlices[i] = PreparedGeometrySlice{
                .slabOffset = totalBytes,
                .byteSize = streams[i].size(),
            };
            totalBytes += alignUp16(streams[i].size());
        }
        if (totalBytes == 0u) {
            return;
        }

        out.slabAllocator = allocator.allocator;
        out.geometrySlab =
            createGpuBuffer(totalBytes, BufferMemoryMode::DeviceOnly, allocator.allocator, device.vkdevice,
                            device.queueFamilyIndices, "AsyncGeometrySlab", kGeometrySlabTracyName,
                            vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR);

        // Single batched copy when the full geometry slab fits in half the ring (common case)
        const vk::DeviceSize maxSingleBatch =
            std::max<vk::DeviceSize>(uploadRing.capacityBytes() / 2u, vk::DeviceSize{4u} << 20);
        if (totalBytes <= maxSingleBatch) {
            vk::raii::CommandBuffer& cmd = uploadRing.beginCommandBuffer();
            const RebarUploadRing::Slice ringSlice = uploadRing.allocate(totalBytes, 16u);
            auto* dstPtr = static_cast<std::byte*>(ringSlice.mapped);
            for (size_t i = 0; i < kCachedGeometryStreamCount; ++i) {
                const PreparedGeometrySlice& slice = out.geometrySlices[i];
                if (slice.byteSize == 0u) {
                    continue;
                }
                std::memcpy(dstPtr + slice.slabOffset, streams[i].data(), static_cast<size_t>(slice.byteSize));
            }
            recordCopyBuffer(cmd, uploadRing.ringBuffer(), *out.geometrySlab.buffer, totalBytes, ringSlice.offset, 0u);
            const vk::MemoryBarrier2 barrier{
                .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
                .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
                .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
            };
            cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &barrier});
            uploadRing.waitTimeline(uploadRing.submitCommandBuffer(cmd));
            return;
        }

        uint64_t lastTimeline = 0u;
        for (size_t i = 0; i < kCachedGeometryStreamCount; ++i) {
            const PreparedGeometrySlice& slice = out.geometrySlices[i];
            if (slice.byteSize == 0u) {
                continue;
            }
            lastTimeline =
                uploadRing.copyHostBytesToDevice(*out.geometrySlab.buffer, slice.slabOffset, streams[i], false);
        }
        if (lastTimeline > 0u) {
            uploadRing.waitTimeline(lastTimeline);
        }
    }
} // namespace

PreparedAsset::~PreparedAsset() { destroy(); }

PreparedAsset::PreparedAsset(PreparedAsset&& other) noexcept :
    jobId(other.jobId), sourceKey(std::move(other.sourceKey)), displayName(std::move(other.displayName)),
    position(other.position), isCacheHit(other.isCacheHit), usedGpuDecompress(other.usedGpuDecompress),
    elapsedSeconds(other.elapsedSeconds), presentStreams(other.presentStreams),
    extraAttributeMask(other.extraAttributeMask), localBounds(other.localBounds),
    unionMeshletDraw(other.unionMeshletDraw), samplers(std::move(other.samplers)), textures(std::move(other.textures)),
    materials(std::move(other.materials)), primitiveDraws(std::move(other.primitiveDraws)),
    nodeDraws(std::move(other.nodeDraws)), lights(std::move(other.lights)),
    emissivePrimRanges(std::move(other.emissivePrimRanges)), primitives(std::move(other.primitives)),
    emissiveTriangles(std::move(other.emissiveTriangles)), slabAllocator(std::exchange(other.slabAllocator, nullptr)),
    geometrySlab(std::exchange(other.geometrySlab, GpuBuffer{})), geometrySlices(other.geometrySlices),
    ommData(std::move(other.ommData)), megaGeometry(std::move(other.megaGeometry))
{
}

PreparedAsset& PreparedAsset::operator=(PreparedAsset&& other) noexcept
{
    if (this != &other) {
        destroy();
        jobId = other.jobId;
        sourceKey = std::move(other.sourceKey);
        displayName = std::move(other.displayName);
        position = other.position;
        isCacheHit = other.isCacheHit;
        usedGpuDecompress = other.usedGpuDecompress;
        elapsedSeconds = other.elapsedSeconds;
        presentStreams = other.presentStreams;
        extraAttributeMask = other.extraAttributeMask;
        localBounds = other.localBounds;
        unionMeshletDraw = other.unionMeshletDraw;
        samplers = std::move(other.samplers);
        textures = std::move(other.textures);
        materials = std::move(other.materials);
        primitiveDraws = std::move(other.primitiveDraws);
        nodeDraws = std::move(other.nodeDraws);
        lights = std::move(other.lights);
        emissivePrimRanges = std::move(other.emissivePrimRanges);
        primitives = std::move(other.primitives);
        emissiveTriangles = std::move(other.emissiveTriangles);
        slabAllocator = std::exchange(other.slabAllocator, nullptr);
        geometrySlab = std::exchange(other.geometrySlab, GpuBuffer{});
        geometrySlices = other.geometrySlices;
        ommData = std::move(other.ommData);
        megaGeometry = std::move(other.megaGeometry);
    }
    return *this;
}

void PreparedAsset::destroy() noexcept
{
    megaGeometry.destroy();
    ommData.destroy();
    textures.clear();
    if (slabAllocator != nullptr && geometrySlab.isValid()) {
        destroyGpuBuffer(slabAllocator, geometrySlab, kGeometrySlabTracyName);
    }
    slabAllocator = nullptr;
}

AssetStreamer::AssetStreamer(const Device& deviceIn, const VkAllocator& allocatorIn, AssetCache& assetCacheIn,
                             RebarUploadRing& uploadRingIn) :
    device(deviceIn), allocator(allocatorIn), assetCache(assetCacheIn), uploadRing(uploadRingIn)
{
    const size_t hw = std::max<size_t>(1u, std::thread::hardware_concurrency());
    numWorkers = std::clamp<size_t>(hw > 2u ? (hw - 2u) : 2u, 2u, 8u);
    executor = std::make_unique<tf::Executor>(numWorkers, tf::make_worker_interface<TracyWorkerInterface>());
    logInfo(std::format("AssetStreamer initialized: {} Taskflow workers | uploadQueue={} (dedicated={})", numWorkers,
                        uploadRing.usesAsyncComputeQueue() ? "async-compute" : "graphics",
                        uploadRing.usesDedicatedAssetQueue()),
            "AssetStreamer");
}

AssetStreamer::~AssetStreamer() { shutdown(); }

void AssetStreamer::shutdown()
{
    stopRequested.store(true, std::memory_order_release);
    if (executor) {
        executor->wait_for_all();
        executor.reset();
    }
    const std::lock_guard lock(stateMutex);
    readyQueue.clear();
    jobs.clear();
    failedEvents.clear();
    pendingCount.store(0u, std::memory_order_release);
}

uint64_t AssetStreamer::enqueueLoad(const std::filesystem::path& resolvedPath, glm::vec3 position)
{
    if (stopRequested.load(std::memory_order_acquire) || !executor) {
        return 0u;
    }
    const uint64_t id = nextJobId.fetch_add(1u, std::memory_order_relaxed);
    const std::string name = resolvedPath.filename().string();
    {
        const std::lock_guard lock(stateMutex);
        jobs.push_back(ActiveJobState{
            .id = id,
            .name = name,
            .path = resolvedPath.string(),
            .startTime = std::chrono::steady_clock::now(),
            .stage = AssetLoadStage::Queued,
            .progress = 0.0f,
            .isCacheHit = false,
            .detail = {},
        });
    }
    pendingCount.fetch_add(1u, std::memory_order_release);

    executor->silent_async([this, id, resolvedPath, position]() { runLoadJob(id, resolvedPath, position); });
    logInfo(std::format("Queued async load [job {}]: '{}'", id, resolvedPath.string()), "AssetStreamer");
    return id;
}

std::optional<PreparedAsset> AssetStreamer::tryPopReady()
{
    const std::lock_guard lock(stateMutex);
    if (readyQueue.empty()) {
        return std::nullopt;
    }
    PreparedAsset asset = std::move(readyQueue.front());
    readyQueue.pop_front();
    // Remove the matching job entry when popped for commit
    std::erase_if(jobs, [jobId = asset.jobId](const ActiveJobState& j) { return j.id == jobId; });
    pendingCount.fetch_sub(1u, std::memory_order_release);
    return asset;
}

std::vector<CompletedLoadEvent> AssetStreamer::popFailedEvents()
{
    const std::lock_guard lock(stateMutex);
    std::vector<CompletedLoadEvent> out;
    out.swap(failedEvents);
    return out;
}

std::vector<ActiveLoadJobSnapshot> AssetStreamer::activeJobs() const
{
    const auto now = std::chrono::steady_clock::now();
    const std::lock_guard lock(stateMutex);
    std::vector<ActiveLoadJobSnapshot> out;
    out.reserve(jobs.size());
    for (const ActiveJobState& j : jobs) {
        out.push_back(ActiveLoadJobSnapshot{
            .id = j.id,
            .name = j.name,
            .path = j.path,
            .stage = j.stage,
            .progress = j.progress,
            .elapsedSeconds = std::chrono::duration<double>(now - j.startTime).count(),
            .isCacheHit = j.isCacheHit,
            .detail = j.detail,
        });
    }
    return out;
}

bool AssetStreamer::hasPendingWork() const noexcept { return pendingCount.load(std::memory_order_acquire) > 0u; }

void AssetStreamer::updateJob(uint64_t id, AssetLoadStage stage, float progress, bool isCacheHit, std::string detail)
{
    const std::lock_guard lock(stateMutex);
    for (ActiveJobState& j : jobs) {
        if (j.id == id) {
            j.stage = stage;
            j.progress = std::clamp(progress, 0.0f, 1.0f);
            j.isCacheHit = isCacheHit;
            j.detail = std::move(detail);
            return;
        }
    }
}

void AssetStreamer::removeActiveJob(uint64_t id)
{
    const std::lock_guard lock(stateMutex);
    std::erase_if(jobs, [id](const ActiveJobState& j) { return j.id == id; });
}

void AssetStreamer::runLoadJob(uint64_t jobId, std::filesystem::path resolvedPath, glm::vec3 position)
{
    ZoneScopedN("Job_AssetLoad");
    const auto startTime = std::chrono::steady_clock::now();
    const std::string displayName = resolvedPath.filename().string();

    try {
        if (stopRequested.load(std::memory_order_acquire)) {
            removeActiveJob(jobId);
            pendingCount.fetch_sub(1u, std::memory_order_release);
            return;
        }

        std::optional<PreparedAsset> prepared;
        const uint64_t ommHash = OmmBakeConfig::fromEnv().configHash();

        if (assetCache.isEnabled()) {
            updateJob(jobId, AssetLoadStage::ReadingCache, 0.1f, false);
            if (uploadRing.isGpuDecompressionActive()) {
                if (std::optional<CompressedCachedModelData> compressed =
                        assetCache.tryLoadCompressed(resolvedPath, ommHash)) {
                    prepared = prepareFromCompressedCache(jobId, std::move(*compressed), position, startTime);
                }
            } else {
                if (std::optional<CachedModelData> cached = assetCache.tryLoad(resolvedPath, ommHash)) {
                    prepared = prepareFromCpuCache(jobId, std::move(*cached), position, startTime);
                }
            }
        }

        if (!prepared && !stopRequested.load(std::memory_order_acquire)) {
            prepared = prepareFromColdGltf(jobId, resolvedPath, position, startTime);
        }

        if (stopRequested.load(std::memory_order_acquire)) {
            removeActiveJob(jobId);
            pendingCount.fetch_sub(1u, std::memory_order_release);
            return;
        }

        if (!prepared) {
            throw std::runtime_error("Model loader returned no data");
        }

        prepared->elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
        updateJob(jobId, AssetLoadStage::ReadyToCommit, 1.0f, prepared->isCacheHit);

        const std::lock_guard lock(stateMutex);
        if (stopRequested.load(std::memory_order_acquire)) {
            std::erase_if(jobs, [jobId](const ActiveJobState& j) { return j.id == jobId; });
            pendingCount.fetch_sub(1u, std::memory_order_release);
            return;
        }
        readyQueue.push_back(std::move(*prepared));
    } catch (const std::exception& error) {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
        logError(std::format("Async load failed [job {}] '{}': {}", jobId, displayName, error.what()), "AssetStreamer");
        const std::lock_guard lock(stateMutex);
        std::erase_if(jobs, [jobId](const ActiveJobState& j) { return j.id == jobId; });
        failedEvents.push_back(CompletedLoadEvent{
            .id = jobId,
            .name = displayName,
            .success = false,
            .isCacheHit = false,
            .elapsedSeconds = elapsed,
            .message = std::format("Failed to load {}: {}", displayName, error.what()),
        });
        pendingCount.fetch_sub(1u, std::memory_order_release);
    }
}

PreparedAsset AssetStreamer::prepareFromCompressedCache(uint64_t jobId, CompressedCachedModelData&& cached,
                                                        glm::vec3 position,
                                                        std::chrono::steady_clock::time_point startTime)
{
    ZoneScopedN("GPU_AsyncAssetBuild");
    updateJob(jobId, AssetLoadStage::UploadingGpu, 0.30f, true, "GPU GDeflate");

    PreparedAsset out{};
    out.jobId = jobId;
    out.sourceKey = std::move(cached.sourceKey);
    out.displayName = std::filesystem::path(out.sourceKey).filename().string();
    out.position = position;
    out.isCacheHit = true;
    out.usedGpuDecompress = true;
    out.presentStreams = cached.presentStreams;
    out.extraAttributeMask = cached.extraAttributeMask;
    out.localBounds = cached.localBounds;
    out.unionMeshletDraw = cached.unionMeshletDraw;
    out.samplers = std::move(cached.samplers);
    out.materials = std::move(cached.materials);
    out.primitiveDraws = std::move(cached.primitiveDraws);
    out.nodeDraws = std::move(cached.nodeDraws);
    out.lights = std::move(cached.lights);
    out.emissivePrimRanges = std::move(cached.emissivePrimRanges);
    out.primitives = std::move(cached.cpuPrimitives);
    out.emissiveTriangles = std::move(cached.cpuEmissiveTriangles);

    const auto gatherBlobPages = [&](const AssetCacheBlobDesc* desc, std::vector<std::span<const uint8_t>>& outPages,
                                     std::vector<uint32_t>& outSizes)
    {
        if (desc == nullptr || desc->uncompressedSize == 0u) {
            return;
        }
        outPages.reserve(desc->pageCount);
        outSizes.reserve(desc->pageCount);
        for (uint32_t i = 0; i < desc->pageCount; ++i) {
            const AssetCachePageDesc& p = cached.pages[desc->firstPage + i];
            outPages.emplace_back(cached.rawFileBytes.data() + p.fileOffset, p.compressedSize);
            outSizes.push_back(p.uncompressedSize);
        }
    };

    // Prepare texture upload descriptors
    std::vector<TextureManager::GDeflateTextureUpload> texUploads;
    texUploads.reserve(cached.textures.size());
    for (size_t i = 0; i < cached.textures.size(); ++i) {
        const CachedTextureRecord& rec = cached.textures[i];
        const AssetCacheBlobDesc* blob = cached.findBlob(CacheBlobKind::TextureMipChain, static_cast<uint32_t>(i));
        TextureManager::GDeflateTextureUpload req{
            .cacheKey = rec.cacheKey,
            .format = static_cast<vk::Format>(rec.texture.format),
            .width = rec.texture.width,
            .height = rec.texture.height,
            .mips = rec.texture.mips,
            .colorSpace = rec.colorSpace,
            .uncompressedSize = blob != nullptr ? blob->uncompressedSize : 0u,
            .compressedPages = {},
            .pageUncompressedSizes = {},
        };
        gatherBlobPages(blob, req.compressedPages, req.pageUncompressedSizes);
        texUploads.push_back(std::move(req));
    }

    // Prepare OMM blob references
    std::vector<GDeflateOmmBlobRef> ommBlobRefs(cached.bakedOmm.primitives.size());
    for (size_t i = 0; i < cached.bakedOmm.primitives.size(); ++i) {
        GDeflateOmmBlobRef& ref = ommBlobRefs[i];
        const auto idxBlob = cached.findBlob(CacheBlobKind::OmmIndexBytes, static_cast<uint32_t>(i));
        const auto arrBlob = cached.findBlob(CacheBlobKind::OmmArrayData, static_cast<uint32_t>(i));
        const auto descBlob = cached.findBlob(CacheBlobKind::OmmDescArray, static_cast<uint32_t>(i));
        if (idxBlob != nullptr) {
            ref.indexUncompressedSize = idxBlob->uncompressedSize;
            gatherBlobPages(idxBlob, ref.indexPages, ref.indexPageUncompressedSizes);
        }
        if (arrBlob != nullptr) {
            ref.arrayDataUncompressedSize = arrBlob->uncompressedSize;
            gatherBlobPages(arrBlob, ref.arrayDataPages, ref.arrayDataPageUncompressedSizes);
        }
        if (descBlob != nullptr) {
            ref.descUncompressedSize = descBlob->uncompressedSize;
            gatherBlobPages(descBlob, ref.descPages, ref.descPageUncompressedSizes);
        }
    }

    // Layout 16B-aligned DeviceOnly geometry slab for direct vkCmdDecompressMemoryEXT writes
    vk::DeviceSize totalGeomBytes = 0u;
    std::array<const AssetCacheBlobDesc*, kCachedGeometryStreamCount> geomBlobs{};
    for (size_t i = 0; i < kCachedGeometryStreamCount; ++i) {
        if (!isBulkGeometryStream(i)) {
            continue;
        }
        const AssetCacheBlobDesc* blob = cached.findBlob(CacheBlobKind::GeometryBuffer, static_cast<uint32_t>(i));
        if (blob == nullptr || blob->uncompressedSize == 0u) {
            continue;
        }
        geomBlobs[i] = blob;
        out.geometrySlices[i] = PreparedGeometrySlice{
            .slabOffset = totalGeomBytes,
            .byteSize = blob->uncompressedSize,
        };
        totalGeomBytes += alignUp16(blob->uncompressedSize);
    }

    if (totalGeomBytes > 0u) {
        out.slabAllocator = allocator.allocator;
        out.geometrySlab =
            createGpuBuffer(totalGeomBytes, BufferMemoryMode::DeviceOnly, allocator.allocator, device.vkdevice,
                            device.queueFamilyIndices, "AsyncGeometrySlab", kGeometrySlabTracyName,
                            vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR);
    }

    std::vector<GDeflatePageUpload> geomPages;
    for (size_t i = 0; i < kCachedGeometryStreamCount; ++i) {
        const AssetCacheBlobDesc* blob = geomBlobs[i];
        if (blob == nullptr) {
            continue;
        }
        const vk::DeviceAddress targetBase = out.geometrySlab.address + out.geometrySlices[i].slabOffset;
        vk::DeviceSize pageOffset = 0u;
        for (uint32_t p = 0; p < blob->pageCount; ++p) {
            const AssetCachePageDesc& page = cached.pages[blob->firstPage + p];
            geomPages.push_back(GDeflatePageUpload{
                .compressedBytes = {cached.rawFileBytes.data() + page.fileOffset, page.compressedSize},
                .dstAddress = targetBase + pageOffset,
                .uncompressedSize = page.uncompressedSize,
            });
            pageOffset += page.uncompressedSize;
        }
    }

    const std::vector<uint32_t> primMatFlags = buildPrimitiveMaterialFlags(out.primitives, out.materials);

    // Acquire uploadRing per GPU phase so main-thread commit never waits behind an entire model's build
    {
        const std::unique_lock uploadLock = uploadRing.lockUpload();
        out.textures = TextureManager::prepareGDeflateTexturesAsync(device, allocator, uploadRing, texUploads);
    }
    if (stopRequested.load(std::memory_order_acquire)) {
        return out;
    }

    if (!geomPages.empty()) {
        const std::unique_lock uploadLock = uploadRing.lockUpload();
        (void)uploadRing.decompressPagesToDevice(geomPages, true);
    }

    updateJob(jobId, AssetLoadStage::BuildingRt, 0.70f, true, "OMM + CLAS/BLAS");
    {
        const std::unique_lock uploadLock = uploadRing.lockUpload();
        out.ommData =
            buildModelOmmFromGDeflate(device, allocator, uploadRing, out.displayName,
                                      static_cast<uint32_t>(out.primitives.size()), cached.bakedOmm, ommBlobRefs);
    }
    {
        const std::unique_lock uploadLock = uploadRing.lockUpload();
        const auto triIdx = static_cast<size_t>(AssetBuffer::MeshletTriangles);
        const vk::DeviceAddress meshletTriBase = out.geometrySlices[triIdx].byteSize > 0u
            ? (out.geometrySlab.address + out.geometrySlices[triIdx].slabOffset)
            : vk::DeviceAddress{0u};
        out.megaGeometry = buildModelMegaGeometry(device, allocator, uploadRing,
                                                  ModelMegaGeometryInput{
                                                      .modelName = out.displayName,
                                                      .scratchPositions = cached.cpuPositions,
                                                      .scratchMeshlets = cached.cpuMeshlets,
                                                      .scratchMeshletVertices = cached.cpuMeshletVertices,
                                                      .meshletTrianglesBaseAddress = meshletTriBase,
                                                      .modelPrimitives = out.primitives,
                                                      .materialStore = nullptr,
                                                      .primitiveMaterialFlags = primMatFlags,
                                                      .ommData = &out.ommData,
                                                  });
    }

    for (size_t p = 0; p < out.primitives.size(); ++p) {
        out.primitives[p].blasFlags = out.megaGeometry.primitiveBlasFlags[p];
        out.primitives[p].blasDeviceAddress = out.megaGeometry.primitiveBlasAddresses[p];
    }
    out.elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
    return out;
}

PreparedAsset AssetStreamer::prepareFromCpuCache(uint64_t jobId, CachedModelData&& cached, glm::vec3 position,
                                                 std::chrono::steady_clock::time_point startTime)
{
    ZoneScopedN("GPU_AsyncAssetBuild");
    updateJob(jobId, AssetLoadStage::UploadingGpu, 0.35f, true, "CPU GDeflate + hostImageCopy");

    PreparedAsset out{};
    out.jobId = jobId;
    out.sourceKey = std::move(cached.sourceKey);
    out.displayName = std::filesystem::path(out.sourceKey).filename().string();
    out.position = position;
    out.isCacheHit = true;
    out.usedGpuDecompress = false;
    out.presentStreams = cached.presentStreams;
    out.extraAttributeMask = cached.extraAttributeMask;
    out.localBounds = cached.localBounds;
    out.unionMeshletDraw = cached.unionMeshletDraw;
    out.samplers = std::move(cached.samplers);
    out.materials = std::move(cached.materials);
    out.primitiveDraws = std::move(cached.primitiveDraws);
    out.nodeDraws = std::move(cached.nodeDraws);
    out.lights = std::move(cached.lights);
    out.emissivePrimRanges = std::move(cached.emissivePrimRanges);

    const auto& primBytes = cached.geometryStreams[static_cast<size_t>(AssetBuffer::Primitives)];
    out.primitives.resize(primBytes.size() / sizeof(GpuPrimitive));
    if (!out.primitives.empty()) {
        std::memcpy(out.primitives.data(), primBytes.data(), out.primitives.size() * sizeof(GpuPrimitive));
    }
    const auto& emissiveBytes = cached.geometryStreams[static_cast<size_t>(AssetBuffer::EmissiveTriangles)];
    out.emissiveTriangles.resize(emissiveBytes.size() / sizeof(GpuEmissiveTriangle));
    if (!out.emissiveTriangles.empty()) {
        std::memcpy(out.emissiveTriangles.data(), emissiveBytes.data(),
                    out.emissiveTriangles.size() * sizeof(GpuEmissiveTriangle));
    }

    // Host-side Vulkan 1.4 hostImageCopy into distinct optimal VkImages (100% thread-safe, no queue submit)
    out.textures.resize(cached.textures.size());
    for (size_t i = 0; i < cached.textures.size(); ++i) {
        if (stopRequested.load(std::memory_order_acquire)) {
            return out;
        }
        const CachedTextureRecord& rec = cached.textures[i];
        out.textures[i] = TextureManager::prepareBcTextureHostCopy(
            device, allocator, rec.cacheKey, static_cast<vk::Format>(rec.texture.format), rec.texture.width,
            rec.texture.height, rec.texture.mips, rec.texture.data, rec.colorSpace);
    }

    const auto& posBytes = cached.geometryStreams[static_cast<size_t>(AssetBuffer::Positions)];
    const auto& meshletBytes = cached.geometryStreams[static_cast<size_t>(AssetBuffer::Meshlets)];
    const auto& meshletVertBytes = cached.geometryStreams[static_cast<size_t>(AssetBuffer::MeshletVertices)];
    const std::span<const glm::vec3> posSpan(reinterpret_cast<const glm::vec3*>(posBytes.data()),
                                             posBytes.size() / sizeof(glm::vec3));
    const std::span<const GpuMeshletDesc> mlSpan(reinterpret_cast<const GpuMeshletDesc*>(meshletBytes.data()),
                                                 meshletBytes.size() / sizeof(GpuMeshletDesc));
    const std::span<const uint32_t> mlVertSpan(reinterpret_cast<const uint32_t*>(meshletVertBytes.data()),
                                               meshletVertBytes.size() / sizeof(uint32_t));
    const std::vector<uint32_t> primMatFlags = buildPrimitiveMaterialFlags(out.primitives, out.materials);

    {
        const std::unique_lock uploadLock = uploadRing.lockUpload();
        uploadGeometryStreamsToSlab(device, allocator, uploadRing, cached.geometryStreams, out);
    }
    updateJob(jobId, AssetLoadStage::BuildingRt, 0.70f, true, "OMM + CLAS/BLAS");
    {
        const std::unique_lock uploadLock = uploadRing.lockUpload();
        out.ommData = buildModelOmmFromBaked(device, allocator, uploadRing, out.displayName,
                                             static_cast<uint32_t>(out.primitives.size()), cached.bakedOmm);
    }
    {
        const std::unique_lock uploadLock = uploadRing.lockUpload();
        const auto triIdx = static_cast<size_t>(AssetBuffer::MeshletTriangles);
        const vk::DeviceAddress meshletTriBase = out.geometrySlices[triIdx].byteSize > 0u
            ? (out.geometrySlab.address + out.geometrySlices[triIdx].slabOffset)
            : vk::DeviceAddress{0u};
        out.megaGeometry = buildModelMegaGeometry(device, allocator, uploadRing,
                                                  ModelMegaGeometryInput{
                                                      .modelName = out.displayName,
                                                      .scratchPositions = posSpan,
                                                      .scratchMeshlets = mlSpan,
                                                      .scratchMeshletVertices = mlVertSpan,
                                                      .meshletTrianglesBaseAddress = meshletTriBase,
                                                      .modelPrimitives = out.primitives,
                                                      .materialStore = nullptr,
                                                      .primitiveMaterialFlags = primMatFlags,
                                                      .ommData = &out.ommData,
                                                  });
    }

    for (size_t p = 0; p < out.primitives.size(); ++p) {
        out.primitives[p].blasFlags = out.megaGeometry.primitiveBlasFlags[p];
        out.primitives[p].blasDeviceAddress = out.megaGeometry.primitiveBlasAddresses[p];
    }
    out.elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
    return out;
}

PreparedAsset AssetStreamer::prepareFromColdGltf(uint64_t jobId, const std::filesystem::path& resolvedPath,
                                                 glm::vec3 position, std::chrono::steady_clock::time_point startTime)
{
    updateJob(jobId, AssetLoadStage::ParsingGltf, 0.15f, false);
    std::optional<CpuLoadedGltfModel> cpuModelOpt = AssetsLoader::loadGltfCpuOnly(resolvedPath, executor.get());
    if (!cpuModelOpt) {
        throw std::runtime_error(std::format("glTF parse failed for '{}'", resolvedPath.string()));
    }
    CpuLoadedGltfModel cpuModel = std::move(*cpuModelOpt);
    GeometryStore& geom = cpuModel.geometryStore;
    MaterialStore& mats = cpuModel.materialStore;
    const uint32_t defaultMatId = mats.defaultMaterialId();

    PreparedAsset out{};
    out.jobId = jobId;
    out.sourceKey = resolvedPath.string();
    out.displayName = resolvedPath.filename().string();
    out.position = position;
    out.isCacheHit = false;
    out.usedGpuDecompress = false;
    out.presentStreams = geom.presentStreams;
    out.localBounds = geom.nodeBoundingSphere(0u, static_cast<uint32_t>(geom.nodeDraws.size()));
    out.unionMeshletDraw = cpuModel.unionMeshletDraw;
    out.samplers = std::move(cpuModel.samplers);

    // Local materials: mats.infos[0] is engine:default; rows [1..N) map to local [0..N-1)
    const size_t localMatCount = mats.infos.size() > 1u ? (mats.infos.size() - 1u) : 0u;
    out.materials.reserve(localMatCount);
    for (size_t i = 1u; i < mats.infos.size(); ++i) {
        out.materials.push_back(CachedMaterialRecord{
            .name = mats.infos[i].name,
            .material = mats.infos[i].material,
            .extension = mats.infos[i].extension,
        });
    }
    const auto toLocalMatId = [&](uint32_t matRow) -> uint32_t
    {
        if (matRow == kNoneIndex || matRow == defaultMatId || matRow >= mats.infos.size()) {
            return kNoneIndex;
        }
        return matRow - 1u;
    };

    // Pack model-relative GpuPrimitives & GpuNodes
    out.primitiveDraws = geom.primitiveDraws;
    out.nodeDraws = geom.nodeDraws;
    out.primitives.reserve(geom.primitiveDraws.size());
    std::vector<GpuPrimitive> ommPrimitives;
    ommPrimitives.reserve(geom.primitiveDraws.size());
    for (size_t p = 0; p < geom.primitiveDraws.size(); ++p) {
        const PrimitiveDraw& draw = geom.primitiveDraws[p];
        const bool isDef = (draw.materialId == kNoneIndex || draw.materialId == defaultMatId);
        GpuPrimitive gpuPrim{
            .firstMeshlet = draw.meshlets.firstMeshlet,
            .meshletCount = draw.meshlets.meshletCount,
            .firstGroup = draw.firstGroup,
            .groupCount = draw.groupCount,
            .materialId = isDef ? kNoneIndex : draw.materialId,
            .firstVertex = draw.firstVertex,
            .vertexCount = draw.vertexCount,
            .firstIndex = draw.firstIndex,
            .indexCount = draw.indexCount,
        };
        ommPrimitives.push_back(gpuPrim);
        gpuPrim.materialId = toLocalMatId(draw.materialId);
        out.primitives.push_back(gpuPrim);
        out.primitiveDraws[p].materialId = toLocalMatId(draw.materialId);
    }

    std::vector<GpuNode> packedNodes;
    packedNodes.reserve(geom.nodeDraws.size());
    for (const NodeDraw& node : geom.nodeDraws) {
        packedNodes.push_back(GpuNode{
            .localToModel = affineRows(node.localToModel),
            .boundingSphere = node.boundingSphere,
            .firstPrimitive = node.firstPrimitive,
            .primitiveCount = node.primitiveCount,
            .flags = node.flags,
            .pad0 = 0u,
        });
    }

    out.lights.reserve(cpuModel.lightStore.instances.size());
    for (const LightInstance& inst : cpuModel.lightStore.instances) {
        GpuLight light{};
        light.position = inst.position;
        light.direction = inst.direction;
        if (inst.defIndex < cpuModel.lightStore.defs.size()) {
            const LightDef& def = cpuModel.lightStore.defs[inst.defIndex];
            light.range = def.range;
            light.intensity = def.intensity;
            light.color = def.color;
            light.type = def.type;
            light.innerCone = def.innerCone;
            light.outerCone = def.outerCone;
        }
        out.lights.push_back(light);
    }

    // Tag meshlet bounds with DoubleSided / AlphaTested bits
    for (GpuMeshletBounds& bounds : geom.meshletBounds) {
        const uint32_t primLocal = bounds.primitiveLocalIndex & GpuMeshletBoundFlag::PrimIndexMask;
        if (primLocal < ommPrimitives.size()) {
            const uint32_t matId = ommPrimitives[primLocal].materialId;
            const uint32_t matRow = (matId == kNoneIndex || matId >= mats.size()) ? defaultMatId : matId;
            const uint32_t matFlags = mats.infos[matRow].material.flags;
            uint32_t packedField = primLocal;
            if ((matFlags & GpuMaterialFlag::DoubleSided) != 0u) {
                packedField |= GpuMeshletBoundFlag::DoubleSided;
            }
            if ((matFlags & GpuMaterialFlag::AlphaModeMask) != GpuMaterialFlag::AlphaOpaque) {
                packedField |= GpuMeshletBoundFlag::AlphaTested;
            }
            bounds.primitiveLocalIndex = packedField;
        }
    }

    // Extract emissive triangles per local primitive
    out.emissivePrimRanges.assign(ommPrimitives.size(), CachedRange{});
    for (size_t p = 0; p < ommPrimitives.size(); ++p) {
        const GpuPrimitive& prim = ommPrimitives[p];
        const uint32_t matRow =
            (prim.materialId == kNoneIndex || prim.materialId >= mats.size()) ? defaultMatId : prim.materialId;
        const MaterialStore::MaterialInfo& matInfo = mats.infos[matRow];
        const bool isUnlit = (matInfo.material.flags & GpuMaterialFlag::Unlit) != 0u;
        const float strength = std::max(matInfo.extension.emissiveStrength, 0.0f);
        const glm::vec3 effEmissive = matInfo.material.emissiveFactor * strength;
        if (isUnlit || !(effEmissive.x > 0.0f || effEmissive.y > 0.0f || effEmissive.z > 0.0f)) {
            continue;
        }
        const uint32_t firstTri = static_cast<uint32_t>(out.emissiveTriangles.size());
        for (uint32_t m = 0; m < prim.meshletCount; ++m) {
            const uint32_t mlIdx = prim.firstMeshlet + m;
            if (mlIdx >= geom.meshlets.size()) {
                break;
            }
            const GpuMeshletDesc& ml = geom.meshlets[mlIdx];
            for (uint32_t t = 0; t < ml.triangleCount; ++t) {
                const uint32_t triBase = ml.triangleOffset + t * 3u;
                if (triBase + 2u >= geom.meshletTriangles.size()) {
                    break;
                }
                const uint32_t v0 = geom.meshletVertices[ml.vertexOffset + geom.meshletTriangles[triBase + 0u]];
                const uint32_t v1 = geom.meshletVertices[ml.vertexOffset + geom.meshletTriangles[triBase + 1u]];
                const uint32_t v2 = geom.meshletVertices[ml.vertexOffset + geom.meshletTriangles[triBase + 2u]];
                if (v0 >= geom.positions.size() || v1 >= geom.positions.size() || v2 >= geom.positions.size()) {
                    continue;
                }
                const glm::vec3 e1 = geom.positions[v1] - geom.positions[v0];
                const glm::vec3 e2 = geom.positions[v2] - geom.positions[v0];
                if (glm::length(glm::cross(e1, e2)) <= 1e-12f) {
                    continue;
                }
                out.emissiveTriangles.push_back(GpuEmissiveTriangle{
                    .v0 = v0,
                    .v1 = v1,
                    .v2 = v2,
                    .materialId = toLocalMatId(matRow),
                });
            }
        }
        const uint32_t triCount = static_cast<uint32_t>(out.emissiveTriangles.size()) - firstTri;
        if (triCount > 0u) {
            out.emissivePrimRanges[p] = CachedRange{.first = firstTri, .count = triCount};
        }
    }

    // Quantize vertex streams
    bool uv0Float32 = false;
    bool uv1Float32 = false;
    const std::vector<uint32_t> qNormals =
        (geom.presentStreams & GpuModelAttribute::Normals) != 0 ? geom.packQuantizedNormals() : std::vector<uint32_t>{};
    const std::vector<uint32_t> qTangents = (geom.presentStreams & GpuModelAttribute::Tangents) != 0
        ? geom.packQuantizedTangents()
        : std::vector<uint32_t>{};
    const std::vector<uint32_t> qUv0 = (geom.presentStreams & GpuModelAttribute::Uv0) != 0
        ? GeometryStore::packQuantizedUv(geom.uv0, uv0Float32)
        : std::vector<uint32_t>{};
    const std::vector<uint32_t> qUv1 = (geom.presentStreams & GpuModelAttribute::Uv1) != 0
        ? GeometryStore::packQuantizedUv(geom.uv1, uv1Float32)
        : std::vector<uint32_t>{};
    const std::vector<uint32_t> qColors =
        (geom.presentStreams & GpuModelAttribute::Colors) != 0 ? geom.packQuantizedColors() : std::vector<uint32_t>{};
    if (uv0Float32) {
        out.extraAttributeMask |= GpuModelAttribute::Uv0Float32;
    }
    if (uv1Float32) {
        out.extraAttributeMask |= GpuModelAttribute::Uv1Float32;
    }

    std::array<std::vector<std::byte>, kCachedGeometryStreamCount> geomStreams;
    const auto packStream = [&](AssetBuffer id, std::span<const std::byte> src)
    {
        if (!src.empty()) {
            geomStreams[static_cast<size_t>(id)].assign(src.begin(), src.end());
        }
    };
    packStream(AssetBuffer::Positions, std::as_bytes(std::span(geom.positions)));
    packStream(AssetBuffer::Meshlets, std::as_bytes(std::span(geom.meshlets)));
    packStream(AssetBuffer::MeshletVertices, std::as_bytes(std::span(geom.meshletVertices)));
    packStream(AssetBuffer::MeshletTriangles, std::as_bytes(std::span(geom.meshletTriangles)));
    packStream(AssetBuffer::MeshletBounds, std::as_bytes(std::span(geom.meshletBounds)));
    packStream(AssetBuffer::MeshletGroups, std::as_bytes(std::span(geom.meshletGroups)));
    packStream(AssetBuffer::Normals, std::as_bytes(std::span(qNormals)));
    packStream(AssetBuffer::Tangents, std::as_bytes(std::span(qTangents)));
    packStream(AssetBuffer::Uv0, std::as_bytes(std::span(qUv0)));
    packStream(AssetBuffer::Uv1, std::as_bytes(std::span(qUv1)));
    packStream(AssetBuffer::Colors, std::as_bytes(std::span(qColors)));
    packStream(AssetBuffer::Indices, std::as_bytes(std::span(geom.indices)));
    packStream(AssetBuffer::Nodes, std::as_bytes(std::span(packedNodes)));

    // Bake OMMs on CPU
    updateJob(jobId, AssetLoadStage::BakingOmm, 0.35f, false);
    const OmmBakeConfig ommConfig = OmmBakeConfig::fromEnv();
    BakedModelOmm bakedOmm{};
    {
        ZoneScopedN("Job_OmmBake");
        bakedOmm = bakeModelOmmCpu(device,
                                   ModelOmmInput{
                                       .modelName = out.displayName,
                                       .scratchUv0 = geom.uv0,
                                       .scratchUv1 = geom.uv1,
                                       .scratchMeshlets = geom.meshlets,
                                       .scratchMeshletVertices = geom.meshletVertices,
                                       .scratchMeshletTriangles = geom.meshletTriangles,
                                       .modelPrimitives = ommPrimitives,
                                       .materialStore = mats,
                                       .alphaPlanes = geom.alphaPlanes,
                                       .samplerOmmParams = geom.samplerOmmParams,
                                       .config = ommConfig,
                                   });
    }
    if (stopRequested.load(std::memory_order_acquire)) {
        return out;
    }

    // Encode textures to BC7/BC5 in parallel on Taskflow (corun avoids nested executor deadlock)
    const size_t texCount = cpuModel.textureSources.size();
    std::vector<std::optional<EncodedBcTexture>> encodedTextures(texCount);
    if (texCount > 0u) {
        updateJob(jobId, AssetLoadStage::EncodingTextures, 0.45f, false, std::format("0 / {}", texCount));
        warmUpKtx2BasisEncoder();
        std::atomic<size_t> encodedDone{0u};
        const auto encodeOne = [&](size_t i)
        {
            ZoneScopedN("Job_KtxEncode");
            if (stopRequested.load(std::memory_order_acquire)) {
                return;
            }
            try {
                encodedTextures[i] = AssetCache::encodeTextureSource(cpuModel.textureSources[i]);
            } catch (const std::exception& error) {
                logWarn(std::format("Async BC encode failed for '{}': {}", cpuModel.textureSources[i].cacheKey,
                                    error.what()),
                        "AssetStreamer");
            }
            const size_t done = encodedDone.fetch_add(1u, std::memory_order_relaxed) + 1u;
            const float prog = 0.45f + 0.30f * (static_cast<float>(done) / static_cast<float>(texCount));
            updateJob(jobId, AssetLoadStage::EncodingTextures, prog, false, std::format("{} / {}", done, texCount));
        };
        if (texCount == 1u) {
            encodeOne(0u);
        } else {
            tf::Taskflow tfEncode;
            tfEncode.for_each_index(size_t{0}, texCount, size_t{1}, encodeOne);
            if (executor->this_worker_id() >= 0) {
                executor->corun(tfEncode);
            } else {
                executor->run(tfEncode).wait();
            }
        }
    }
    if (stopRequested.load(std::memory_order_acquire)) {
        return out;
    }

    // Enqueue .ecache write with pre-encoded BC7/BC5 mip chains (zero double-encoding!)
    bool allTexturesEncoded = true;
    for (const auto& enc : encodedTextures) {
        if (!enc || !enc->isValid()) {
            allTexturesEncoded = false;
            break;
        }
    }
    if (assetCache.isEnabled() && allTexturesEncoded) {
        AssetCacheWriteJob cacheJob{};
        cacheJob.sourcePath = resolvedPath;
        cacheJob.ommConfigHash = ommConfig.configHash();
        cacheJob.presentStreams = out.presentStreams;
        cacheJob.extraAttributeMask = out.extraAttributeMask;
        cacheJob.localBounds = out.localBounds;
        cacheJob.unionMeshletDraw = out.unionMeshletDraw;
        cacheJob.samplers = out.samplers;
        cacheJob.textureSources = cpuModel.textureSources;
        cacheJob.preEncodedTextures.reserve(texCount);
        for (size_t i = 0; i < texCount; ++i) {
            cacheJob.preEncodedTextures.push_back(*encodedTextures[i]);
        }
        cacheJob.materials = out.materials;
        cacheJob.primitiveDraws = out.primitiveDraws;
        cacheJob.nodeDraws = out.nodeDraws;
        cacheJob.lights = out.lights;
        cacheJob.emissivePrimRanges = out.emissivePrimRanges;
        cacheJob.geometryStreams = geomStreams;
        if (!out.primitives.empty()) {
            const auto b = std::as_bytes(std::span(out.primitives));
            cacheJob.geometryStreams[static_cast<size_t>(AssetBuffer::Primitives)].assign(b.begin(), b.end());
        }
        if (!out.emissiveTriangles.empty()) {
            const auto b = std::as_bytes(std::span(out.emissiveTriangles));
            cacheJob.geometryStreams[static_cast<size_t>(AssetBuffer::EmissiveTriangles)].assign(b.begin(), b.end());
        }
        cacheJob.bakedOmm = bakedOmm;
        assetCache.enqueueWrite(std::move(cacheJob));
    }

    // Upload BC7/BC5 textures via thread-safe Vulkan 1.4 hostImageCopy (no queue submit)
    updateJob(jobId, AssetLoadStage::UploadingGpu, 0.78f, false, "hostImageCopy + ReBAR slab");
    out.textures.resize(texCount);
    for (size_t i = 0; i < texCount; ++i) {
        if (stopRequested.load(std::memory_order_acquire)) {
            return out;
        }
        if (encodedTextures[i] && encodedTextures[i]->isValid()) {
            const EncodedBcTexture& enc = *encodedTextures[i];
            out.textures[i] = TextureManager::prepareBcTextureHostCopy(
                device, allocator, cpuModel.textureSources[i].cacheKey, static_cast<vk::Format>(enc.format), enc.width,
                enc.height, enc.mips, enc.data, cpuModel.textureSources[i].colorSpace);
        }
    }

    const std::vector<uint32_t> primMatFlags = buildPrimitiveMaterialFlags(out.primitives, out.materials);
    {
        const std::unique_lock uploadLock = uploadRing.lockUpload();
        uploadGeometryStreamsToSlab(device, allocator, uploadRing, geomStreams, out);
    }
    updateJob(jobId, AssetLoadStage::BuildingRt, 0.88f, false, "OMM + CLAS/BLAS");
    {
        const std::unique_lock uploadLock = uploadRing.lockUpload();
        out.ommData = buildModelOmmFromBaked(device, allocator, uploadRing, out.displayName,
                                             static_cast<uint32_t>(out.primitives.size()), bakedOmm);
    }
    {
        const std::unique_lock uploadLock = uploadRing.lockUpload();
        const auto triIdx = static_cast<size_t>(AssetBuffer::MeshletTriangles);
        const vk::DeviceAddress meshletTriBase = out.geometrySlices[triIdx].byteSize > 0u
            ? (out.geometrySlab.address + out.geometrySlices[triIdx].slabOffset)
            : vk::DeviceAddress{0u};
        out.megaGeometry = buildModelMegaGeometry(device, allocator, uploadRing,
                                                  ModelMegaGeometryInput{
                                                      .modelName = out.displayName,
                                                      .scratchPositions = geom.positions,
                                                      .scratchMeshlets = geom.meshlets,
                                                      .scratchMeshletVertices = geom.meshletVertices,
                                                      .meshletTrianglesBaseAddress = meshletTriBase,
                                                      .modelPrimitives = out.primitives,
                                                      .materialStore = nullptr,
                                                      .primitiveMaterialFlags = primMatFlags,
                                                      .ommData = &out.ommData,
                                                  });
    }

    for (size_t p = 0; p < out.primitives.size(); ++p) {
        out.primitives[p].blasFlags = out.megaGeometry.primitiveBlasFlags[p];
        out.primitives[p].blasDeviceAddress = out.megaGeometry.primitiveBlasAddresses[p];
    }
    out.elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
    return out;
}
