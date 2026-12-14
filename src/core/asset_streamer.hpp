#pragma once

#include "../rt/vk_mega_geometry.hpp"
#include "../rt/vk_omm.hpp"
#include "../util/vk_utils.hpp"
#include "asset_cache.hpp"
#include "texture_manager.hpp"
#include "types.hpp"
#include "vk_allocator.hpp"
#include "vk_device.hpp"
#include "vk_upload_ring.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace tf
{
    class Executor;
}

enum class AssetLoadStage : uint8_t
{
    Queued = 0,
    ReadingCache,
    ParsingGltf,
    BakingOmm,
    EncodingTextures,
    UploadingGpu,
    BuildingRt,
    ReadyToCommit,
};

[[nodiscard]] constexpr const char* assetLoadStageName(AssetLoadStage stage) noexcept
{
    switch (stage) {
    case AssetLoadStage::Queued:
        return "Queued";
    case AssetLoadStage::ReadingCache:
        return "Reading .ecache";
    case AssetLoadStage::ParsingGltf:
        return "Parsing glTF + meshlets";
    case AssetLoadStage::BakingOmm:
        return "Baking OMMs";
    case AssetLoadStage::EncodingTextures:
        return "Encoding KTX2 BC7/BC5";
    case AssetLoadStage::UploadingGpu:
        return "GPU upload / decompress";
    case AssetLoadStage::BuildingRt:
        return "Building OMM + CLAS/BLAS";
    case AssetLoadStage::ReadyToCommit:
        return "Ready to commit";
    }
    return "Loading";
}

struct ActiveLoadJobSnapshot
{
    uint64_t id = 0;
    std::string name;
    std::string path;
    AssetLoadStage stage = AssetLoadStage::Queued;
    float progress = 0.0f;
    double elapsedSeconds = 0.0;
    bool isCacheHit = false;
    std::string detail;
};

struct CompletedLoadEvent
{
    uint64_t id = 0;
    std::string name;
    bool success = false;
    bool isCacheHit = false;
    double elapsedSeconds = 0.0;
    std::string message;
};

struct PreparedGeometrySlice
{
    vk::DeviceSize slabOffset = 0;
    vk::DeviceSize byteSize = 0;
};

// Self-contained GPU-ready model prepared off the main thread via Taskflow + dedicated asset compute queue,
// awaiting a non-blocking (<1 ms) render-thread frame-boundary commit (M7.4 / X3-X4).
struct PreparedAsset
{
    uint64_t jobId = 0;
    std::string sourceKey;
    std::string displayName;
    glm::vec3 position{0.0f};
    bool isCacheHit = false;
    bool usedGpuDecompress = false;
    double elapsedSeconds = 0.0;

    uint32_t presentStreams = 0;
    uint32_t extraAttributeMask = 0;
    glm::vec4 localBounds{0.0f};
    MeshletDraw unionMeshletDraw{};

    std::vector<SamplerOmmParams> samplers;
    std::vector<TextureManager::PreparedTexture> textures;
    std::vector<CachedMaterialRecord> materials;
    std::vector<PrimitiveDraw> primitiveDraws;
    std::vector<NodeDraw> nodeDraws;
    std::vector<GpuLight> lights;
    std::vector<CachedRange> emissivePrimRanges;
    // blasFlags & blasDeviceAddress already populated; materialId is model-local until commit remaps it
    std::vector<GpuPrimitive> primitives;
    // materialId is model-local until commit remaps it
    std::vector<GpuEmissiveTriangle> emissiveTriangles;

    // Single DeviceOnly VRAM slab holding 16B-aligned slices of bulk geometry streams.
    VmaAllocator slabAllocator = nullptr;
    GpuBuffer geometrySlab;
    std::array<PreparedGeometrySlice, kCachedGeometryStreamCount> geometrySlices{};

    ModelOmmData ommData;
    ModelMegaGeometry megaGeometry;

    PreparedAsset() = default;
    ~PreparedAsset();
    PreparedAsset(const PreparedAsset&) = delete;
    PreparedAsset& operator=(const PreparedAsset&) = delete;
    PreparedAsset(PreparedAsset&& other) noexcept;
    PreparedAsset& operator=(PreparedAsset&& other) noexcept;
    void destroy() noexcept;
};

// Taskflow worker-thread asset loading pipeline (M7.4):
// - Cache hit: disk I/O -> RebarUploadRing GDeflate decompress -> BC7/BC5 textures + OMM + CLAS/BLAS on
// assetComputeQueue.
// - Cache miss: glTF parse -> meshlets -> quantization -> OMM CPU bake -> KTX2 BC7/BC5 encode -> .ecache write ->
//   hostImageCopy BC textures + ReBAR geometry slab + OMM + CLAS/BLAS on assetComputeQueue.
class AssetStreamer
{
public:
    AssetStreamer(const Device& device, const VkAllocator& allocator, AssetCache& assetCache,
                  RebarUploadRing& uploadRing);
    ~AssetStreamer();

    AssetStreamer(const AssetStreamer&) = delete;
    AssetStreamer& operator=(const AssetStreamer&) = delete;
    AssetStreamer(AssetStreamer&&) = delete;
    AssetStreamer& operator=(AssetStreamer&&) = delete;

    // Enqueues an asynchronous background model load and returns its monotonic job ID.
    uint64_t enqueueLoad(const std::filesystem::path& resolvedPath, glm::vec3 position);

    // Non-blocking frame-boundary poll: pops one GPU-ready PreparedAsset if available.
    [[nodiscard]] std::optional<PreparedAsset> tryPopReady();

    // Non-blocking poll for failed background load notifications (for UI status reporting).
    [[nodiscard]] std::vector<CompletedLoadEvent> popFailedEvents();

    // Snapshot of currently active background loads for ImGui display.
    [[nodiscard]] std::vector<ActiveLoadJobSnapshot> activeJobs() const;

    // True while any worker job is running or any PreparedAsset awaits frame-boundary commit.
    [[nodiscard]] bool hasPendingWork() const noexcept;

    [[nodiscard]] size_t workerCount() const noexcept { return numWorkers; }

    // Stops accepting new work, waits for active Taskflow jobs, and frees un-committed GPU assets before teardown.
    void shutdown();

private:
    struct ActiveJobState
    {
        uint64_t id = 0;
        std::string name;
        std::string path;
        std::chrono::steady_clock::time_point startTime;
        AssetLoadStage stage = AssetLoadStage::Queued;
        float progress = 0.0f;
        bool isCacheHit = false;
        std::string detail;
    };

    void updateJob(uint64_t id, AssetLoadStage stage, float progress, bool isCacheHit, std::string detail = {});
    void removeActiveJob(uint64_t id);
    void runLoadJob(uint64_t jobId, std::filesystem::path resolvedPath, glm::vec3 position);
    [[nodiscard]] PreparedAsset prepareFromCompressedCache(uint64_t jobId, CompressedCachedModelData&& cached,
                                                           glm::vec3 position,
                                                           std::chrono::steady_clock::time_point startTime);
    [[nodiscard]] PreparedAsset prepareFromCpuCache(uint64_t jobId, CachedModelData&& cached, glm::vec3 position,
                                                    std::chrono::steady_clock::time_point startTime);
    [[nodiscard]] PreparedAsset prepareFromColdGltf(uint64_t jobId, const std::filesystem::path& resolvedPath,
                                                    glm::vec3 position,
                                                    std::chrono::steady_clock::time_point startTime);

    const Device& device;
    const VkAllocator& allocator;
    AssetCache& assetCache;
    RebarUploadRing& uploadRing;

    size_t numWorkers = 0;
    std::unique_ptr<tf::Executor> executor;
    std::atomic<bool> stopRequested{false};
    std::atomic<uint64_t> nextJobId{1u};
    std::atomic<uint32_t> pendingCount{0u};

    mutable std::mutex stateMutex;
    std::vector<ActiveJobState> jobs;
    std::deque<PreparedAsset> readyQueue;
    std::vector<CompletedLoadEvent> failedEvents;
};
