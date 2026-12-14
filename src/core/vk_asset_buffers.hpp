#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <vulkan/vulkan_raii.hpp>
#include "../core/types.hpp"
#include "../rt/vk_mega_geometry.hpp"
#include "../rt/vk_omm.hpp"
#include "../util/vk_utils.hpp"
#include "asset_cache.hpp"
#include "geometry_store.hpp"
#include "light_store.hpp"
#include "material_store.hpp"
#include "object_storage.hpp"
#include "texture_manager.hpp"
#include "vk_allocator.hpp"
#include "vk_device.hpp"
#include "vk_frame_sync.hpp"
#include "vk_retire_queue.hpp"
#include "vk_upload_ring.hpp"

// Device-local SSBOs appended by flushGpuAssets, read by shaders via BDA (loaded once / rarely).
// Order defines upload order and the kAssetBufferInfo table rows.
enum class AssetBuffer : uint8_t
{
    Positions, // glm::vec3[] (12 B, direct CLAS input)
    Meshlets, // GpuMeshletDesc[] (32 B)
    MeshletVertices, // uint32_t[] remap
    MeshletTriangles, // uint8_t[] local corners
    MeshletBounds, // GpuMeshletBounds[] (32 B: tight AABB + normal cone + prim index)
    MeshletGroups, // GpuMeshletGroup[] (32 B: <= 32 contiguous meshlets/group)
    Normals, // uint32_t[] oct16 (4 B)
    Tangents, // uint32_t[] oct16 + 1-bit handedness (4 B)
    Uv0, // uint32_t[] half2 (4 B) or 2x uint32_t float2 fallback
    Uv1, // uint32_t[] half2 (4 B) or 2x uint32_t float2 fallback
    Colors, // uint32_t[] unorm8x4 (4 B, optional)
    Indices,
    Materials, // shared rows, MaterialStore ids; not sliced per model
    PbrExt, // sparse rows, indexed by GpuMaterial::extensionIndex; not sliced per model
    Lights, // per entity, rewritten from LightStore::uploaded; not sliced per model
    Primitives, // GpuPrimitive[], parallel to GeometryStore::primitiveDraws
    Nodes, // GpuNode[], parallel to GeometryStore::nodeDraws
    EmissiveTriangles, // GpuEmissiveTriangle[], compact per-model slice of emissive primitives only
    Count
};
inline constexpr size_t kAssetBufferCount = std::to_underlying(AssetBuffer::Count);

// [first, first + count) in elements
struct ElementRange
{
    uint32_t first = 0;
    uint32_t count = 0;

    [[nodiscard]] uint32_t end() const noexcept { return first + count; }
};

// buffers holding one contiguous slice per model; the others are shared (Materials, PbrExt) or per entity (Lights)
[[nodiscard]] constexpr bool isModelSliced(AssetBuffer id) noexcept
{
    return id != AssetBuffer::Materials && id != AssetBuffer::PbrExt && id != AssetBuffer::Lights;
}

// One uploaded model, shared by every entity loaded from the same file. Owns a contiguous slice of every
// model-sliced asset buffer and catalog array; erasing its last entity drops the slices and shifts everything after
// them. GPU data that points into other GPU data is relative to the model's slice, so compaction is a plain copy.
struct ModelAllocation
{
    std::array<ElementRange, kAssetBufferCount> gpu; // empty for buffers that are not model-sliced
    ElementRange primitives; // GeometryStore::primitiveDraws
    ElementRange auxBlobs; // GeometryStore::auxBlobs
    ElementRange nodes; // GeometryStore::nodeDraws
    // resolved model file (AssetsLoader::resolveModelPath), the cache key
    std::string key;
    // union over the model's primitives, copied into every instance
    MeshletDraw meshletDraw;
    // union of the node spheres, model space
    glm::vec4 localBounds{0.0f};
    // model space, instanceIndex unset; every instance appends its own copy
    std::vector<GpuLight> lights;
    // per-local-primitive [first, count) range inside this model's EmissiveTriangles slice
    std::vector<ElementRange> emissivePrimRanges;
    uint32_t emissiveTriangleCount = 0;
    // one reference each, dropped with the model
    std::vector<uint32_t> materialRefs; // MaterialStore rows
    std::vector<uint32_t> textureRefs; // TextureManager heap indices
    // GpuModelAttribute::Uv0Float32 / Uv1Float32 bits preserved across rebuildModelTable()
    uint32_t extraAttributeMask = 0;
    // entities drawing the model
    uint32_t refCount = 0;
    // opacity micromap storage + handles freed on model unload (declared before megaGeometry so CLAS dies first)
    ModelOmmData ommData;
    // compacted CLAS + cluster BLAS pools freed automatically on model unload
    ModelMegaGeometry megaGeometry;
};

struct PreparedAsset;

struct AsyncCommitResult
{
    std::optional<EntityId> entity;
    uint64_t uploadTimelineValue = 0; // non-zero: next frame must GPU-wait on uploadRing.timelineSemaphore()
    std::vector<vk::ImageMemoryBarrier2> textureAcquireBarriers; // non-empty only on non-maintenance9 GPUs
};

// Device-local GPU asset buffers (geometry, materials, lights, primitives, nodes) and the host-visible GpuModel table.
class AssetBuffers
{
public:
    AssetBuffers(const Device& deviceWrapper, const VkAllocator& allocator, FrameSync& frameSync,
                 GeometryStore& geometryStore, MaterialStore& materialStore, LightStore& lightStore,
                 ObjectStorage& objectStorage, TextureManager& textureManager, RetireQueue& retireQueue,
                 AssetCache& assetCache, RebarUploadRing& uploadRing);
    ~AssetBuffers();

    AssetBuffers(const AssetBuffers&) = delete;
    AssetBuffers& operator=(const AssetBuffers&) = delete;
    AssetBuffers(AssetBuffers&&) = delete;
    AssetBuffers& operator=(AssetBuffers&&) = delete;

    // allocates the initial model table and flushes any startup load scratch
    void init();
    // append load scratch to device-local SSBOs as one model, then drop CPU bulk arrays.
    // scratch without a new entity (failed load) is discarded
    void flushGpuAssets();
    // commits a finalized model loaded from .ecache using CPU GDeflate decompression + staged upload (M7.2 / A/B)
    [[nodiscard]] std::optional<EntityId> commitCachedModel(CachedModelData&& cached, glm::vec3 position);
    // commits a finalized model from .ecache using RebarUploadRing -> vkCmdDecompressMemoryEXT on async compute (M7.3)
    [[nodiscard]] std::optional<EntityId> commitCompressedCachedModel(CompressedCachedModelData&& cached,
                                                                      glm::vec3 position);
    // M7.4: zero-CPU-wait frame-boundary commit of a worker-prepared asset (GPU copy ordered via timeline semaphores)
    [[nodiscard]] AsyncCommitResult commitPreparedModel(PreparedAsset&& prepared);
    [[nodiscard]] std::optional<ModelId> findModel(std::string_view key) const;
    // new entity drawing an uploaded model; nothing is loaded or uploaded except its light rows
    EntityId instantiateModel(ModelId modelId, const Transform& transform);
    // erases the entity; its model goes with its last entity (compaction, material release).
    // returns the texture references the caller must drop (TextureManager::release). GPU must be idle.
    [[nodiscard]] std::vector<uint32_t> eraseEntity(EntityId id);

    void tracyPlotResources() const;

    [[nodiscard]] const GpuBuffer& asset(AssetBuffer id) const noexcept { return assetBuffers[std::to_underlying(id)]; }
    [[nodiscard]] vk::DeviceAddress modelTableAddress() const noexcept { return modelTable.address; }
    // appends are exact, so used bytes / stride is the uploaded element count
    [[nodiscard]] uint32_t uploadedCount(AssetBuffer id) const noexcept;
    // address of the model's slice of an asset buffer
    [[nodiscard]] vk::DeviceAddress modelAssetAddress(AssetBuffer id, ModelId modelId) const noexcept;
    // bytes the model's slices occupy, shared by all its entities
    [[nodiscard]] vk::DeviceSize modelGpuBytes(ModelId modelId) const noexcept;
    // {used, capacity} summed over all asset buffers
    [[nodiscard]] std::pair<vk::DeviceSize, vk::DeviceSize> assetTotals() const noexcept;

    std::array<GpuBuffer, kAssetBufferCount> assetBuffers;
    // indexed by ModelId (ObjectStorage::modelIds)
    std::vector<ModelAllocation> modelAllocations;

private:
    // bytes written at dstOffset of an asset buffer; the buffer grows (x2) when the write passes its capacity
    struct AssetUpload
    {
        AssetBuffer id;
        std::span<const std::byte> bytes;
        vk::DeviceSize dstOffset;
    };
    // load rows packed from scratch into their GPU form
    struct PackedScratch
    {
        std::vector<uint32_t> normals;
        std::vector<uint32_t> tangents;
        std::vector<uint32_t> uv0;
        std::vector<uint32_t> uv1;
        std::vector<uint32_t> colors;
        std::vector<GpuPrimitive> primitives;
        std::vector<GpuNode> nodes;
        std::vector<GpuEmissiveTriangle> emissiveTriangles;
        PackedMaterialBatch materialBatch;
    };

    void rebuildModelTable();
    // scratch PrimitiveDraws as model-relative GpuPrimitives; call before remapScratchOffsets
    [[nodiscard]] std::vector<GpuPrimitive> packScratchPrimitives() const;
    // scratch NodeDraws as model-relative GpuNodes
    [[nodiscard]] std::vector<GpuNode> packScratchNodes() const;
    void destroyAssetBuffer(AssetBuffer id);
    void retireAssetBuffer(AssetBuffer id, uint64_t retireTimelineOverride = 0u);
    // allocates a GPU asset buffer with the table's memory mode (Rebar or DeviceOnly); not yet installed
    [[nodiscard]] GpuBuffer createAssetBuffer(AssetBuffer id, vk::DeviceSize capacity) const;
    // replaces the asset buffer (retiring the old one) with an already-filled buffer
    void installAssetBuffer(AssetBuffer id, GpuBuffer&& next, vk::DeviceSize usedBytes,
                            uint64_t retireTimelineOverride = 0u);
    // ReBAR buffers receive direct CPU writes; DeviceOnly buffers share one staging buffer and submit
    void uploadAssetBuffers(std::span<const AssetUpload> uploads);
    [[nodiscard]] std::span<const std::byte> scratchBytes(AssetBuffer id, const PackedScratch& packed) const;
    // dirty material rows, one upload per run of consecutive ids
    void appendMaterialUploads(PackedScratch& packed, std::vector<AssetUpload>& uploads) const;
    // links the entity to the model and appends its light rows; call uploadLights after
    void attachEntity(EntityId entity, ModelId modelId);
    // rewrites the light buffer from LightStore::uploaded
    void uploadLights();
    // drops a model nothing draws; returns its texture references
    [[nodiscard]] std::vector<uint32_t> eraseModel(ModelId modelId);
    // removes the model's byte ranges from every asset buffer in one submit
    void compactAssetBuffers(const ModelAllocation& removed);
    // shifts every catalog reference past the removed slices and erases the slices and the model
    void rebaseCatalog(ModelId modelId, const ModelAllocation& removed);
    // failed load: nothing reaches the GPU and the catalog returns to the last flush
    void discardScratch();
    void remapScratchOffsets();
    // model-space light template; attachEntity sets the owner per instance
    [[nodiscard]] std::vector<GpuLight> packScratchLights() const;

    const Device& deviceWrapper;
    const VkAllocator& allocator;
    const vk::raii::Device& device;
    const std::vector<uint32_t>& queueFamilyIndices;
    FrameSync& frameSync;
    ObjectStorage& objectStorage;
    GeometryStore& geometryStore;
    MaterialStore& materialStore;
    LightStore& lightStore;
    TextureManager& textureManager;
    RetireQueue& retireQueue;
    AssetCache& assetCache;
    RebarUploadRing& uploadRing;

    // GpuModel[modelTableCapacity], rows rewritten in place after every flush and erase (GPU idle)
    HostBuffer modelTable;
    uint32_t modelTableCapacity = 0;
};
