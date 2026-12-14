#include "vk_asset_buffers.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <format>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include "Constants.h"
#include "asset_streamer.hpp"
#include "static_headers/logger.hpp"
#include "util/debug.hpp"
#include "util/vk_tracy.hpp"

namespace
{
    // runs on every exit from its scope, also during unwinding
    template <std::invocable F>
    class ScopeExit
    {
    public:
        explicit ScopeExit(F onExit) : onExit(std::move(onExit)) {}
        ~ScopeExit() { onExit(); }

        ScopeExit(const ScopeExit&) = delete;
        ScopeExit& operator=(const ScopeExit&) = delete;
        ScopeExit(ScopeExit&&) = delete;
        ScopeExit& operator=(ScopeExit&&) = delete;

    private:
        F onExit;
    };

    struct AssetBufferInfo
    {
        const char* debugName;
        const char* tracyName;
        // Tracy keeps plot name pointers, so these must be literals
        const char* plotUsed;
        const char* plotCapacity;
        vk::DeviceSize stride;
        BufferMemoryMode memoryMode;
    };

    // rows follow AssetBuffer order. Bulk geometry stays DeviceOnly for future async/GDeflate streaming;
    // small CPU-authored tables (Materials, PbrExt, Lights) live in ReBAR VRAM for direct zero-staging writes.
    constexpr std::array<AssetBufferInfo, kAssetBufferCount> kAssetBufferInfo{{
        {"PositionBuffer", "GPU/Positions", "Vulkan/PositionBytes", "Vulkan/PositionCapacityBytes", sizeof(glm::vec3),
         BufferMemoryMode::DeviceOnly},
        {"MeshletBuffer", "GPU/Meshlets", "Vulkan/MeshletBytes", "Vulkan/MeshletCapacityBytes", sizeof(GpuMeshletDesc),
         BufferMemoryMode::DeviceOnly},
        {"MeshletVertexBuffer", "GPU/MeshletVertices", "Vulkan/MeshletVertexBytes", "Vulkan/MeshletVertexCapacityBytes",
         sizeof(uint32_t), BufferMemoryMode::DeviceOnly},
        {"MeshletTriangleBuffer", "GPU/MeshletTriangles", "Vulkan/MeshletTriangleBytes",
         "Vulkan/MeshletTriangleCapacityBytes", sizeof(uint8_t), BufferMemoryMode::DeviceOnly},
        {"MeshletBoundsBuffer", "GPU/MeshletBounds", "Vulkan/MeshletBoundsBytes", "Vulkan/MeshletBoundsCapacityBytes",
         sizeof(GpuMeshletBounds), BufferMemoryMode::DeviceOnly},
        {"MeshletGroupBuffer", "GPU/MeshletGroups", "Vulkan/MeshletGroupBytes", "Vulkan/MeshletGroupCapacityBytes",
         sizeof(GpuMeshletGroup), BufferMemoryMode::DeviceOnly},
        {"NormalBuffer", "GPU/Normals", "Vulkan/NormalBytes", "Vulkan/NormalCapacityBytes", sizeof(uint32_t),
         BufferMemoryMode::DeviceOnly},
        {"TangentBuffer", "GPU/Tangents", "Vulkan/TangentBytes", "Vulkan/TangentCapacityBytes", sizeof(uint32_t),
         BufferMemoryMode::DeviceOnly},
        {"Uv0Buffer", "GPU/Uv0", "Vulkan/Uv0Bytes", "Vulkan/Uv0CapacityBytes", sizeof(uint32_t),
         BufferMemoryMode::DeviceOnly},
        {"Uv1Buffer", "GPU/Uv1", "Vulkan/Uv1Bytes", "Vulkan/Uv1CapacityBytes", sizeof(uint32_t),
         BufferMemoryMode::DeviceOnly},
        {"ColorBuffer", "GPU/Colors", "Vulkan/ColorBytes", "Vulkan/ColorCapacityBytes", sizeof(uint32_t),
         BufferMemoryMode::DeviceOnly},
        {"IndexBuffer", "GPU/Indices", "Vulkan/IndexBytes", "Vulkan/IndexCapacityBytes", sizeof(uint32_t),
         BufferMemoryMode::DeviceOnly},
        {"MaterialBuffer", "GPU/Materials", "Vulkan/MaterialBytes", "Vulkan/MaterialCapacityBytes", sizeof(GpuMaterial),
         BufferMemoryMode::Rebar},
        {"PbrExtBuffer", "GPU/PbrExtensions", "Vulkan/PbrExtBytes", "Vulkan/PbrExtCapacityBytes",
         sizeof(GpuMaterialExtension), BufferMemoryMode::Rebar},
        {"LightBuffer", "GPU/Lights", "Vulkan/LightBytes", "Vulkan/LightCapacityBytes", sizeof(GpuLight),
         BufferMemoryMode::Rebar},
        {"PrimitiveBuffer", "GPU/Primitives", "Vulkan/PrimitiveBytes", "Vulkan/PrimitiveCapacityBytes",
         sizeof(GpuPrimitive), BufferMemoryMode::DeviceOnly},
        {"NodeBuffer", "GPU/Nodes", "Vulkan/NodeBytes", "Vulkan/NodeCapacityBytes", sizeof(GpuNode),
         BufferMemoryMode::DeviceOnly},
        {"EmissiveTriangleBuffer", "GPU/EmissiveTriangles", "Vulkan/EmissiveTriBytes",
         "Vulkan/EmissiveTriCapacityBytes", sizeof(GpuEmissiveTriangle), BufferMemoryMode::DeviceOnly},
    }};

    constexpr const char* kModelTableTracyName = "GPU/ModelTable";

    // GpuNode stores the affine part as rows; glm is column-major
    [[nodiscard]] std::array<glm::vec4, 3> affineRows(const glm::mat4& matrix)
    {
        std::array<glm::vec4, 3> rows{};
        for (int row = 0; row < 3; ++row) {
            rows[row] = {matrix[0][row], matrix[1][row], matrix[2][row], matrix[3][row]};
        }
        return rows;
    }

    [[nodiscard]] std::string formatBytes(vk::DeviceSize bytes)
    {
        constexpr vk::DeviceSize kKiB = 1024;
        constexpr vk::DeviceSize kMiB = kKiB * 1024;
        if (bytes < kKiB) {
            return std::format("{} B", bytes);
        }
        if (bytes < kMiB) {
            return std::format("{:.1f} KiB", static_cast<double>(bytes) / static_cast<double>(kKiB));
        }
        return std::format("{:.2f} MiB", static_cast<double>(bytes) / static_cast<double>(kMiB));
    }

    [[nodiscard]] vk::DeviceSize nextCapacity(vk::DeviceSize current, vk::DeviceSize needed)
    {
        if (needed == 0) {
            return current;
        }
        if (current == 0) {
            return needed;
        }
        vk::DeviceSize cap = current;
        while (cap < needed) {
            cap *= 2;
        }
        return cap;
    }
} // namespace

AssetBuffers::AssetBuffers(const Device& deviceWrapperIn, const VkAllocator& allocator, FrameSync& frameSync,
                           GeometryStore& geometryStoreIn, MaterialStore& materialStoreIn, LightStore& lightStoreIn,
                           ObjectStorage& objectStorageIn, TextureManager& textureManagerIn, RetireQueue& retireQueueIn,
                           AssetCache& assetCacheIn, RebarUploadRing& uploadRingIn) :
    deviceWrapper(deviceWrapperIn), allocator(allocator), device(deviceWrapperIn.vkdevice),
    queueFamilyIndices(deviceWrapperIn.queueFamilyIndices), frameSync(frameSync), objectStorage(objectStorageIn),
    geometryStore(geometryStoreIn), materialStore(materialStoreIn), lightStore(lightStoreIn),
    textureManager(textureManagerIn), retireQueue(retireQueueIn), assetCache(assetCacheIn), uploadRing(uploadRingIn)
{
    static_assert(kCachedGeometryStreamCount == kAssetBufferCount);
    logInfo("Initialized", "AssetBuffers");
}

AssetBuffers::~AssetBuffers()
{
    logInfo("Destructor called", "AssetBuffers");
    modelAllocations.clear();
    destroyHostBuffer(allocator.allocator, modelTable, kModelTableTracyName);
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        destroyAssetBuffer(static_cast<AssetBuffer>(i));
    }
}

void AssetBuffers::init()
{
    logInfo("init() started", "AssetBuffers");
    rebuildModelTable();
    flushGpuAssets();
}

void AssetBuffers::rebuildModelTable()
{
    ZoneScopedN("AssetBuffers::rebuildModelTable");
    const auto modelCount = static_cast<uint32_t>(modelAllocations.size());
    // Always allocate a fresh table and retire the previous one so in-flight frames keep their immutable GpuModel rows
    retireQueue.retire(std::exchange(modelTable, HostBuffer{}), kModelTableTracyName);
    modelTableCapacity = std::max(modelCount, 1u);
    modelTable = createHostBuffer(sizeof(GpuModel) * static_cast<vk::DeviceSize>(modelTableCapacity),
                                  allocator.allocator, device, queueFamilyIndices, "ModelTable", kModelTableTracyName);

    auto* rows = static_cast<GpuModel*>(modelTable.mapped);
    for (ModelId id = 0; id < modelCount; ++id) {
        // a stream the model does not have stays 0
        const auto slice = [&](AssetBuffer buffer) -> vk::DeviceAddress
        { return modelAllocations[id].gpu[std::to_underlying(buffer)].count > 0 ? modelAssetAddress(buffer, id) : 0; };
        GpuModel model{
            .positions = slice(AssetBuffer::Positions),
            .meshlets = slice(AssetBuffer::Meshlets),
            .meshletVertices = slice(AssetBuffer::MeshletVertices),
            .meshletTriangles = slice(AssetBuffer::MeshletTriangles),
            .meshletBounds = slice(AssetBuffer::MeshletBounds),
            .meshletGroups = slice(AssetBuffer::MeshletGroups),
            .normals = slice(AssetBuffer::Normals),
            .tangents = slice(AssetBuffer::Tangents),
            .uv0 = slice(AssetBuffer::Uv0),
            .uv1 = slice(AssetBuffer::Uv1),
            .colors = slice(AssetBuffer::Colors),
            .indices = slice(AssetBuffer::Indices),
            .nodes = slice(AssetBuffer::Nodes),
            .emissiveTriangles = slice(AssetBuffer::EmissiveTriangles),
            .attributeMask = modelAllocations[id].extraAttributeMask,
            .nodeCount = modelAllocations[id].nodes.count,
            .meshletGroupCount = modelAllocations[id].gpu[std::to_underlying(AssetBuffer::MeshletGroups)].count,
            .firstPrimitive = modelAllocations[id].primitives.first,
            .emissiveTriangleCount = modelAllocations[id].emissiveTriangleCount,
            .padModel = 0,
        };
        const std::array<std::pair<vk::DeviceAddress, uint32_t>, 6> streams{{
            {model.normals, GpuModelAttribute::Normals},
            {model.tangents, GpuModelAttribute::Tangents},
            {model.uv0, GpuModelAttribute::Uv0},
            {model.uv1, GpuModelAttribute::Uv1},
            {model.colors, GpuModelAttribute::Colors},
            {model.indices, GpuModelAttribute::Indices},
        }};
        for (const auto& [address, bit] : streams) {
            if (address != 0) {
                model.attributeMask |= bit;
            }
        }
        rows[id] = model;
    }
    logInfo(std::format("model table: {} / {} rows bda=0x{:x}", modelCount, modelTableCapacity,
                        static_cast<uint64_t>(modelTable.address)),
            "AssetBuffers");
}

void AssetBuffers::destroyAssetBuffer(AssetBuffer id)
{
    GpuBuffer& target = assetBuffers[std::to_underlying(id)];
    if (!target.isValid()) {
        return;
    }
    const AssetBufferInfo& info = kAssetBufferInfo[std::to_underlying(id)];
    logInfo(std::format("destroy {} (used {} / cap {} bda=0x{:x})", info.tracyName, formatBytes(target.usedBytes),
                        formatBytes(target.capacityBytes), static_cast<uint64_t>(target.address)),
            "AssetBuffers");
    destroyGpuBuffer(allocator.allocator, target, info.tracyName);
}

void AssetBuffers::retireAssetBuffer(AssetBuffer id, uint64_t retireTimelineOverride)
{
    GpuBuffer& target = assetBuffers[std::to_underlying(id)];
    if (!target.isValid()) {
        return;
    }
    const AssetBufferInfo& info = kAssetBufferInfo[std::to_underlying(id)];
    logDebug(std::format("retire {} (used {} / cap {} bda=0x{:x})", info.tracyName, formatBytes(target.usedBytes),
                         formatBytes(target.capacityBytes), static_cast<uint64_t>(target.address)),
             "AssetBuffers");
    if (retireTimelineOverride > 0u) {
        retireQueue.retireAfter(retireTimelineOverride, std::exchange(target, GpuBuffer{}), info.tracyName);
    } else {
        retireQueue.retire(std::exchange(target, GpuBuffer{}), info.tracyName);
    }
}

uint32_t AssetBuffers::uploadedCount(AssetBuffer id) const noexcept
{
    return static_cast<uint32_t>(asset(id).usedBytes / kAssetBufferInfo[std::to_underlying(id)].stride);
}

vk::DeviceAddress AssetBuffers::modelAssetAddress(AssetBuffer id, ModelId modelId) const noexcept
{
    const vk::DeviceSize stride = kAssetBufferInfo[std::to_underlying(id)].stride;
    return asset(id).address + modelAllocations[modelId].gpu[std::to_underlying(id)].first * stride;
}

vk::DeviceSize AssetBuffers::modelGpuBytes(ModelId modelId) const noexcept
{
    vk::DeviceSize bytes = 0;
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        bytes += modelAllocations[modelId].gpu[i].count * kAssetBufferInfo[i].stride;
    }
    bytes += modelAllocations[modelId].ommData.totalGpuBytes();
    bytes += modelAllocations[modelId].megaGeometry.totalGpuBytes();
    return bytes;
}

std::optional<ModelId> AssetBuffers::findModel(std::string_view key) const
{
    const auto it = std::ranges::find(modelAllocations, key, &ModelAllocation::key);
    if (it == modelAllocations.end()) {
        return std::nullopt;
    }
    return static_cast<ModelId>(it - modelAllocations.begin());
}

std::pair<vk::DeviceSize, vk::DeviceSize> AssetBuffers::assetTotals() const noexcept
{
    vk::DeviceSize usedBytes = 0;
    vk::DeviceSize capacityBytes = 0;
    for (const GpuBuffer& buffer : assetBuffers) {
        usedBytes += buffer.usedBytes;
        capacityBytes += buffer.capacityBytes;
    }
    return {usedBytes, capacityBytes};
}

GpuBuffer AssetBuffers::createAssetBuffer(AssetBuffer id, vk::DeviceSize capacity) const
{
    const AssetBufferInfo& info = kAssetBufferInfo[std::to_underlying(id)];
    vk::BufferUsageFlags2 extraUsage{};
    if (id == AssetBuffer::MeshletTriangles || id == AssetBuffer::Positions) {
        extraUsage |= vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR;
    }
    return createGpuBuffer(capacity, info.memoryMode, allocator.allocator, device, queueFamilyIndices, info.debugName,
                           nullptr, extraUsage);
}

void AssetBuffers::installAssetBuffer(AssetBuffer id, GpuBuffer&& next, vk::DeviceSize usedBytes,
                                      uint64_t retireTimelineOverride)
{
    retireAssetBuffer(id, retireTimelineOverride);

    GpuBuffer& dst = assetBuffers[std::to_underlying(id)];
    const AssetBufferInfo& info = kAssetBufferInfo[std::to_underlying(id)];
    // clear moved-from VMA handle so caller cleanup loops see memory == nullptr
    dst = std::exchange(next, GpuBuffer{});
    dst.usedBytes = usedBytes;
    tracyResourceAlloc(static_cast<VkBuffer>(*dst.buffer), static_cast<size_t>(dst.capacityBytes), info.tracyName);
}

void AssetBuffers::uploadAssetBuffers(std::span<const AssetUpload> uploads)
{
    ZoneScopedN("AssetBuffers::uploadAssetBuffers");
    std::array<vk::DeviceSize, kAssetBufferCount> maxWriteEnd{};
    std::array<bool, kAssetBufferCount> fullyOverwritten{};
    vk::DeviceSize totalUploadBytes = 0;
    for (const AssetUpload& upload : uploads) {
        if (!upload.bytes.empty()) {
            const size_t idx = std::to_underlying(upload.id);
            const vk::DeviceSize writeEnd = upload.dstOffset + upload.bytes.size_bytes();
            maxWriteEnd[idx] = std::max(maxWriteEnd[idx], writeEnd);
            totalUploadBytes += upload.bytes.size_bytes();
            if (upload.dstOffset == 0 && writeEnd >= assetBuffers[idx].usedBytes) {
                fullyOverwritten[idx] = true;
            }
        }
    }
    if (totalUploadBytes == 0) {
        return;
    }
    ZoneValue(static_cast<uint64_t>(totalUploadBytes));

    struct Grown
    {
        AssetBuffer id;
        GpuBuffer buffer;
        vk::DeviceSize usedBytes = 0;
        bool copyPriorData = false;
    };
    std::vector<Grown> grown;
    std::array<GpuBuffer*, kAssetBufferCount> targetBuffers{};
    std::array<vk::DeviceSize, kAssetBufferCount> pendingInPlaceUsed{};
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        targetBuffers[i] = &assetBuffers[i];
        pendingInPlaceUsed[i] = assetBuffers[i].usedBytes;
    }

    // reserve upfront so targetBuffers pointers into grown stay valid across emplace_back
    grown.reserve(kAssetBufferCount);
    StagingBuffer staging;
    const FrameSync::OneTimeCommands oneTime = frameSync.oneTimeCommands();
    vk::raii::CommandBuffer& cmd = oneTime.cmd;
    bool isRecording = false;
    // staging declared before cleanup so cmd.reset() runs before ~StagingBuffer() on throw
    const ScopeExit cleanup(
        [&]
        {
            if (isRecording) {
                try {
                    cmd.reset();
                } catch (const vk::SystemError& error) {
                    logError(std::format("upload command buffer reset failed: {}", error.what()), "AssetBuffers");
                }
            }
            for (Grown& next : grown) {
                destroyGpuBuffer(allocator.allocator, next.buffer);
            }
        });

    bool needsPriorCopy = false;
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        const auto id = static_cast<AssetBuffer>(i);
        const GpuBuffer& dst = assetBuffers[i];
        const vk::DeviceSize neededEnd = maxWriteEnd[i];
        if (neededEnd == 0 || (dst.isValid() && neededEnd <= dst.capacityBytes)) {
            continue;
        }
        const vk::DeviceSize newUsed = std::max(dst.usedBytes, neededEnd);
        const vk::DeviceSize newCapacity = nextCapacity(dst.capacityBytes, newUsed);
        const std::string_view debugName = kAssetBufferInfo[i].debugName;
        logInfo(std::format("{} {}: used {} -> {} (cap {} -> {})", dst.usedBytes == 0 ? "create" : "grow", debugName,
                            formatBytes(dst.usedBytes), formatBytes(newUsed), formatBytes(dst.capacityBytes),
                            formatBytes(newCapacity)),
                "AssetBuffers");
        const bool copyPrior = dst.isValid() && dst.usedBytes > 0 && !fullyOverwritten[i];
        Grown& next = grown.emplace_back(Grown{
            .id = id, .buffer = createAssetBuffer(id, newCapacity), .usedBytes = newUsed, .copyPriorData = copyPrior});
        needsPriorCopy = needsPriorCopy || copyPrior;
        targetBuffers[i] = &next.buffer;
    }

    std::vector<BufferCopyWrite> stagedWrites;
    stagedWrites.reserve(uploads.size());
    for (const AssetUpload& upload : uploads) {
        const size_t idx = std::to_underlying(upload.id);
        const GpuBuffer& dst = assetBuffers[idx];
        const std::string_view debugName = kAssetBufferInfo[idx].debugName;
        const vk::DeviceSize srcBytes = upload.bytes.size_bytes();
        if (srcBytes == 0) {
            logInfo(std::format("skip {}: empty scratch (used {} / cap {})", debugName, formatBytes(dst.usedBytes),
                                formatBytes(dst.capacityBytes)),
                    "AssetBuffers");
            continue;
        }
        const bool isInPlace = targetBuffers[idx] == &assetBuffers[idx];
        if (isInPlace) {
            pendingInPlaceUsed[idx] = std::max(pendingInPlaceUsed[idx], upload.dstOffset + srcBytes);
            logInfo(std::format("in place{} {}: {} at {} -> used {} (cap {})",
                                targetBuffers[idx]->isDirectWritable() ? " (rebar)" : "", debugName,
                                formatBytes(srcBytes), formatBytes(upload.dstOffset),
                                formatBytes(pendingInPlaceUsed[idx]), formatBytes(dst.capacityBytes)),
                    "AssetBuffers");
        }
        if (!targetBuffers[idx]->isDirectWritable()) {
            stagedWrites.push_back(BufferCopyWrite{
                .dstBuffer = *targetBuffers[idx]->buffer,
                .dstOffset = upload.dstOffset,
                .bytes = upload.bytes,
            });
        }
    }

    // ReBAR-only in-place or full-overwrite writes skip GPU command recording and submission entirely
    if (needsPriorCopy || !stagedWrites.empty()) {
        cmd.begin(vk::CommandBufferBeginInfo{.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        isRecording = true;
        for (const Grown& next : grown) {
            if (next.copyPriorData) {
                const GpuBuffer& oldBuf = assetBuffers[std::to_underlying(next.id)];
                recordCopyBuffer(cmd, *oldBuf.buffer, *next.buffer.buffer, oldBuf.usedBytes);
            }
        }
        if (needsPriorCopy && !stagedWrites.empty()) {
            recordCopyToCopyBarrier(cmd);
        }
        if (!stagedWrites.empty()) {
            staging =
                recordStagedCopies(device, allocator.allocator, queueFamilyIndices, cmd, stagedWrites, "AssetStaging");
        }
        submitAndWait(cmd, oneTime.queue);
        isRecording = false;
    }

    // Direct ReBAR writes run after any GPU growth copy has drained, so old->new VRAM copies cannot race CPU writes
    for (const AssetUpload& upload : uploads) {
        if (upload.bytes.empty()) {
            continue;
        }
        const size_t idx = std::to_underlying(upload.id);
        if (targetBuffers[idx]->isDirectWritable()) {
            writeGpuBufferDirect(*targetBuffers[idx], upload.dstOffset, upload.bytes);
        }
    }

    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        if (targetBuffers[i] == &assetBuffers[i] && assetBuffers[i].isValid()) {
            assetBuffers[i].usedBytes = pendingInPlaceUsed[i];
        }
    }
    for (Grown& next : grown) {
        installAssetBuffer(next.id, std::move(next.buffer), next.usedBytes);
    }

    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        if (maxWriteEnd[i] == 0) {
            continue;
        }
        const GpuBuffer& dst = assetBuffers[i];
        const std::string message =
            std::format("{} ready used {} / cap {} bda=0x{:x}", kAssetBufferInfo[i].debugName,
                        formatBytes(dst.usedBytes), formatBytes(dst.capacityBytes), static_cast<uint64_t>(dst.address));
        logInfo(message, "AssetBuffers");
        TracyMessage(message.c_str(), message.size());
    }
}

std::span<const std::byte> AssetBuffers::scratchBytes(AssetBuffer id, const PackedScratch& packed) const
{
    // absent optional streams are zero-filled in scratch; skipping them leaves the slice empty and the bit clear
    const auto optionalStream = [this](const auto& column, uint32_t attribute)
    {
        return (geometryStore.presentStreams & attribute) != 0 ? std::as_bytes(std::span(column))
                                                               : std::span<const std::byte>{};
    };
    switch (id) {
    case AssetBuffer::Positions:
        return std::as_bytes(std::span(geometryStore.positions));
    case AssetBuffer::Meshlets:
        return std::as_bytes(std::span(geometryStore.meshlets));
    case AssetBuffer::MeshletVertices:
        return std::as_bytes(std::span(geometryStore.meshletVertices));
    case AssetBuffer::MeshletTriangles:
        return std::as_bytes(std::span(geometryStore.meshletTriangles));
    case AssetBuffer::MeshletBounds:
        return std::as_bytes(std::span(geometryStore.meshletBounds));
    case AssetBuffer::MeshletGroups:
        return std::as_bytes(std::span(geometryStore.meshletGroups));
    case AssetBuffer::Normals:
        return optionalStream(packed.normals, GpuModelAttribute::Normals);
    case AssetBuffer::Tangents:
        return optionalStream(packed.tangents, GpuModelAttribute::Tangents);
    case AssetBuffer::Uv0:
        return optionalStream(packed.uv0, GpuModelAttribute::Uv0);
    case AssetBuffer::Uv1:
        return optionalStream(packed.uv1, GpuModelAttribute::Uv1);
    case AssetBuffer::Colors:
        return optionalStream(packed.colors, GpuModelAttribute::Colors);
    case AssetBuffer::Indices:
        return std::as_bytes(std::span(geometryStore.indices));
    // not model-sliced: appendMaterialUploads and uploadLights write them
    case AssetBuffer::Materials:
    case AssetBuffer::PbrExt:
    case AssetBuffer::Lights:
        return {};
    case AssetBuffer::Primitives:
        return std::as_bytes(std::span(packed.primitives));
    case AssetBuffer::Nodes:
        return std::as_bytes(std::span(packed.nodes));
    case AssetBuffer::EmissiveTriangles:
        return std::as_bytes(std::span(packed.emissiveTriangles));
    case AssetBuffer::Count:
        break;
    }
    return {};
}

void AssetBuffers::remapScratchOffsets()
{
    ZoneScopedN("AssetBuffers::remapScratchOffsets");
    // GPU data stays model-relative (see ModelAllocation); only the CPU catalog becomes absolute
    GeometryStore& geometry = geometryStore;
    const uint32_t vertexBase = uploadedCount(AssetBuffer::Positions);
    const uint32_t meshletBase = uploadedCount(AssetBuffer::Meshlets);
    const uint32_t groupBase = uploadedCount(AssetBuffer::MeshletGroups);
    const uint32_t indexBase = uploadedCount(AssetBuffer::Indices);
    const uint32_t newPrimitives =
        static_cast<uint32_t>(geometry.primitiveDraws.size()) - geometry.flushedPrimitiveCount;
    logInfo(std::format("remap scratch: +{} prims onto gpu verts={} meshlets={} groups={} indices={}", newPrimitives,
                        vertexBase, meshletBase, groupBase, indexBase),
            "AssetBuffers");
    for (uint32_t p = geometry.flushedPrimitiveCount; p < geometry.primitiveDraws.size(); ++p) {
        PrimitiveDraw& draw = geometry.primitiveDraws[p];
        draw.firstVertex += vertexBase;
        draw.firstIndex += indexBase;
        draw.meshlets.firstMeshlet += meshletBase;
        draw.firstGroup += groupBase;
    }
    for (EntityId id = 0; id < objectStorage.size(); ++id) {
        if (objectStorage.firstPrimitives[id] >= geometry.flushedPrimitiveCount) {
            objectStorage.meshletDraws[id].firstMeshlet += meshletBase;
        }
    }
}

std::vector<GpuPrimitive> AssetBuffers::packScratchPrimitives() const
{
    ZoneScopedN("AssetBuffers::packScratchPrimitives");
    std::vector<GpuPrimitive> packed;
    packed.reserve(geometryStore.primitiveDraws.size() - geometryStore.flushedPrimitiveCount);
    for (uint32_t p = geometryStore.flushedPrimitiveCount; p < geometryStore.primitiveDraws.size(); ++p) {
        const PrimitiveDraw& draw = geometryStore.primitiveDraws[p];
        const bool isDefaultMaterial =
            draw.materialId == kNoneIndex || draw.materialId == materialStore.defaultMaterialId();
        packed.push_back(GpuPrimitive{
            .firstMeshlet = draw.meshlets.firstMeshlet,
            .meshletCount = draw.meshlets.meshletCount,
            .firstGroup = draw.firstGroup,
            .groupCount = draw.groupCount,
            // material rows are shared, so the id is absolute
            .materialId = isDefaultMaterial ? kNoneIndex : draw.materialId,
            .firstVertex = draw.firstVertex,
            .vertexCount = draw.vertexCount,
            .firstIndex = draw.firstIndex,
            .indexCount = draw.indexCount,
        });
    }
    return packed;
}

std::vector<GpuNode> AssetBuffers::packScratchNodes() const
{
    std::vector<GpuNode> packed;
    packed.reserve(geometryStore.nodeDraws.size() - geometryStore.flushedNodeCount);
    for (uint32_t n = geometryStore.flushedNodeCount; n < geometryStore.nodeDraws.size(); ++n) {
        const NodeDraw& node = geometryStore.nodeDraws[n];
        packed.push_back(GpuNode{
            .localToModel = affineRows(node.localToModel),
            .boundingSphere = node.boundingSphere,
            // catalog rows past the watermark are this model's
            .firstPrimitive = node.firstPrimitive - geometryStore.flushedPrimitiveCount,
            .primitiveCount = node.primitiveCount,
            .flags = node.flags,
            .pad0 = 0,
        });
    }
    return packed;
}

std::vector<GpuLight> AssetBuffers::packScratchLights() const
{
    ZoneScopedN("AssetBuffers::packScratchLights");
    std::vector<GpuLight> packed;
    packed.reserve(lightStore.instances.size());
    logInfo(std::format("pack lights: {} defs {} instances (gpu already {})", lightStore.defs.size(),
                        lightStore.instances.size(), lightStore.uploadedCount()),
            "AssetBuffers");
    for (const LightInstance& instance : lightStore.instances) {
        GpuLight light{};
        light.position = instance.position;
        light.direction = instance.direction;
        if (instance.defIndex < lightStore.defs.size()) {
            const LightDef& def = lightStore.defs[instance.defIndex];
            light.range = def.range;
            light.intensity = def.intensity;
            light.color = def.color;
            light.type = def.type;
            light.innerCone = def.innerCone;
            light.outerCone = def.outerCone;
        }
        packed.push_back(light);
    }
    return packed;
}

void AssetBuffers::flushGpuAssets()
{
    ZoneScopedN("AssetBuffers::flushGpuAssets");
    logInfo("flushGpuAssets() started", "AssetBuffers");
    logInfo(std::format("cpu scratch: verts={} meshlets={} groups={} meshletVerts={} triCorners={} indices={} "
                        "normals={} tangents={} uv1={} new materials={} lights={}/{} prims={} (flushed {})",
                        geometryStore.positions.size(), geometryStore.meshlets.size(),
                        geometryStore.meshletGroups.size(), geometryStore.meshletVertices.size(),
                        geometryStore.meshletTriangles.size(), geometryStore.indices.size(),
                        geometryStore.normals.size(), geometryStore.tangents.size(), geometryStore.uv1.size(),
                        materialStore.dirtyRows.size(), lightStore.defs.size(), lightStore.instances.size(),
                        geometryStore.primitiveDraws.size(), geometryStore.flushedPrimitiveCount),
            "AssetBuffers");

    // one model per flush keeps every slice contiguous and its GPU data model-relative
    const auto pendingEntities = std::ranges::count(objectStorage.modelIds, kInvalidModelId);
    if (pendingEntities > 1) {
        throw std::logic_error(std::format("flushGpuAssets: {} models pending, expected at most 1", pendingEntities));
    }
    if (pendingEntities == 0) {
        discardScratch();
        return;
    }
    const EntityId entity = objectStorage.size() - 1;
    if (objectStorage.modelIds[entity] != kInvalidModelId) {
        throw std::logic_error("flushGpuAssets: the pending entity must be the newest");
    }

    const auto modelId = static_cast<ModelId>(modelAllocations.size());
    ModelAllocation allocation{
        .gpu = {},
        .primitives = {geometryStore.flushedPrimitiveCount,
                       static_cast<uint32_t>(geometryStore.primitiveDraws.size()) -
                           geometryStore.flushedPrimitiveCount},
        .auxBlobs = {geometryStore.flushedAuxBlobCount,
                     static_cast<uint32_t>(geometryStore.auxBlobs.size()) - geometryStore.flushedAuxBlobCount},
        .nodes = {geometryStore.flushedNodeCount,
                  static_cast<uint32_t>(geometryStore.nodeDraws.size()) - geometryStore.flushedNodeCount},
        .key = objectStorage.names[entity],
        .meshletDraw = {},
        .localBounds = glm::vec4{0.0f},
        .lights = packScratchLights(),
        .emissivePrimRanges = {},
        .emissiveTriangleCount = 0,
        .materialRefs = {},
        .textureRefs = std::move(geometryStore.textureRefs),
        .extraAttributeMask = 0,
        .refCount = 0,
        .ommData = {},
        .megaGeometry = {},
    };

    allocation.localBounds = geometryStore.nodeBoundingSphere(allocation.nodes.first, allocation.nodes.count);
    bool uv0Float32 = false;
    bool uv1Float32 = false;
    PackedScratch packed{
        .normals = (geometryStore.presentStreams & GpuModelAttribute::Normals) != 0
            ? geometryStore.packQuantizedNormals()
            : std::vector<uint32_t>{},
        .tangents = (geometryStore.presentStreams & GpuModelAttribute::Tangents) != 0
            ? geometryStore.packQuantizedTangents()
            : std::vector<uint32_t>{},
        .uv0 = (geometryStore.presentStreams & GpuModelAttribute::Uv0) != 0
            ? GeometryStore::packQuantizedUv(geometryStore.uv0, uv0Float32)
            : std::vector<uint32_t>{},
        .uv1 = (geometryStore.presentStreams & GpuModelAttribute::Uv1) != 0
            ? GeometryStore::packQuantizedUv(geometryStore.uv1, uv1Float32)
            : std::vector<uint32_t>{},
        .colors = (geometryStore.presentStreams & GpuModelAttribute::Colors) != 0 ? geometryStore.packQuantizedColors()
                                                                                  : std::vector<uint32_t>{},
        .primitives = packScratchPrimitives(),
        .nodes = packScratchNodes(),
        .emissiveTriangles = {},
        .materialBatch = {},
    };
    if (uv0Float32) {
        allocation.extraAttributeMask |= GpuModelAttribute::Uv0Float32;
    }
    if (uv1Float32) {
        allocation.extraAttributeMask |= GpuModelAttribute::Uv1Float32;
    }

    // Extract emissive triangles per local primitive so light_world only iterates emitting geometry
    const uint32_t defaultMatId = materialStore.defaultMaterialId();
    allocation.emissivePrimRanges.assign(packed.primitives.size(), ElementRange{});
    for (size_t p = 0; p < packed.primitives.size(); ++p) {
        const GpuPrimitive& prim = packed.primitives[p];
        const uint32_t matRow =
            (prim.materialId == kNoneIndex || prim.materialId >= materialStore.size()) ? defaultMatId : prim.materialId;
        const MaterialStore::MaterialInfo& matInfo = materialStore.infos[matRow];
        const bool isUnlit = (matInfo.material.flags & GpuMaterialFlag::Unlit) != 0u;
        const float strength = std::max(matInfo.extension.emissiveStrength, 0.0f);
        const glm::vec3 effEmissive = matInfo.material.emissiveFactor * strength;
        if (isUnlit || !(effEmissive.x > 0.0f || effEmissive.y > 0.0f || effEmissive.z > 0.0f)) {
            continue;
        }

        const uint32_t firstTri = static_cast<uint32_t>(packed.emissiveTriangles.size());
        for (uint32_t m = 0; m < prim.meshletCount; ++m) {
            const uint32_t meshletIdx = prim.firstMeshlet + m;
            if (meshletIdx >= geometryStore.meshlets.size()) {
                break;
            }
            const GpuMeshletDesc& ml = geometryStore.meshlets[meshletIdx];
            for (uint32_t t = 0; t < ml.triangleCount; ++t) {
                const uint32_t triBase = ml.triangleOffset + t * 3u;
                if (triBase + 2u >= geometryStore.meshletTriangles.size()) {
                    break;
                }
                const uint32_t c0 = geometryStore.meshletTriangles[triBase + 0u];
                const uint32_t c1 = geometryStore.meshletTriangles[triBase + 1u];
                const uint32_t c2 = geometryStore.meshletTriangles[triBase + 2u];
                const uint32_t v0 = geometryStore.meshletVertices[ml.vertexOffset + c0];
                const uint32_t v1 = geometryStore.meshletVertices[ml.vertexOffset + c1];
                const uint32_t v2 = geometryStore.meshletVertices[ml.vertexOffset + c2];
                if (v0 >= geometryStore.positions.size() || v1 >= geometryStore.positions.size() ||
                    v2 >= geometryStore.positions.size()) {
                    continue;
                }
                const glm::vec3 e1 = geometryStore.positions[v1] - geometryStore.positions[v0];
                const glm::vec3 e2 = geometryStore.positions[v2] - geometryStore.positions[v0];
                if (glm::length(glm::cross(e1, e2)) <= 1e-12f) {
                    continue;
                }
                packed.emissiveTriangles.push_back(GpuEmissiveTriangle{
                    .v0 = v0,
                    .v1 = v1,
                    .v2 = v2,
                    .materialId = matRow,
                });
            }
        }
        const uint32_t triCount = static_cast<uint32_t>(packed.emissiveTriangles.size()) - firstTri;
        if (triCount > 0u) {
            allocation.emissivePrimRanges[p] = ElementRange{.first = firstTri, .count = triCount};
        }
    }
    allocation.emissiveTriangleCount = static_cast<uint32_t>(packed.emissiveTriangles.size());
    if (allocation.emissiveTriangleCount > 0u) {
        logInfo(std::format("extracted {} emissive triangles across {} primitives", allocation.emissiveTriangleCount,
                            packed.primitives.size()),
                "AssetBuffers");
    }

    // Snapshot model-relative catalog draws before remapScratchOffsets() rebases them to GPU-absolute
    const bool captureCache = assetCache.isEnabled();
    std::vector<PrimitiveDraw> cachePrimitiveDraws;
    std::vector<NodeDraw> cacheNodeDraws;
    MeshletDraw cacheUnionDraw{};
    if (captureCache) {
        cachePrimitiveDraws.assign(geometryStore.primitiveDraws.begin() + geometryStore.flushedPrimitiveCount,
                                   geometryStore.primitiveDraws.end());
        cacheNodeDraws.assign(geometryStore.nodeDraws.begin() + geometryStore.flushedNodeCount,
                              geometryStore.nodeDraws.end());
        for (NodeDraw& node : cacheNodeDraws) {
            node.firstPrimitive -= geometryStore.flushedPrimitiveCount;
        }
        cacheUnionDraw = objectStorage.meshletDraws[entity];
    }

    remapScratchOffsets();

    // Tag each meshlet's bounds with DoubleSided / AlphaTested bits so GPU culling partitions bins with zero
    // indirection
    for (GpuMeshletBounds& bounds : geometryStore.meshletBounds) {
        const uint32_t primLocal = bounds.primitiveLocalIndex & GpuMeshletBoundFlag::PrimIndexMask;
        if (primLocal < packed.primitives.size()) {
            const uint32_t matId = packed.primitives[primLocal].materialId;
            const uint32_t matRow = (matId == kNoneIndex || matId >= materialStore.size()) ? defaultMatId : matId;
            const uint32_t matFlags = materialStore.infos[matRow].material.flags;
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

    logInfo(std::format("material cache: rows={} live={} new={} hits={} misses={}", materialStore.size(),
                        materialStore.liveCount(), materialStore.dirtyRows.size(), materialStore.cacheHits,
                        materialStore.cacheMisses),
            "AssetBuffers");

    std::array<uint32_t, kAssetBufferCount> firsts{};
    std::vector<AssetUpload> uploads;
    uploads.reserve(kAssetBufferCount);
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        const auto id = static_cast<AssetBuffer>(i);
        if (!isModelSliced(id) || id == AssetBuffer::Primitives) {
            continue;
        }
        firsts[i] = uploadedCount(id);
        uploads.push_back({.id = id, .bytes = scratchBytes(id, packed), .dstOffset = asset(id).usedBytes});
    }
    appendMaterialUploads(packed, uploads);
    uploadAssetBuffers(uploads);
    materialStore.dirtyRows.clear();

    // Bake & build opacity micromaps for alpha-tested primitives before CLAS build consumes them
    const std::string modelLabel = std::filesystem::path(allocation.key).filename().string();
    const OmmBakeConfig ommConfig = OmmBakeConfig::fromEnv();
    BakedModelOmm bakedOmm = bakeModelOmmCpu(deviceWrapper,
                                             ModelOmmInput{
                                                 .modelName = modelLabel,
                                                 .scratchUv0 = geometryStore.uv0,
                                                 .scratchUv1 = geometryStore.uv1,
                                                 .scratchMeshlets = geometryStore.meshlets,
                                                 .scratchMeshletVertices = geometryStore.meshletVertices,
                                                 .scratchMeshletTriangles = geometryStore.meshletTriangles,
                                                 .modelPrimitives = packed.primitives,
                                                 .materialStore = materialStore,
                                                 .alphaPlanes = geometryStore.alphaPlanes,
                                                 .samplerOmmParams = geometryStore.samplerOmmParams,
                                                 .config = ommConfig,
                                             });
    allocation.ommData = buildModelOmmFromBaked(deviceWrapper, allocator, frameSync, modelLabel,
                                                static_cast<uint32_t>(packed.primitives.size()), bakedOmm);

    // Enqueue async background BC7/BC5 + GDeflate .ecache write using finalized quantized streams & baked OMMs
    if (captureCache) {
        AssetCacheWriteJob cacheJob{};
        cacheJob.sourcePath = allocation.key;
        cacheJob.ommConfigHash = ommConfig.configHash();
        cacheJob.presentStreams = geometryStore.presentStreams;
        cacheJob.extraAttributeMask = allocation.extraAttributeMask;
        cacheJob.localBounds = allocation.localBounds;
        cacheJob.unionMeshletDraw = cacheUnionDraw;
        cacheJob.nodeDraws = std::move(cacheNodeDraws);
        cacheJob.lights = allocation.lights;
        cacheJob.emissivePrimRanges.reserve(allocation.emissivePrimRanges.size());
        for (const ElementRange& r : allocation.emissivePrimRanges) {
            cacheJob.emissivePrimRanges.push_back(CachedRange{.first = r.first, .count = r.count});
        }

        // Remap runtime texture/sampler/material indices into self-contained model-local indices
        std::unordered_map<uint32_t, uint32_t> texHeapToLocal;
        std::unordered_map<uint32_t, uint32_t> sampHeapToLocal;
        std::unordered_map<uint32_t, uint32_t> matRowToLocal;
        bool allTexturesCapturable = true;

        const auto mapTexToLocal = [&](uint32_t heapIdx) -> uint32_t
        {
            if (heapIdx == kNoneIndex || heapIdx == textureManager.getDefaultTextureIndex()) {
                return kNoneIndex;
            }
            if (const auto it = texHeapToLocal.find(heapIdx); it != texHeapToLocal.end()) {
                return it->second;
            }
            const auto srcIt = geometryStore.cacheTextureSources.find(heapIdx);
            if (srcIt == geometryStore.cacheTextureSources.end()) {
                allTexturesCapturable = false;
                return kNoneIndex;
            }
            const auto localIdx = static_cast<uint32_t>(cacheJob.textureSources.size());
            cacheJob.textureSources.push_back(srcIt->second);
            texHeapToLocal.emplace(heapIdx, localIdx);
            return localIdx;
        };

        const auto mapSampToLocal = [&](uint32_t heapIdx) -> uint32_t
        {
            if (heapIdx == kNoneIndex) {
                return kNoneIndex;
            }
            if (const auto it = sampHeapToLocal.find(heapIdx); it != sampHeapToLocal.end()) {
                return it->second;
            }
            const auto localIdx = static_cast<uint32_t>(cacheJob.samplers.size());
            cacheJob.samplers.push_back(textureManager.samplerParams(heapIdx).value_or(SamplerOmmParams{}));
            sampHeapToLocal.emplace(heapIdx, localIdx);
            return localIdx;
        };

        const auto mapMatToLocal = [&](uint32_t matRow) -> uint32_t
        {
            if (matRow == kNoneIndex || matRow == defaultMatId || matRow >= materialStore.size()) {
                return kNoneIndex;
            }
            if (const auto it = matRowToLocal.find(matRow); it != matRowToLocal.end()) {
                return it->second;
            }
            const auto localIdx = static_cast<uint32_t>(cacheJob.materials.size());
            const MaterialStore::MaterialInfo& info = materialStore.infos[matRow];
            CachedMaterialRecord rec{
                .name = info.name,
                .material = info.material,
                .extension = info.extension,
            };
            remapMaterialSlots(rec.material, rec.extension, mapTexToLocal, mapSampToLocal);
            cacheJob.materials.push_back(std::move(rec));
            matRowToLocal.emplace(matRow, localIdx);
            return localIdx;
        };

        cacheJob.primitiveDraws = std::move(cachePrimitiveDraws);
        for (PrimitiveDraw& draw : cacheJob.primitiveDraws) {
            draw.materialId = mapMatToLocal(draw.materialId);
        }

        std::vector<GpuPrimitive> localPrims = packed.primitives;
        for (GpuPrimitive& prim : localPrims) {
            prim.materialId = mapMatToLocal(prim.materialId);
            prim.blasFlags = 0u;
            prim.blasDeviceAddress = 0u;
        }
        std::vector<GpuEmissiveTriangle> localEmissive = packed.emissiveTriangles;
        for (GpuEmissiveTriangle& tri : localEmissive) {
            tri.materialId = mapMatToLocal(tri.materialId);
        }

        if (allTexturesCapturable) {
            const auto copyStream = [&](AssetBuffer id, std::span<const std::byte> bytes)
            {
                if (!bytes.empty()) {
                    cacheJob.geometryStreams[std::to_underlying(id)].assign(bytes.begin(), bytes.end());
                }
            };
            for (size_t i = 0; i < kAssetBufferCount; ++i) {
                const auto id = static_cast<AssetBuffer>(i);
                if (!isModelSliced(id) || id == AssetBuffer::Primitives || id == AssetBuffer::EmissiveTriangles) {
                    continue;
                }
                copyStream(id, scratchBytes(id, packed));
            }
            copyStream(AssetBuffer::Primitives, std::as_bytes(std::span(localPrims)));
            copyStream(AssetBuffer::EmissiveTriangles, std::as_bytes(std::span(localEmissive)));
            cacheJob.bakedOmm = std::move(bakedOmm);
            assetCache.enqueueWrite(std::move(cacheJob));
        }
    }

    // Build static compacted CLAS + per-primitive cluster BLAS reading uploaded MeshletTriangles + scratch positions
    const vk::DeviceAddress meshletTriBase =
        asset(AssetBuffer::MeshletTriangles).address + firsts[std::to_underlying(AssetBuffer::MeshletTriangles)];
    allocation.megaGeometry = buildModelMegaGeometry(deviceWrapper, allocator, frameSync,
                                                     ModelMegaGeometryInput{
                                                         .modelName = modelLabel,
                                                         .scratchPositions = geometryStore.positions,
                                                         .scratchMeshlets = geometryStore.meshlets,
                                                         .scratchMeshletVertices = geometryStore.meshletVertices,
                                                         .meshletTrianglesBaseAddress = meshletTriBase,
                                                         .modelPrimitives = packed.primitives,
                                                         .materialStore = &materialStore,
                                                         .ommData = &allocation.ommData,
                                                     });
    for (size_t p = 0; p < packed.primitives.size(); ++p) {
        packed.primitives[p].blasFlags = allocation.megaGeometry.primitiveBlasFlags[p];
        packed.primitives[p].blasDeviceAddress = allocation.megaGeometry.primitiveBlasAddresses[p];
    }

    // Upload Primitives slice with populated blasFlags & blasDeviceAddress
    firsts[std::to_underlying(AssetBuffer::Primitives)] = uploadedCount(AssetBuffer::Primitives);
    if (!packed.primitives.empty()) {
        const std::array primUploads{AssetUpload{
            .id = AssetBuffer::Primitives,
            .bytes = std::as_bytes(std::span(packed.primitives)),
            .dstOffset = asset(AssetBuffer::Primitives).usedBytes,
        }};
        uploadAssetBuffers(primUploads);
    }

    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        if (isModelSliced(static_cast<AssetBuffer>(i))) {
            allocation.gpu[i] = {firsts[i], uploadedCount(static_cast<AssetBuffer>(i)) - firsts[i]};
        }
    }
    // remapped to GPU-absolute above
    allocation.meshletDraw = objectStorage.meshletDraws[entity];
    allocation.materialRefs = materialStore.commitModel();
    modelAllocations.push_back(std::move(allocation));
    attachEntity(entity, modelId);
    uploadLights();

    geometryStore.clearScratch();
    lightStore.clearScratch();
    rebuildModelTable();
#if ENGINE_USE_MIMALLOC
    // load scratch (decoded images, geometry, file buffers) is freed by now; return those pages to the OS
    mi_collect(true);
#endif

    logInfo(std::format("gpu catalog: verts={} meshlets={} groups={} meshletVerts={} triCorners={} indices={} "
                        "materials={} lights={} prims={}",
                        uploadedCount(AssetBuffer::Positions), uploadedCount(AssetBuffer::Meshlets),
                        uploadedCount(AssetBuffer::MeshletGroups), uploadedCount(AssetBuffer::MeshletVertices),
                        uploadedCount(AssetBuffer::MeshletTriangles), uploadedCount(AssetBuffer::Indices),
                        materialStore.liveCount(), lightStore.uploadedCount(), geometryStore.primitiveDraws.size()),
            "AssetBuffers");
    const auto [gpuAssetBytes, gpuAssetCapacity] = assetTotals();
    logInfo(std::format("gpu ssbo total: used {} / cap {}", formatBytes(gpuAssetBytes), formatBytes(gpuAssetCapacity)),
            "AssetBuffers");
#ifdef TRACY_ENABLE
    const std::string tracyMsg =
        std::format("flush gpu assets total={} verts={} meshlets={} materials={} lights={}", formatBytes(gpuAssetBytes),
                    uploadedCount(AssetBuffer::Positions), uploadedCount(AssetBuffer::Meshlets),
                    materialStore.liveCount(), lightStore.uploadedCount());
    TracyMessage(tracyMsg.c_str(), tracyMsg.size());
#endif
    tracyPlotResources();
}

void AssetBuffers::discardScratch()
{
    logInfo("flushGpuAssets: no new model, discarding load scratch", "AssetBuffers");
    geometryStore.discardScratch();
    lightStore.clearScratch();
    materialStore.discardModel();
#if ENGINE_USE_MIMALLOC
    mi_collect(true);
#endif
}

std::optional<EntityId> AssetBuffers::commitCachedModel(CachedModelData&& cached, glm::vec3 position)
{
    ZoneScopedN("AssetBuffers::commitCachedModel");
    materialStore.beginModel();

    std::vector<uint32_t> uploadedTexHeaps;
    uploadedTexHeaps.reserve(cached.textures.size());
    bool texturesCommitted = false;
    const ScopeExit rollback(
        [&]
        {
            if (!texturesCommitted) {
                textureManager.releaseUnreferenced(uploadedTexHeaps);
                materialStore.discardModel();
            }
        });

    // 1. Upload pre-encoded BC7/BC5 mip chains via hostImageCopy (zero staging / mipgen blits) and recreate samplers
    std::vector<uint32_t> localTexToHeap(cached.textures.size(), kNoneIndex);
    for (size_t i = 0; i < cached.textures.size(); ++i) {
        const CachedTextureRecord& rec = cached.textures[i];
        const uint32_t heap = textureManager.loadTextureFromCompressedBc(
            rec.cacheKey, static_cast<vk::Format>(rec.texture.format), rec.texture.width, rec.texture.height,
            rec.texture.mips, rec.texture.data, rec.colorSpace);
        localTexToHeap[i] = heap;
        if (heap != kNoneIndex && heap != textureManager.getDefaultTextureIndex()) {
            uploadedTexHeaps.push_back(heap);
        }
    }

    std::vector<uint32_t> localSampToHeap(cached.samplers.size(), kNoneIndex);
    for (size_t i = 0; i < cached.samplers.size(); ++i) {
        const SamplerOmmParams& s = cached.samplers[i];
        localSampToHeap[i] = textureManager.getOrCreateSampler(s.minFilter, s.magFilter, s.wrapS, s.wrapT);
    }

    // 2. Remap cached materials into live MaterialStore rows
    const uint32_t defaultMatId = materialStore.defaultMaterialId();
    std::vector<uint32_t> localMatToRow(cached.materials.size(), defaultMatId);
    const auto mapTex = [&](uint32_t localIdx) -> uint32_t
    { return localIdx < localTexToHeap.size() ? localTexToHeap[localIdx] : kNoneIndex; };
    const auto mapSamp = [&](uint32_t localIdx) -> uint32_t
    { return localIdx < localSampToHeap.size() ? localSampToHeap[localIdx] : kNoneIndex; };
    for (size_t i = 0; i < cached.materials.size(); ++i) {
        GpuMaterial gpu = cached.materials[i].material;
        MaterialPbrExtension ext = cached.materials[i].extension;
        remapMaterialSlots(gpu, ext, mapTex, mapSamp);
        localMatToRow[i] = materialStore.add(gpu, ext, cached.materials[i].name);
    }

    const auto mapMatRow = [&](uint32_t localIdx) -> uint32_t
    { return localIdx < localMatToRow.size() ? localMatToRow[localIdx] : defaultMatId; };
    const auto mapPrimMatRow = [&](uint32_t localIdx) -> uint32_t
    {
        const uint32_t row = mapMatRow(localIdx);
        return (row == defaultMatId) ? kNoneIndex : row;
    };

    // 3. Reconstruct typed Primitives and EmissiveTriangles slices with live MaterialStore rows
    const auto& primStream = cached.geometryStreams[std::to_underlying(AssetBuffer::Primitives)];
    if ((primStream.size() % sizeof(GpuPrimitive)) != 0u) {
        throw std::runtime_error("commitCachedModel: corrupted Primitives stream size");
    }
    std::vector<GpuPrimitive> primitives(primStream.size() / sizeof(GpuPrimitive));
    if (!primitives.empty()) {
        std::memcpy(primitives.data(), primStream.data(), primStream.size());
        for (GpuPrimitive& prim : primitives) {
            prim.materialId = mapPrimMatRow(prim.materialId);
        }
    }

    const auto& emissiveStream = cached.geometryStreams[std::to_underlying(AssetBuffer::EmissiveTriangles)];
    if ((emissiveStream.size() % sizeof(GpuEmissiveTriangle)) != 0u) {
        throw std::runtime_error("commitCachedModel: corrupted EmissiveTriangles stream size");
    }
    std::vector<GpuEmissiveTriangle> emissiveTriangles(emissiveStream.size() / sizeof(GpuEmissiveTriangle));
    if (!emissiveTriangles.empty()) {
        std::memcpy(emissiveTriangles.data(), emissiveStream.data(), emissiveStream.size());
        for (GpuEmissiveTriangle& tri : emissiveTriangles) {
            tri.materialId = mapMatRow(tri.materialId);
        }
    }

    // 4. Upload all finalized quantized geometry streams + materials in one batch
    std::array<uint32_t, kAssetBufferCount> firsts{};
    std::vector<AssetUpload> uploads;
    uploads.reserve(kAssetBufferCount);
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        const auto id = static_cast<AssetBuffer>(i);
        if (!isModelSliced(id) || id == AssetBuffer::Primitives) {
            continue;
        }
        firsts[i] = uploadedCount(id);
        const std::span<const std::byte> bytes = (id == AssetBuffer::EmissiveTriangles)
            ? std::as_bytes(std::span(emissiveTriangles))
            : std::span<const std::byte>(cached.geometryStreams[i]);
        uploads.push_back({.id = id, .bytes = bytes, .dstOffset = asset(id).usedBytes});
    }
    PackedScratch packedMat{};
    appendMaterialUploads(packedMat, uploads);
    uploadAssetBuffers(uploads);
    materialStore.dirtyRows.clear();

    // 5. Build GPU OMMs directly from cached BakedModelOmm (zero CPU OMM baking!)
    const std::string modelLabel = std::filesystem::path(cached.sourceKey).filename().string();
    ModelOmmData ommData = buildModelOmmFromBaked(deviceWrapper, allocator, frameSync, modelLabel,
                                                  static_cast<uint32_t>(primitives.size()), cached.bakedOmm);

    // 6. Build static compacted CLAS + BLAS from decompressed Positions/Meshlets/MeshletVertices
    const auto& posBytes = cached.geometryStreams[std::to_underlying(AssetBuffer::Positions)];
    const auto& mlBytes = cached.geometryStreams[std::to_underlying(AssetBuffer::Meshlets)];
    const auto& mlvBytes = cached.geometryStreams[std::to_underlying(AssetBuffer::MeshletVertices)];
    const std::span<const glm::vec3> scratchPositions(reinterpret_cast<const glm::vec3*>(posBytes.data()),
                                                      posBytes.size() / sizeof(glm::vec3));
    const std::span<const GpuMeshletDesc> scratchMeshlets(reinterpret_cast<const GpuMeshletDesc*>(mlBytes.data()),
                                                          mlBytes.size() / sizeof(GpuMeshletDesc));
    const std::span<const uint32_t> scratchMeshletVertices(reinterpret_cast<const uint32_t*>(mlvBytes.data()),
                                                           mlvBytes.size() / sizeof(uint32_t));
    const vk::DeviceAddress meshletTriBase =
        asset(AssetBuffer::MeshletTriangles).address + firsts[std::to_underlying(AssetBuffer::MeshletTriangles)];
    ModelMegaGeometry megaGeometry = buildModelMegaGeometry(deviceWrapper, allocator, frameSync,
                                                            ModelMegaGeometryInput{
                                                                .modelName = modelLabel,
                                                                .scratchPositions = scratchPositions,
                                                                .scratchMeshlets = scratchMeshlets,
                                                                .scratchMeshletVertices = scratchMeshletVertices,
                                                                .meshletTrianglesBaseAddress = meshletTriBase,
                                                                .modelPrimitives = primitives,
                                                                .materialStore = &materialStore,
                                                                .ommData = &ommData,
                                                            });
    for (size_t p = 0; p < primitives.size(); ++p) {
        primitives[p].blasFlags = megaGeometry.primitiveBlasFlags[p];
        primitives[p].blasDeviceAddress = megaGeometry.primitiveBlasAddresses[p];
    }

    // 7. Upload Primitives slice with populated blasFlags & blasDeviceAddress
    firsts[std::to_underlying(AssetBuffer::Primitives)] = uploadedCount(AssetBuffer::Primitives);
    if (!primitives.empty()) {
        const std::array primUploads{AssetUpload{
            .id = AssetBuffer::Primitives,
            .bytes = std::as_bytes(std::span(primitives)),
            .dstOffset = asset(AssetBuffer::Primitives).usedBytes,
        }};
        uploadAssetBuffers(primUploads);
    }

    // 8. Append rebased CPU catalog entries, create entity, retain textures & materials, and publish ModelTable
    const uint32_t primBase = static_cast<uint32_t>(geometryStore.primitiveDraws.size());
    const uint32_t nodeBase = static_cast<uint32_t>(geometryStore.nodeDraws.size());
    const uint32_t vertexBase = firsts[std::to_underlying(AssetBuffer::Positions)];
    const uint32_t meshletBase = firsts[std::to_underlying(AssetBuffer::Meshlets)];
    const uint32_t groupBase = firsts[std::to_underlying(AssetBuffer::MeshletGroups)];
    const uint32_t indexBase = firsts[std::to_underlying(AssetBuffer::Indices)];

    for (PrimitiveDraw draw : cached.primitiveDraws) {
        draw.firstVertex += vertexBase;
        draw.firstIndex += indexBase;
        draw.meshlets.firstMeshlet += meshletBase;
        draw.firstGroup += groupBase;
        draw.materialId = mapMatRow(draw.materialId);
        geometryStore.primitiveDraws.push_back(draw);
    }
    for (NodeDraw node : cached.nodeDraws) {
        node.firstPrimitive += primBase;
        geometryStore.nodeDraws.push_back(node);
    }
    geometryStore.flushedPrimitiveCount = static_cast<uint32_t>(geometryStore.primitiveDraws.size());
    geometryStore.flushedNodeCount = static_cast<uint32_t>(geometryStore.nodeDraws.size());

    MeshletDraw unionDraw = cached.unionMeshletDraw;
    unionDraw.firstMeshlet += meshletBase;

    const auto primCount = static_cast<uint32_t>(cached.primitiveDraws.size());
    const EntityId entity =
        objectStorage.create(Transform{.position = position}, unionDraw, primBase, primCount, cached.sourceKey);

    std::ranges::sort(uploadedTexHeaps);
    const auto [uFirst, uLast] = std::ranges::unique(uploadedTexHeaps);
    uploadedTexHeaps.erase(uFirst, uLast);
    textureManager.retain(uploadedTexHeaps);
    texturesCommitted = true;

    const auto modelId = static_cast<ModelId>(modelAllocations.size());
    ModelAllocation allocation{
        .gpu = {},
        .primitives = {primBase, primCount},
        .auxBlobs = {geometryStore.flushedAuxBlobCount, 0u},
        .nodes = {nodeBase, static_cast<uint32_t>(cached.nodeDraws.size())},
        .key = std::move(cached.sourceKey),
        .meshletDraw = unionDraw,
        .localBounds = cached.localBounds,
        .lights = std::move(cached.lights),
        .emissivePrimRanges = {},
        .emissiveTriangleCount = static_cast<uint32_t>(emissiveTriangles.size()),
        .materialRefs = materialStore.commitModel(),
        .textureRefs = std::move(uploadedTexHeaps),
        .extraAttributeMask = cached.extraAttributeMask,
        .refCount = 0u,
        .ommData = std::move(ommData),
        .megaGeometry = std::move(megaGeometry),
    };
    allocation.emissivePrimRanges.reserve(cached.emissivePrimRanges.size());
    for (const CachedRange& r : cached.emissivePrimRanges) {
        allocation.emissivePrimRanges.push_back(ElementRange{.first = r.first, .count = r.count});
    }
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        if (isModelSliced(static_cast<AssetBuffer>(i))) {
            allocation.gpu[i] = {firsts[i], uploadedCount(static_cast<AssetBuffer>(i)) - firsts[i]};
        }
    }

    modelAllocations.push_back(std::move(allocation));
    attachEntity(entity, modelId);
    uploadLights();
    rebuildModelTable();
#if ENGINE_USE_MIMALLOC
    mi_collect(true);
#endif
    tracyPlotResources();
    return entity;
}

std::optional<EntityId> AssetBuffers::commitCompressedCachedModel(CompressedCachedModelData&& cached,
                                                                  glm::vec3 position)
{
    ZoneScopedN("AssetBuffers::commitCompressedCachedModel");
    materialStore.beginModel();

    std::vector<uint32_t> uploadedTexHeaps;
    uploadedTexHeaps.reserve(cached.textures.size());
    bool texturesCommitted = false;
    const ScopeExit rollback(
        [&]
        {
            if (!texturesCommitted) {
                textureManager.releaseUnreferenced(uploadedTexHeaps);
                materialStore.discardModel();
            }
        });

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

    // 1. Stream BC7/BC5 mip chains through RebarUploadRing -> vkCmdDecompressMemoryEXT -> copyBufferToImage2 + QFOT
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

    const std::vector<uint32_t> localTexToHeap =
        textureManager.loadTexturesFromGDeflate(texUploads, uploadRing, frameSync);
    for (const uint32_t heap : localTexToHeap) {
        if (heap != kNoneIndex && heap != textureManager.getDefaultTextureIndex()) {
            uploadedTexHeaps.push_back(heap);
        }
    }

    std::vector<uint32_t> localSampToHeap(cached.samplers.size(), kNoneIndex);
    for (size_t i = 0; i < cached.samplers.size(); ++i) {
        const SamplerOmmParams& s = cached.samplers[i];
        localSampToHeap[i] = textureManager.getOrCreateSampler(s.minFilter, s.magFilter, s.wrapS, s.wrapT);
    }

    // 2. Remap cached materials into live MaterialStore rows
    const uint32_t defaultMatId = materialStore.defaultMaterialId();
    std::vector<uint32_t> localMatToRow(cached.materials.size(), defaultMatId);
    const auto mapTex = [&](uint32_t localIdx) -> uint32_t
    { return localIdx < localTexToHeap.size() ? localTexToHeap[localIdx] : kNoneIndex; };
    const auto mapSamp = [&](uint32_t localIdx) -> uint32_t
    { return localIdx < localSampToHeap.size() ? localSampToHeap[localIdx] : kNoneIndex; };
    for (size_t i = 0; i < cached.materials.size(); ++i) {
        GpuMaterial gpu = cached.materials[i].material;
        MaterialPbrExtension ext = cached.materials[i].extension;
        remapMaterialSlots(gpu, ext, mapTex, mapSamp);
        localMatToRow[i] = materialStore.add(gpu, ext, cached.materials[i].name);
    }

    const auto mapMatRow = [&](uint32_t localIdx) -> uint32_t
    { return localIdx < localMatToRow.size() ? localMatToRow[localIdx] : defaultMatId; };
    const auto mapPrimMatRow = [&](uint32_t localIdx) -> uint32_t
    {
        const uint32_t row = mapMatRow(localIdx);
        return (row == defaultMatId) ? kNoneIndex : row;
    };

    std::vector<GpuPrimitive> primitives = std::move(cached.cpuPrimitives);
    for (GpuPrimitive& prim : primitives) {
        prim.materialId = mapPrimMatRow(prim.materialId);
    }
    std::vector<GpuEmissiveTriangle> emissiveTriangles = std::move(cached.cpuEmissiveTriangles);
    for (GpuEmissiveTriangle& tri : emissiveTriangles) {
        tri.materialId = mapMatRow(tri.materialId);
    }

    // 3. Ensure capacity for all GPU-decompressed DeviceOnly geometry streams (grow with prior-copy if needed)
    std::array<uint32_t, kAssetBufferCount> firsts{};
    std::array<const AssetCacheBlobDesc*, kAssetBufferCount> geomBlobs{};
    std::array<vk::DeviceSize, kAssetBufferCount> dstOffsets{};

    struct GrownGeom
    {
        AssetBuffer id;
        GpuBuffer buffer;
        vk::DeviceSize prevUsedBytes = 0;
    };
    std::vector<GrownGeom> grownGeom;
    grownGeom.reserve(kAssetBufferCount);
    bool needsPriorCopy = false;

    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        const auto id = static_cast<AssetBuffer>(i);
        if (!isModelSliced(id) || id == AssetBuffer::Primitives || id == AssetBuffer::EmissiveTriangles) {
            continue;
        }
        firsts[i] = uploadedCount(id);
        dstOffsets[i] = asset(id).usedBytes;
        const AssetCacheBlobDesc* blob = cached.findBlob(CacheBlobKind::GeometryBuffer, static_cast<uint32_t>(i));
        if (blob == nullptr || blob->uncompressedSize == 0u) {
            continue;
        }
        geomBlobs[i] = blob;
        const vk::DeviceSize neededEnd = dstOffsets[i] + blob->uncompressedSize;
        if (!assetBuffers[i].isValid() || neededEnd > assetBuffers[i].capacityBytes) {
            const vk::DeviceSize newCap = nextCapacity(assetBuffers[i].capacityBytes, neededEnd);
            const bool copyPrior = assetBuffers[i].isValid() && assetBuffers[i].usedBytes > 0u;
            grownGeom.push_back(GrownGeom{
                .id = id,
                .buffer = createAssetBuffer(id, newCap),
                .prevUsedBytes = assetBuffers[i].usedBytes,
            });
            needsPriorCopy = needsPriorCopy || copyPrior;
        }
    }

    if (!grownGeom.empty()) {
        if (needsPriorCopy) {
            const FrameSync::OneTimeCommands oneTime = frameSync.oneTimeCommands();
            oneTime.cmd.begin(vk::CommandBufferBeginInfo{.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
            for (const GrownGeom& g : grownGeom) {
                if (g.prevUsedBytes > 0u) {
                    recordCopyBuffer(oneTime.cmd, *assetBuffers[std::to_underlying(g.id)].buffer, *g.buffer.buffer,
                                     g.prevUsedBytes);
                }
            }
            submitAndWait(oneTime.cmd, oneTime.queue);
        }
        for (GrownGeom& g : grownGeom) {
            installAssetBuffer(g.id, std::move(g.buffer), g.prevUsedBytes);
        }
    }

    // 4. Decompress all geometry streams directly into final DeviceOnly AssetBuffers BDAs on async compute!
    // (1-byte-stride MeshletTriangles falls back to a 4B-aligned DeviceOnly scratch copy if dstOffset is unaligned.)
    struct UnalignedFixup
    {
        AssetBuffer id = AssetBuffer::MeshletTriangles;
        vk::raii::Buffer scratchBuf = nullptr;
        VmaAllocation scratchMem = nullptr;
        vk::DeviceSize dstOffset = 0;
        vk::DeviceSize size = 0;
    };
    std::vector<UnalignedFixup> unalignedFixups;
    const ScopeExit cleanupFixups(
        [&]
        {
            for (UnalignedFixup& f : unalignedFixups) {
                destroyVmaBuffer(allocator.allocator, f.scratchBuf, f.scratchMem);
            }
        });

    std::vector<GDeflatePageUpload> geomPages;
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        const AssetCacheBlobDesc* blob = geomBlobs[i];
        if (blob == nullptr) {
            continue;
        }
        vk::DeviceAddress targetBase = assetBuffers[i].address + dstOffsets[i];
        if ((targetBase & 3u) != 0u) {
            UnalignedFixup& fix = unalignedFixups.emplace_back();
            fix.id = static_cast<AssetBuffer>(i);
            fix.dstOffset = dstOffsets[i];
            fix.size = blob->uncompressedSize;
            createBuffer(std::max<vk::DeviceSize>((blob->uncompressedSize + 15u) & ~vk::DeviceSize{15u}, 16u),
                         vk::BufferUsageFlagBits2::eTransferSrc | vk::BufferUsageFlagBits2::eShaderDeviceAddress |
                             vk::BufferUsageFlagBits2::eMemoryDecompressionEXT,
                         vk::MemoryPropertyFlagBits::eDeviceLocal, fix.scratchBuf, fix.scratchMem, allocator.allocator,
                         device, queueFamilyIndices, "GDeflateAlignScratch", 0, 16u);
            targetBase = device.getBufferAddress({.buffer = *fix.scratchBuf});
        }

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
        assetBuffers[i].usedBytes = dstOffsets[i] + blob->uncompressedSize;
    }

    if (!geomPages.empty()) {
        (void)uploadRing.decompressPagesToDevice(geomPages, true);
    }

    if (!unalignedFixups.empty()) {
        const FrameSync::OneTimeCommands oneTime = frameSync.oneTimeCommands();
        oneTime.cmd.begin(vk::CommandBufferBeginInfo{.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        for (const UnalignedFixup& f : unalignedFixups) {
            recordCopyBuffer(oneTime.cmd, *f.scratchBuf, *assetBuffers[std::to_underlying(f.id)].buffer, f.size, 0u,
                             f.dstOffset);
        }
        submitAndWait(oneTime.cmd, oneTime.queue);
    }

    // 5. Upload small remapped EmissiveTriangles + ReBAR Materials/PbrExt directly
    firsts[std::to_underlying(AssetBuffer::EmissiveTriangles)] = uploadedCount(AssetBuffer::EmissiveTriangles);
    std::vector<AssetUpload> smallUploads;
    if (!emissiveTriangles.empty()) {
        smallUploads.push_back(AssetUpload{
            .id = AssetBuffer::EmissiveTriangles,
            .bytes = std::as_bytes(std::span(emissiveTriangles)),
            .dstOffset = asset(AssetBuffer::EmissiveTriangles).usedBytes,
        });
    }
    PackedScratch packedMat{};
    appendMaterialUploads(packedMat, smallUploads);
    uploadAssetBuffers(smallUploads);
    materialStore.dirtyRows.clear();

    // 6. Decompress baked OMM payloads on async compute directly into DeviceOnly buffers & build VkMicromapEXT
    const std::string modelLabel = std::filesystem::path(cached.sourceKey).filename().string();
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
    ModelOmmData ommData =
        buildModelOmmFromGDeflate(deviceWrapper, allocator, uploadRing, modelLabel,
                                  static_cast<uint32_t>(primitives.size()), cached.bakedOmm, ommBlobRefs);

    // 7. Build static compacted CLAS + BLAS reading GPU-decompressed MeshletTriangles + CPU Positions/Meshlets
    const vk::DeviceAddress meshletTriBase =
        asset(AssetBuffer::MeshletTriangles).address + firsts[std::to_underlying(AssetBuffer::MeshletTriangles)];
    ModelMegaGeometry megaGeometry = buildModelMegaGeometry(deviceWrapper, allocator, frameSync,
                                                            ModelMegaGeometryInput{
                                                                .modelName = modelLabel,
                                                                .scratchPositions = cached.cpuPositions,
                                                                .scratchMeshlets = cached.cpuMeshlets,
                                                                .scratchMeshletVertices = cached.cpuMeshletVertices,
                                                                .meshletTrianglesBaseAddress = meshletTriBase,
                                                                .modelPrimitives = primitives,
                                                                .materialStore = &materialStore,
                                                                .ommData = &ommData,
                                                            });
    for (size_t p = 0; p < primitives.size(); ++p) {
        primitives[p].blasFlags = megaGeometry.primitiveBlasFlags[p];
        primitives[p].blasDeviceAddress = megaGeometry.primitiveBlasAddresses[p];
    }

    // 8. Upload Primitives slice with populated blasFlags & blasDeviceAddress
    firsts[std::to_underlying(AssetBuffer::Primitives)] = uploadedCount(AssetBuffer::Primitives);
    if (!primitives.empty()) {
        const std::array primUploads{AssetUpload{
            .id = AssetBuffer::Primitives,
            .bytes = std::as_bytes(std::span(primitives)),
            .dstOffset = asset(AssetBuffer::Primitives).usedBytes,
        }};
        uploadAssetBuffers(primUploads);
    }

    // 9. Append rebased CPU catalog entries, create entity, retain textures & materials, and publish ModelTable
    const uint32_t primBase = static_cast<uint32_t>(geometryStore.primitiveDraws.size());
    const uint32_t nodeBase = static_cast<uint32_t>(geometryStore.nodeDraws.size());
    const uint32_t vertexBase = firsts[std::to_underlying(AssetBuffer::Positions)];
    const uint32_t meshletBase = firsts[std::to_underlying(AssetBuffer::Meshlets)];
    const uint32_t groupBase = firsts[std::to_underlying(AssetBuffer::MeshletGroups)];
    const uint32_t indexBase = firsts[std::to_underlying(AssetBuffer::Indices)];

    for (PrimitiveDraw draw : cached.primitiveDraws) {
        draw.firstVertex += vertexBase;
        draw.firstIndex += indexBase;
        draw.meshlets.firstMeshlet += meshletBase;
        draw.firstGroup += groupBase;
        draw.materialId = mapMatRow(draw.materialId);
        geometryStore.primitiveDraws.push_back(draw);
    }
    for (NodeDraw node : cached.nodeDraws) {
        node.firstPrimitive += primBase;
        geometryStore.nodeDraws.push_back(node);
    }
    geometryStore.flushedPrimitiveCount = static_cast<uint32_t>(geometryStore.primitiveDraws.size());
    geometryStore.flushedNodeCount = static_cast<uint32_t>(geometryStore.nodeDraws.size());

    MeshletDraw unionDraw = cached.unionMeshletDraw;
    unionDraw.firstMeshlet += meshletBase;

    const auto primCount = static_cast<uint32_t>(cached.primitiveDraws.size());
    const EntityId entity =
        objectStorage.create(Transform{.position = position}, unionDraw, primBase, primCount, cached.sourceKey);

    std::ranges::sort(uploadedTexHeaps);
    const auto [uFirst, uLast] = std::ranges::unique(uploadedTexHeaps);
    uploadedTexHeaps.erase(uFirst, uLast);
    textureManager.retain(uploadedTexHeaps);
    texturesCommitted = true;

    const auto modelId = static_cast<ModelId>(modelAllocations.size());
    ModelAllocation allocation{
        .gpu = {},
        .primitives = {primBase, primCount},
        .auxBlobs = {geometryStore.flushedAuxBlobCount, 0u},
        .nodes = {nodeBase, static_cast<uint32_t>(cached.nodeDraws.size())},
        .key = std::move(cached.sourceKey),
        .meshletDraw = unionDraw,
        .localBounds = cached.localBounds,
        .lights = std::move(cached.lights),
        .emissivePrimRanges = {},
        .emissiveTriangleCount = static_cast<uint32_t>(emissiveTriangles.size()),
        .materialRefs = materialStore.commitModel(),
        .textureRefs = std::move(uploadedTexHeaps),
        .extraAttributeMask = cached.extraAttributeMask,
        .refCount = 0u,
        .ommData = std::move(ommData),
        .megaGeometry = std::move(megaGeometry),
    };
    allocation.emissivePrimRanges.reserve(cached.emissivePrimRanges.size());
    for (const CachedRange& r : cached.emissivePrimRanges) {
        allocation.emissivePrimRanges.push_back(ElementRange{.first = r.first, .count = r.count});
    }
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        if (isModelSliced(static_cast<AssetBuffer>(i))) {
            allocation.gpu[i] = {firsts[i], uploadedCount(static_cast<AssetBuffer>(i)) - firsts[i]};
        }
    }

    modelAllocations.push_back(std::move(allocation));
    attachEntity(entity, modelId);
    uploadLights();
    rebuildModelTable();
#if ENGINE_USE_MIMALLOC
    mi_collect(true);
#endif
    tracyPlotResources();
    return entity;
}

AsyncCommitResult AssetBuffers::commitPreparedModel(PreparedAsset&& prepared)
{
    ZoneScopedN("AssetBuffers::commitPreparedModel");
    AsyncCommitResult result{};

    // Deduplicate if the same model finished loading twice or was already loaded synchronously
    if (const std::optional<ModelId> existing = findModel(prepared.sourceKey)) {
        result.entity = instantiateModel(*existing, Transform{.position = prepared.position});
        return result;
    }

    materialStore.beginModel();
    std::vector<uint32_t> uploadedTexHeaps;
    uploadedTexHeaps.reserve(prepared.textures.size());
    bool texturesCommitted = false;
    const ScopeExit rollback(
        [&]
        {
            if (!texturesCommitted) {
                textureManager.releaseUnreferenced(uploadedTexHeaps);
                materialStore.discardModel();
            }
        });

    // 1. Adopt worker-prepared GPU textures (pure CPU descriptor writes, <0.05 ms)
    const std::vector<uint32_t> localTexToHeap = textureManager.adoptPreparedTextures(
        std::move(prepared.textures), uploadRing.uploadQueueFamilyIndex(), result.textureAcquireBarriers);
    for (const uint32_t heap : localTexToHeap) {
        if (heap != kNoneIndex && heap != textureManager.getDefaultTextureIndex()) {
            uploadedTexHeaps.push_back(heap);
        }
    }

    std::vector<uint32_t> localSampToHeap(prepared.samplers.size(), kNoneIndex);
    for (size_t i = 0; i < prepared.samplers.size(); ++i) {
        const SamplerOmmParams& s = prepared.samplers[i];
        localSampToHeap[i] = textureManager.getOrCreateSampler(s.minFilter, s.magFilter, s.wrapS, s.wrapT);
    }

    // 2. Remap model-local materials into live MaterialStore rows
    const uint32_t defaultMatId = materialStore.defaultMaterialId();
    std::vector<uint32_t> localMatToRow(prepared.materials.size(), defaultMatId);
    const auto mapTex = [&](uint32_t localIdx) -> uint32_t
    { return localIdx < localTexToHeap.size() ? localTexToHeap[localIdx] : kNoneIndex; };
    const auto mapSamp = [&](uint32_t localIdx) -> uint32_t
    { return localIdx < localSampToHeap.size() ? localSampToHeap[localIdx] : kNoneIndex; };
    for (size_t i = 0; i < prepared.materials.size(); ++i) {
        GpuMaterial gpu = prepared.materials[i].material;
        MaterialPbrExtension ext = prepared.materials[i].extension;
        remapMaterialSlots(gpu, ext, mapTex, mapSamp);
        localMatToRow[i] = materialStore.add(gpu, ext, prepared.materials[i].name);
    }

    const auto mapMatRow = [&](uint32_t localIdx) -> uint32_t
    { return localIdx < localMatToRow.size() ? localMatToRow[localIdx] : defaultMatId; };
    const auto mapPrimMatRow = [&](uint32_t localIdx) -> uint32_t
    {
        const uint32_t row = mapMatRow(localIdx);
        return (row == defaultMatId) ? kNoneIndex : row;
    };

    std::vector<GpuPrimitive> primitives = std::move(prepared.primitives);
    for (GpuPrimitive& prim : primitives) {
        prim.materialId = mapPrimMatRow(prim.materialId);
    }
    std::vector<GpuEmissiveTriangle> emissiveTriangles = std::move(prepared.emissiveTriangles);
    for (GpuEmissiveTriangle& tri : emissiveTriangles) {
        tri.materialId = mapMatRow(tri.materialId);
    }

    // 3. Direct ReBAR writes for Materials & PbrExt (zero GPU copy, zero CPU wait!)
    if (!materialStore.dirtyRows.empty()) {
        const auto writeRebarTable = [&](AssetBuffer tableId, const std::vector<MaterialRowRun>& runs,
                                         std::span<const std::byte> packedBytes, vk::DeviceSize elemStride,
                                         bool isExtension)
        {
            vk::DeviceSize maxEnd = 0u;
            for (const MaterialRowRun& run : runs) {
                maxEnd = std::max(maxEnd, static_cast<vk::DeviceSize>(run.firstRow + run.rowCount) * elemStride);
            }
            if (maxEnd == 0u) {
                return;
            }
            GpuBuffer& dst = assetBuffers[std::to_underlying(tableId)];
            if (dst.isValid() && maxEnd <= dst.capacityBytes) {
                for (const MaterialRowRun& run : runs) {
                    const vk::DeviceSize byteOffset = static_cast<vk::DeviceSize>(run.firstRow) * elemStride;
                    const vk::DeviceSize byteCount = static_cast<vk::DeviceSize>(run.rowCount) * elemStride;
                    std::memcpy(static_cast<std::byte*>(dst.mapped) + byteOffset,
                                packedBytes.data() + static_cast<vk::DeviceSize>(run.packedOffset) * elemStride,
                                static_cast<size_t>(byteCount));
                }
                dst.usedBytes = std::max(dst.usedBytes, maxEnd);
            } else {
                // Buffer must grow: pack all live rows from CPU MaterialStore straight into a fresh ReBAR buffer
                // (avoids WC readback or GPU stall, retires old buffer cleanly via RetireQueue).
                std::vector<uint32_t> allRows;
                allRows.reserve(materialStore.infos.size());
                for (uint32_t r = 0; r < materialStore.infos.size(); ++r) {
                    if (!materialStore.infos[r].isFree) {
                        allRows.push_back(r);
                    }
                }
                const PackedMaterialBatch fullBatch = packMaterialBatch(materialStore, allRows);
                const auto& fullRuns = isExtension ? fullBatch.extensionRuns : fullBatch.materialRuns;
                const std::span<const std::byte> fullBytes = isExtension
                    ? std::as_bytes(std::span(fullBatch.extensions))
                    : std::as_bytes(std::span(fullBatch.materials));
                vk::DeviceSize fullEnd = maxEnd;
                for (const MaterialRowRun& run : fullRuns) {
                    fullEnd = std::max(fullEnd, static_cast<vk::DeviceSize>(run.firstRow + run.rowCount) * elemStride);
                }
                const vk::DeviceSize newCap = nextCapacity(dst.capacityBytes, fullEnd);
                GpuBuffer fresh = createAssetBuffer(tableId, newCap);
                for (const MaterialRowRun& run : fullRuns) {
                    const vk::DeviceSize byteOffset = static_cast<vk::DeviceSize>(run.firstRow) * elemStride;
                    const vk::DeviceSize byteCount = static_cast<vk::DeviceSize>(run.rowCount) * elemStride;
                    std::memcpy(static_cast<std::byte*>(fresh.mapped) + byteOffset,
                                fullBytes.data() + static_cast<vk::DeviceSize>(run.packedOffset) * elemStride,
                                static_cast<size_t>(byteCount));
                }
                installAssetBuffer(tableId, std::move(fresh), fullEnd);
            }
        };

        const PackedMaterialBatch batch = packMaterialBatch(materialStore, materialStore.dirtyRows);
        writeRebarTable(AssetBuffer::Materials, batch.materialRuns, std::as_bytes(std::span(batch.materials)),
                        sizeof(GpuMaterial), false);
        writeRebarTable(AssetBuffer::PbrExt, batch.extensionRuns, std::as_bytes(std::span(batch.extensions)),
                        sizeof(GpuMaterialExtension), true);
        materialStore.dirtyRows.clear();
    }

    // 4. Plan DeviceOnly model-sliced AssetBuffers (bulk slab + remapped Primitives + EmissiveTriangles)
    std::array<uint32_t, kAssetBufferCount> firsts{};
    std::array<vk::DeviceSize, kAssetBufferCount> dstOffsets{};
    std::array<vk::DeviceSize, kAssetBufferCount> copySizes{};

    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        const auto id = static_cast<AssetBuffer>(i);
        if (!isModelSliced(id)) {
            continue;
        }
        firsts[i] = uploadedCount(id);
        dstOffsets[i] = asset(id).usedBytes;
        if (id == AssetBuffer::Primitives) {
            copySizes[i] = static_cast<vk::DeviceSize>(primitives.size()) * sizeof(GpuPrimitive);
        } else if (id == AssetBuffer::EmissiveTriangles) {
            copySizes[i] = static_cast<vk::DeviceSize>(emissiveTriangles.size()) * sizeof(GpuEmissiveTriangle);
        } else {
            copySizes[i] = prepared.geometrySlices[i].byteSize;
        }
    }

    struct GrownGeom
    {
        AssetBuffer id;
        GpuBuffer buffer;
        vk::DeviceSize prevUsedBytes = 0;
        vk::DeviceSize newUsedBytes = 0;
    };
    std::vector<GrownGeom> grownGeom;
    grownGeom.reserve(kAssetBufferCount);
    std::array<vk::Buffer, kAssetBufferCount> dstVkBuffers{};
    bool hasAnyGpuCopy = false;

    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        const auto id = static_cast<AssetBuffer>(i);
        if (!isModelSliced(id) || copySizes[i] == 0u) {
            continue;
        }
        hasAnyGpuCopy = true;
        const vk::DeviceSize neededEnd = dstOffsets[i] + copySizes[i];
        if (!assetBuffers[i].isValid() || neededEnd > assetBuffers[i].capacityBytes) {
            const vk::DeviceSize newCap = nextCapacity(assetBuffers[i].capacityBytes, neededEnd);
            GrownGeom& g = grownGeom.emplace_back(GrownGeom{
                .id = id,
                .buffer = createAssetBuffer(id, newCap),
                .prevUsedBytes = assetBuffers[i].usedBytes,
                .newUsedBytes = neededEnd,
            });
            dstVkBuffers[i] = *g.buffer.buffer;
        } else {
            dstVkBuffers[i] = *assetBuffers[i].buffer;
        }
    }

    // 5. Submit ONE non-blocking VRAM-to-VRAM copy batch on uploadRing (GPU-ordered after previous frame, zero CPU
    // wait!)
    if (hasAnyGpuCopy) {
        const std::unique_lock uploadLock = uploadRing.lockUpload();

        const vk::DeviceSize primBytes = copySizes[std::to_underlying(AssetBuffer::Primitives)];
        const vk::DeviceSize emissiveBytes = copySizes[std::to_underlying(AssetBuffer::EmissiveTriangles)];
        const vk::DeviceSize alignedPrimBytes = (primBytes + 15u) & ~vk::DeviceSize{15u};
        const vk::DeviceSize totalRingBytes = alignedPrimBytes + emissiveBytes;
        RebarUploadRing::Slice ringSlice{};
        if (totalRingBytes > 0u) {
            ringSlice = uploadRing.allocate(totalRingBytes, 16u);
            if (primBytes > 0u) {
                std::memcpy(ringSlice.mapped, primitives.data(), static_cast<size_t>(primBytes));
            }
            if (emissiveBytes > 0u) {
                std::memcpy(static_cast<std::byte*>(ringSlice.mapped) + alignedPrimBytes, emissiveTriangles.data(),
                            static_cast<size_t>(emissiveBytes));
            }
        }

        vk::raii::CommandBuffer& cmd = uploadRing.beginCommandBuffer();
        const auto beginLabelFn = device.getDispatcher()->vkCmdBeginDebugUtilsLabelEXT;
        const auto endLabelFn = device.getDispatcher()->vkCmdEndDebugUtilsLabelEXT;
        if (beginLabelFn != nullptr) {
            cmd.beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{.pLabelName = "GPU_CommitPreparedAsset"});
        }

        for (const GrownGeom& g : grownGeom) {
            if (g.prevUsedBytes > 0u) {
                recordCopyBuffer(cmd, *assetBuffers[std::to_underlying(g.id)].buffer, *g.buffer.buffer,
                                 g.prevUsedBytes);
            }
        }
        for (size_t i = 0; i < kAssetBufferCount; ++i) {
            const auto id = static_cast<AssetBuffer>(i);
            if (!isModelSliced(id) || copySizes[i] == 0u) {
                continue;
            }
            if (id == AssetBuffer::Primitives) {
                recordCopyBuffer(cmd, uploadRing.ringBuffer(), dstVkBuffers[i], primBytes, ringSlice.offset,
                                 dstOffsets[i]);
            } else if (id == AssetBuffer::EmissiveTriangles) {
                recordCopyBuffer(cmd, uploadRing.ringBuffer(), dstVkBuffers[i], emissiveBytes,
                                 ringSlice.offset + alignedPrimBytes, dstOffsets[i]);
            } else {
                recordCopyBuffer(cmd, *prepared.geometrySlab.buffer, dstVkBuffers[i], copySizes[i],
                                 prepared.geometrySlices[i].slabOffset, dstOffsets[i]);
            }
        }

        const vk::MemoryBarrier2 publishCopies{
            .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
            .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &publishCopies});
        if (endLabelFn != nullptr) {
            cmd.endDebugUtilsLabelEXT();
        }

        // Order after the most recently submitted frame so in-place appends never race with in-flight reads
        const vk::Semaphore waitFrameSem =
            frameSync.frameTimelineValue > 0u ? *frameSync.frameTimelineSemaphore : vk::Semaphore{};
        result.uploadTimelineValue = uploadRing.submitCommandBuffer(cmd, waitFrameSem, frameSync.frameTimelineValue);
    }

    // Keep replaced prior buffers & geometrySlab alive until the upcoming frame (which waits on uploadTimelineValue)
    // completes; retiring at frameTimelineValue (N-1) would destroy them while UploadRingCmd is still executing!
    const uint64_t nextFrameTimeline = frameSync.frameTimelineValue + 1u;
    for (GrownGeom& g : grownGeom) {
        installAssetBuffer(g.id, std::move(g.buffer), g.newUsedBytes, hasAnyGpuCopy ? nextFrameTimeline : 0u);
    }
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        const auto id = static_cast<AssetBuffer>(i);
        if (!isModelSliced(id) || copySizes[i] == 0u) {
            continue;
        }
        assetBuffers[i].usedBytes = std::max(assetBuffers[i].usedBytes, dstOffsets[i] + copySizes[i]);
    }
    if (prepared.geometrySlab.isValid()) {
        retireQueue.retireAfter(nextFrameTimeline, std::exchange(prepared.geometrySlab, GpuBuffer{}),
                                "GPU/AsyncGeometrySlab");
        prepared.slabAllocator = nullptr;
    }

    // 6. Append rebased CPU catalog entries, create entity, retain textures & materials, and publish ModelTable
    const uint32_t primBase = static_cast<uint32_t>(geometryStore.primitiveDraws.size());
    const uint32_t nodeBase = static_cast<uint32_t>(geometryStore.nodeDraws.size());
    const uint32_t vertexBase = firsts[std::to_underlying(AssetBuffer::Positions)];
    const uint32_t meshletBase = firsts[std::to_underlying(AssetBuffer::Meshlets)];
    const uint32_t groupBase = firsts[std::to_underlying(AssetBuffer::MeshletGroups)];
    const uint32_t indexBase = firsts[std::to_underlying(AssetBuffer::Indices)];

    for (PrimitiveDraw draw : prepared.primitiveDraws) {
        draw.firstVertex += vertexBase;
        draw.firstIndex += indexBase;
        draw.meshlets.firstMeshlet += meshletBase;
        draw.firstGroup += groupBase;
        draw.materialId = mapMatRow(draw.materialId);
        geometryStore.primitiveDraws.push_back(draw);
    }
    for (NodeDraw node : prepared.nodeDraws) {
        node.firstPrimitive += primBase;
        geometryStore.nodeDraws.push_back(node);
    }
    geometryStore.flushedPrimitiveCount = static_cast<uint32_t>(geometryStore.primitiveDraws.size());
    geometryStore.flushedNodeCount = static_cast<uint32_t>(geometryStore.nodeDraws.size());

    MeshletDraw unionDraw = prepared.unionMeshletDraw;
    unionDraw.firstMeshlet += meshletBase;

    const auto primCount = static_cast<uint32_t>(prepared.primitiveDraws.size());
    const EntityId entity = objectStorage.create(Transform{.position = prepared.position}, unionDraw, primBase,
                                                 primCount, prepared.sourceKey);

    std::ranges::sort(uploadedTexHeaps);
    const auto [uFirst, uLast] = std::ranges::unique(uploadedTexHeaps);
    uploadedTexHeaps.erase(uFirst, uLast);
    textureManager.retain(uploadedTexHeaps);
    texturesCommitted = true;

    const auto modelId = static_cast<ModelId>(modelAllocations.size());
    ModelAllocation allocation{
        .gpu = {},
        .primitives = {primBase, primCount},
        .auxBlobs = {geometryStore.flushedAuxBlobCount, 0u},
        .nodes = {nodeBase, static_cast<uint32_t>(prepared.nodeDraws.size())},
        .key = std::move(prepared.sourceKey),
        .meshletDraw = unionDraw,
        .localBounds = prepared.localBounds,
        .lights = std::move(prepared.lights),
        .emissivePrimRanges = {},
        .emissiveTriangleCount = static_cast<uint32_t>(emissiveTriangles.size()),
        .materialRefs = materialStore.commitModel(),
        .textureRefs = std::move(uploadedTexHeaps),
        .extraAttributeMask = prepared.extraAttributeMask,
        .refCount = 0u,
        .ommData = std::move(prepared.ommData),
        .megaGeometry = std::move(prepared.megaGeometry),
    };
    allocation.emissivePrimRanges.reserve(prepared.emissivePrimRanges.size());
    for (const CachedRange& r : prepared.emissivePrimRanges) {
        allocation.emissivePrimRanges.push_back(ElementRange{.first = r.first, .count = r.count});
    }
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        if (isModelSliced(static_cast<AssetBuffer>(i))) {
            allocation.gpu[i] = {firsts[i], uploadedCount(static_cast<AssetBuffer>(i)) - firsts[i]};
        }
    }

    modelAllocations.push_back(std::move(allocation));
    attachEntity(entity, modelId);
    uploadLights();
    rebuildModelTable();
    tracyPlotResources();
    result.entity = entity;
    return result;
}

void AssetBuffers::appendMaterialUploads(PackedScratch& packed, std::vector<AssetUpload>& uploads) const
{
    packed.materialBatch = packMaterialBatch(materialStore, materialStore.dirtyRows);
    const std::span<const GpuMaterial> materials(packed.materialBatch.materials);
    for (const MaterialRowRun& run : packed.materialBatch.materialRuns) {
        uploads.push_back({.id = AssetBuffer::Materials,
                           .bytes = std::as_bytes(materials.subspan(run.packedOffset, run.rowCount)),
                           .dstOffset = static_cast<vk::DeviceSize>(run.firstRow) * sizeof(GpuMaterial)});
    }
    const std::span<const GpuMaterialExtension> extensions(packed.materialBatch.extensions);
    for (const MaterialRowRun& run : packed.materialBatch.extensionRuns) {
        uploads.push_back({.id = AssetBuffer::PbrExt,
                           .bytes = std::as_bytes(extensions.subspan(run.packedOffset, run.rowCount)),
                           .dstOffset = static_cast<vk::DeviceSize>(run.firstRow) * sizeof(GpuMaterialExtension)});
    }
}

void AssetBuffers::attachEntity(EntityId entity, ModelId modelId)
{
    ModelAllocation& model = modelAllocations[modelId];
    objectStorage.modelIds[entity] = modelId;
    objectStorage.localBounds[entity] = model.localBounds;
    ++model.refCount;
    for (GpuLight light : model.lights) {
        light.instanceIndex = entity;
        lightStore.uploaded.push_back(light);
    }
}

void AssetBuffers::uploadLights()
{
    const std::span<const std::byte> bytes = std::as_bytes(std::span(lightStore.uploaded));
    if (bytes.empty()) {
        retireAssetBuffer(AssetBuffer::Lights);
        return;
    }
    // Always publish into a fresh ReBAR buffer and retire the old one so in-flight light_world never reads partial rows
    GpuBuffer fresh = createAssetBuffer(AssetBuffer::Lights, bytes.size_bytes());
    std::memcpy(fresh.mapped, bytes.data(), bytes.size_bytes());
    installAssetBuffer(AssetBuffer::Lights, std::move(fresh), bytes.size_bytes());
}

EntityId AssetBuffers::instantiateModel(ModelId modelId, const Transform& transform)
{
    ZoneScopedN("AssetBuffers::instantiateModel");
    const ModelAllocation& model = modelAllocations.at(modelId);
    const EntityId entity =
        objectStorage.create(transform, model.meshletDraw, model.primitives.first, model.primitives.count, model.key);
    attachEntity(entity, modelId);
    materialStore.noteReuse(model.materialRefs);
    uploadLights();
    logInfo(std::format("instance entity {} of model {} '{}': {} entities share {} on GPU", entity, modelId, model.key,
                        modelAllocations[modelId].refCount, formatBytes(modelGpuBytes(modelId))),
            "AssetBuffers");
    tracyPlotResources();
    return entity;
}

std::vector<uint32_t> AssetBuffers::eraseEntity(EntityId id)
{
    ZoneScopedN("AssetBuffers::eraseEntity");
    if (id >= objectStorage.size()) {
        throw std::out_of_range(std::format("eraseEntity: no entity {}", id));
    }
    const ModelId modelId = objectStorage.modelIds[id];
    logInfo(std::format("erase entity {} '{}' (model {})", id, objectStorage.names[id], modelId), "AssetBuffers");

    // owners are entity ids, which shift down past the erased one
    std::vector<GpuLight>& lightRows = lightStore.uploaded;
    std::erase_if(lightRows, [id](const GpuLight& light) { return light.instanceIndex == id; });
    for (GpuLight& light : lightRows) {
        if (light.instanceIndex > id) {
            --light.instanceIndex;
        }
    }
    objectStorage.erase(id);

    std::vector<uint32_t> releasedTextures;
    if (modelId != kInvalidModelId && --modelAllocations[modelId].refCount == 0) {
        releasedTextures = eraseModel(modelId);
    }
    uploadLights();
    if (objectStorage.empty()) {
        geometryStore.extensionsUsed.clear();
        geometryStore.extensionsRequired.clear();
    }

    const auto [gpuAssetBytes, gpuAssetCapacity] = assetTotals();
    logInfo(std::format("gpu ssbo total after erase: used {} / cap {}", formatBytes(gpuAssetBytes),
                        formatBytes(gpuAssetCapacity)),
            "AssetBuffers");
    tracyPlotResources();
    return releasedTextures;
}

std::vector<uint32_t> AssetBuffers::eraseModel(ModelId modelId)
{
    ZoneScopedN("AssetBuffers::eraseModel");
    logInfo(std::format("erase model {} '{}': {} on GPU, {} primitives, {} materials, {} textures", modelId,
                        modelAllocations[modelId].key, formatBytes(modelGpuBytes(modelId)),
                        modelAllocations[modelId].primitives.count, modelAllocations[modelId].materialRefs.size(),
                        modelAllocations[modelId].textureRefs.size()),
            "AssetBuffers");
    ModelAllocation removed = std::move(modelAllocations[modelId]);
    compactAssetBuffers(removed);
    rebaseCatalog(modelId, removed);
    // Defer ReBAR material-row reuse and CLAS/BLAS/OMM destruction until in-flight frames finish (M7.1 / R5)
    MaterialStore::RetiredRows retiredMats = materialStore.releaseDeferred(removed.materialRefs);
    retireQueue.retireMaterialRows(materialStore, std::move(retiredMats.materialRows),
                                   std::move(retiredMats.extensionRows));
    retireQueue.retire(std::move(removed.megaGeometry), std::move(removed.ommData));
    rebuildModelTable();
    return std::move(removed.textureRefs);
}

void AssetBuffers::compactAssetBuffers(const ModelAllocation& removed)
{
    ZoneScopedN("AssetBuffers::compactAssetBuffers");
    struct Compacted
    {
        AssetBuffer id;
        GpuBuffer buffer;
        vk::DeviceSize usedBytes = 0;
    };
    std::vector<Compacted> compacted;
    const FrameSync::OneTimeCommands oneTime = frameSync.oneTimeCommands();
    vk::raii::CommandBuffer& cmd = oneTime.cmd;
    bool isRecording = false;
    const ScopeExit cleanup(
        [&]
        {
            if (isRecording) {
                try {
                    cmd.reset();
                } catch (const vk::SystemError& error) {
                    logError(std::format("compact command buffer reset failed: {}", error.what()), "AssetBuffers");
                }
            }
            for (Compacted& next : compacted) {
                destroyGpuBuffer(allocator.allocator, next.buffer);
            }
        });

    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        const auto id = static_cast<AssetBuffer>(i);
        const ElementRange range = removed.gpu[i];
        if (range.count == 0) {
            continue;
        }
        const GpuBuffer& src = assetBuffers[i];
        const vk::DeviceSize stride = kAssetBufferInfo[i].stride;
        const vk::DeviceSize cutFirst = range.first * stride;
        const vk::DeviceSize cutEnd = range.end() * stride;
        const vk::DeviceSize remaining = src.usedBytes - (cutEnd - cutFirst);
        if (remaining == 0) {
            retireAssetBuffer(id);
            continue;
        }

        // exact fit: the point of unloading is returning the memory
        Compacted& next = compacted.emplace_back(
            Compacted{.id = id, .buffer = createAssetBuffer(id, remaining), .usedBytes = remaining});
        if (!isRecording) {
            cmd.begin(vk::CommandBufferBeginInfo{.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
            isRecording = true;
        }
        recordCopyBuffer(cmd, *src.buffer, *next.buffer.buffer, cutFirst, 0, 0);
        if (cutEnd < src.usedBytes) {
            recordCopyBuffer(cmd, *src.buffer, *next.buffer.buffer, src.usedBytes - cutEnd, cutEnd, cutFirst);
        }
    }

    if (isRecording) {
        submitAndWait(cmd, oneTime.queue);
        isRecording = false;
    }
    for (Compacted& next : compacted) {
        installAssetBuffer(next.id, std::move(next.buffer), next.usedBytes);
    }
}

void AssetBuffers::rebaseCatalog(ModelId modelId, const ModelAllocation& removed)
{
    ZoneScopedN("AssetBuffers::rebaseCatalog");
    const auto gpuRange = [&removed](AssetBuffer buffer) { return removed.gpu[std::to_underlying(buffer)]; };
    // references past a removed slice move down by its size; kNoneIndex stays
    const auto shift = [](uint32_t& value, ElementRange cut)
    {
        if (value != kNoneIndex && value >= cut.end()) {
            value -= cut.count;
        }
    };
    const auto eraseSlice = [](auto& column, ElementRange cut)
    { column.erase(column.begin() + cut.first, column.begin() + cut.end()); };

    GeometryStore& geometry = geometryStore;
    eraseSlice(geometry.primitiveDraws, removed.primitives);
    eraseSlice(geometry.auxBlobs, removed.auxBlobs);
    eraseSlice(geometry.nodeDraws, removed.nodes);
    geometry.flushedNodeCount -= removed.nodes.count;
    geometry.flushedPrimitiveCount -= removed.primitives.count;
    geometry.flushedAuxBlobCount -= removed.auxBlobs.count;

    // material ids are shared rows that never move
    for (PrimitiveDraw& draw : geometry.primitiveDraws) {
        shift(draw.meshlets.firstMeshlet, gpuRange(AssetBuffer::Meshlets));
        shift(draw.firstGroup, gpuRange(AssetBuffer::MeshletGroups));
        shift(draw.firstVertex, gpuRange(AssetBuffer::Positions));
        shift(draw.firstIndex, gpuRange(AssetBuffer::Indices));
    }
    for (NodeDraw& node : geometry.nodeDraws) {
        shift(node.firstPrimitive, removed.primitives);
    }

    modelAllocations.erase(modelAllocations.begin() + modelId);
    for (EntityId other = 0; other < objectStorage.size(); ++other) {
        shift(objectStorage.firstPrimitives[other], removed.primitives);
        shift(objectStorage.meshletDraws[other].firstMeshlet, gpuRange(AssetBuffer::Meshlets));
        ModelId& otherModel = objectStorage.modelIds[other];
        if (otherModel != kInvalidModelId && otherModel > modelId) {
            --otherModel;
        }
    }
    for (ModelAllocation& allocation : modelAllocations) {
        for (size_t i = 0; i < kAssetBufferCount; ++i) {
            shift(allocation.gpu[i].first, removed.gpu[i]);
        }
        shift(allocation.primitives.first, removed.primitives);
        shift(allocation.auxBlobs.first, removed.auxBlobs);
        shift(allocation.nodes.first, removed.nodes);
        shift(allocation.meshletDraw.firstMeshlet, gpuRange(AssetBuffer::Meshlets));
    }
}

void AssetBuffers::tracyPlotResources() const
{
#ifdef TRACY_ENABLE
    TracyPlot("Vulkan/PrimitiveCount", static_cast<double>(geometryStore.primitiveDraws.size()));
    TracyPlot("Vulkan/MeshletCount", static_cast<double>(uploadedCount(AssetBuffer::Meshlets)));
    TracyPlot("Vulkan/MeshletGroupCount", static_cast<double>(uploadedCount(AssetBuffer::MeshletGroups)));
    TracyPlot("Vulkan/MeshletVertexCount", static_cast<double>(uploadedCount(AssetBuffer::MeshletVertices)));
    TracyPlot("Vulkan/MeshletTriangleCorners", static_cast<double>(uploadedCount(AssetBuffer::MeshletTriangles)));
    TracyPlot("Vulkan/VerticesInUse", static_cast<double>(uploadedCount(AssetBuffer::Positions)));
    TracyPlot("Vulkan/IndexCount", static_cast<double>(uploadedCount(AssetBuffer::Indices)));
    TracyPlot("Vulkan/MaterialCount", static_cast<double>(materialStore.liveCount()));
    TracyPlot("Vulkan/MaterialCacheSize", static_cast<double>(materialStore.size()));
    TracyPlot("Vulkan/MaterialCacheHits", static_cast<double>(materialStore.cacheHits));
    TracyPlot("Vulkan/MaterialCacheMisses", static_cast<double>(materialStore.cacheMisses));
    TracyPlot("Vulkan/LightCount", static_cast<double>(lightStore.uploadedCount()));
    for (size_t i = 0; i < kAssetBufferCount; ++i) {
        TracyPlot(kAssetBufferInfo[i].plotUsed, static_cast<double>(assetBuffers[i].usedBytes));
        TracyPlot(kAssetBufferInfo[i].plotCapacity, static_cast<double>(assetBuffers[i].capacityBytes));
    }
    const auto [gpuAssetBytes, gpuAssetCapacity] = assetTotals();
    TracyPlot("Vulkan/GpuAssetBytes", static_cast<double>(gpuAssetBytes));
    TracyPlot("Vulkan/GpuAssetCapacityBytes", static_cast<double>(gpuAssetCapacity));
    TracyPlot("Vulkan/NodeCount", static_cast<double>(geometryStore.nodeDraws.size()));
    TracyPlot("Vulkan/MeshBdaReady",
              static_cast<double>(asset(AssetBuffer::Positions).address != 0 &&
                                  asset(AssetBuffer::Meshlets).address != 0 &&
                                  asset(AssetBuffer::MeshletVertices).address != 0 &&
                                  asset(AssetBuffer::MeshletTriangles).address != 0));
    uint32_t totalClas = 0;
    uint32_t totalBlas = 0;
    vk::DeviceSize totalClasBytes = 0;
    uint32_t totalOmmCount = 0;
    vk::DeviceSize totalOmmBytes = 0;
    for (const ModelAllocation& model : modelAllocations) {
        totalClas += model.megaGeometry.clasCount;
        totalBlas += model.megaGeometry.blasCount;
        totalClasBytes += model.megaGeometry.clasCompactedBytes;
        totalOmmCount += model.ommData.totalUniqueOmms;
        totalOmmBytes += model.ommData.totalGpuBytes();
    }
    TracyPlot("RT/ClasCount", static_cast<int64_t>(totalClas));
    TracyPlot("RT/ClasCompactedMiB", static_cast<double>(totalClasBytes) / (1024.0 * 1024.0));
    TracyPlot("RT/BlasCount", static_cast<int64_t>(totalBlas));
    TracyPlot("RT/OmmCount", static_cast<int64_t>(totalOmmCount));
    TracyPlot("RT/OmmBytes", static_cast<int64_t>(totalOmmBytes));
#endif
}
