#pragma once

#include "../core/geometry_store.hpp"
#include "../core/material_store.hpp"
#include "../core/types.hpp"
#include "../core/vk_allocator.hpp"
#include "../core/vk_device.hpp"
#include "../core/vk_frame_sync.hpp"
#include "../core/vk_upload_ring.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <vulkan/vulkan_raii.hpp>

enum class OmmBakeFormat : uint8_t
{
    TwoState = 0, // 1 bit/micro-tri (optimal under FORCE_OMM_2_STATE; half the VRAM of 4-state)
    FourState = 1, // 2 bits/micro-tri (preserves unknown states)
};

struct OmmBakeConfig
{
    OmmBakeFormat format = OmmBakeFormat::TwoState;
    uint32_t maxSubdivisionLevel = 5u;
    float dynamicSubdivisionScale = 1.0f;
    vk::DeviceSize maxArrayDataSizeBytes = vk::DeviceSize{100u} * 1024u * 1024u;
    bool enabled = true;

    [[nodiscard]] static OmmBakeConfig fromEnv();
    [[nodiscard]] uint64_t configHash() const noexcept;
};

// CPU-baked opacity micromap payload for one alpha primitive (serializable to M7.2 .ecache GDeflate blobs).
struct BakedPrimitiveOmm
{
    uint32_t primitiveIndex = 0;
    uint32_t triangleCount = 0;
    std::vector<uint32_t> clusterFirstTriangle;

    std::vector<uint8_t> arrayData;
    std::vector<vk::MicromapTriangleEXT> descArray;
    std::vector<vk::MicromapUsageEXT> usages;
    std::vector<uint8_t> indexBytes;
    uint32_t indexStride = 0;
    uint32_t format = 0;
    uint32_t specialTransparent = 0;
    uint32_t specialOpaque = 0;
    uint32_t specialUnknownTransparent = 0;
    uint32_t specialUnknownOpaque = 0;
    std::array<uint32_t, 13> subdivHistogram{};
    bool valid = false;
};

struct BakedModelOmm
{
    std::vector<BakedPrimitiveOmm> primitives;
    double cpuBakeMs = 0.0;
};

// Baked opacity micromap metadata for a single model-local primitive (empty when primitive is opaque).
struct PrimitiveOmmData
{
    uint32_t primitiveIndex = 0;
    // Index into ModelOmmData::micromaps, or kNoneIndex when all triangles resolved to special indices
    uint32_t micromapIndex = kNoneIndex;
    // Device address of this primitive's built VkMicromapEXT storage slice (0 when special-indices-only)
    vk::DeviceAddress micromapArrayAddress = 0;
    vk::DeviceSize micromapSize = 0;
    // Device address of this primitive's triangle OMM index buffer (in final cluster-then-triangle order)
    vk::DeviceAddress indexBufferAddress = 0;
    // 2 for int16_t indices, 4 for int32_t indices, 0 when no OMM data
    uint32_t indexStride = 0;
    uint32_t triangleCount = 0;
    uint32_t uniqueOmmCount = 0;
    uint32_t specialTransparentCount = 0;
    uint32_t specialOpaqueCount = 0;
    uint32_t specialUnknownTransparentCount = 0;
    uint32_t specialUnknownOpaqueCount = 0;
    uint32_t format = 0;
    // Starting triangle index inside indexBufferAddress for each meshlet of this primitive
    std::vector<uint32_t> clusterFirstTriangle;

    [[nodiscard]] bool hasOmm() const noexcept { return indexBufferAddress != 0 && indexStride != 0; }
};

// Permanent per-model Opacity Micromap storage & VkMicromapEXT handles owned by ModelAllocation.
struct ModelOmmData
{
    VmaAllocator allocator = nullptr;
    vk::raii::Buffer micromapStorage = nullptr;
    VmaAllocation micromapStorageMemory = nullptr;
    vk::DeviceAddress micromapStorageAddress = 0;
    vk::DeviceSize micromapStorageBytes = 0;

    vk::raii::Buffer indexBuffer = nullptr;
    VmaAllocation indexBufferMemory = nullptr;
    vk::DeviceAddress indexBufferAddress = 0;
    vk::DeviceSize indexBufferBytes = 0;

    // Declared after backing buffers so default destruction destroys VkMicromapEXT handles before their VkBuffer.
    std::vector<vk::raii::MicromapEXT> micromaps;
    // Parallel to the model's primitives; default-initialized entries for opaque primitives
    std::vector<PrimitiveOmmData> primitives;

    uint32_t alphaPrimitiveCount = 0;
    uint32_t bakedMicromapCount = 0;
    uint32_t totalAlphaTriangles = 0;
    uint32_t totalUniqueOmms = 0;
    std::array<uint32_t, 13> subdivHistogram{};
    double cpuBakeMs = 0.0;
    double gpuBuildMs = 0.0;

    ModelOmmData() = default;
    ~ModelOmmData();

    ModelOmmData(const ModelOmmData&) = delete;
    ModelOmmData& operator=(const ModelOmmData&) = delete;
    ModelOmmData(ModelOmmData&& other) noexcept;
    ModelOmmData& operator=(ModelOmmData&& other) noexcept;

    void destroy() noexcept;
    [[nodiscard]] vk::DeviceSize totalGpuBytes() const noexcept { return micromapStorageBytes + indexBufferBytes; }
};

struct ModelOmmInput
{
    std::string_view modelName;
    std::span<const glm::vec2> scratchUv0;
    std::span<const glm::vec2> scratchUv1;
    std::span<const GpuMeshletDesc> scratchMeshlets;
    std::span<const uint32_t> scratchMeshletVertices;
    std::span<const uint8_t> scratchMeshletTriangles;
    std::span<const GpuPrimitive> modelPrimitives;
    const MaterialStore& materialStore;
    const std::unordered_map<uint32_t, AlphaTexturePlane>& alphaPlanes;
    const std::unordered_map<uint32_t, SamplerOmmParams>& samplerOmmParams;
    OmmBakeConfig config{};
};

// Pure CPU bake via NVIDIA OMM SDK for all AlphaMask/AlphaBlend primitives (serializable to .ecache).
[[nodiscard]] BakedModelOmm bakeModelOmmCpu(const Device& device, const ModelOmmInput& input);

struct GDeflateOmmBlobRef
{
    std::vector<std::span<const uint8_t>> indexPages;
    std::vector<uint32_t> indexPageUncompressedSizes;
    uint64_t indexUncompressedSize = 0;

    std::vector<std::span<const uint8_t>> arrayDataPages;
    std::vector<uint32_t> arrayDataPageUncompressedSizes;
    uint64_t arrayDataUncompressedSize = 0;

    std::vector<std::span<const uint8_t>> descPages;
    std::vector<uint32_t> descPageUncompressedSizes;
    uint64_t descUncompressedSize = 0;
};

// Uploads pre-baked OMM payloads (fresh or loaded from .ecache) and builds DeviceOnly VkMicromapEXT objects.
[[nodiscard]] ModelOmmData buildModelOmmFromBaked(const Device& device, const VkAllocator& allocator,
                                                  FrameSync& frameSync, std::string_view modelName,
                                                  uint32_t primitiveCount, const BakedModelOmm& bakedModel);

// M7.4: Thread-safe overload submitting OMM builds on RebarUploadRing's dedicated asset compute queue.
[[nodiscard]] ModelOmmData buildModelOmmFromBaked(const Device& device, const VkAllocator& allocator,
                                                  RebarUploadRing& uploadRing, std::string_view modelName,
                                                  uint32_t primitiveCount, const BakedModelOmm& bakedModel);

// M7.3: Decompresses baked OMM payloads on async compute via RebarUploadRing -> vkCmdDecompressMemoryEXT
// directly into DeviceOnly buffers and builds VkMicromapEXT objects with zero host staging.
[[nodiscard]] ModelOmmData buildModelOmmFromGDeflate(const Device& device, const VkAllocator& allocator,
                                                     RebarUploadRing& uploadRing, std::string_view modelName,
                                                     uint32_t primitiveCount, const BakedModelOmm& bakedMetadata,
                                                     std::span<const GDeflateOmmBlobRef> compressedBlobs);

// Convenience wrapper: bakeModelOmmCpu + buildModelOmmFromBaked.
[[nodiscard]] ModelOmmData buildModelOmm(const Device& device, const VkAllocator& allocator, FrameSync& frameSync,
                                         const ModelOmmInput& input);
