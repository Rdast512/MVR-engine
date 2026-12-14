#pragma once

#include "../core/material_store.hpp"
#include "../core/types.hpp"
#include "../core/vk_allocator.hpp"
#include "../core/vk_device.hpp"
#include "../core/vk_frame_sync.hpp"
#include "../core/vk_upload_ring.hpp"
#include "vk_omm.hpp"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>
#include <vulkan/vulkan_raii.hpp>

// Permanent per-model RTX Mega Geometry pools (compacted CLASes + cluster BLASes) owned by ModelAllocation.
struct ModelMegaGeometry
{
    VmaAllocator allocator = nullptr;
    vk::raii::Buffer clasPool = nullptr;
    VmaAllocation clasMemory = nullptr;
    vk::DeviceAddress clasAddress = 0;

    vk::raii::Buffer blasPool = nullptr;
    VmaAllocation blasMemory = nullptr;
    vk::DeviceAddress blasAddress = 0;

    // Parallel to the model's primitives; 0 for empty primitives
    std::vector<vk::DeviceAddress> primitiveBlasAddresses;
    std::vector<uint32_t> primitiveBlasFlags;

    uint32_t clasCount = 0;
    uint32_t opaqueClasCount = 0;
    uint32_t alphaMaskedClasCount = 0;
    uint32_t ommAttachedClasCount = 0;
    uint32_t blasCount = 0;
    vk::DeviceSize clasWorstCaseBytes = 0;
    vk::DeviceSize clasCompactedBytes = 0;
    vk::DeviceSize blasWorstCaseBytes = 0;
    vk::DeviceSize blasCompactedBytes = 0;

    ModelMegaGeometry() = default;
    ~ModelMegaGeometry();

    ModelMegaGeometry(const ModelMegaGeometry&) = delete;
    ModelMegaGeometry& operator=(const ModelMegaGeometry&) = delete;
    ModelMegaGeometry(ModelMegaGeometry&& other) noexcept;
    ModelMegaGeometry& operator=(ModelMegaGeometry&& other) noexcept;

    void destroy() noexcept;
    [[nodiscard]] vk::DeviceSize totalGpuBytes() const noexcept { return clasCompactedBytes + blasCompactedBytes; }
};

struct ModelMegaGeometryInput
{
    std::string_view modelName;
    std::span<const glm::vec3> scratchPositions;
    std::span<const GpuMeshletDesc> scratchMeshlets;
    std::span<const uint32_t> scratchMeshletVertices;
    // BDA of the model's uploaded AssetBuffer::MeshletTriangles slice
    vk::DeviceAddress meshletTrianglesBaseAddress = 0;
    std::span<const GpuPrimitive> modelPrimitives;
    const MaterialStore* materialStore = nullptr;
    // Optional per-primitive GpuMaterial::flags (used by worker-thread async builds without touching MaterialStore)
    std::span<const uint32_t> primitiveMaterialFlags{};
    // Optional per-model baked OMM data; non-null attaches per-cluster OMM subranges to alpha-tested CLASes
    const ModelOmmData* ommData = nullptr;
};

// Builds static 64V/126T CLASes (opaque & alpha-masked batches), compacts them via MOVE_OBJECTS into a tight
// DeviceOnly clasPool, and builds 1 compact cluster BLAS per non-empty primitive into blasPool.
[[nodiscard]] ModelMegaGeometry buildModelMegaGeometry(const Device& device, const VkAllocator& allocator,
                                                       FrameSync& frameSync, const ModelMegaGeometryInput& input);

// M7.4: Thread-safe overload submitting CLAS/BLAS builds on RebarUploadRing's dedicated asset compute queue.
[[nodiscard]] ModelMegaGeometry buildModelMegaGeometry(const Device& device, const VkAllocator& allocator,
                                                       RebarUploadRing& uploadRing,
                                                       const ModelMegaGeometryInput& input);
