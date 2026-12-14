#pragma once

#include "../Constants.h"
#include "../core/types.hpp"
#include "../core/vk_allocator.hpp"
#include "../core/vk_asset_buffers.hpp"
#include "../core/vk_device.hpp"
#include "../core/vk_frame_data.hpp"
#include "../core/vk_retire_queue.hpp"
#include "../render/vk_shader_objects.hpp"
#include "../scene/vk_scene.hpp"
#include "../util/vk_utils.hpp"

#include <array>
#include <cstdint>
#include <vulkan/vulkan_raii.hpp>

class VkTracyContext;

struct PtlasStats
{
    bool valid = false;
    uint32_t rayInstanceCount = 0;
    uint32_t partitionCount = 0;
    uint32_t maxInstancesPerPartition = 0;
    uint32_t globalPartitionCapacity = 0;
    uint32_t lastUpdatedOps = 0;
    uint32_t lastIndirectOpCount = 0;
    bool lastBuildWasFull = false;
    uint64_t completedUpdates = 0;
    vk::DeviceSize ptlasBytes = 0;
    vk::DeviceSize scratchBytes = 0;
};

// Manages the single in-place Partitioned TLAS (VK_NV_partitioned_acceleration_structure) and GPU-written
// GpuRayInstance[] metadata table. Updates execute on the async compute queue (or serially on graphics when
// async compute is toggled off) with a zero-op fast path on unchanged frames.
class PtlasScene
{
public:
    PtlasScene(const Device& device, const VkAllocator& allocator, RetireQueue& retireQueue);
    ~PtlasScene();

    PtlasScene(const PtlasScene&) = delete;
    PtlasScene& operator=(const PtlasScene&) = delete;
    PtlasScene(PtlasScene&&) = delete;
    PtlasScene& operator=(PtlasScene&&) = delete;

    void init(const ShaderObjects& shaderObjects);

    // Syncs PTLAS layout whenever FrameData::sceneVersion() changes and harvests completed op-count readbacks.
    void beginFrame(uint32_t frameSlot, const FrameData& frameData, const Scene& scene,
                    const AssetBuffers& assetBuffers);

    // Records ptlas_build_ops.slang + vkCmdBuildPartitionedAccelerationStructuresNV (full build or in-place update).
    void recordUpdate(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, vk::DeviceAddress frameRootAddress,
                      VkTracyContext* tracyCtx);

    [[nodiscard]] bool isValid() const noexcept { return ptlasAddress != 0 && rayInstanceCount > 0; }
    [[nodiscard]] vk::DeviceAddress tlasAddress() const noexcept { return ptlasAddress; }
    [[nodiscard]] vk::DeviceAddress rayInstancesAddress() const noexcept { return rayInstancesAddr; }
    [[nodiscard]] uint32_t instanceCount() const noexcept { return rayInstanceCount; }
    [[nodiscard]] const PtlasStats& stats() const noexcept { return latestStats; }

private:
    struct ReadbackSlot
    {
        vk::raii::Buffer buffer = nullptr;
        VmaAllocation memory = nullptr;
        void* mapped = nullptr;
        bool hasSubmitted = false;
        bool submittedFullBuild = false;
    };

    void rebuildForScene(const FrameData& frameData, const Scene& scene, const AssetBuffers& assetBuffers);
    void retireSceneBuffers() noexcept;
    void destroySceneBuffers() noexcept;
    void destroyReadbackBuffers() noexcept;

    const Device& device;
    const VkAllocator& allocator;
    RetireQueue& retireQueue;

    vk::raii::ShaderEXT buildOpsShader = nullptr;

    vk::raii::Buffer ptlasBuffer = nullptr;
    VmaAllocation ptlasMemory = nullptr;
    vk::DeviceAddress ptlasAddress = 0;

    vk::raii::Buffer scratchBuffer = nullptr;
    VmaAllocation scratchMemory = nullptr;
    vk::DeviceAddress scratchAddress = 0;

    vk::raii::Buffer rayInstancesBuffer = nullptr;
    VmaAllocation rayInstancesMemory = nullptr;
    vk::DeviceAddress rayInstancesAddr = 0;

    vk::raii::Buffer cachedStateBuffer = nullptr;
    VmaAllocation cachedStateMemory = nullptr;
    vk::DeviceAddress cachedStateAddress = 0;

    vk::raii::Buffer writeInstancesBuffer = nullptr;
    VmaAllocation writeInstancesMemory = nullptr;
    vk::DeviceAddress writeInstancesAddress = 0;

    vk::raii::Buffer indirectOpBuffer = nullptr;
    VmaAllocation indirectOpMemory = nullptr;
    vk::DeviceAddress indirectOpAddress = 0;

    vk::raii::Buffer indirectOpCountBuffer = nullptr;
    VmaAllocation indirectOpCountMemory = nullptr;
    vk::DeviceAddress indirectOpCountAddress = 0;

    HostBuffer instanceDescs;

    std::array<ReadbackSlot, MAX_FRAMES_IN_FLIGHT> readbackSlots{};

    vk::PartitionedAccelerationStructureFlagsNV ptlasFlags{.enablePartitionTranslation = vk::False};
    vk::PartitionedAccelerationStructureInstancesInputNV inputInfo{};

    uint64_t builtSceneVersion = UINT64_MAX;
    uint32_t rayInstanceCount = 0;
    bool needsFullBuild = false;
    PtlasStats latestStats{};
};
