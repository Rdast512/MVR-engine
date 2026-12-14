#include "vk_ptlas.hpp"

#include "../static_headers/logger.hpp"
#include "../util/vk_tracy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
    constexpr const char* kPtlasTracyName = "GPU/PTLAS";
    constexpr const char* kPtlasScratchTracyName = "GPU/PtlasScratch";
    constexpr const char* kRayInstancesTracyName = "GPU/RayInstances";
    constexpr uint32_t kSpatialGridDim = 4u; // up to 4x4x4 = 64 static partitions before compaction
    constexpr uint32_t kWorkgroupSize = 64u;

    // Must match shaders/passes/ptlas_build_ops.slang PtlasInstanceDesc (32 B)
    struct PtlasInstanceDesc
    {
        uint32_t entityIndex = 0;
        uint32_t modelIndex = 0;
        uint32_t nodeIndex = 0;
        uint32_t nodeInstanceIndex = 0;
        uint32_t primitiveIndex = 0;
        uint32_t partitionIndex = 0;
        uint32_t pad0 = 0;
        uint32_t pad1 = 0;
    };
    static_assert(sizeof(PtlasInstanceDesc) == 32);

    // Must match shaders/passes/ptlas_build_ops.slang PtlasCachedState (64 B)
    struct PtlasCachedState
    {
        glm::vec4 row0{0.0f};
        glm::vec4 row1{0.0f};
        glm::vec4 row2{0.0f};
        uint32_t rayFlags = 0;
        uint32_t partitionIndex = 0;
        vk::DeviceAddress blasAddress = 0;
    };
    static_assert(sizeof(PtlasCachedState) == 64);

    // Must match shaders/passes/ptlas_build_ops.slang PtlasBuildOpsPushData (64 B)
    struct PtlasBuildOpsPushData
    {
        vk::DeviceAddress frameRoot = 0;
        vk::DeviceAddress instanceDescs = 0;
        vk::DeviceAddress cachedState = 0;
        vk::DeviceAddress writeInstances = 0;
        vk::DeviceAddress indirectOp = 0;
        vk::DeviceAddress indirectOpCount = 0;
        uint32_t rayInstanceCount = 0;
        uint32_t forceFullBuild = 0;
        uint32_t pad0 = 0;
        uint32_t pad1 = 0;
    };
    static_assert(sizeof(PtlasBuildOpsPushData) == 64);

    // Verify Vulkan PTLAS struct layouts match shaders/passes/ptlas_build_ops.slang bit-for-bit
    static_assert(sizeof(VkBuildPartitionedAccelerationStructureIndirectCommandNV) == 24);
    static_assert(offsetof(VkBuildPartitionedAccelerationStructureIndirectCommandNV, opType) == 0);
    static_assert(offsetof(VkBuildPartitionedAccelerationStructureIndirectCommandNV, argCount) == 4);
    static_assert(offsetof(VkBuildPartitionedAccelerationStructureIndirectCommandNV, argData) == 8);

    static_assert(sizeof(VkPartitionedAccelerationStructureWriteInstanceDataNV) == 104);
    static_assert(offsetof(VkPartitionedAccelerationStructureWriteInstanceDataNV, transform) == 0);
    static_assert(offsetof(VkPartitionedAccelerationStructureWriteInstanceDataNV, explicitAABB) == 48);
    static_assert(offsetof(VkPartitionedAccelerationStructureWriteInstanceDataNV, instanceID) == 72);
    static_assert(offsetof(VkPartitionedAccelerationStructureWriteInstanceDataNV, instanceMask) == 76);
    static_assert(offsetof(VkPartitionedAccelerationStructureWriteInstanceDataNV,
                           instanceContributionToHitGroupIndex) == 80);
    static_assert(offsetof(VkPartitionedAccelerationStructureWriteInstanceDataNV, instanceFlags) == 84);
    static_assert(offsetof(VkPartitionedAccelerationStructureWriteInstanceDataNV, instanceIndex) == 88);
    static_assert(offsetof(VkPartitionedAccelerationStructureWriteInstanceDataNV, partitionIndex) == 92);
    static_assert(offsetof(VkPartitionedAccelerationStructureWriteInstanceDataNV, accelerationStructure) == 96);

    [[nodiscard]] constexpr uint32_t divCeil(uint32_t n, uint32_t d) noexcept { return (n + d - 1u) / d; }

    [[nodiscard]] std::string formatByteSize(vk::DeviceSize bytes)
    {
        if (bytes >= 1024ull * 1024ull) {
            return std::format("{:.2f} MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
        }
        if (bytes >= 1024ull) {
            return std::format("{:.1f} KiB", static_cast<double>(bytes) / 1024.0);
        }
        return std::format("{} B", bytes);
    }
} // namespace

PtlasScene::PtlasScene(const Device& deviceIn, const VkAllocator& allocatorIn, RetireQueue& retireQueueIn) :
    device(deviceIn), allocator(allocatorIn), retireQueue(retireQueueIn)
{
}

PtlasScene::~PtlasScene()
{
    destroySceneBuffers();
    destroyReadbackBuffers();
}

void PtlasScene::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("PtlasScene::init");
    buildOpsShader = shaderObjects.createComputeShader("ptlas_build_ops.spv", "ptlasBuildOpsMain", "PtlasBuildOps");

    destroyReadbackBuffers();
    const vk::DeviceSize readbackBytes = sizeof(uint32_t) * 2u;
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        ReadbackSlot& slot = readbackSlots[i];
        createBuffer(readbackBytes, vk::BufferUsageFlagBits2::eTransferDst,
                     vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent |
                         vk::MemoryPropertyFlagBits::eHostCached,
                     slot.buffer, slot.memory, allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("PtlasReadback_{}", i),
                     VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
        VmaAllocationInfo allocInfo{};
        vmaGetAllocationInfo(allocator.allocator, slot.memory, &allocInfo);
        slot.mapped = allocInfo.pMappedData;
        if (slot.mapped != nullptr) {
            std::memset(slot.mapped, 0, readbackBytes);
        }
        slot.hasSubmitted = false;
        slot.submittedFullBuild = false;
    }
}

void PtlasScene::destroyReadbackBuffers() noexcept
{
    for (ReadbackSlot& slot : readbackSlots) {
        destroyVmaBuffer(allocator.allocator, slot.buffer, slot.memory);
        slot.mapped = nullptr;
        slot.hasSubmitted = false;
        slot.submittedFullBuild = false;
    }
}

void PtlasScene::retireSceneBuffers() noexcept
{
    retireQueue.retire(std::exchange(ptlasBuffer, nullptr), std::exchange(ptlasMemory, nullptr), kPtlasTracyName);
    ptlasAddress = 0;
    retireQueue.retire(std::exchange(scratchBuffer, nullptr), std::exchange(scratchMemory, nullptr),
                       kPtlasScratchTracyName);
    scratchAddress = 0;
    retireQueue.retire(std::exchange(rayInstancesBuffer, nullptr), std::exchange(rayInstancesMemory, nullptr),
                       kRayInstancesTracyName);
    rayInstancesAddr = 0;
    retireQueue.retire(std::exchange(cachedStateBuffer, nullptr), std::exchange(cachedStateMemory, nullptr));
    cachedStateAddress = 0;
    retireQueue.retire(std::exchange(writeInstancesBuffer, nullptr), std::exchange(writeInstancesMemory, nullptr));
    writeInstancesAddress = 0;
    retireQueue.retire(std::exchange(indirectOpBuffer, nullptr), std::exchange(indirectOpMemory, nullptr));
    indirectOpAddress = 0;
    retireQueue.retire(std::exchange(indirectOpCountBuffer, nullptr), std::exchange(indirectOpCountMemory, nullptr));
    indirectOpCountAddress = 0;
    retireQueue.retire(std::exchange(instanceDescs, HostBuffer{}));
    rayInstanceCount = 0;
    needsFullBuild = false;
}

void PtlasScene::destroySceneBuffers() noexcept
{
    destroyVmaBuffer(allocator.allocator, ptlasBuffer, ptlasMemory, kPtlasTracyName);
    ptlasAddress = 0;
    destroyVmaBuffer(allocator.allocator, scratchBuffer, scratchMemory, kPtlasScratchTracyName);
    scratchAddress = 0;
    destroyVmaBuffer(allocator.allocator, rayInstancesBuffer, rayInstancesMemory, kRayInstancesTracyName);
    rayInstancesAddr = 0;
    destroyVmaBuffer(allocator.allocator, cachedStateBuffer, cachedStateMemory);
    cachedStateAddress = 0;
    destroyVmaBuffer(allocator.allocator, writeInstancesBuffer, writeInstancesMemory);
    writeInstancesAddress = 0;
    destroyVmaBuffer(allocator.allocator, indirectOpBuffer, indirectOpMemory);
    indirectOpAddress = 0;
    destroyVmaBuffer(allocator.allocator, indirectOpCountBuffer, indirectOpCountMemory);
    indirectOpCountAddress = 0;
    destroyHostBuffer(allocator.allocator, instanceDescs, nullptr);
    rayInstanceCount = 0;
    needsFullBuild = false;
}

void PtlasScene::beginFrame(uint32_t frameSlot, const FrameData& frameData, const Scene& scene,
                            const AssetBuffers& assetBuffers)
{
    ZoneScopedN("PtlasScene::beginFrame");

    // Harvest op counts written by this frame slot on its previous completed turn (fence + timeline already waited).
    ReadbackSlot& slot = readbackSlots[frameSlot];
    if (slot.hasSubmitted && slot.mapped != nullptr) {
        std::array<uint32_t, 2> counts{};
        std::memcpy(counts.data(), slot.mapped, sizeof(counts));
        latestStats.lastUpdatedOps = counts[0];
        latestStats.lastIndirectOpCount = counts[1];
        latestStats.lastBuildWasFull = slot.submittedFullBuild;
        ++latestStats.completedUpdates;
#ifdef TRACY_ENABLE
        TracyPlot("RT/PtlasUpdatedOps", static_cast<int64_t>(latestStats.lastUpdatedOps));
#endif
    }

    if (builtSceneVersion != frameData.sceneVersion()) {
        rebuildForScene(frameData, scene, assetBuffers);
        builtSceneVersion = frameData.sceneVersion();
    }
}

void PtlasScene::rebuildForScene(const FrameData& frameData, const Scene& scene, const AssetBuffers& assetBuffers)
{
    ZoneScopedN("PtlasScene::rebuildForScene");

    // Retire old scene PTLAS buffers until in-flight frames complete instead of stalling with waitIdle()
    retireSceneBuffers();
    for (ReadbackSlot& slot : readbackSlots) {
        slot.hasSubmitted = false;
        slot.submittedFullBuild = false;
    }
    latestStats = PtlasStats{};

    const ObjectStorage& objects = scene.objectStorage;
    const GeometryStore& geometry = scene.geometryStore;
    const uint32_t entityCount = objects.size();
    if (entityCount == 0u || frameData.nodeInstanceCount == 0u) {
        return;
    }

    struct PendingInstance
    {
        PtlasInstanceDesc desc{};
        glm::vec3 worldCenter{0.0f};
    };

    std::vector<PendingInstance> pending;
    pending.reserve(frameData.nodeInstanceCount);

    glm::vec3 sceneMin{std::numeric_limits<float>::max()};
    glm::vec3 sceneMax{std::numeric_limits<float>::lowest()};

    for (EntityId id = 0; id < entityCount; ++id) {
        const ModelId modelId = objects.modelIds[id];
        if (modelId == kInvalidModelId || modelId >= assetBuffers.modelAllocations.size()) {
            continue;
        }
        const ModelAllocation& alloc = assetBuffers.modelAllocations[modelId];
        if (alloc.megaGeometry.primitiveBlasAddresses.empty()) {
            continue;
        }

        const glm::mat4 entityMatrix = computeModelMatrix(objects.transforms[id]);
        const uint32_t nodeBase = frameData.entityNodeInstanceFirst[id];

        for (uint32_t localNode = 0; localNode < alloc.nodes.count; ++localNode) {
            const uint32_t nodeInstanceIndex = nodeBase + localNode;
            const NodeDraw& node = geometry.nodeDraws[alloc.nodes.first + localNode];
            const glm::vec4 worldSphere = transformBoundingSphere(entityMatrix, node.boundingSphere);
            const glm::vec3 worldCenter = glm::vec3(worldSphere);

            for (uint32_t p = 0; p < node.primitiveCount; ++p) {
                const uint32_t globalPrimIndex = node.firstPrimitive + p;
                if (globalPrimIndex < alloc.primitives.first || globalPrimIndex >= alloc.primitives.end()) {
                    continue;
                }
                const uint32_t localPrimIndex = globalPrimIndex - alloc.primitives.first;
                if (localPrimIndex >= alloc.megaGeometry.primitiveBlasAddresses.size() ||
                    alloc.megaGeometry.primitiveBlasAddresses[localPrimIndex] == 0) {
                    continue;
                }

                PendingInstance entry{};
                entry.desc = PtlasInstanceDesc{
                    .entityIndex = id,
                    .modelIndex = modelId,
                    .nodeIndex = localNode,
                    .nodeInstanceIndex = nodeInstanceIndex,
                    .primitiveIndex = globalPrimIndex,
                    .partitionIndex = 0u,
                    .pad0 = 0,
                    .pad1 = 0,
                };
                entry.worldCenter = worldCenter;
                pending.push_back(entry);

                sceneMin = glm::min(sceneMin, worldCenter);
                sceneMax = glm::max(sceneMax, worldCenter);
            }
        }
    }

    if (pending.empty()) {
        return;
    }

    const uint32_t maxHwPartitions =
        std::max(1u, device.capabilities.partitionedAccelerationStructure.maxPartitionCount);
    const glm::vec3 sceneExtent = glm::max(sceneMax - sceneMin, glm::vec3(1e-3f));

    // Map instances onto a compact 3D spatial grid (only non-empty cells become partitions).
    // Moving one entity then rebuilds only its spatial partition in-place on async compute.
    std::unordered_map<uint32_t, uint32_t> cellToPartition;
    std::vector<uint32_t> partitionCounts;
    uint32_t globalCount = 0;

    std::vector<PtlasInstanceDesc> descs;
    descs.reserve(pending.size());

    for (const PendingInstance& item : pending) {
        PtlasInstanceDesc desc = item.desc;
        const glm::vec3 norm = glm::clamp((item.worldCenter - sceneMin) / sceneExtent, 0.0f, 0.999999f);
        const uint32_t cx = std::min(kSpatialGridDim - 1u, static_cast<uint32_t>(norm.x * kSpatialGridDim));
        const uint32_t cy = std::min(kSpatialGridDim - 1u, static_cast<uint32_t>(norm.y * kSpatialGridDim));
        const uint32_t cz = std::min(kSpatialGridDim - 1u, static_cast<uint32_t>(norm.z * kSpatialGridDim));
        const uint32_t cellKey = (cz * kSpatialGridDim + cy) * kSpatialGridDim + cx;

        auto it = cellToPartition.find(cellKey);
        if (it == cellToPartition.end()) {
            if (partitionCounts.size() < maxHwPartitions) {
                const uint32_t newPart = static_cast<uint32_t>(partitionCounts.size());
                it = cellToPartition.emplace(cellKey, newPart).first;
                partitionCounts.push_back(0u);
            } else {
                // Overflow past hardware partition limit routes into the global partition (~0u).
                desc.partitionIndex = VK_PARTITIONED_ACCELERATION_STRUCTURE_PARTITION_INDEX_GLOBAL_NV;
                ++globalCount;
                descs.push_back(desc);
                continue;
            }
        }
        desc.partitionIndex = it->second;
        ++partitionCounts[desc.partitionIndex];
        descs.push_back(desc);
    }

    const uint32_t partitionCount = std::max(1u, static_cast<uint32_t>(partitionCounts.size()));
    uint32_t maxInstancesPerPartition = 1u;
    for (uint32_t count : partitionCounts) {
        maxInstancesPerPartition = std::max(maxInstancesPerPartition, count);
    }

    rayInstanceCount = static_cast<uint32_t>(descs.size());
    ptlasFlags = vk::PartitionedAccelerationStructureFlagsNV{.enablePartitionTranslation = vk::False};
    inputInfo = vk::PartitionedAccelerationStructureInstancesInputNV{
        .pNext = &ptlasFlags,
        .flags = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace,
        .instanceCount = rayInstanceCount,
        .maxInstancePerPartitionCount = std::min(maxInstancesPerPartition, rayInstanceCount),
        .partitionCount = partitionCount,
        .maxInstanceInGlobalPartitionCount = globalCount,
    };

    const vk::AccelerationStructureBuildSizesInfoKHR sizeInfo =
        device.vkdevice.getPartitionedAccelerationStructuresBuildSizesNV(inputInfo);

    const vk::DeviceSize asAlign = 256u;
    const vk::DeviceSize scratchAlign = std::max<vk::DeviceSize>(
        256u, device.capabilities.accelerationStructure.minAccelerationStructureScratchOffsetAlignment);
    const vk::DeviceSize ptlasBytes = std::max<vk::DeviceSize>(sizeInfo.accelerationStructureSize, 256u);
    const vk::DeviceSize scratchBytes =
        std::max<vk::DeviceSize>(std::max(sizeInfo.buildScratchSize, sizeInfo.updateScratchSize), 256u);

    createBuffer(ptlasBytes,
                 vk::BufferUsageFlagBits2::eAccelerationStructureStorageKHR |
                     vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, ptlasBuffer, ptlasMemory, allocator.allocator,
                 device.vkdevice, device.queueFamilyIndices, "PTLAS", 0, asAlign);
    ptlasAddress = device.vkdevice.getBufferAddress({.buffer = *ptlasBuffer});
    tracyResourceAlloc(*ptlasBuffer, ptlasBytes, kPtlasTracyName);

    createBuffer(scratchBytes,
                 vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, scratchBuffer, scratchMemory, allocator.allocator,
                 device.vkdevice, device.queueFamilyIndices, "PtlasScratch", 0, scratchAlign);
    scratchAddress = device.vkdevice.getBufferAddress({.buffer = *scratchBuffer});
    tracyResourceAlloc(*scratchBuffer, scratchBytes, kPtlasScratchTracyName);

    const vk::DeviceSize rayInstancesBytes = sizeof(GpuRayInstance) * static_cast<vk::DeviceSize>(rayInstanceCount);
    createBuffer(rayInstancesBytes,
                 vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, rayInstancesBuffer, rayInstancesMemory, allocator.allocator,
                 device.vkdevice, device.queueFamilyIndices, "RayInstances");
    rayInstancesAddr = device.vkdevice.getBufferAddress({.buffer = *rayInstancesBuffer});
    tracyResourceAlloc(*rayInstancesBuffer, rayInstancesBytes, kRayInstancesTracyName);

    const vk::DeviceSize cachedStateBytes = sizeof(PtlasCachedState) * static_cast<vk::DeviceSize>(rayInstanceCount);
    createBuffer(cachedStateBytes,
                 vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, cachedStateBuffer, cachedStateMemory, allocator.allocator,
                 device.vkdevice, device.queueFamilyIndices, "PtlasCachedState");
    cachedStateAddress = device.vkdevice.getBufferAddress({.buffer = *cachedStateBuffer});

    const vk::DeviceSize writeInstancesBytes =
        sizeof(VkPartitionedAccelerationStructureWriteInstanceDataNV) * static_cast<vk::DeviceSize>(rayInstanceCount);
    createBuffer(writeInstancesBytes,
                 vk::BufferUsageFlagBits2::eStorageBuffer |
                     vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR |
                     vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, writeInstancesBuffer, writeInstancesMemory,
                 allocator.allocator, device.vkdevice, device.queueFamilyIndices, "PtlasWriteInstances", 0, 16u);
    writeInstancesAddress = device.vkdevice.getBufferAddress({.buffer = *writeInstancesBuffer});

    createBuffer(sizeof(VkBuildPartitionedAccelerationStructureIndirectCommandNV),
                 vk::BufferUsageFlagBits2::eStorageBuffer |
                     vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR |
                     vk::BufferUsageFlagBits2::eTransferDst | vk::BufferUsageFlagBits2::eTransferSrc |
                     vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, indirectOpBuffer, indirectOpMemory, allocator.allocator,
                 device.vkdevice, device.queueFamilyIndices, "PtlasIndirectOp", 0, 16u);
    indirectOpAddress = device.vkdevice.getBufferAddress({.buffer = *indirectOpBuffer});

    createBuffer(sizeof(uint32_t),
                 vk::BufferUsageFlagBits2::eStorageBuffer |
                     vk::BufferUsageFlagBits2::eAccelerationStructureBuildInputReadOnlyKHR |
                     vk::BufferUsageFlagBits2::eTransferDst | vk::BufferUsageFlagBits2::eTransferSrc |
                     vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, indirectOpCountBuffer, indirectOpCountMemory,
                 allocator.allocator, device.vkdevice, device.queueFamilyIndices, "PtlasIndirectOpCount", 0, 16u);
    indirectOpCountAddress = device.vkdevice.getBufferAddress({.buffer = *indirectOpCountBuffer});

    const vk::DeviceSize descsBytes = sizeof(PtlasInstanceDesc) * static_cast<vk::DeviceSize>(rayInstanceCount);
    instanceDescs = createHostBuffer(descsBytes, allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                                     "PtlasInstanceDescs", nullptr);
    std::memcpy(instanceDescs.mapped, descs.data(), descsBytes);

    needsFullBuild = true;
    latestStats = PtlasStats{
        .valid = true,
        .rayInstanceCount = rayInstanceCount,
        .partitionCount = partitionCount,
        .maxInstancesPerPartition = inputInfo.maxInstancePerPartitionCount,
        .globalPartitionCapacity = globalCount,
        .lastUpdatedOps = 0,
        .lastIndirectOpCount = 0,
        .lastBuildWasFull = true,
        .completedUpdates = 0,
        .ptlasBytes = ptlasBytes,
        .scratchBytes = scratchBytes,
    };

    logInfo(std::format("PTLAS layout ready: {} instances across {} static partition(s) (max {}/part, global={}) | "
                        "AS={} scratch={}",
                        rayInstanceCount, partitionCount, inputInfo.maxInstancePerPartitionCount, globalCount,
                        formatByteSize(ptlasBytes), formatByteSize(scratchBytes)),
            "PtlasScene");
}

void PtlasScene::recordUpdate(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot,
                              vk::DeviceAddress frameRootAddress, [[maybe_unused]] VkTracyContext* tracyCtx)
{
    ZoneScopedN("PtlasScene::recordUpdate");
    if (!isValid() || *buildOpsShader == nullptr) {
        return;
    }

#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
#endif

    const bool fullBuild = needsFullBuild;
    needsFullBuild = false;

    // Order prior frame's RT reads / AS build / readback copy before resetting indirect ops and updating in-place.
    const vk::MemoryBarrier2 preBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader |
            vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR | vk::PipelineStageFlagBits2::eCopy,
        .srcAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
            vk::AccessFlagBits2::eAccelerationStructureReadKHR | vk::AccessFlagBits2::eAccelerationStructureWriteKHR |
            vk::AccessFlagBits2::eTransferRead,
        .dstStageMask = vk::PipelineStageFlagBits2::eAllTransfer | vk::PipelineStageFlagBits2::eComputeShader |
            vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
        .dstAccessMask = vk::AccessFlagBits2::eTransferWrite | vk::AccessFlagBits2::eShaderRead |
            vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eAccelerationStructureReadKHR |
            vk::AccessFlagBits2::eAccelerationStructureWriteKHR,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &preBarrier});

    // Reset indirect WRITE_INSTANCE header (argCount = 0) and op count (0) via VK_KHR_device_address_commands.
    const VkBuildPartitionedAccelerationStructureIndirectCommandNV initOp{
        .opType = VK_PARTITIONED_ACCELERATION_STRUCTURE_OP_TYPE_WRITE_INSTANCE_NV,
        .argCount = 0u,
        .argData = {.startAddress = writeInstancesAddress,
                    .strideInBytes = sizeof(VkPartitionedAccelerationStructureWriteInstanceDataNV)},
    };
    cmd.updateMemoryKHR(vk::DeviceAddressRangeKHR{.address = indirectOpAddress, .size = sizeof(initOp)},
                        vk::AddressCommandFlagBitsKHR::eStorageBufferUsage,
                        vk::ArrayProxy<const VkBuildPartitionedAccelerationStructureIndirectCommandNV>(initOp));
    cmd.fillMemoryKHR(vk::DeviceAddressRangeKHR{.address = indirectOpCountAddress, .size = sizeof(uint32_t)},
                      vk::AddressCommandFlagBitsKHR::eStorageBufferUsage, 0u);

    const vk::MemoryBarrier2 initToOpsBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eAllTransfer,
        .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &initToOpsBarrier});

    // 1. Emit changed VkPartitionedAccelerationStructureWriteInstanceDataNV rows + update GpuRayInstance[].
    {
        ZoneScopedN("PtlasOps");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZonePtlasOps, *cmd, "GPU_PtlasOps", gpuTrace);
#endif
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *buildOpsShader);
        const PtlasBuildOpsPushData push{
            .frameRoot = frameRootAddress,
            .instanceDescs = instanceDescs.address,
            .cachedState = cachedStateAddress,
            .writeInstances = writeInstancesAddress,
            .indirectOp = indirectOpAddress,
            .indirectOpCount = indirectOpCountAddress,
            .rayInstanceCount = rayInstanceCount,
            .forceFullBuild = fullBuild ? 1u : 0u,
            .pad0 = 0u,
            .pad1 = 0u,
        };
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
        cmd.dispatch(divCeil(rayInstanceCount, kWorkgroupSize), 1u, 1u);
    }

    // 2. Make GPU-written op header, count, and write-instance payload visible to AS build + readback copy.
    const vk::MemoryBarrier2 opsToBuildBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR | vk::PipelineStageFlagBits2::eCopy,
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eAccelerationStructureReadKHR |
            vk::AccessFlagBits2::eTransferRead,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &opsToBuildBarrier});

    ReadbackSlot& readback = readbackSlots[frameSlot];
    if (*readback.buffer != nullptr) {
        const vk::BufferCopy argCountCopy{
            .srcOffset = offsetof(VkBuildPartitionedAccelerationStructureIndirectCommandNV, argCount),
            .dstOffset = 0,
            .size = sizeof(uint32_t),
        };
        const vk::BufferCopy opCountCopy{
            .srcOffset = 0,
            .dstOffset = sizeof(uint32_t),
            .size = sizeof(uint32_t),
        };
        cmd.copyBuffer(*indirectOpBuffer, *readback.buffer, argCountCopy);
        cmd.copyBuffer(*indirectOpCountBuffer, *readback.buffer, opCountCopy);
        readback.hasSubmitted = true;
        readback.submittedFullBuild = fullBuild;
    }

    // 3. Full build on scene topology change (src = 0); in-place update otherwise (src = dst, 0 ops on static frames).
    {
        ZoneScopedN("PtlasUpdate");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZonePtlasUpdate, *cmd, "GPU_PtlasUpdate", gpuTrace);
#endif
        vk::PartitionedAccelerationStructureInstancesInputNV liveInput = inputInfo;
        liveInput.pNext = &ptlasFlags;
        const vk::BuildPartitionedAccelerationStructureInfoNV buildInfo{
            .input = liveInput,
            .srcAccelerationStructureData = fullBuild ? vk::DeviceAddress{0} : ptlasAddress,
            .dstAccelerationStructureData = ptlasAddress,
            .scratchData = scratchAddress,
            .srcInfos = indirectOpAddress,
            .srcInfosCount = indirectOpCountAddress,
        };
        cmd.buildPartitionedAccelerationStructuresNV(buildInfo);
    }

    // 4. Publish updated PTLAS + GpuRayInstance[] to downstream compute RayQuery consumers.
    const vk::MemoryBarrier2 postBuildBarrier{
        .srcStageMask =
            vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR | vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eAccelerationStructureWriteKHR | vk::AccessFlagBits2::eShaderWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eAccelerationStructureReadKHR | vk::AccessFlagBits2::eShaderRead,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &postBuildBarrier});
}
