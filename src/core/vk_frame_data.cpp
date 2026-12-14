#include "vk_frame_data.hpp"
#include "static_headers/logger.hpp"
#include "util/vk_tracy.hpp"

#include <algorithm>
#include <format>
#include <utility>

namespace
{
    constexpr const char* kInstanceUboTracyName = "GPU/InstanceUBO";
    constexpr const char* kNodeInstanceTracyName = "GPU/NodeInstances";
    constexpr const char* kNodeInstanceLinksTracyName = "GPU/NodeInstanceLinks";
} // namespace

FrameData::FrameData(const Device& device, const VkAllocator& allocator, const AssetBuffers& assetBuffers,
                     ObjectStorage& objectStorage, const LightStore& lightStore, const Camera& camera,
                     RetireQueue& retireQueue) :
    device(device), allocator(allocator), assetBuffers(assetBuffers), objectStorage(objectStorage),
    lightStore(lightStore), camera(camera), retireQueue(retireQueue)
{
}

FrameData::~FrameData()
{
    destroyInstanceUboBuffers();
    destroyNodeInstanceBuffers();
    destroyHostBuffer(allocator.allocator, nodeInstanceLinks, kNodeInstanceLinksTracyName);
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        destroyHostBuffer(allocator.allocator, frameRoots[i], nullptr);
    }
}

void FrameData::destroyNodeInstanceBuffers()
{
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        destroyVmaBuffer(allocator.allocator, nodeInstanceBuffers[i], nodeInstanceMemories[i], kNodeInstanceTracyName);
        nodeInstanceAddresses[i] = 0;
    }
}

void FrameData::init()
{
    logInfo("init() started", "FrameData");
    ensureInstanceCapacity(std::max(objectStorage.size(), 1u));
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        frameRoots[i] = createHostBuffer(sizeof(GpuFrameRoot), allocator.allocator, device.vkdevice,
                                         device.queueFamilyIndices, std::format("FrameRoot_{}", i), nullptr);
    }
    rebuildNodeInstanceLayout();
}

void FrameData::destroyInstanceUboBuffers()
{
    ZoneScopedN("FrameData::destroyInstanceUboBuffers");
    for (HostBuffer& ubo : instanceUbos) {
        destroyHostBuffer(allocator.allocator, ubo, kInstanceUboTracyName);
    }
    instanceCapacity = 0;
}

void FrameData::ensureInstanceCapacity(uint32_t entityCount)
{
    if (entityCount <= instanceCapacity) {
        return;
    }

    ZoneScopedN("FrameData::ensureInstanceCapacity");
    // headroom so interactive loads do not reallocate every time
    const uint32_t newCapacity = std::max(entityCount, instanceCapacity * 2);
    logInfo(std::format("Growing instance GpuObjectUB capacity {} -> {}", instanceCapacity, newCapacity), "FrameData");

    for (HostBuffer& ubo : instanceUbos) {
        retireQueue.retire(std::exchange(ubo, HostBuffer{}), kInstanceUboTracyName);
    }
    instanceCapacity = newCapacity;

    const vk::DeviceSize bufferSize = sizeof(GpuObjectUB) * static_cast<vk::DeviceSize>(instanceCapacity);
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        instanceUbos[i] = createHostBuffer(bufferSize, allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                                           std::format("InstanceObjectUB_{}", i), kInstanceUboTracyName);
    }
}

void FrameData::rebuildNodeInstanceLayout()
{
    entityNodeInstanceFirst.resize(objectStorage.size());
    uint32_t rows = 0;
    for (EntityId id = 0; id < objectStorage.size(); ++id) {
        entityNodeInstanceFirst[id] = rows;
        const ModelId modelId = objectStorage.modelIds[id];
        if (modelId != kInvalidModelId) {
            rows += assetBuffers.modelAllocations[modelId].nodes.count;
        }
    }
    nodeInstanceCount = rows;
    ++layoutVersion;
    const uint32_t linksCapacity = std::max(rows, 1u);
    if (rows > nodeInstanceCapacity || nodeInstanceMemories[0] == nullptr) {
        nodeInstanceCapacity = std::max({rows, nodeInstanceCapacity * 2, 1u});
        logInfo(std::format("node instances: {} rows, capacity {}", rows, nodeInstanceCapacity), "FrameData");
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            retireQueue.retire(std::move(nodeInstanceBuffers[i]), std::exchange(nodeInstanceMemories[i], nullptr),
                               kNodeInstanceTracyName);
            nodeInstanceAddresses[i] = 0;
        }

        const vk::DeviceSize bufferSize = sizeof(GpuNodeInstance) * static_cast<vk::DeviceSize>(nodeInstanceCapacity);
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            createBuffer(
                bufferSize, vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                vk::MemoryPropertyFlagBits::eDeviceLocal, nodeInstanceBuffers[i], nodeInstanceMemories[i],
                allocator.allocator, device.vkdevice, device.queueFamilyIndices, std::format("NodeInstances_{}", i));
            nodeInstanceAddresses[i] = device.vkdevice.getBufferAddress({.buffer = *nodeInstanceBuffers[i]});
        }
    }

    // Always allocate a fresh link table and retire the previous one so in-flight scene_update never reads overwritten
    // rows
    retireQueue.retire(std::exchange(nodeInstanceLinks, HostBuffer{}), kNodeInstanceLinksTracyName);
    nodeInstanceLinks =
        createHostBuffer(sizeof(GpuNodeInstanceLink) * static_cast<vk::DeviceSize>(linksCapacity), allocator.allocator,
                         device.vkdevice, device.queueFamilyIndices, "NodeInstanceLinks", kNodeInstanceLinksTracyName);

    // rewrite the static entity->node link table once on scene changes; GPU scene_update computes transforms each frame
    auto* links = static_cast<GpuNodeInstanceLink*>(nodeInstanceLinks.mapped);
    for (EntityId id = 0; id < objectStorage.size(); ++id) {
        const ModelId modelId = objectStorage.modelIds[id];
        if (modelId == kInvalidModelId) {
            continue;
        }
        const uint32_t count = assetBuffers.modelAllocations[modelId].nodes.count;
        const uint32_t base = entityNodeInstanceFirst[id];
        for (uint32_t k = 0; k < count; ++k) {
            links[base + k] = GpuNodeInstanceLink{
                .entityIndex = id,
                .modelIndex = modelId,
                .nodeIndex = k,
                .pad0 = 0,
            };
        }
    }
}

void FrameData::writeFrameRoot(uint32_t frameSlot, const GpuDebugView& debugView,
                               vk::DeviceAddress visibleMeshletsAddress, vk::DeviceAddress targetsAddress,
                               uint32_t frameIndex, vk::DeviceAddress tlasAddress,
                               vk::DeviceAddress rayInstancesAddress, uint32_t rayInstanceCount,
                               vk::DeviceAddress exposureBufferAddress)
{
    *static_cast<GpuFrameRoot*>(frameRoots[frameSlot].mapped) = GpuFrameRoot{
        .camera = camera.cameraBufferAddresses[frameSlot],
        .instances = instanceUbos[frameSlot].address,
        .models = assetBuffers.modelTableAddress(),
        .primitives = assetBuffers.asset(AssetBuffer::Primitives).address,
        .materials = assetBuffers.asset(AssetBuffer::Materials).address,
        .pbrExtensions = assetBuffers.asset(AssetBuffer::PbrExt).address,
        .lights = assetBuffers.asset(AssetBuffer::Lights).address,
        .tlas = tlasAddress,
        .nodeInstances = nodeInstanceAddresses[frameSlot],
        .targets = targetsAddress,
        .visibleMeshlets = visibleMeshletsAddress,
        .rayInstances = rayInstancesAddress,
        .exposureBuffer = exposureBufferAddress,
        .lightCount = lightStore.uploadedCount(),
        .instanceCount = objectStorage.size(),
        .primitiveCount = assetBuffers.uploadedCount(AssetBuffer::Primitives),
        .nodeInstanceCount = nodeInstanceCount,
        .rayInstanceCount = rayInstanceCount,
        .frameIndex = frameIndex,
        .debugView = debugView,
    };
}

void FrameData::updateFrame(uint32_t frameSlot, const GpuDebugView& debugView, vk::DeviceAddress visibleMeshletsAddress,
                            vk::DeviceAddress targetsAddress, uint32_t frameIndex, vk::DeviceAddress tlasAddress,
                            vk::DeviceAddress rayInstancesAddress, uint32_t rayInstanceCount,
                            vk::DeviceAddress exposureBufferAddress)
{
    ZoneScopedN("FrameData::updateFrame");
    ensureInstanceCapacity(objectStorage.size());
    writeFrameRoot(frameSlot, debugView, visibleMeshletsAddress, targetsAddress, frameIndex, tlasAddress,
                   rayInstancesAddress, rayInstanceCount, exposureBufferAddress);

    // write-combined memory: whole rows, never read back; GPU scene_update expands into GpuNodeInstance[]
    auto* instances = static_cast<GpuObjectUB*>(instanceUbos[frameSlot].mapped);
    for (EntityId id = 0; id < objectStorage.size(); ++id) {
        const glm::mat4 model = computeModelMatrix(objectStorage.transforms[id]);
        instances[id] = GpuObjectUB{
            .modelMatrix = model,
            .prevModelMatrix = objectStorage.prevModelMatrices[id],
            .boundingSphere = transformBoundingSphere(model, objectStorage.localBounds[id]),
            // entities loaded from one file share its model
            .modelIndex = objectStorage.modelIds[id],
            .instanceFlags = objectStorage.flags[id],
            .pad0 = 0,
            .pad1 = 0,
        };
        objectStorage.prevModelMatrices[id] = model;
    }
}

void FrameData::tracyPlotResources() const
{
#ifdef TRACY_ENABLE
    uint32_t activeEntities = 0;
    uint32_t activeMeshlets = 0;
    for (EntityId id = 0; id < objectStorage.size(); ++id) {
        if ((objectStorage.flags[id] & EntityFlag::Active) == 0) {
            continue;
        }
        ++activeEntities;
        activeMeshlets += objectStorage.meshletDraws[id].meshletCount;
    }

    TracyPlot("Vulkan/EntityCount", static_cast<double>(objectStorage.size()));
    TracyPlot("Vulkan/ActiveEntities", static_cast<double>(activeEntities));
    TracyPlot("Vulkan/ActiveMeshlets", static_cast<double>(activeMeshlets));
    TracyPlot("Vulkan/InstanceCapacity", static_cast<double>(instanceCapacity));
    TracyPlot("Vulkan/NodeInstanceCount", static_cast<double>(nodeInstanceCount));
    TracyPlot("Vulkan/InstanceUboBytes", static_cast<double>(sizeof(GpuObjectUB) * instanceCapacity));
#endif
}
