#include "vk_frame_data.hpp"
#include "static_headers/logger.hpp"
#include "util/vk_tracy.hpp"

#include <algorithm>
#include <format>

namespace
{
    constexpr const char* kInstanceUboTracyName = "GPU/InstanceUBO";
    constexpr const char* kNodeInstanceTracyName = "GPU/NodeInstances";
    constexpr const char* kDrawRecordTracyName = "GPU/DrawRecords";
} // namespace

FrameData::FrameData(const Device& device, const VkAllocator& allocator, const AssetBuffers& assetBuffers,
                     ObjectStorage& objectStorage, const GeometryStore& geometryStore, const LightStore& lightStore,
                     const Camera& camera) :
    device(device), allocator(allocator), assetBuffers(assetBuffers), objectStorage(objectStorage),
    geometryStore(geometryStore), lightStore(lightStore), camera(camera)
{
}

FrameData::~FrameData()
{
    destroyInstanceUboBuffers();
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        destroyHostBuffer(allocator.allocator, frameRoots[i], nullptr);
        destroyHostBuffer(allocator.allocator, nodeInstanceBuffers[i], kNodeInstanceTracyName);
        destroyHostBuffer(allocator.allocator, drawRecordBuffers[i], kDrawRecordTracyName);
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

    destroyInstanceUboBuffers();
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
    if (rows <= nodeInstanceCapacity && nodeInstanceBuffers[0].memory != nullptr) {
        return;
    }
    // callers hold the GPU idle, so every frame slot can be replaced
    nodeInstanceCapacity = std::max({rows, nodeInstanceCapacity * 2, 1u});
    logInfo(std::format("node instances: {} rows, capacity {}", rows, nodeInstanceCapacity), "FrameData");
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        destroyHostBuffer(allocator.allocator, nodeInstanceBuffers[i], kNodeInstanceTracyName);
        nodeInstanceBuffers[i] = createHostBuffer(
            sizeof(GpuNodeInstance) * static_cast<vk::DeviceSize>(nodeInstanceCapacity), allocator.allocator,
            device.vkdevice, device.queueFamilyIndices, std::format("NodeInstances_{}", i), kNodeInstanceTracyName);
    }
}

GpuDrawRecord* FrameData::mapDrawRecords(uint32_t frameSlot, uint32_t count)
{
    if (count > drawRecordCapacity[frameSlot] || drawRecordBuffers[frameSlot].memory == nullptr) {
        // only this slot is replaced; its previous frame finished before recording started
        drawRecordCapacity[frameSlot] = std::max({count, drawRecordCapacity[frameSlot] * 2, 64u});
        destroyHostBuffer(allocator.allocator, drawRecordBuffers[frameSlot], kDrawRecordTracyName);
        drawRecordBuffers[frameSlot] = createHostBuffer(
            sizeof(GpuDrawRecord) * static_cast<vk::DeviceSize>(drawRecordCapacity[frameSlot]), allocator.allocator,
            device.vkdevice, device.queueFamilyIndices, std::format("DrawRecords_{}", frameSlot), kDrawRecordTracyName);
    }
    drawRecordCount[frameSlot] = count;
    return static_cast<GpuDrawRecord*>(drawRecordBuffers[frameSlot].mapped);
}

void FrameData::writeFrameRoot(uint32_t frameSlot, const GpuDebugView& debugView)
{
    *static_cast<GpuFrameRoot*>(frameRoots[frameSlot].mapped) = GpuFrameRoot{
        .camera = camera.cameraBufferAddresses[frameSlot],
        .instances = instanceUbos[frameSlot].address,
        .models = assetBuffers.modelTableAddress(),
        .primitives = assetBuffers.asset(AssetBuffer::Primitives).address,
        .materials = assetBuffers.asset(AssetBuffer::Materials).address,
        .pbrExtensions = assetBuffers.asset(AssetBuffer::PbrExt).address,
        .lights = assetBuffers.asset(AssetBuffer::Lights).address,
        .tlas = 0,
        .nodeInstances = nodeInstanceBuffers[frameSlot].address,
        .drawRecords = drawRecordBuffers[frameSlot].address,
        .lightCount = lightStore.uploadedCount(),
        .instanceCount = objectStorage.size(),
        .primitiveCount = assetBuffers.uploadedCount(AssetBuffer::Primitives),
        .nodeInstanceCount = nodeInstanceCount,
        .drawRecordCount = drawRecordCount[frameSlot],
        .pad0 = 0,
        .debugView = debugView,
    };
}

void FrameData::writeNodeInstances(uint32_t frameSlot)
{
    ZoneScopedN("FrameData::writeNodeInstances");
    // write-combined memory: whole rows, never read back
    auto* rows = static_cast<GpuNodeInstance*>(nodeInstanceBuffers[frameSlot].mapped);
    const auto entityCount = static_cast<EntityId>(entityNodeInstanceFirst.size());
    for (EntityId id = 0; id < entityCount; ++id) {
        const ModelId modelId = objectStorage.modelIds[id];
        if (modelId == kInvalidModelId || (objectStorage.flags[id] & EntityFlag::Active) == 0) {
            continue;
        }
        const glm::mat4 entityMatrix = computeModelMatrix(objectStorage.transforms[id]);
        const glm::mat4& prevEntityMatrix = objectStorage.prevModelMatrices[id];
        const ElementRange nodes = assetBuffers.modelAllocations[modelId].nodes;
        for (uint32_t k = 0; k < nodes.count; ++k) {
            const NodeDraw& node = geometryStore.nodeDraws[nodes.first + k];
            const glm::mat4 world = entityMatrix * node.localToModel;
            // the entity transform can mirror too, so winding follows the combined matrix
            const bool isMirrored = glm::determinant(glm::mat3(world)) < 0.0f;
            rows[entityNodeInstanceFirst[id] + k] = GpuNodeInstance{
                .worldMatrix = world,
                .prevWorldMatrix = prevEntityMatrix * node.localToModel,
                .boundingSphere = transformBoundingSphere(entityMatrix, node.boundingSphere),
                .entityIndex = id,
                .modelIndex = modelId,
                .nodeIndex = k,
                .flags = (node.flags & ~NodeFlag::FlipWinding) | (isMirrored ? NodeFlag::FlipWinding : 0u),
            };
        }
    }
}

void FrameData::updateFrame(uint32_t frameSlot, const GpuDebugView& debugView)
{
    ZoneScopedN("FrameData::updateFrame");
    ensureInstanceCapacity(objectStorage.size());
    writeFrameRoot(frameSlot, debugView);
    // reads prevModelMatrices before the entity loop below advances them
    writeNodeInstances(frameSlot);

    // write-combined memory: whole rows, never read back
    auto* instances = static_cast<GpuObjectUB*>(instanceUbos[frameSlot].mapped);
    for (EntityId id = 0; id < objectStorage.size(); ++id) {
        if ((objectStorage.flags[id] & EntityFlag::Active) == 0) {
            continue;
        }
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
