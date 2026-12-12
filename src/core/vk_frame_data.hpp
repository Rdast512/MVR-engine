#pragma once
#include <array>
#include <cstdint>
#include <vector>
#include "../Constants.h"
#include "../scene/vk_camera.hpp"
#include "../util/vk_utils.hpp"
#include "light_store.hpp"
#include "object_storage.hpp"
#include "types.hpp"
#include "vk_allocator.hpp"
#include "vk_asset_buffers.hpp"
#include "vk_device.hpp"

// Per-frame-in-flight CPU-written GPU buffers: GpuFrameRoot, GpuObjectUB instances, GpuNodeInstance, GpuDrawRecord.
class FrameData
{
public:
    FrameData(const Device& device, const VkAllocator& allocator, const AssetBuffers& assetBuffers,
              ObjectStorage& objectStorage, const LightStore& lightStore, const Camera& camera);
    ~FrameData();

    FrameData(const FrameData&) = delete;
    FrameData& operator=(const FrameData&) = delete;
    FrameData(FrameData&&) = delete;
    FrameData& operator=(FrameData&&) = delete;

    void init();
    // grows/recreates the per-frame GpuObjectUB arrays to fit entityCount entries (GPU idle or before writes)
    void ensureInstanceCapacity(uint32_t entityCount);
    // entity-major node-instance rows; grows the per-frame buffers (GPU idle)
    void rebuildNodeInstanceLayout();
    // count rows of this frame slot's draw-record buffer, grown if needed (the slot must not be in flight)
    [[nodiscard]] GpuDrawRecord* mapDrawRecords(uint32_t frameSlot, uint32_t count);
    // debugView: DebugViewSettings::packGpu() of the frame being recorded
    void updateFrame(uint32_t frameSlot, const GpuDebugView& debugView, vk::DeviceAddress visibleMeshletsAddress = 0);

    void tracyPlotResources() const;

    [[nodiscard]] vk::DeviceAddress frameRootAddress(uint32_t frameSlot) const noexcept
    {
        return frameRoots[frameSlot].address;
    }
    [[nodiscard]] vk::DeviceAddress nodeInstanceLinksAddress() const noexcept { return nodeInstanceLinks.address; }
    [[nodiscard]] vk::Buffer nodeInstanceBuffer(uint32_t frameSlot) const noexcept
    {
        return *nodeInstanceBuffers[frameSlot];
    }
    [[nodiscard]] uint64_t sceneVersion() const noexcept { return layoutVersion; }

    // first node-instance row per entity (entity-major); rebuilt whenever entities or models change
    std::vector<uint32_t> entityNodeInstanceFirst;
    uint32_t nodeInstanceCount = 0;

private:
    void destroyInstanceUboBuffers();
    void destroyNodeInstanceBuffers();
    void writeFrameRoot(uint32_t frameSlot, const GpuDebugView& debugView, vk::DeviceAddress visibleMeshletsAddress);

    const Device& device;
    const VkAllocator& allocator;
    const AssetBuffers& assetBuffers;
    ObjectStorage& objectStorage;
    const LightStore& lightStore;
    const Camera& camera;

    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> instanceUbos;
    uint32_t instanceCapacity = 0;
    // static entity->node links written on scene changes; scene_update.slang writes DeviceOnly nodeInstanceBuffers
    HostBuffer nodeInstanceLinks;
    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> nodeInstanceBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> nodeInstanceMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> nodeInstanceAddresses{};
    uint32_t nodeInstanceCapacity = 0;
    uint64_t layoutVersion = 0;
    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> drawRecordBuffers;
    std::array<uint32_t, MAX_FRAMES_IN_FLIGHT> drawRecordCapacity{};
    std::array<uint32_t, MAX_FRAMES_IN_FLIGHT> drawRecordCount{};
    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> frameRoots;
};
