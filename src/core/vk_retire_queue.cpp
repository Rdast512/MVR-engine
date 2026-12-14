#include "vk_retire_queue.hpp"

#include "../static_headers/logger.hpp"
#include "../util/vk_tracy.hpp"

#include <format>

RetireQueue::RetireQueue(const VkAllocator& allocatorIn, const FrameSync& frameSyncIn) :
    allocator(allocatorIn), frameSync(frameSyncIn)
{
}

RetireQueue::~RetireQueue() { flushAll(); }

void RetireQueue::collect()
{
    ZoneScopedN("RetireQueue::collect");
    if (!entries.empty()) {
        const uint64_t completed = frameSync.completedFrameTimeline();
        while (!entries.empty() && entries.front().timelineValue <= completed) {
            Entry entry = std::move(entries.front());
            entries.pop_front();
            entry.action.run();
            ++totalCollected;
        }
    }
#ifdef TRACY_ENABLE
    TracyPlot("Upload/RetireQueueSize", static_cast<int64_t>(entries.size()));
#endif
}

void RetireQueue::flushAll()
{
    ZoneScopedN("RetireQueue::flushAll");
    const size_t drained = entries.size();
    while (!entries.empty()) {
        Entry entry = std::move(entries.front());
        entries.pop_front();
        entry.action.run();
        ++totalCollected;
    }
    if (drained > 0u) {
        logDebug(std::format("RetireQueue flushed {} pending entries (total retired={} collected={})", drained,
                             totalRetired, totalCollected),
                 "RetireQueue");
    }
#ifdef TRACY_ENABLE
    TracyPlot("Upload/RetireQueueSize", static_cast<int64_t>(0));
#endif
}

void RetireQueue::retire(GpuBuffer&& buffer, const char* tracyName)
{
    retireAfter(currentTimeline(), std::move(buffer), tracyName);
}

void RetireQueue::retireAfter(uint64_t timelineValue, GpuBuffer&& buffer, const char* tracyName)
{
    if (!buffer.isValid()) {
        return;
    }
    const VmaAllocator vma = allocator.allocator;
    retireAfter(timelineValue,
                [vma, buf = std::move(buffer), tracyName]() mutable { destroyGpuBuffer(vma, buf, tracyName); });
}

void RetireQueue::retire(HostBuffer&& buffer, const char* tracyName)
{
    if (buffer.memory == nullptr && *buffer.buffer == nullptr) {
        return;
    }
    const VmaAllocator vma = allocator.allocator;
    retireAfter(currentTimeline(),
                [vma, buf = std::move(buffer), tracyName]() mutable { destroyHostBuffer(vma, buf, tracyName); });
}

void RetireQueue::retire(vk::raii::Buffer&& buffer, VmaAllocation memory, const char* tracyName)
{
    if (memory == nullptr && *buffer == nullptr) {
        return;
    }
    const VmaAllocator vma = allocator.allocator;
    retireAfter(currentTimeline(), [vma, buf = std::move(buffer), memory, tracyName]() mutable
                { destroyVmaBuffer(vma, buf, memory, tracyName); });
}

void RetireQueue::retire(vk::raii::ImageView&& view, vk::raii::Image&& image, VmaAllocation memory,
                         const char* tracyName)
{
    if (memory == nullptr && *image == nullptr && *view == nullptr) {
        return;
    }
    const VmaAllocator vma = allocator.allocator;
    retireAfter(currentTimeline(),
                [vma, v = std::move(view), img = std::move(image), memory, tracyName]() mutable
                {
                    v = nullptr;
                    destroyVmaImage(vma, img, memory, tracyName);
                });
}

void RetireQueue::retire(vk::raii::Image&& image, VmaAllocation memory, const char* tracyName)
{
    if (memory == nullptr && *image == nullptr) {
        return;
    }
    const VmaAllocator vma = allocator.allocator;
    retireAfter(currentTimeline(), [vma, img = std::move(image), memory, tracyName]() mutable
                { destroyVmaImage(vma, img, memory, tracyName); });
}

void RetireQueue::retire(StagingBuffer&& staging)
{
    if (!staging.isValid()) {
        return;
    }
    retireAfter(currentTimeline(), [s = std::move(staging)]() mutable { s = StagingBuffer{}; });
}

void RetireQueue::retire(TextureAsset&& asset, DescriptorManager& descriptorManager)
{
    const VmaAllocator vma = allocator.allocator;
    const uint32_t heapIndex = asset.descriptorHeapIndex;
    retireAfter(currentTimeline(),
                [vma, tex = std::move(asset), &descriptorManager, heapIndex]() mutable
                {
                    tex.textureImageView = nullptr;
                    destroyVmaImage(vma, tex.textureImage, tex.textureImageMemory, "GPU/Textures");
                    if (heapIndex != kNoneIndex) {
                        descriptorManager.freeImageDescriptor(heapIndex);
                    }
                });
}

void RetireQueue::retire(ModelMegaGeometry&& megaGeometry, ModelOmmData&& ommData)
{
    if (megaGeometry.totalGpuBytes() == 0u && ommData.totalGpuBytes() == 0u && ommData.totalUniqueOmms == 0u) {
        return;
    }
    retireAfter(currentTimeline(),
                [mg = std::move(megaGeometry), omm = std::move(ommData)]() mutable
                {
                    // CLAS references OMMs; destroy megaGeometry strictly before ommData
                    mg = ModelMegaGeometry{};
                    omm = ModelOmmData{};
                });
}

void RetireQueue::retireImageDescriptor(DescriptorManager& descriptorManager, uint32_t heapIndex)
{
    if (heapIndex == kNoneIndex) {
        return;
    }
    retireAfter(currentTimeline(),
                [&descriptorManager, heapIndex]() { descriptorManager.freeImageDescriptor(heapIndex); });
}

void RetireQueue::retireMaterialRows(MaterialStore& materialStore, std::vector<uint32_t> materialRows,
                                     std::vector<uint32_t> extensionRows)
{
    if (materialRows.empty() && extensionRows.empty()) {
        return;
    }
    retireAfter(currentTimeline(),
                [&materialStore, matRows = std::move(materialRows), extRows = std::move(extensionRows)]()
                { materialStore.reclaimRetired(matRows, extRows); });
}
