#pragma once

#include "../rt/vk_mega_geometry.hpp"
#include "../rt/vk_omm.hpp"
#include "../util/vk_utils.hpp"
#include "material_store.hpp"
#include "types.hpp"
#include "vk_allocator.hpp"
#include "vk_descriptors.hpp"
#include "vk_frame_sync.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <utility>
#include <vector>
#include <vulkan/vulkan_raii.hpp>

// Timeline-keyed deferred destruction queue (M7.1 / X5).
// Holds retired GPU buffers, images, CLAS/BLAS/OMMs, staging buffers, and R5 descriptor/material slots
// until the frame timeline semaphore passes the last submitted frame that could still reference them.
class RetireQueue
{
public:
    RetireQueue(const VkAllocator& allocator, const FrameSync& frameSync);
    ~RetireQueue();

    RetireQueue(const RetireQueue&) = delete;
    RetireQueue& operator=(const RetireQueue&) = delete;
    RetireQueue(RetireQueue&&) = delete;
    RetireQueue& operator=(RetireQueue&&) = delete;

    // Monotonic timeline value of the latest submitted frame (0 before the first frame submit).
    [[nodiscard]] uint64_t currentTimeline() const noexcept { return frameSync.frameTimelineValue; }
    [[nodiscard]] size_t pendingCount() const noexcept { return entries.size(); }
    [[nodiscard]] uint64_t totalRetiredCount() const noexcept { return totalRetired; }
    [[nodiscard]] uint64_t totalCollectedCount() const noexcept { return totalCollected; }

    // Non-blocking poll once per frame after the slot's fence completes.
    void collect();

    // Unconditionally destroys all pending entries (caller must guarantee GPU is idle).
    void flushAll();

    // Schedules an arbitrary move-only destroyer to run once completedFrameTimeline >= timelineValue.
    template <std::invocable F>
    void retireAfter(uint64_t timelineValue, F&& destroyer)
    {
        if (timelineValue == 0u) {
            std::forward<F>(destroyer)();
            ++totalRetired;
            ++totalCollected;
            return;
        }
        entries.push_back(Entry{
            .timelineValue = timelineValue,
            .action = DeferredAction(std::forward<F>(destroyer)),
        });
        ++totalRetired;
    }

    void retire(GpuBuffer&& buffer, const char* tracyName = nullptr);
    void retireAfter(uint64_t timelineValue, GpuBuffer&& buffer, const char* tracyName = nullptr);
    void retire(HostBuffer&& buffer, const char* tracyName = nullptr);
    void retire(vk::raii::Buffer&& buffer, VmaAllocation memory, const char* tracyName = nullptr);
    void retire(vk::raii::ImageView&& view, vk::raii::Image&& image, VmaAllocation memory,
                const char* tracyName = nullptr);
    void retire(vk::raii::Image&& image, VmaAllocation memory, const char* tracyName = nullptr);
    void retire(StagingBuffer&& staging);
    // Destroys the texture image+view and then returns its heap slot to DescriptorManager (mitigates R5).
    void retire(TextureAsset&& asset, DescriptorManager& descriptorManager);
    // Destroys CLAS/BLAS before OMMs so acceleration structures die before the micromaps they reference.
    void retire(ModelMegaGeometry&& megaGeometry, ModelOmmData&& ommData);
    // Defers descriptor-heap slot rewrite + free-list return (mitigates R5).
    void retireImageDescriptor(DescriptorManager& descriptorManager, uint32_t heapIndex);
    // Defers returning freed MaterialStore rows & extension rows to active free lists (mitigates R5).
    void retireMaterialRows(MaterialStore& materialStore, std::vector<uint32_t> materialRows,
                            std::vector<uint32_t> extensionRows);

private:
    // Move-only type-erased callable (libc++ 23 does not ship std::move_only_function yet).
    class DeferredAction
    {
    public:
        DeferredAction() = default;

        template <std::invocable F>
        explicit DeferredAction(F&& fn) : impl(std::make_unique<Model<std::decay_t<F>>>(std::forward<F>(fn)))
        {
        }

        void run()
        {
            if (impl) {
                impl->run();
                impl.reset();
            }
        }

    private:
        struct Concept
        {
            virtual ~Concept() = default;
            virtual void run() = 0;
        };

        template <std::invocable F>
        struct Model final : Concept
        {
            explicit Model(F&& fnIn) : fn(std::move(fnIn)) {}
            void run() override { fn(); }
            F fn;
        };

        std::unique_ptr<Concept> impl;
    };

    struct Entry
    {
        uint64_t timelineValue = 0;
        DeferredAction action;
    };

    const VkAllocator& allocator;
    const FrameSync& frameSync;
    std::deque<Entry> entries;
    uint64_t totalRetired = 0;
    uint64_t totalCollected = 0;
};
