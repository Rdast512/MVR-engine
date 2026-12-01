#pragma once

#include "../Constants.h"
#include "core/types.hpp"
#include "core/vk_allocator.hpp"
#include "core/vk_device.hpp"
#include "game_mode.hpp"
#include "util/vk_utils.hpp"
#include "vk_rt_scene.hpp"
#include "vk_shader_objects.hpp"

#include <array>
#include <cstdint>
#include <glm/vec3.hpp>
#include <vulkan/vulkan_raii.hpp>

// M9F.1 + M9F.2 World-space camera-snapped 2-level dominant-fixture cascade & NEE-AT visibility-guided tail builder.
// Runs on async compute right after light_world, overlapping graphics vis-buffer & resolve:
//   1. updateFixturesMain: updates each physical fixture's world-space boundingSphere, totalFlux, and inclusive CDF.
//   2. assignCascadeDominantLightsMain: wave-parallel top-4 fixture assignment for 4,096 world-space cascade cells.
//   3. buildNeeAtMain (when game.lightSampling == NeeAt): updates 16-slot per-cell visible fixture distributions from
//      last frame's atomic visibility feedback with exact integer world-space cell reprojection.
// Lazily allocates buffers only while dominant lights or NEE-AT are active, retiring after MAX_FRAMES_IN_FLIGHT.
class DominantLights
{
public:
    DominantLights(const Device& device, const VkAllocator& allocator, const ShaderObjects& shaderObjects);
    ~DominantLights();

    DominantLights(const DominantLights&) = delete;
    DominantLights& operator=(const DominantLights&) = delete;
    DominantLights(DominantLights&&) = delete;
    DominantLights& operator=(DominantLights&&) = delete;

    // rolling 120-frame averages of the async-compute fixture, dominant cascade, and NEE-AT passes (M9F N7)
    struct Stats
    {
        float selectMs = 0.0f; // fixture bounds + CDF update
        float assignMs = 0.0f; // world-space cascade top-4 assignment
        float neeAtMs = 0.0f;  // NEE-AT visibility-guided tail build
        float totalMs = 0.0f;
        uint64_t lastStartTick = 0;
        uint64_t lastEndTick = 0;
        uint32_t fixtureCount = 0;
    };

    // Called at frame boundary after slot fence: collects timestamps, rebuilds fixture metadata on layout change,
    // updates snapped world-space cascade origins with hysteresis, and lazily allocates/retires GPU buffers.
    void prepareFrame(uint32_t frameSlot, uint32_t frameNumber, uint32_t dominantCount, bool isNeeAtRequested,
                      bool isHistoryReset, uint32_t punctualLocalLightCount, uint32_t localLightCount,
                      bool areTriangleLightsSampled, const RayTracingScene& rtScene, const glm::vec3& cameraPos);

    // Async compute command buffer, right after light_world's writes are visible
    void recordBuild(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, vk::DeviceAddress frameRoot);
    // Called when dominant lights & NEE-AT are skipped this frame so rolling averages decay cleanly to 0
    void skipBuild(uint32_t frameSlot) noexcept;

    [[nodiscard]] bool isActive() const noexcept
    {
        return (activeDominantCount > 0 || activeNeeAt) && gridBuffers[0] != nullptr && activeFixtureCount > 0;
    }
    [[nodiscard]] bool isDominantActive() const noexcept { return activeDominantCount > 0 && isActive(); }
    [[nodiscard]] bool isNeeAtActive() const noexcept
    {
        return activeNeeAt && neeAtCellsBuffers[0] != nullptr && isActive();
    }
    [[nodiscard]] uint32_t appliedDominantCount() const noexcept { return isDominantActive() ? activeDominantCount : 0u; }
    [[nodiscard]] uint32_t fixtureCount() const noexcept { return isActive() ? activeFixtureCount : 0u; }
    [[nodiscard]] Stats getStats() const noexcept;

    [[nodiscard]] vk::DeviceAddress gridAddress(uint32_t frameSlot) const noexcept
    {
        return isActive() ? gridAddresses[frameSlot] : 0;
    }
    [[nodiscard]] vk::DeviceAddress fixturesAddress(uint32_t frameSlot) const noexcept
    {
        return isActive() ? fixtureAddresses[frameSlot] : 0;
    }
    [[nodiscard]] vk::DeviceAddress fixtureIdsAddress(uint32_t frameSlot) const noexcept
    {
        return isActive() ? fixtureIdsAddresses[frameSlot] : 0;
    }
    [[nodiscard]] vk::DeviceAddress fixtureCdfAddress(uint32_t frameSlot) const noexcept
    {
        return isActive() ? fixtureCdfAddresses[frameSlot] : 0;
    }
    [[nodiscard]] vk::DeviceAddress neeAtCellsAddress(uint32_t frameSlot) const noexcept
    {
        return isNeeAtActive() ? neeAtCellsAddresses[frameSlot] : 0;
    }
    [[nodiscard]] vk::DeviceAddress neeAtFeedbackAddress(uint32_t frameSlot) const noexcept
    {
        return isNeeAtActive() ? neeAtFeedbackAddresses[frameSlot] : 0;
    }
    [[nodiscard]] vk::DeviceAddress neeAtVisCountersAddress(uint32_t frameSlot) const noexcept
    {
        return isNeeAtActive() ? neeAtVisCountersAddresses[frameSlot] : 0;
    }

private:
    static constexpr size_t kHistorySize = 120;
    // start, after updateFixtures, after dominantAssign, after buildNeeAt
    static constexpr uint32_t kQueriesPerFrame = 4;

    void ensureGridBuffers();
    void releaseGridBuffers();
    void ensureFixtureBuffers(uint32_t fixtureCountNeeded, uint32_t localLightCountNeeded);
    void releaseFixtureBuffers();
    void ensureNeeAtBuffers();
    void releaseNeeAtBuffers();
    void rebuildFixtureCatalog(uint32_t punctualLocalLightCount, uint32_t localLightCount,
                               bool areTriangleLightsSampled, const RayTracingScene& rtScene);
    void updateCascadeOrigins(const glm::vec3& cameraPos, bool isReset);
    void collectTimestamps(uint32_t frameSlot);

    const Device& device;
    const VkAllocator& allocator;
    const ShaderObjects& shaderObjects;

    // 2-level world-space cascade grid: GpuDominantCascadeHeader (32 B) + uint4[kDominantClusterCount]
    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> gridBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> gridMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> gridAddresses{};

    // Per-layout host templates copied into device-local per-slot buffers on layout change
    HostBuffer fixtureTemplate;
    HostBuffer fixtureIdsTemplate;
    uint32_t fixtureTemplateCapacity = 0;
    uint32_t fixtureIdsTemplateCapacity = 0;

    // Device-local per-slot fixture metadata, light->fixture ID table, and flux CDF
    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> fixtureBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> fixtureMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> fixtureAddresses{};
    std::array<uint32_t, MAX_FRAMES_IN_FLIGHT> fixtureCapacities{};

    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> fixtureIdsBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> fixtureIdsMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> fixtureIdsAddresses{};
    std::array<uint32_t, MAX_FRAMES_IN_FLIGHT> fixtureIdsCapacities{};

    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> fixtureCdfBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> fixtureCdfMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> fixtureCdfAddresses{};
    std::array<uint32_t, MAX_FRAMES_IN_FLIGHT> fixtureCdfCapacities{};

    std::array<uint32_t, MAX_FRAMES_IN_FLIGHT> slotFixtureVersions{};
    uint32_t fixtureCatalogVersion = 0;
    uint32_t cachedRtTemplatesVersion = ~0u;
    uint32_t cachedPunctualCount = ~0u;
    uint32_t cachedLocalLightCount = ~0u;
    bool cachedTriSampled = false;

    // M9F.2 NEE-AT ping-pong buffers (allocated lazily only when game.lightSampling == NeeAt)
    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> neeAtCellsBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> neeAtCellsMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> neeAtCellsAddresses{};

    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> neeAtStateBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> neeAtStateMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> neeAtStateAddresses{};

    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> neeAtFeedbackBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> neeAtFeedbackMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> neeAtFeedbackAddresses{};

    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> neeAtVisCountersBuffers{nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> neeAtVisCountersMemories{};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> neeAtVisCountersAddresses{};

    // Snapped world-space cascade origins with hysteresis
    glm::vec3 fineOrigin{0.0f};
    glm::vec3 coarseOrigin{0.0f};
    glm::ivec3 fineShift{0};
    glm::ivec3 coarseShift{0};
    bool hasCascadeOrigins = false;
    bool neeAtHistoryValid = false;
    bool neeAtResetThisFrame = true;

    vk::raii::QueryPool timestamps = nullptr;
    float timestampPeriodNs = 0.0f;
    std::array<bool, MAX_FRAMES_IN_FLIGHT> isTimed{};
    std::array<bool, MAX_FRAMES_IN_FLIGHT> isSkipped{};
    std::array<std::array<float, kHistorySize>, 3> histories{};
    size_t historyHead = 0;
    size_t historyCount = 0;
    uint64_t lastStartTick = 0;
    uint64_t lastEndTick = 0;

    uint32_t activeDominantCount = 0;
    uint32_t activeFixtureCount = 0;
    uint32_t activeLocalLightCount = 0;
    bool activeNeeAt = false;
    uint32_t lastActiveFrame = 0;
    uint32_t lastNeeAtActiveFrame = 0;
};
