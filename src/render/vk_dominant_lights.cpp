#include "vk_dominant_lights.hpp"
#include "push_data.hpp"
#include "static_headers/logger.hpp"
#include "util/vk_tracy.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <numeric>
#include <vector>

namespace
{
    constexpr vk::BufferUsageFlags2 kDeviceStorageUsage = vk::BufferUsageFlagBits2::eStorageBuffer |
        vk::BufferUsageFlagBits2::eShaderDeviceAddress | vk::BufferUsageFlagBits2::eTransferDst;

    // Snap world origin to multiples of snapStep with 0.75 * snapStep hysteresis dead zone
    glm::vec3 snapCascadeOrigin(const glm::vec3& cameraPos, float cellSize, const glm::vec3& halfExtent,
                                bool hasPrev, const glm::vec3& prevOrigin, glm::ivec3& outShift)
    {
        const float snapStep = static_cast<float>(kDominantSnapCells) * cellSize;
        if (!hasPrev) {
            const glm::vec3 snappedCenter = glm::floor(cameraPos / snapStep + 0.5f) * snapStep;
            outShift = glm::ivec3(0);
            return snappedCenter - halfExtent;
        }
        const glm::vec3 prevCenter = prevOrigin + halfExtent;
        glm::ivec3 stepDelta(0);
        const float threshold = 0.75f * snapStep;
        for (int a = 0; a < 3; ++a) {
            const float diff = cameraPos[a] - prevCenter[a];
            if (std::abs(diff) > threshold) {
                stepDelta[a] = static_cast<int32_t>(std::llround(diff / snapStep));
            }
        }
        outShift = stepDelta * static_cast<int32_t>(kDominantSnapCells);
        return prevOrigin + glm::vec3(stepDelta) * snapStep;
    }
} // namespace

DominantLights::DominantLights(const Device& device, const VkAllocator& allocator, const ShaderObjects& shaderObjects) :
    device(device), allocator(allocator), shaderObjects(shaderObjects)
{
    const vk::PhysicalDeviceLimits& limits = device.capabilities.properties2.properties.limits;
    const auto queueFamilies = device.physicalDevice.getQueueFamilyProperties2();
    if (limits.timestampPeriod > 0.0f &&
        queueFamilies[device.computeIndex].queueFamilyProperties.timestampValidBits > 0) {
        timestampPeriodNs = limits.timestampPeriod;
        timestamps = vk::raii::QueryPool(device.vkdevice, vk::QueryPoolCreateInfo{
                                                              .queryType = vk::QueryType::eTimestamp,
                                                              .queryCount = kQueriesPerFrame * MAX_FRAMES_IN_FLIGHT,
                                                          });
    }
}

DominantLights::~DominantLights()
{
    releaseNeeAtBuffers();
    releaseFixtureBuffers();
    releaseGridBuffers();
}

void DominantLights::ensureGridBuffers()
{
    if (gridBuffers[0] != nullptr) {
        return;
    }
    constexpr vk::DeviceSize kGridBytes = sizeof(GpuDominantCascadeHeader) +
        static_cast<vk::DeviceSize>(kDominantClusterCount) * sizeof(uint32_t) * kDominantMaxLights;
    constexpr vk::BufferUsageFlags2 kUsage =
        vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress;
    for (uint32_t slot = 0; slot < MAX_FRAMES_IN_FLIGHT; ++slot) {
        createBuffer(kGridBytes, kUsage, vk::MemoryPropertyFlagBits::eDeviceLocal, gridBuffers[slot],
                     gridMemories[slot], allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("DominantCascadeGrid_{}", slot));
        gridAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *gridBuffers[slot]});
    }
    logInfo(std::format("World-space dominant cascade allocated: {} levels x {}x{}x{} = {} cells ({:.1f} KiB/slot)",
                        kDominantCascadeLevels, kDominantGridX, kDominantGridY, kDominantGridZ, kDominantClusterCount,
                        static_cast<double>(kGridBytes) / 1024.0),
            "DominantLights");
}

void DominantLights::releaseGridBuffers()
{
    if (gridBuffers[0] == nullptr) {
        return;
    }
    for (uint32_t slot = 0; slot < MAX_FRAMES_IN_FLIGHT; ++slot) {
        destroyVmaBuffer(allocator.allocator, gridBuffers[slot], gridMemories[slot]);
        gridAddresses[slot] = 0;
    }
    hasCascadeOrigins = false;
    logInfo("World-space dominant cascade retired", "DominantLights");
}

void DominantLights::ensureFixtureBuffers(uint32_t fixtureCountNeeded, uint32_t localLightCountNeeded)
{
    if (fixtureCountNeeded == 0 || localLightCountNeeded == 0) {
        return;
    }
    if (fixtureCountNeeded > fixtureTemplateCapacity) {
        destroyHostBuffer(allocator.allocator, fixtureTemplate, "LightFixtureTemplate");
        fixtureTemplateCapacity = std::bit_ceil(std::max(fixtureCountNeeded, 64u));
        fixtureTemplate = createHostBuffer(static_cast<vk::DeviceSize>(fixtureTemplateCapacity) * sizeof(GpuLightFixture),
                                           allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                                           "LightFixtureTemplate", "LightFixtureTemplate",
                                           vk::BufferUsageFlagBits2::eTransferSrc);
    }
    if (localLightCountNeeded > fixtureIdsTemplateCapacity) {
        destroyHostBuffer(allocator.allocator, fixtureIdsTemplate, "LightFixtureIdsTemplate");
        fixtureIdsTemplateCapacity = std::bit_ceil(std::max(localLightCountNeeded, 256u));
        fixtureIdsTemplate =
            createHostBuffer(static_cast<vk::DeviceSize>(fixtureIdsTemplateCapacity) * sizeof(uint32_t),
                             allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                             "LightFixtureIdsTemplate", "LightFixtureIdsTemplate",
                             vk::BufferUsageFlagBits2::eTransferSrc);
    }
    for (uint32_t slot = 0; slot < MAX_FRAMES_IN_FLIGHT; ++slot) {
        if (fixtureCountNeeded > fixtureCapacities[slot]) {
            destroyVmaBuffer(allocator.allocator, fixtureBuffers[slot], fixtureMemories[slot]);
            fixtureCapacities[slot] = std::bit_ceil(std::max(fixtureCountNeeded, 64u));
            createBuffer(static_cast<vk::DeviceSize>(fixtureCapacities[slot]) * sizeof(GpuLightFixture),
                         kDeviceStorageUsage, vk::MemoryPropertyFlagBits::eDeviceLocal, fixtureBuffers[slot],
                         fixtureMemories[slot], allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                         std::format("LightFixtures_{}", slot));
            fixtureAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *fixtureBuffers[slot]});
            slotFixtureVersions[slot] = 0;
        }
        if (localLightCountNeeded > fixtureIdsCapacities[slot]) {
            destroyVmaBuffer(allocator.allocator, fixtureIdsBuffers[slot], fixtureIdsMemories[slot]);
            fixtureIdsCapacities[slot] = std::bit_ceil(std::max(localLightCountNeeded, 256u));
            createBuffer(static_cast<vk::DeviceSize>(fixtureIdsCapacities[slot]) * sizeof(uint32_t),
                         kDeviceStorageUsage, vk::MemoryPropertyFlagBits::eDeviceLocal, fixtureIdsBuffers[slot],
                         fixtureIdsMemories[slot], allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                         std::format("LightFixtureIds_{}", slot));
            fixtureIdsAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *fixtureIdsBuffers[slot]});
            slotFixtureVersions[slot] = 0;
        }
        if (localLightCountNeeded > fixtureCdfCapacities[slot]) {
            destroyVmaBuffer(allocator.allocator, fixtureCdfBuffers[slot], fixtureCdfMemories[slot]);
            fixtureCdfCapacities[slot] = std::bit_ceil(std::max(localLightCountNeeded, 256u));
            createBuffer(static_cast<vk::DeviceSize>(fixtureCdfCapacities[slot]) * sizeof(float),
                         vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                         vk::MemoryPropertyFlagBits::eDeviceLocal, fixtureCdfBuffers[slot], fixtureCdfMemories[slot],
                         allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                         std::format("LightFixtureCdf_{}", slot));
            fixtureCdfAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *fixtureCdfBuffers[slot]});
        }
    }
}

void DominantLights::releaseFixtureBuffers()
{
    destroyHostBuffer(allocator.allocator, fixtureTemplate, "LightFixtureTemplate");
    destroyHostBuffer(allocator.allocator, fixtureIdsTemplate, "LightFixtureIdsTemplate");
    fixtureTemplateCapacity = 0;
    fixtureIdsTemplateCapacity = 0;
    for (uint32_t slot = 0; slot < MAX_FRAMES_IN_FLIGHT; ++slot) {
        destroyVmaBuffer(allocator.allocator, fixtureBuffers[slot], fixtureMemories[slot]);
        fixtureAddresses[slot] = 0;
        fixtureCapacities[slot] = 0;
        destroyVmaBuffer(allocator.allocator, fixtureIdsBuffers[slot], fixtureIdsMemories[slot]);
        fixtureIdsAddresses[slot] = 0;
        fixtureIdsCapacities[slot] = 0;
        destroyVmaBuffer(allocator.allocator, fixtureCdfBuffers[slot], fixtureCdfMemories[slot]);
        fixtureCdfAddresses[slot] = 0;
        fixtureCdfCapacities[slot] = 0;
        slotFixtureVersions[slot] = 0;
    }
    cachedRtTemplatesVersion = ~0u;
    cachedPunctualCount = ~0u;
    cachedLocalLightCount = ~0u;
    activeFixtureCount = 0;
    activeLocalLightCount = 0;
}

void DominantLights::ensureNeeAtBuffers()
{
    if (neeAtCellsBuffers[0] != nullptr) {
        return;
    }
    constexpr vk::BufferUsageFlags2 kUsage =
        vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress;
    constexpr vk::DeviceSize kCellsBytes = static_cast<vk::DeviceSize>(kDominantClusterCount) * sizeof(GpuNeeAtCell);
    constexpr vk::DeviceSize kStateBytes =
        static_cast<vk::DeviceSize>(kDominantClusterCount) * sizeof(GpuNeeAtCellState);
    constexpr vk::DeviceSize kFeedbackBytes =
        static_cast<vk::DeviceSize>(kDominantClusterCount) * kNeeAtFeedbackBuckets * sizeof(uint32_t);
    constexpr vk::DeviceSize kVisBytes =
        static_cast<vk::DeviceSize>(kDominantClusterCount) * kNeeAtSlotsPerCell * sizeof(uint32_t);

    for (uint32_t slot = 0; slot < MAX_FRAMES_IN_FLIGHT; ++slot) {
        createBuffer(kCellsBytes, kUsage, vk::MemoryPropertyFlagBits::eDeviceLocal, neeAtCellsBuffers[slot],
                     neeAtCellsMemories[slot], allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("NeeAtCells_{}", slot));
        neeAtCellsAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *neeAtCellsBuffers[slot]});

        createBuffer(kStateBytes, kUsage, vk::MemoryPropertyFlagBits::eDeviceLocal, neeAtStateBuffers[slot],
                     neeAtStateMemories[slot], allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("NeeAtState_{}", slot));
        neeAtStateAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *neeAtStateBuffers[slot]});

        createBuffer(kFeedbackBytes, kUsage, vk::MemoryPropertyFlagBits::eDeviceLocal, neeAtFeedbackBuffers[slot],
                     neeAtFeedbackMemories[slot], allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("NeeAtFeedback_{}", slot));
        neeAtFeedbackAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *neeAtFeedbackBuffers[slot]});

        createBuffer(kVisBytes, kUsage, vk::MemoryPropertyFlagBits::eDeviceLocal, neeAtVisCountersBuffers[slot],
                     neeAtVisCountersMemories[slot], allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("NeeAtVisCounters_{}", slot));
        neeAtVisCountersAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *neeAtVisCountersBuffers[slot]});
    }
    neeAtHistoryValid = false;
    logInfo(std::format("NEE-AT buffers allocated: {} cells x {} slots ({:.1f} KiB/slot)", kDominantClusterCount,
                        kNeeAtSlotsPerCell,
                        static_cast<double>(kCellsBytes + kStateBytes + kFeedbackBytes + kVisBytes) / 1024.0),
            "DominantLights");
}

void DominantLights::releaseNeeAtBuffers()
{
    if (neeAtCellsBuffers[0] == nullptr) {
        return;
    }
    for (uint32_t slot = 0; slot < MAX_FRAMES_IN_FLIGHT; ++slot) {
        destroyVmaBuffer(allocator.allocator, neeAtCellsBuffers[slot], neeAtCellsMemories[slot]);
        neeAtCellsAddresses[slot] = 0;
        destroyVmaBuffer(allocator.allocator, neeAtStateBuffers[slot], neeAtStateMemories[slot]);
        neeAtStateAddresses[slot] = 0;
        destroyVmaBuffer(allocator.allocator, neeAtFeedbackBuffers[slot], neeAtFeedbackMemories[slot]);
        neeAtFeedbackAddresses[slot] = 0;
        destroyVmaBuffer(allocator.allocator, neeAtVisCountersBuffers[slot], neeAtVisCountersMemories[slot]);
        neeAtVisCountersAddresses[slot] = 0;
    }
    neeAtHistoryValid = false;
    logInfo("NEE-AT buffers retired", "DominantLights");
}

void DominantLights::rebuildFixtureCatalog(uint32_t punctualLocalLightCount, uint32_t localLightCount,
                                           bool areTriangleLightsSampled, const RayTracingScene& rtScene)
{
    ZoneScopedN("DominantLights::rebuildFixtureCatalog");
    const std::span<const RayTracingScene::TriangleFixtureRef> triFixtures =
        areTriangleLightsSampled ? rtScene.getTriangleFixtures() : std::span<const RayTracingScene::TriangleFixtureRef>{};
    std::vector<GpuLightFixture> fixtures;
    fixtures.reserve(punctualLocalLightCount + triFixtures.size());
    std::vector<uint32_t> lightToFixture(localLightCount, kNoneIndex);

    for (uint32_t i = 0; i < punctualLocalLightCount && i < localLightCount; ++i) {
        const auto fixtureId = static_cast<uint32_t>(fixtures.size());
        fixtures.push_back(GpuLightFixture{
            .firstLightIndex = i,
            .lightCount = 1u,
            .cdfOffset = i,
            .totalFlux = 0.0f,
            .flags = GpuLightFixtureFlag::Punctual,
        });
        lightToFixture[i] = fixtureId;
    }

    for (const RayTracingScene::TriangleFixtureRef& ref : triFixtures) {
        if (ref.triangleCount == 0) {
            continue;
        }
        const uint32_t firstLight = punctualLocalLightCount + ref.firstTriangle;
        if (firstLight >= localLightCount) {
            continue;
        }
        const uint32_t clampedCount = std::min(ref.triangleCount, localLightCount - firstLight);
        const auto fixtureId = static_cast<uint32_t>(fixtures.size());
        fixtures.push_back(GpuLightFixture{
            .firstLightIndex = firstLight,
            .lightCount = clampedCount,
            .cdfOffset = firstLight,
            .totalFlux = 0.0f,
            .flags = 0u,
        });
        for (uint32_t k = 0; k < clampedCount; ++k) {
            lightToFixture[firstLight + k] = fixtureId;
        }
    }

    activeFixtureCount = static_cast<uint32_t>(fixtures.size());
    activeLocalLightCount = localLightCount;
    if (activeFixtureCount > 0 && localLightCount > 0) {
        ensureFixtureBuffers(activeFixtureCount, localLightCount);
        std::memcpy(fixtureTemplate.mapped, fixtures.data(), std::span(fixtures).size_bytes());
        std::memcpy(fixtureIdsTemplate.mapped, lightToFixture.data(), std::span(lightToFixture).size_bytes());
        ++fixtureCatalogVersion;
        neeAtHistoryValid = false;
        logInfo(std::format("Light fixture catalog rebuilt: {} local lights -> {} fixtures ({} punctual, {} emissive)",
                            localLightCount, activeFixtureCount, punctualLocalLightCount,
                            activeFixtureCount - std::min(punctualLocalLightCount, activeFixtureCount)),
                "DominantLights");
    }
    cachedRtTemplatesVersion = rtScene.templatesVersion();
    cachedPunctualCount = punctualLocalLightCount;
    cachedLocalLightCount = localLightCount;
    cachedTriSampled = areTriangleLightsSampled;
}

void DominantLights::updateCascadeOrigins(const glm::vec3& cameraPos, bool isReset)
{
    const glm::vec3 fineHalfExtent =
        0.5f * glm::vec3(kDominantGridX, kDominantGridY, kDominantGridZ) * kDominantFineCellSize;
    const glm::vec3 coarseHalfExtent =
        0.5f * glm::vec3(kDominantGridX, kDominantGridY, kDominantGridZ) * kDominantCoarseCellSize;
    const bool usePrev = hasCascadeOrigins && !isReset;
    fineOrigin = snapCascadeOrigin(cameraPos, kDominantFineCellSize, fineHalfExtent, usePrev, fineOrigin, fineShift);
    coarseOrigin =
        snapCascadeOrigin(cameraPos, kDominantCoarseCellSize, coarseHalfExtent, usePrev, coarseOrigin, coarseShift);
    hasCascadeOrigins = true;
}

void DominantLights::prepareFrame(uint32_t frameSlot, uint32_t frameNumber, uint32_t dominantCount,
                                  bool isNeeAtRequested, bool isHistoryReset, uint32_t punctualLocalLightCount,
                                  uint32_t localLightCount, bool areTriangleLightsSampled,
                                  const RayTracingScene& rtScene, const glm::vec3& cameraPos)
{
    collectTimestamps(frameSlot);
    const uint32_t clampedDom = localLightCount > 0 ? std::min(dominantCount, kDominantMaxLights) : 0u;
    const bool wantNeeAt = localLightCount > 0 && isNeeAtRequested;
    activeDominantCount = clampedDom;
    activeNeeAt = wantNeeAt;

    if (clampedDom > 0 || wantNeeAt) {
        ensureGridBuffers();
        lastActiveFrame = frameNumber;
        const bool catalogDirty = cachedRtTemplatesVersion != rtScene.templatesVersion() ||
            cachedPunctualCount != punctualLocalLightCount || cachedLocalLightCount != localLightCount ||
            cachedTriSampled != areTriangleLightsSampled || fixtureBuffers[0] == nullptr;
        if (catalogDirty) {
            rebuildFixtureCatalog(punctualLocalLightCount, localLightCount, areTriangleLightsSampled, rtScene);
        }
        updateCascadeOrigins(cameraPos, isHistoryReset);
    } else if (gridBuffers[0] != nullptr && frameNumber >= lastActiveFrame + MAX_FRAMES_IN_FLIGHT) {
        releaseNeeAtBuffers();
        releaseFixtureBuffers();
        releaseGridBuffers();
        return;
    }

    if (wantNeeAt && activeFixtureCount > 0) {
        ensureNeeAtBuffers();
        lastNeeAtActiveFrame = frameNumber;
        neeAtResetThisFrame = isHistoryReset || !neeAtHistoryValid;
    } else if (neeAtCellsBuffers[0] != nullptr && frameNumber >= lastNeeAtActiveFrame + MAX_FRAMES_IN_FLIGHT) {
        releaseNeeAtBuffers();
    }
}

void DominantLights::recordBuild(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, vk::DeviceAddress frameRoot)
{
    if (!isActive()) {
        skipBuild(frameSlot);
        return;
    }
    ZoneScopedN("DominantLights::recordBuild");
    const uint32_t firstQuery = frameSlot * kQueriesPerFrame;
    const bool recordTiming = timestampPeriodNs > 0.0f;
    isTimed[frameSlot] = recordTiming;
    isSkipped[frameSlot] = false;
    if (recordTiming) {
        cmd.resetQueryPool(*timestamps, firstQuery, kQueriesPerFrame);
        cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eTopOfPipe, *timestamps, firstQuery);
    }

    // Upload static fixture metadata + light->fixture ID map into this frame slot only on layout changes
    if (slotFixtureVersions[frameSlot] != fixtureCatalogVersion) {
        cmd.copyBuffer(*fixtureTemplate.buffer, *fixtureBuffers[frameSlot],
                       vk::BufferCopy{.srcOffset = 0,
                                      .dstOffset = 0,
                                      .size = static_cast<vk::DeviceSize>(activeFixtureCount) * sizeof(GpuLightFixture)});
        cmd.copyBuffer(*fixtureIdsTemplate.buffer, *fixtureIdsBuffers[frameSlot],
                       vk::BufferCopy{.srcOffset = 0,
                                      .dstOffset = 0,
                                      .size = static_cast<vk::DeviceSize>(activeLocalLightCount) * sizeof(uint32_t)});
        const vk::MemoryBarrier2 copyBarrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eCopy,
            .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &copyBarrier});
        slotFixtureVersions[frameSlot] = fixtureCatalogVersion;
    }

    const DominantLightsPushData push{
        .frameRoot = frameRoot,
        .grid = gridAddresses[frameSlot],
        .fineOrigin = fineOrigin,
        .fineCellSize = kDominantFineCellSize,
        .coarseOrigin = coarseOrigin,
        .coarseCellSize = kDominantCoarseCellSize,
        .dominantCount = activeDominantCount,
        .fixtureCount = activeFixtureCount,
    };

    // Stage 1: update each physical fixture's world-space boundingSphere, totalFlux, and inclusive flux CDF
    ShaderObjects::bindComputeShader(cmd, shaderObjects.frameShaders.dominantSelect);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(activeFixtureCount, 1, 1);
    if (recordTiming) {
        cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eComputeShader, *timestamps, firstQuery + 1);
    }

    const vk::MemoryBarrier2 stageBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &stageBarrier});

    // Stage 2: wave-parallel top-4 dominant fixture assignment per world-space cascade cell (also writes header)
    ShaderObjects::bindComputeShader(cmd, shaderObjects.frameShaders.dominantAssign);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(kDominantClusterCount, 1, 1);
    if (recordTiming) {
        cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eComputeShader, *timestamps, firstQuery + 2);
    }

    // Stage 3 (M9F.2): update per-cell NEE-AT visibility-guided tail distributions when active
    if (isNeeAtActive()) {
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &stageBarrier});
        const uint32_t prevSlot = (frameSlot + MAX_FRAMES_IN_FLIGHT - 1u) % MAX_FRAMES_IN_FLIGHT;
        const NeeAtPushData neePush{
            .frameRoot = frameRoot,
            .prevState = neeAtStateAddresses[prevSlot],
            .curState = neeAtStateAddresses[frameSlot],
            .curCells = neeAtCellsAddresses[frameSlot],
            .prevFeedback = neeAtFeedbackAddresses[prevSlot],
            .prevVisCounters = neeAtVisCountersAddresses[prevSlot],
            .curFeedback = neeAtFeedbackAddresses[frameSlot],
            .curVisCounters = neeAtVisCountersAddresses[frameSlot],
            .fineShift = fineShift,
            .isHistoryReset = neeAtResetThisFrame ? 1u : 0u,
            .coarseShift = coarseShift,
            .dominantCount = activeDominantCount,
        };
        ShaderObjects::bindComputeShader(cmd, shaderObjects.frameShaders.lightNeeAt);
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &neePush, .size = sizeof(neePush)}});
        cmd.dispatch(kDominantClusterCount, 1, 1);
        neeAtHistoryValid = true;
        neeAtResetThisFrame = false;
    }
    if (recordTiming) {
        cmd.writeTimestamp2(vk::PipelineStageFlagBits2::eComputeShader, *timestamps, firstQuery + 3);
    }
}

void DominantLights::skipBuild(uint32_t frameSlot) noexcept
{
    isTimed[frameSlot] = false;
    isSkipped[frameSlot] = true;
}

void DominantLights::collectTimestamps(uint32_t frameSlot)
{
    if (isSkipped[frameSlot]) {
        isSkipped[frameSlot] = false;
        lastStartTick = 0;
        lastEndTick = 0;
        histories[0][historyHead] = 0.0f;
        histories[1][historyHead] = 0.0f;
        histories[2][historyHead] = 0.0f;
        historyHead = (historyHead + 1) % kHistorySize;
        historyCount = std::min(historyCount + 1, kHistorySize);
        return;
    }
    if (!isTimed[frameSlot]) {
        return;
    }
    isTimed[frameSlot] = false;
    const auto [result, ticks] = timestamps.getResults<uint64_t>(
        frameSlot * kQueriesPerFrame, kQueriesPerFrame, kQueriesPerFrame * sizeof(uint64_t), sizeof(uint64_t),
        vk::QueryResultFlagBits::e64);
    if (result != vk::Result::eSuccess) {
        lastStartTick = 0;
        lastEndTick = 0;
        return;
    }
    const auto toMs = [this](uint64_t begin, uint64_t end) {
        return end > begin ? static_cast<float>(end - begin) * timestampPeriodNs * 1e-6f : 0.0f;
    };
    lastStartTick = ticks[0];
    lastEndTick = ticks[3];
    histories[0][historyHead] = toMs(ticks[0], ticks[1]);
    histories[1][historyHead] = toMs(ticks[1], ticks[2]);
    histories[2][historyHead] = toMs(ticks[2], ticks[3]);
    TracyPlot("Dominant fixtures (async)", static_cast<double>(histories[0][historyHead]));
    TracyPlot("Dominant cascade (async)", static_cast<double>(histories[1][historyHead]));
    TracyPlot("NEE-AT build (async)", static_cast<double>(histories[2][historyHead]));
    historyHead = (historyHead + 1) % kHistorySize;
    historyCount = std::min(historyCount + 1, kHistorySize);
}

DominantLights::Stats DominantLights::getStats() const noexcept
{
    const auto average = [this](const std::array<float, kHistorySize>& samples) {
        return historyCount == 0
            ? 0.0f
            : std::reduce(samples.begin(), samples.end(), 0.0f) / static_cast<float>(historyCount);
    };
    const float selectMs = average(histories[0]);
    const float assignMs = average(histories[1]);
    const float neeAtMs = average(histories[2]);
    return Stats{
        .selectMs = selectMs,
        .assignMs = assignMs,
        .neeAtMs = neeAtMs,
        .totalMs = selectMs + assignMs + neeAtMs,
        .lastStartTick = lastStartTick,
        .lastEndTick = lastEndTick,
        .fixtureCount = activeFixtureCount,
    };
}
