#include "vk_sharc.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>

namespace
{
    constexpr uint32_t kSharcFlagSkyEnabled = 1u << 0;
    constexpr uint32_t kSharcFlagFireflyClamp = 1u << 1;
    constexpr uint32_t kSharcFlagMaterialDemod = 1u << 2;

    // Mirrored in shaders/gi/sharc.slang (GpuSharcData, 96 B scalar layout)
    struct GpuSharcData
    {
        uint64_t hashEntriesAddress = 0;
        uint64_t accumulationAddress = 0;
        uint64_t resolvedAddress = 0;
        uint64_t occupiedCounterAddress = 0;

        glm::vec3 cameraPosition{0.0f};
        float sceneScale = 30.0f;
        glm::vec3 cameraPositionPrev{0.0f};
        float radianceScale = 1000.0f;

        uint32_t capacity = 0u;
        uint32_t accumulationFrameNum = 20u;
        uint32_t staleFrameNumMax = 60u;
        uint32_t updateWidth = 0u;
        uint32_t updateHeight = 0u;
        uint32_t updateMaxBounces = 4u;
        float roughnessThreshold = 0.4f;
        float levelBias = 0.0f;
    };
    static_assert(sizeof(GpuSharcData) == 96);
    static_assert(offsetof(GpuSharcData, hashEntriesAddress) == 0);
    static_assert(offsetof(GpuSharcData, occupiedCounterAddress) == 24);
    static_assert(offsetof(GpuSharcData, cameraPosition) == 32);
    static_assert(offsetof(GpuSharcData, cameraPositionPrev) == 48);
    static_assert(offsetof(GpuSharcData, capacity) == 64);
    static_assert(offsetof(GpuSharcData, levelBias) == 92);

    // Mirrored in shaders/passes/sharc_update.slang (112 B scalar layout)
    struct SharcUpdatePushData
    {
        uint64_t frameRoot = 0;
        uint64_t worldLights = 0;
        uint64_t sharcData = 0;
        uint64_t lightPresample = 0;
        uint32_t totalLightCount = 0;
        uint32_t flags = 0;
        float maxBounceRadiance = 20.0f;
        float skyIntensity = 0.85f;
        glm::vec3 sunToLight{0.0f, 1.0f, 0.0f};
        float pad0 = 0.0f;
        glm::vec3 skyZenithColor{0.18f, 0.42f, 0.85f};
        float pad1 = 0.0f;
        glm::vec3 skyHorizonColor{0.68f, 0.78f, 0.92f};
        float pad2 = 0.0f;
        glm::vec3 sunRadiance{0.0f, 0.0f, 0.0f};
        float pad3 = 0.0f;
    };
    static_assert(sizeof(SharcUpdatePushData) == 112);

    // Mirrored in shaders/passes/sharc_resolve.slang (16 B)
    struct SharcResolvePushData
    {
        uint64_t sharcData = 0;
        uint32_t frameIndex = 0;
        uint32_t flags = 0;
    };
    static_assert(sizeof(SharcResolvePushData) == 16);

    [[nodiscard]] constexpr uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }

    constexpr vk::DeviceSize kHashEntryStride = 8u; // uint64_t HashGridKey
    constexpr vk::DeviceSize kAccumulationStride = 16u; // SharcAccumulationData (uint4)
    constexpr vk::DeviceSize kResolvedStride = 16u; // SharcPackedData (float16_t4 + 2*uint)
    constexpr const char* kSharcTracyName = "GPU/SharcBuffers";
} // namespace

SharcRadianceCache::SharcRadianceCache(const Device& deviceIn, const VkAllocator& allocatorIn,
                                       DescriptorManager& descriptorManagerIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn)
{
}

SharcRadianceCache::~SharcRadianceCache() { release(); }

void SharcRadianceCache::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("SharcRadianceCache::init");
    updateShader = shaderObjects.createComputeShader("sharc_update.spv", "sharcUpdateMain", "SharcUpdate");
    resolveShader = shaderObjects.createComputeShader("sharc_resolve.spv", "sharcResolveMain", "SharcResolve");
    clearShader = shaderObjects.createComputeShader("sharc_resolve.spv", "sharcClearMain", "SharcClear");

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        sharcDataBuffers[i] = createHostBuffer(sizeof(GpuSharcData), allocator.allocator, device.vkdevice,
                                               device.queueFamilyIndices, std::format("SharcData_{}", i), nullptr);
        occupiedCounterBuffers[i] =
            createHostBuffer(sizeof(uint32_t) * 4u, allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                             std::format("SharcOccupied_{}", i), nullptr);
        *static_cast<uint32_t*>(occupiedCounterBuffers[i].mapped) = 0u;
    }
    logInfo("SHaRC 1.8.3 initialized (pure Vulkan 1.4 compute + 64-bit BDA atomics, lazy allocation)", "SHaRC");
}

void SharcRadianceCache::releaseBuffers() noexcept
{
    destroyVmaBuffer(allocator.allocator, hashEntriesBuffer, hashEntriesMemory, kSharcTracyName);
    destroyVmaBuffer(allocator.allocator, accumulationBuffer, accumulationMemory, kSharcTracyName);
    destroyVmaBuffer(allocator.allocator, resolvedBuffer, resolvedMemory, kSharcTracyName);
    hashEntriesAddress = 0;
    accumulationAddress = 0;
    resolvedAddress = 0;
    allocatedCapacity = 0u;
    clearNextFrame = true;
    lastStats.allocated = false;
    lastStats.capacity = 0u;
    lastStats.occupiedCells = 0u;
    lastStats.allocatedBufferBytes = 0u;
}

void SharcRadianceCache::release() noexcept
{
    releaseBuffers();
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        destroyHostBuffer(allocator.allocator, sharcDataBuffers[i], nullptr);
        destroyHostBuffer(allocator.allocator, occupiedCounterBuffers[i], nullptr);
    }
    updateShader = nullptr;
    resolveShader = nullptr;
    clearShader = nullptr;
    activeThisFrame = false;
    hasPrevCamera = false;
    lastStats = {};
}

void SharcRadianceCache::ensureBuffers(uint32_t targetCapacity)
{
    if (allocatedCapacity == targetCapacity && *hashEntriesBuffer != nullptr) {
        return;
    }
    if (*hashEntriesBuffer != nullptr) {
        device.vkdevice.waitIdle();
        releaseBuffers();
    }

    const vk::BufferUsageFlags2 usage = vk::BufferUsageFlagBits2::eStorageBuffer |
        vk::BufferUsageFlagBits2::eShaderDeviceAddress | vk::BufferUsageFlagBits2::eTransferDst;
    const vk::DeviceSize hashBytes = static_cast<vk::DeviceSize>(targetCapacity) * kHashEntryStride;
    const vk::DeviceSize accumBytes = static_cast<vk::DeviceSize>(targetCapacity) * kAccumulationStride;
    const vk::DeviceSize resolvedBytes = static_cast<vk::DeviceSize>(targetCapacity) * kResolvedStride;

    createBuffer(hashBytes, usage, vk::MemoryPropertyFlagBits::eDeviceLocal, hashEntriesBuffer, hashEntriesMemory,
                 allocator.allocator, device.vkdevice, device.queueFamilyIndices, "SHaRC_HashEntries");
    createBuffer(accumBytes, usage, vk::MemoryPropertyFlagBits::eDeviceLocal, accumulationBuffer, accumulationMemory,
                 allocator.allocator, device.vkdevice, device.queueFamilyIndices, "SHaRC_Accumulation");
    createBuffer(resolvedBytes, usage, vk::MemoryPropertyFlagBits::eDeviceLocal, resolvedBuffer, resolvedMemory,
                 allocator.allocator, device.vkdevice, device.queueFamilyIndices, "SHaRC_Resolved");

    hashEntriesAddress = device.vkdevice.getBufferAddress({.buffer = *hashEntriesBuffer});
    accumulationAddress = device.vkdevice.getBufferAddress({.buffer = *accumulationBuffer});
    resolvedAddress = device.vkdevice.getBufferAddress({.buffer = *resolvedBuffer});
    allocatedCapacity = targetCapacity;
    clearNextFrame = true;
    hasPrevCamera = false;

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        *static_cast<uint32_t*>(occupiedCounterBuffers[i].mapped) = 0u;
    }

    lastStats.allocated = true;
    lastStats.capacity = allocatedCapacity;
    lastStats.allocatedBufferBytes = hashBytes + accumBytes + resolvedBytes;
    lastStats.occupiedCells = 0u;
    lastStats.updatedFrames = 0u;

    logInfo(std::format(
                "Allocated SHaRC buffers: capacity={} ({:.1f} MiB: hash={:.1f} + accum={:.1f} + resolved={:.1f})",
                allocatedCapacity, static_cast<double>(lastStats.allocatedBufferBytes) / (1024.0 * 1024.0),
                static_cast<double>(hashBytes) / (1024.0 * 1024.0), static_cast<double>(accumBytes) / (1024.0 * 1024.0),
                static_cast<double>(resolvedBytes) / (1024.0 * 1024.0)),
            "SHaRC");
}

void SharcRadianceCache::beginFrame(uint32_t frameSlot, vk::Extent2D renderExtent, const glm::vec3& cameraPosition,
                                    RadianceCacheMode activeCacheMode, DebugView activeDebugView, bool indirectEnabled,
                                    bool unbiasedAccumulation, uint64_t sceneVersion)
{
    ZoneScopedN("SharcRadianceCache::beginFrame");

    // Retire DeviceOnly SHaRC VRAM cleanly when switched away from SHaRC (0 MB, 0.00 ms)
    if (activeCacheMode != RadianceCacheMode::Sharc) {
        if (isAllocated()) {
            device.vkdevice.waitIdle();
            releaseBuffers();
            logInfo("Retired SHaRC DeviceOnly buffers (0.0 MiB, 0.00 ms)", "SHaRC");
        }
        activeThisFrame = false;
        lastStats.activeThisFrame = false;
        TracyPlot("GI/SharcOccupiedCells", 0LL);
        return;
    }

    const bool isSharcDebug = (activeDebugView == DebugView::SharcCache);
    const bool wantActive = isReady() && (renderExtent.width > 0u) && (renderExtent.height > 0u) &&
        (indirectEnabled || isSharcDebug) && (!unbiasedAccumulation || isSharcDebug);

    if (!wantActive) {
        activeThisFrame = false;
        lastStats.activeThisFrame = false;
        TracyPlot("GI/SharcOccupiedCells", static_cast<int64_t>(lastStats.occupiedCells));
        return;
    }

    const uint32_t targetCapacity = 1u << std::clamp(settings.capacityLog2, 18u, 22u);
    ensureBuffers(targetCapacity);

    const float clampedScale = std::clamp(settings.sceneScale, 5.0f, 100.0f);
    const float clampedBias = std::clamp(settings.levelBias, -2.0f, 2.0f);
    if (settings.requestClearNextFrame || sceneVersion != lastSceneVersion ||
        std::abs(clampedScale - lastSceneScale) > 1e-4f || std::abs(clampedBias - lastLevelBias) > 1e-4f ||
        settings.materialDemodulation != lastMaterialDemod) {
        clearNextFrame = true;
        settings.requestClearNextFrame = false;
        lastSceneVersion = sceneVersion;
        lastSceneScale = clampedScale;
        lastLevelBias = clampedBias;
        lastMaterialDemod = settings.materialDemodulation;
    }

    // Read fenced occupied-cell count from this slot's previous use, then reset to 0 for this frame
    auto* counterPtr = static_cast<uint32_t*>(occupiedCounterBuffers[frameSlot].mapped);
    lastStats.occupiedCells = clearNextFrame ? 0u : *counterPtr;
    *counterPtr = 0u;
    TracyPlot("GI/SharcOccupiedCells", static_cast<int64_t>(lastStats.occupiedCells));

    const uint32_t downscale = std::clamp(settings.downscaleFactor, 1u, 10u);
    updateExtent = vk::Extent2D{
        std::max(divCeil(renderExtent.width, downscale), 1u),
        std::max(divCeil(renderExtent.height, downscale), 1u),
    };

    const glm::vec3 camPrev = hasPrevCamera ? prevCameraPosition : cameraPosition;
    prevCameraPosition = cameraPosition;
    hasPrevCamera = true;

    const GpuSharcData gpu{
        .hashEntriesAddress = hashEntriesAddress,
        .accumulationAddress = accumulationAddress,
        .resolvedAddress = resolvedAddress,
        .occupiedCounterAddress = occupiedCounterBuffers[frameSlot].address,
        .cameraPosition = cameraPosition,
        .sceneScale = clampedScale,
        .cameraPositionPrev = camPrev,
        .radianceScale = std::clamp(settings.radianceScale, 10.0f, 1e5f),
        .capacity = allocatedCapacity,
        .accumulationFrameNum = std::clamp(settings.accumulationFrameNum, 1u, 256u),
        .staleFrameNumMax = std::clamp(settings.staleFrameNumMax, 8u, 512u),
        .updateWidth = updateExtent.width,
        .updateHeight = updateExtent.height,
        .updateMaxBounces = std::clamp(settings.updateMaxBounces, 2u, 6u),
        .roughnessThreshold = std::clamp(settings.roughnessThreshold, 0.0f, 1.0f),
        .levelBias = clampedBias,
    };
    *static_cast<GpuSharcData*>(sharcDataBuffers[frameSlot].mapped) = gpu;

    activeThisFrame = true;
    lastStats.activeThisFrame = true;
    lastStats.updateExtent = updateExtent;
}

void SharcRadianceCache::recordUpdateAndResolve(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot,
                                                const SharcUpdateInputs& inputs,
                                                [[maybe_unused]] VkTracyContext* tracyCtx)
{
    if (!activeThisFrame || !isAllocated() || !isReady()) {
        return;
    }

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);

    const uint32_t linearGroups = divCeil(allocatedCapacity, 256u);

    // 1. Zero-initialize SHaRC hash/accum/resolved buffers on first use or reset via pure compute BDA
    if (clearNextFrame) {
        ZoneScopedN("SharcClear");
#ifdef TRACY_ENABLE
        const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
        TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
        TracyVkNamedZone(gpuCtx, gpuZoneSharcClear, *cmd, "GPU_SharcClear", gpuTrace);
#endif
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *clearShader);
        const SharcResolvePushData clearPush{
            .sharcData = sharcDataBuffers[frameSlot].address,
            .frameIndex = inputs.frameIndex,
            .flags = 0u,
        };
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &clearPush, .size = sizeof(clearPush)}});
        cmd.dispatch(linearGroups, 1u, 1u);

        const vk::MemoryBarrier2 afterClear{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &afterClear});
        clearNextFrame = false;
        lastStats.updatedFrames = 0u;
    }

    // 2. Sparse multi-bounce update pass (64-bit atomic hash insertions + u32 radiance accumulation)
    if (settings.updateCache) {
        ZoneScopedN("SharcUpdate");
#ifdef TRACY_ENABLE
        const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
        TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
        TracyVkNamedZone(gpuCtx, gpuZoneSharcUpdate, *cmd, "GPU_SharcUpdate", gpuTrace);
#endif
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *updateShader);

        uint32_t flags = 0u;
        if (inputs.skyEnabled) {
            flags |= kSharcFlagSkyEnabled;
        }
        if (inputs.enableFireflyClamp) {
            flags |= kSharcFlagFireflyClamp;
        }
        if (settings.materialDemodulation) {
            flags |= kSharcFlagMaterialDemod;
        }

        const SharcUpdatePushData updatePush{
            .frameRoot = inputs.frameRootAddress,
            .worldLights = inputs.worldLightsAddress,
            .sharcData = sharcDataBuffers[frameSlot].address,
            .lightPresample = inputs.lightPresampleAddress,
            .totalLightCount = inputs.totalLightCount,
            .flags = flags,
            .maxBounceRadiance = inputs.maxBounceRadiance,
            .skyIntensity = inputs.skyIntensity,
            .sunToLight = inputs.sunToLight,
            .skyZenithColor = inputs.skyZenithColor,
            .skyHorizonColor = inputs.skyHorizonColor,
            .sunRadiance = inputs.sunRadiance,
        };
        cmd.pushDataEXT(
            vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &updatePush, .size = sizeof(updatePush)}});
        cmd.dispatch(divCeil(updateExtent.width, 8u), divCeil(updateExtent.height, 8u), 1u);

        const vk::MemoryBarrier2 afterUpdate{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &afterUpdate});
        ++lastStats.updatedFrames;
    }

    // 3. Temporal resolve + adjacent-level reprojection + stale eviction + accumulation clear
    {
        ZoneScopedN("SharcResolve");
#ifdef TRACY_ENABLE
        const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
        TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
        TracyVkNamedZone(gpuCtx, gpuZoneSharcResolve, *cmd, "GPU_SharcResolve", gpuTrace);
#endif
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *resolveShader);

        const SharcResolvePushData resolvePush{
            .sharcData = sharcDataBuffers[frameSlot].address,
            .frameIndex = inputs.frameIndex,
            .flags = settings.updateCache ? 1u : 0u,
        };
        cmd.pushDataEXT(
            vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &resolvePush, .size = sizeof(resolvePush)}});
        cmd.dispatch(linearGroups, 1u, 1u);

        const vk::MemoryBarrier2 afterResolve{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &afterResolve});
    }
}
