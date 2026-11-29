#include "vk_dominant_lights.hpp"
#include "push_data.hpp"
#include "static_headers/logger.hpp"
#include "util/vk_utils.hpp"

#include <algorithm>
#include <format>

DominantLights::DominantLights(const Device& device, const VkAllocator& allocator, const ShaderObjects& shaderObjects) :
    device(device), allocator(allocator), shaderObjects(shaderObjects)
{
}

DominantLights::~DominantLights() { releaseBuffers(); }

void DominantLights::ensureBuffers()
{
    if (gridBuffers[0] != nullptr) {
        return;
    }
    constexpr vk::DeviceSize kCandidateBytes = static_cast<vk::DeviceSize>(kDominantCandidateCount) * sizeof(uint32_t);
    constexpr vk::DeviceSize kGridBytes =
        static_cast<vk::DeviceSize>(kDominantClusterCount) * sizeof(uint32_t) * kDominantMaxLights;
    constexpr vk::BufferUsageFlags2 kUsage =
        vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress;

    for (uint32_t slot = 0; slot < MAX_FRAMES_IN_FLIGHT; ++slot) {
        createBuffer(kCandidateBytes, kUsage, vk::MemoryPropertyFlagBits::eDeviceLocal, candidateBuffers[slot],
                     candidateMemories[slot], allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("DominantLightCandidates_{}", slot));
        candidateAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *candidateBuffers[slot]});

        createBuffer(kGridBytes, kUsage, vk::MemoryPropertyFlagBits::eDeviceLocal, gridBuffers[slot],
                     gridMemories[slot], allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                     std::format("DominantLightGrid_{}", slot));
        gridAddresses[slot] = device.vkdevice.getBufferAddress({.buffer = *gridBuffers[slot]});
    }
    logInfo(std::format("Dominant light grid allocated: {} clusters x {} lights ({:.1f} KiB/slot)",
                        kDominantClusterCount, kDominantMaxLights, static_cast<double>(kGridBytes) / 1024.0),
            "DominantLights");
}

void DominantLights::releaseBuffers()
{
    if (gridBuffers[0] == nullptr) {
        return;
    }
    for (uint32_t slot = 0; slot < MAX_FRAMES_IN_FLIGHT; ++slot) {
        destroyVmaBuffer(allocator.allocator, candidateBuffers[slot], candidateMemories[slot]);
        candidateAddresses[slot] = 0;
        destroyVmaBuffer(allocator.allocator, gridBuffers[slot], gridMemories[slot]);
        gridAddresses[slot] = 0;
    }
    logInfo("Dominant light grid retired", "DominantLights");
}

void DominantLights::prepareFrame(uint32_t frameNumber, uint32_t dominantCount, uint32_t localLightCount)
{
    const uint32_t clamped = localLightCount > 0 ? std::min(dominantCount, kDominantMaxLights) : 0u;
    activeDominantCount = clamped;
    if (clamped > 0) {
        ensureBuffers();
        lastActiveFrame = frameNumber;
    } else if (gridBuffers[0] != nullptr && frameNumber >= lastActiveFrame + MAX_FRAMES_IN_FLIGHT) {
        releaseBuffers();
    }
}

void DominantLights::recordBuild(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot,
                                 vk::DeviceAddress frameRoot) const
{
    if (!isActive()) {
        return;
    }
    const DominantLightsPushData push{
        .frameRoot = frameRoot,
        .candidates = candidateAddresses[frameSlot],
        .grid = gridAddresses[frameSlot],
        .dominantCount = activeDominantCount,
        .pad0 = 0,
    };
    // Stage 1: reduce all local lights into top-256 brightest candidates (1 workgroup of 256 threads)
    ShaderObjects::bindComputeShader(cmd, shaderObjects.frameShaders.dominantSelect);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(1, 1, 1);

    const vk::MemoryBarrier2 candidateBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &candidateBarrier});

    // Stage 2: assign deterministic top-K dominant lights to each 16x9x16 frustum cluster
    ShaderObjects::bindComputeShader(cmd, shaderObjects.frameShaders.dominantAssign);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(kDominantGridX, kDominantGridY, kDominantGridZ);
}
