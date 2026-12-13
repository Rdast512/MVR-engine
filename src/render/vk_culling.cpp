#include "vk_culling.hpp"

#include "../static_headers/logger.hpp"
#include "../util/vk_tracy.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string_view>

namespace
{
    constexpr uint32_t kCullFlagFrustum = 1u << 0;
    constexpr uint32_t kCullFlagOcclusion = 1u << 1;
    constexpr uint32_t kCullFlagNormalCone = 1u << 2;
    constexpr uint32_t kCullFlagSubPixel = 1u << 3;
    constexpr uint32_t kCullFlagHistoryValid = 1u << 4;

    struct SceneUpdatePushData
    {
        vk::DeviceAddress frameRoot = 0;
        vk::DeviceAddress nodeInstanceLinks = 0;
    };
    static_assert(sizeof(SceneUpdatePushData) == 16);

    struct CullPushData
    {
        vk::DeviceAddress cullParams = 0;
    };
    static_assert(sizeof(CullPushData) == 8);

    [[nodiscard]] uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }

    [[nodiscard]] bool mat4NearEqual(const glm::mat4& a, const glm::mat4& b, float eps) noexcept
    {
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 4; ++r) {
                if (std::fabs(a[c][r] - b[c][r]) > eps) {
                    return false;
                }
            }
        }
        return true;
    }

    [[nodiscard]] glm::vec3 extractForward(const glm::mat4& view) noexcept
    {
        const glm::vec3 fwd(-view[0][2], -view[1][2], -view[2][2]);
        const float len = glm::length(fwd);
        return len > 1e-6f ? (fwd / len) : glm::vec3(0.0f, 0.0f, -1.0f);
    }

    [[nodiscard]] bool readEnvBool(const char* name, bool defaultValue)
    {
        const char* text = std::getenv(name);
        if (text == nullptr || *text == '\0') {
            return defaultValue;
        }
        const std::string_view value(text);
        if (value == "0" || value == "false" || value == "off") {
            return false;
        }
        if (value == "1" || value == "true" || value == "on") {
            return true;
        }
        logWarn(std::format("{}='{}' is unknown; keeping default {}", name, value, defaultValue ? "on" : "off"),
                "GpuCulling");
        return defaultValue;
    }

    void bufferBarrier(const vk::raii::CommandBuffer& cmd, vk::Buffer buffer, vk::PipelineStageFlags2 srcStage,
                       vk::AccessFlags2 srcAccess, vk::PipelineStageFlags2 dstStage, vk::AccessFlags2 dstAccess)
    {
        const vk::BufferMemoryBarrier2 barrier{
            .srcStageMask = srcStage,
            .srcAccessMask = srcAccess,
            .dstStageMask = dstStage,
            .dstAccessMask = dstAccess,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = buffer,
            .offset = 0,
            .size = vk::WholeSize,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .bufferMemoryBarrierCount = 1u,
            .pBufferMemoryBarriers = &barrier,
        });
    }
} // namespace

GpuCulling::GpuCulling(const Device& deviceIn, const VkAllocator& allocatorIn,
                       const DescriptorManager& descriptorManagerIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn)
{
}

GpuCulling::~GpuCulling()
{
    if (hasPreviousFrame) {
        const GpuCullCounters& c = latestStats.counters;
        logInfo(std::format("Last culling stats: visible={} (opaque: p1={}, p2={} | alpha: p1={}, p2={}, total={}) | "
                            "p1Groups={} p2Rej={} | culled: inst={} grp={} frustum={} cone={} subpx={} hiz={} | "
                            "overflow={}",
                            c.totalVisible, c.phase1Visible, c.phase2Visible, c.phase1AlphaVisible,
                            c.phase2AlphaVisible, c.totalAlphaVisible, c.phase1Groups, c.phase2GroupRejects,
                            c.culledInstances, c.culledGroups, c.culledClustersFrustum, c.culledClustersCone,
                            c.culledClustersSubPixel, c.culledClustersHiZ, c.overflowCount),
                "GpuCulling");
    }
    destroyBuffers();
}

void GpuCulling::destroyBuffers() noexcept
{
    for (FrameSlotResources& slot : slots) {
        destroyGpuBuffer(allocator.allocator, slot.phase1Groups);
        destroyGpuBuffer(allocator.allocator, slot.phase2Instances);
        destroyGpuBuffer(allocator.allocator, slot.phase2GroupRejects);
        destroyGpuBuffer(allocator.allocator, slot.visibleMeshlets);
        destroyGpuBuffer(allocator.allocator, slot.dispatchArgs);
        for (GpuBuffer& drawBuf : slot.drawBuffers) {
            destroyGpuBuffer(allocator.allocator, drawBuf);
        }
        destroyHostBuffer(allocator.allocator, slot.params, nullptr);
        destroyCounterReadback(allocator.allocator, slot.counterReadback);
        slot.hasSubmitted = false;
    }
}

void GpuCulling::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("GpuCulling::init");

    settings.enableFrustum = readEnvBool("ENGINE_CULL_FRUSTUM", true);
    settings.enableOcclusion = readEnvBool("ENGINE_CULL_OCCLUSION", true);
    settings.enableNormalCone = readEnvBool("ENGINE_CULL_CONE", true);
    settings.enableSubPixel = readEnvBool("ENGINE_CULL_SUBPIXEL", true);
    settings.freezeCulling = readEnvBool("ENGINE_FREEZE_CULLING", false);
    settings.useDgc = readEnvBool("ENGINE_DGC", false);
    wasOcclusionEnabled = settings.enableOcclusion;

    maxMeshWorkgroupsX = std::max(device.capabilities.meshShader.maxMeshWorkGroupCount[0], 1u);
    if (device.capabilities.meshShader.maxMeshWorkGroupTotalCount != 0u) {
        maxMeshWorkgroupsX = std::min(maxMeshWorkgroupsX, device.capabilities.meshShader.maxMeshWorkGroupTotalCount);
    }
    subPixelBits = device.physicalDevice.getProperties().limits.subPixelPrecisionBits;

    sceneUpdateShader = shaderObjects.createComputeShader("scene_update.spv", "sceneUpdateMain", "SceneUpdate");
    cullInstP1Shader = shaderObjects.createComputeShader("cull_instances.spv", "cullInstancesPhase1Main", "CullInstP1");
    prepP1GroupShader =
        shaderObjects.createComputeShader("cull_instances.spv", "preparePhase1GroupDispatchMain", "PrepP1Group");
    cullGroupsP1Shader = shaderObjects.createComputeShader("cull_groups.spv", "cullGroupsPhase1Main", "CullGroupsP1");
    buildP1DrawsShader =
        shaderObjects.createComputeShader("cull_build_draws.spv", "buildPhase1DrawsMain", "BuildP1Draws");
    cullInstP2Shader = shaderObjects.createComputeShader("cull_instances.spv", "cullInstancesPhase2Main", "CullInstP2");
    prepP2GroupShader =
        shaderObjects.createComputeShader("cull_instances.spv", "preparePhase2GroupDispatchMain", "PrepP2Group");
    cullClustersP2Shader =
        shaderObjects.createComputeShader("cull_clusters.spv", "cullClustersPhase2Main", "CullClustersP2");
    buildP2DrawsShader =
        shaderObjects.createComputeShader("cull_build_draws.spv", "buildPhase2DrawsMain", "BuildP2Draws");

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        FrameSlotResources& slot = slots[i];
        slot.phase1Groups = createGpuBuffer(static_cast<vk::DeviceSize>(kMaxPhase1Groups) * sizeof(GpuGroupWork),
                                            BufferMemoryMode::DeviceOnly, allocator.allocator, device.vkdevice,
                                            device.queueFamilyIndices, std::format("CullPhase1Groups_{}", i));
        slot.phase2Instances = createGpuBuffer(static_cast<vk::DeviceSize>(kMaxPhase2Instances) * sizeof(uint32_t),
                                               BufferMemoryMode::DeviceOnly, allocator.allocator, device.vkdevice,
                                               device.queueFamilyIndices, std::format("CullPhase2Instances_{}", i));
        slot.phase2GroupRejects = createGpuBuffer(
            static_cast<vk::DeviceSize>(kMaxPhase2Rejects) * sizeof(GpuGroupReject), BufferMemoryMode::DeviceOnly,
            allocator.allocator, device.vkdevice, device.queueFamilyIndices, std::format("CullPhase2Rejects_{}", i));
        slot.visibleMeshlets = createGpuBuffer(
            static_cast<vk::DeviceSize>(kMaxVisibleMeshlets) * sizeof(GpuVisibleMeshlet), BufferMemoryMode::DeviceOnly,
            allocator.allocator, device.vkdevice, device.queueFamilyIndices, std::format("CullVisibleMeshlets_{}", i));
        slot.dispatchArgs =
            createGpuBuffer(sizeof(GpuCullDispatchArgs), BufferMemoryMode::DeviceOnly, allocator.allocator,
                            device.vkdevice, device.queueFamilyIndices, std::format("CullDispatchArgs_{}", i), nullptr,
                            vk::BufferUsageFlagBits2::eIndirectBuffer);
        for (uint32_t phase = 0; phase < 2u; ++phase) {
            for (uint32_t bin = 0; bin < kBinCount; ++bin) {
                const uint32_t s = drawSlot(phase, bin);
                slot.drawBuffers[s] = createGpuBuffer(
                    sizeof(GpuDrawPhaseBuffer), BufferMemoryMode::DeviceOnly, allocator.allocator, device.vkdevice,
                    device.queueFamilyIndices,
                    std::format("CullDrawPhase{}_{}_{}", phase, bin == kBinAlphaTested ? "Alpha" : "Opaque", i),
                    nullptr, vk::BufferUsageFlagBits2::eIndirectBuffer);
            }
        }
        slot.params = createHostBuffer(sizeof(GpuCullParams), allocator.allocator, device.vkdevice,
                                       device.queueFamilyIndices, std::format("CullParams_{}", i), nullptr);
        slot.counterReadback = createCounterReadback(sizeof(GpuCullCounters), allocator.allocator, device.vkdevice,
                                                     device.queueFamilyIndices, std::format("CullCounters_{}", i));
    }

    logInfo(std::format("GPU culling ready (drawPath={}, maxMeshGroupsX={}, subPixelBits={}, frustum={}, occlusion={}, "
                        "cone={}, subPixel={}, freeze={})",
                        settings.useDgc ? "DGC" : "IndirectCount", maxMeshWorkgroupsX, subPixelBits,
                        settings.enableFrustum, settings.enableOcclusion, settings.enableNormalCone,
                        settings.enableSubPixel, settings.freezeCulling),
            "GpuCulling");
}

void GpuCulling::onResize()
{
    resizePending = true;
    freezePyramidReady = false;
}

void GpuCulling::beginFrame(uint32_t frameSlot, const Camera& camera, const FrameData& frameData,
                            const HiZPyramid& hizPyramid, vk::Extent2D renderExtent)
{
    ZoneScopedN("GpuCulling::beginFrame");
    FrameSlotResources& slot = slots[frameSlot];

    // read back completed counters from this slot's previous execution (fence already waited)
    if (slot.hasSubmitted && slot.counterReadback.readback.mapped != nullptr) {
        std::memcpy(&latestStats.counters, slot.counterReadback.readback.mapped, sizeof(GpuCullCounters));
        if (latestStats.counters.overflowCount > 0u) {
            logWarn(std::format("GPU culling work buffer overflowed {} entries (p1Groups={}, p2Inst={}, p2Rej={}, "
                                "vis={})",
                                latestStats.counters.overflowCount, latestStats.counters.phase1Groups,
                                latestStats.counters.phase2Instances, latestStats.counters.phase2GroupRejects,
                                latestStats.counters.totalVisible),
                    "GpuCulling");
        }
#ifdef TRACY_ENABLE
        TracyPlot("Cull/Phase1Visible", static_cast<int64_t>(latestStats.counters.phase1Visible));
        TracyPlot("Cull/Phase2Visible", static_cast<int64_t>(latestStats.counters.phase2Visible));
        TracyPlot("Cull/VisibleAlphaClusters", static_cast<int64_t>(latestStats.counters.totalAlphaVisible));
        TracyPlot("Cull/TotalVisible", static_cast<int64_t>(latestStats.counters.totalVisible));
        TracyPlot("Cull/CulledGroups", static_cast<int64_t>(latestStats.counters.culledGroups));
        const int64_t culledClusters = static_cast<int64_t>(latestStats.counters.culledClustersFrustum) +
            static_cast<int64_t>(latestStats.counters.culledClustersCone) +
            static_cast<int64_t>(latestStats.counters.culledClustersSubPixel) +
            static_cast<int64_t>(latestStats.counters.culledClustersHiZ);
        TracyPlot("Cull/CulledClusters", culledClusters);
        TracyPlot("Cull/OverflowCount", static_cast<int64_t>(latestStats.counters.overflowCount));
#endif
    }

    const uint64_t currSceneVersion = frameData.sceneVersion();
    const glm::vec3 currPos = camera.cameraData.cameraPos;
    const glm::vec3 currForward = extractForward(camera.cameraData.view);
    const bool sceneChanged = hasPreviousFrame && (currSceneVersion != lastSceneVersion);
    const bool projChanged = hasPreviousFrame && !mat4NearEqual(camera.cameraData.proj, lastProj, 1e-5f);
    const bool cameraCut = hasPreviousFrame &&
        (glm::length(currPos - lastCameraPos) > 10.0f || glm::dot(currForward, lastCameraForward) < 0.5f);

    // scene edit while frozen drops freeze so the new scene refreshes Hi-Z cleanly
    if (settings.freezeCulling && sceneChanged) {
        settings.freezeCulling = false;
        freezePyramidReady = false;
    }

    const bool freezeJustEnabled = settings.freezeCulling && !wasFrozen;
    const bool freezeJustDisabled = !settings.freezeCulling && wasFrozen;
    const bool occlusionJustEnabled = settings.enableOcclusion && !wasOcclusionEnabled;

    if (freezeJustEnabled) {
        frozenCullViewProj = camera.cameraData.viewProj;
        frozenCullCameraPos = glm::vec4(currPos, camera.cameraData.nearZ);
        // reuse existing Hi-Z only if we already built a valid pyramid on the previous frame
        freezePyramidReady = hasPreviousFrame && !resizePending && hizPyramid.isValid();
    }

    bool historyValid = true;
    std::string reason = "Valid";
    if (!hasPreviousFrame) {
        historyValid = false;
        reason = "Startup (first frame)";
    } else if (resizePending) {
        historyValid = false;
        reason = "Swapchain resized";
    } else if (!hizPyramid.isValid()) {
        historyValid = false;
        reason = "Hi-Z uninitialized";
    } else if (sceneChanged) {
        historyValid = false;
        reason = "Scene changed";
    } else if (projChanged && !settings.freezeCulling) {
        historyValid = false;
        reason = "Projection changed";
    } else if (cameraCut && !settings.freezeCulling) {
        historyValid = false;
        reason = "Camera cut";
    } else if (occlusionJustEnabled) {
        historyValid = false;
        reason = "Occlusion re-enabled";
    } else if (freezeJustDisabled) {
        historyValid = false;
        reason = "Freeze culling disabled";
    } else if (settings.freezeCulling && !freezePyramidReady) {
        historyValid = false;
        reason = "Capturing freeze Hi-Z";
    }

    const bool useHistory = settings.enableOcclusion && historyValid && hizPyramid.isValid();
    frameWillRunPhase2 = useHistory;
    frameWillRebuildHiZ = !settings.freezeCulling || !freezePyramidReady;
    // latch draw path at frame boundary so Phase 1 and Phase 2 always match
    frameUsesDgc = settings.useDgc;
    if (settings.freezeCulling && frameWillRebuildHiZ) {
        // this frame's Hi-Z build populates the frozen pyramid for subsequent frames
        freezePyramidReady = true;
    }

    latestStats.historyValid = useHistory;
    latestStats.invalidationReason = settings.enableOcclusion ? reason : "Occlusion disabled";

    uint32_t flags = 0u;
    if (settings.enableFrustum) {
        flags |= kCullFlagFrustum;
    }
    if (settings.enableOcclusion) {
        flags |= kCullFlagOcclusion;
    }
    if (settings.enableNormalCone) {
        flags |= kCullFlagNormalCone;
    }
    if (settings.enableSubPixel) {
        flags |= kCullFlagSubPixel;
    }
    if (useHistory) {
        flags |= kCullFlagHistoryValid;
    }

    const glm::mat4 activeCullVp = settings.freezeCulling ? frozenCullViewProj : camera.cameraData.viewProj;
    const glm::mat4 activePrevVp = settings.freezeCulling ? frozenCullViewProj : lastViewProj;
    const glm::vec4 activeCullCam =
        settings.freezeCulling ? frozenCullCameraPos : glm::vec4(currPos, camera.cameraData.nearZ);

    const GpuCullParams params{
        .cullViewProj = activeCullVp,
        .prevCullViewProj = activePrevVp,
        .cullCameraPos = activeCullCam,
        .viewportAndHiZ = glm::vec4(static_cast<float>(renderExtent.width), static_cast<float>(renderExtent.height),
                                    static_cast<float>(hizPyramid.width()), static_cast<float>(hizPyramid.height())),
        .frameRoot = frameData.frameRootAddress(frameSlot),
        .phase1Groups = slot.phase1Groups.address,
        .phase2Instances = slot.phase2Instances.address,
        .phase2GroupRejects = slot.phase2GroupRejects.address,
        .visibleMeshlets = slot.visibleMeshlets.address,
        .counters = slot.counterReadback.address,
        .dispatchArgs = slot.dispatchArgs.address,
        .phase1Draws = slot.drawBuffers[drawSlot(0u, kBinOpaque)].address,
        .phase2Draws = slot.drawBuffers[drawSlot(1u, kBinOpaque)].address,
        .phase1AlphaDraws = slot.drawBuffers[drawSlot(0u, kBinAlphaTested)].address,
        .phase2AlphaDraws = slot.drawBuffers[drawSlot(1u, kBinAlphaTested)].address,
        .hizHeapIndex = hizPyramid.sampledHeapIndex(),
        .hizSamplerIndex = hizPyramid.minSamplerHeapIndex(),
        .hizMipCount = hizPyramid.mipCount(),
        .flags = flags,
        .maxPhase1Groups = kMaxPhase1Groups,
        .maxPhase2Instances = kMaxPhase2Instances,
        .maxPhase2Rejects = kMaxPhase2Rejects,
        .maxVisibleMeshlets = kMaxVisibleMeshlets,
        .maxMeshWorkgroupsX = maxMeshWorkgroupsX,
        .subPixelBits = subPixelBits,
    };
    std::memcpy(slot.params.mapped, &params, sizeof(GpuCullParams));

    lastViewProj = camera.cameraData.viewProj;
    lastProj = camera.cameraData.proj;
    lastCameraPos = currPos;
    lastCameraForward = currForward;
    lastSceneVersion = currSceneVersion;
    wasOcclusionEnabled = settings.enableOcclusion;
    wasFrozen = settings.freezeCulling;
    hasPreviousFrame = true;
    resizePending = false;
}

void GpuCulling::recordSceneUpdate(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot,
                                   const FrameData& frameData) const
{
    if (frameData.nodeInstanceCount == 0u) {
        return;
    }

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *sceneUpdateShader);

    const SceneUpdatePushData push{
        .frameRoot = frameData.frameRootAddress(frameSlot),
        .nodeInstanceLinks = frameData.nodeInstanceLinksAddress(),
    };
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(frameData.nodeInstanceCount, 64u), 1u, 1u);

    bufferBarrier(cmd, frameData.nodeInstanceBuffer(frameSlot), vk::PipelineStageFlagBits2::eComputeShader,
                  vk::AccessFlagBits2::eShaderStorageWrite,
                  vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eMeshShaderEXT |
                      vk::PipelineStageFlagBits2::eFragmentShader,
                  vk::AccessFlagBits2::eShaderStorageRead);
}

void GpuCulling::recordPhase1(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, const FrameData& frameData)
{
    FrameSlotResources& slot = slots[frameSlot];
    const CullPushData push{.cullParams = slot.params.address};

    // zero counters, indirect dispatch args, and draw phase counts via VK_KHR_device_address_commands
    recordCounterReset(cmd, slot.counterReadback);
    cmd.fillMemoryKHR(
        vk::DeviceAddressRangeKHR{.address = slot.dispatchArgs.address, .size = sizeof(GpuCullDispatchArgs)},
        vk::AddressCommandFlagBitsKHR::eStorageBufferUsage, 0u);
    for (const GpuBuffer& drawBuf : slot.drawBuffers) {
        cmd.fillMemoryKHR(vk::DeviceAddressRangeKHR{.address = drawBuf.address, .size = 16u},
                          vk::AddressCommandFlagBitsKHR::eStorageBufferUsage, 0u);
    }
    {
        std::array<vk::BufferMemoryBarrier2, 1u + kDrawSlotCount> clearBarriers{};
        clearBarriers[0] = vk::BufferMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eClear,
            .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eDrawIndirect |
                vk::PipelineStageFlagBits2::eMeshShaderEXT,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite |
                vk::AccessFlagBits2::eIndirectCommandRead,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = *slot.dispatchArgs.buffer,
            .offset = 0,
            .size = vk::WholeSize};
        for (uint32_t s = 0; s < kDrawSlotCount; ++s) {
            clearBarriers[1u + s] = vk::BufferMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eClear,
                .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eDrawIndirect |
                    vk::PipelineStageFlagBits2::eCommandPreprocessEXT,
                .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite |
                    vk::AccessFlagBits2::eIndirectCommandRead | vk::AccessFlagBits2::eCommandPreprocessReadEXT,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = *slot.drawBuffers[s].buffer,
                .offset = 0,
                .size = vk::WholeSize};
        }
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .bufferMemoryBarrierCount = static_cast<uint32_t>(clearBarriers.size()),
            .pBufferMemoryBarriers = clearBarriers.data(),
        });
    }

    if (frameData.nodeInstanceCount == 0u) {
        return;
    }

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);

    // 1. Instance cull (Phase 1)
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *cullInstP1Shader);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(frameData.nodeInstanceCount, 64u), 1u, 1u);

    {
        const std::array<vk::BufferMemoryBarrier2, 3> barriers = {
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead |
                                         vk::AccessFlagBits2::eShaderStorageWrite,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.counterReadback.counters,
                                     .offset = 0,
                                     .size = vk::WholeSize},
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.phase1Groups.buffer,
                                     .offset = 0,
                                     .size = vk::WholeSize},
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.phase2Instances.buffer,
                                     .offset = 0,
                                     .size = vk::WholeSize},
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .bufferMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
            .pBufferMemoryBarriers = barriers.data(),
        });
    }

    // 2. Prepare Phase 1 group dispatch & Phase 2 instance dispatch args
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *prepP1GroupShader);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(1u, 1u, 1u);

    bufferBarrier(cmd, *slot.dispatchArgs.buffer, vk::PipelineStageFlagBits2::eComputeShader,
                  vk::AccessFlagBits2::eShaderStorageWrite,
                  vk::PipelineStageFlagBits2::eDrawIndirect | vk::PipelineStageFlagBits2::eComputeShader,
                  vk::AccessFlagBits2::eIndirectCommandRead | vk::AccessFlagBits2::eShaderStorageRead |
                      vk::AccessFlagBits2::eShaderStorageWrite);

    // 3. Group + cluster cull (Phase 1, 1 wave per group)
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *cullGroupsP1Shader);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatchIndirect2KHR(vk::DispatchIndirect2InfoKHR{
        .addressRange = {.address = slot.dispatchArgs.address + kPhase1GroupDispatchOffset, .size = 12u},
        .addressFlags = vk::AddressCommandFlagBitsKHR::eStorageBufferUsage,
    });

    {
        const std::array<vk::BufferMemoryBarrier2, 3> barriers = {
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead |
                                         vk::AccessFlagBits2::eShaderStorageWrite,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.counterReadback.counters,
                                     .offset = 0,
                                     .size = vk::WholeSize},
            vk::BufferMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eMeshShaderEXT |
                    vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = *slot.visibleMeshlets.buffer,
                .offset = 0,
                .size = vk::WholeSize},
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead |
                                         vk::AccessFlagBits2::eShaderStorageWrite,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.phase2GroupRejects.buffer,
                                     .offset = 0,
                                     .size = vk::WholeSize},
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .bufferMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
            .pBufferMemoryBarriers = barriers.data(),
        });
    }

    // 4. Build Phase 1 IndirectCount + DGC draw buffers and set phase2VisibleOffset
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *buildP1DrawsShader);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(1u, 1u, 1u);

    {
        const std::array<vk::BufferMemoryBarrier2, 3> drawBarriers = {
            vk::BufferMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect | vk::PipelineStageFlagBits2::eMeshShaderEXT |
                    vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead | vk::AccessFlagBits2::eShaderStorageRead |
                    vk::AccessFlagBits2::eShaderStorageWrite,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = *slot.dispatchArgs.buffer,
                .offset = 0,
                .size = vk::WholeSize},
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect |
                                         vk::PipelineStageFlagBits2::eCommandPreprocessEXT,
                                     .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead |
                                         vk::AccessFlagBits2::eCommandPreprocessReadEXT,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.drawBuffers[drawSlot(0u, kBinOpaque)].buffer,
                                     .offset = 0,
                                     .size = vk::WholeSize},
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect |
                                         vk::PipelineStageFlagBits2::eCommandPreprocessEXT,
                                     .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead |
                                         vk::AccessFlagBits2::eCommandPreprocessReadEXT,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.drawBuffers[drawSlot(0u, kBinAlphaTested)].buffer,
                                     .offset = 0,
                                     .size = vk::WholeSize},
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .bufferMemoryBarrierCount = static_cast<uint32_t>(drawBarriers.size()),
            .pBufferMemoryBarriers = drawBarriers.data(),
        });
    }
}

void GpuCulling::recordPhase2(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, const FrameData& frameData) const
{
    if (!frameWillRunPhase2 || frameData.nodeInstanceCount == 0u) {
        return;
    }

    const FrameSlotResources& slot = slots[frameSlot];
    const CullPushData push{.cullParams = slot.params.address};

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);

    // 1. Re-test Phase 1 Hi-Z-rejected instances against current Hi-Z Build #1
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *cullInstP2Shader);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatchIndirect2KHR(vk::DispatchIndirect2InfoKHR{
        .addressRange = {.address = slot.dispatchArgs.address + kPhase2InstDispatchOffset, .size = 12u},
        .addressFlags = vk::AddressCommandFlagBitsKHR::eStorageBufferUsage,
    });

    {
        const std::array<vk::BufferMemoryBarrier2, 2> barriers = {
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead |
                                         vk::AccessFlagBits2::eShaderStorageWrite,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.counterReadback.counters,
                                     .offset = 0,
                                     .size = vk::WholeSize},
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.phase2GroupRejects.buffer,
                                     .offset = 0,
                                     .size = vk::WholeSize},
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .bufferMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
            .pBufferMemoryBarriers = barriers.data(),
        });
    }

    // 2. Prepare Phase 2 group/cluster dispatch args
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *prepP2GroupShader);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(1u, 1u, 1u);

    bufferBarrier(cmd, *slot.dispatchArgs.buffer, vk::PipelineStageFlagBits2::eComputeShader,
                  vk::AccessFlagBits2::eShaderStorageWrite,
                  vk::PipelineStageFlagBits2::eDrawIndirect | vk::PipelineStageFlagBits2::eComputeShader,
                  vk::AccessFlagBits2::eIndirectCommandRead | vk::AccessFlagBits2::eShaderStorageRead |
                      vk::AccessFlagBits2::eShaderStorageWrite);

    // 3. Re-test Phase 1 Hi-Z-rejected clusters against current Hi-Z Build #1
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *cullClustersP2Shader);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatchIndirect2KHR(vk::DispatchIndirect2InfoKHR{
        .addressRange = {.address = slot.dispatchArgs.address + kPhase2GroupDispatchOffset, .size = 12u},
        .addressFlags = vk::AddressCommandFlagBitsKHR::eStorageBufferUsage,
    });

    {
        const std::array<vk::BufferMemoryBarrier2, 2> barriers = {
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.counterReadback.counters,
                                     .offset = 0,
                                     .size = vk::WholeSize},
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eMeshShaderEXT |
                                         vk::PipelineStageFlagBits2::eFragmentShader |
                                         vk::PipelineStageFlagBits2::eComputeShader,
                                     .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.visibleMeshlets.buffer,
                                     .offset = 0,
                                     .size = vk::WholeSize},
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .bufferMemoryBarrierCount = static_cast<uint32_t>(barriers.size()),
            .pBufferMemoryBarriers = barriers.data(),
        });
    }

    // 4. Build Phase 2 IndirectCount + DGC draw buffers
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *buildP2DrawsShader);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(1u, 1u, 1u);

    {
        const std::array<vk::BufferMemoryBarrier2, 3> drawBarriers = {
            vk::BufferMemoryBarrier2{
                .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect | vk::PipelineStageFlagBits2::eMeshShaderEXT,
                .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead | vk::AccessFlagBits2::eShaderStorageRead,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .buffer = *slot.dispatchArgs.buffer,
                .offset = 0,
                .size = vk::WholeSize},
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect |
                                         vk::PipelineStageFlagBits2::eCommandPreprocessEXT,
                                     .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead |
                                         vk::AccessFlagBits2::eCommandPreprocessReadEXT,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.drawBuffers[drawSlot(1u, kBinOpaque)].buffer,
                                     .offset = 0,
                                     .size = vk::WholeSize},
            vk::BufferMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                                     .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                                     .dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect |
                                         vk::PipelineStageFlagBits2::eCommandPreprocessEXT,
                                     .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead |
                                         vk::AccessFlagBits2::eCommandPreprocessReadEXT,
                                     .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                     .buffer = *slot.drawBuffers[drawSlot(1u, kBinAlphaTested)].buffer,
                                     .offset = 0,
                                     .size = vk::WholeSize},
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .bufferMemoryBarrierCount = static_cast<uint32_t>(drawBarriers.size()),
            .pBufferMemoryBarriers = drawBarriers.data(),
        });
    }
}

void GpuCulling::recordReadback(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot)
{
    FrameSlotResources& slot = slots[frameSlot];
    recordCounterReadback(cmd, slot.counterReadback, vk::PipelineStageFlagBits2::eComputeShader);
    slot.hasSubmitted = true;
}
