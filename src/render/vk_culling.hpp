#pragma once

#include "../Constants.h"
#include "../core/types.hpp"
#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../core/vk_frame_data.hpp"
#include "../scene/vk_camera.hpp"
#include "../util/vk_utils.hpp"
#include "push_data.hpp"
#include "vk_hiz.hpp"
#include "vk_shader_objects.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

// Matches GpuCullCounters in shaders/core/culling.slang (64 B).
struct GpuCullCounters
{
    uint32_t phase1Groups = 0;
    uint32_t phase1Visible = 0;
    uint32_t phase2Instances = 0;
    uint32_t phase2GroupRejects = 0;
    uint32_t phase2Visible = 0;
    uint32_t totalVisible = 0;
    uint32_t culledInstances = 0;
    uint32_t culledGroups = 0;
    uint32_t culledClustersFrustum = 0;
    uint32_t culledClustersCone = 0;
    uint32_t culledClustersSubPixel = 0;
    uint32_t culledClustersHiZ = 0;
    uint32_t overflowCount = 0;
    uint32_t phase1AlphaVisible = 0;
    uint32_t phase2AlphaVisible = 0;
    uint32_t totalAlphaVisible = 0;
};
static_assert(sizeof(GpuCullCounters) == 64);

// Matches GpuCullDispatchArgs in shaders/core/culling.slang (96 B).
struct GpuCullDispatchArgs
{
    uint32_t phase1GroupX = 0;
    uint32_t phase1GroupY = 1;
    uint32_t phase1GroupZ = 1;
    uint32_t phase1DrawX = 0;
    uint32_t phase1DrawY = 1;
    uint32_t phase1DrawZ = 1;
    uint32_t phase2InstX = 0;
    uint32_t phase2InstY = 1;
    uint32_t phase2InstZ = 1;
    uint32_t phase2GroupX = 0;
    uint32_t phase2GroupY = 1;
    uint32_t phase2GroupZ = 1;
    uint32_t phase2DrawX = 0;
    uint32_t phase2DrawY = 1;
    uint32_t phase2DrawZ = 1;
    uint32_t phase2VisibleOffset = 0;
    uint32_t phase1AlphaDrawX = 0;
    uint32_t phase1AlphaDrawY = 1;
    uint32_t phase1AlphaDrawZ = 1;
    uint32_t phase2AlphaDrawX = 0;
    uint32_t phase2AlphaDrawY = 1;
    uint32_t phase2AlphaDrawZ = 1;
    uint32_t phase2AlphaVisibleOffset = 0;
    uint32_t alphaVisibleBase = 0;
};
static_assert(sizeof(GpuCullDispatchArgs) == 96);
static_assert(offsetof(GpuCullDispatchArgs, phase1GroupX) == 0);
static_assert(offsetof(GpuCullDispatchArgs, phase1DrawX) == 12);
static_assert(offsetof(GpuCullDispatchArgs, phase2InstX) == 24);
static_assert(offsetof(GpuCullDispatchArgs, phase2GroupX) == 36);
static_assert(offsetof(GpuCullDispatchArgs, phase2DrawX) == 48);
static_assert(offsetof(GpuCullDispatchArgs, phase2VisibleOffset) == 60);
static_assert(offsetof(GpuCullDispatchArgs, phase1AlphaDrawX) == 64);
static_assert(offsetof(GpuCullDispatchArgs, phase2AlphaDrawX) == 76);
static_assert(offsetof(GpuCullDispatchArgs, phase2AlphaVisibleOffset) == 88);
static_assert(offsetof(GpuCullDispatchArgs, alphaVisibleBase) == 92);

// Matches GpuCullParams in shaders/core/culling.slang (288 B).
struct alignas(16) GpuCullParams
{
    glm::mat4 cullViewProj{1.0f};
    glm::mat4 prevCullViewProj{1.0f};
    glm::vec4 cullCameraPos{0.0f}; // xyz = world camera pos, w = nearZ
    glm::vec4 viewportAndHiZ{0.0f}; // renderW, renderH, hizW, hizH
    vk::DeviceAddress frameRoot = 0;
    vk::DeviceAddress phase1Groups = 0;
    vk::DeviceAddress phase2Instances = 0;
    vk::DeviceAddress phase2GroupRejects = 0;
    vk::DeviceAddress visibleMeshlets = 0;
    vk::DeviceAddress counters = 0;
    vk::DeviceAddress dispatchArgs = 0;
    vk::DeviceAddress phase1Draws = 0;
    vk::DeviceAddress phase2Draws = 0;
    vk::DeviceAddress phase1AlphaDraws = 0;
    vk::DeviceAddress phase2AlphaDraws = 0;
    uint32_t hizHeapIndex = kNoneIndex;
    uint32_t hizSamplerIndex = kNoneIndex;
    uint32_t hizMipCount = 0;
    uint32_t flags = 0;
    uint32_t maxPhase1Groups = 0;
    uint32_t maxPhase2Instances = 0;
    uint32_t maxPhase2Rejects = 0;
    uint32_t maxVisibleMeshlets = 0;
    uint32_t maxMeshWorkgroupsX = 0;
    uint32_t subPixelBits = 8;
};
static_assert(sizeof(GpuCullParams) == 288);
static_assert(offsetof(GpuCullParams, frameRoot) == 160);
static_assert(offsetof(GpuCullParams, phase1Draws) == 216);
static_assert(offsetof(GpuCullParams, phase2Draws) == 224);
static_assert(offsetof(GpuCullParams, phase1AlphaDraws) == 232);
static_assert(offsetof(GpuCullParams, phase2AlphaDraws) == 240);
static_assert(offsetof(GpuCullParams, hizHeapIndex) == 248);
static_assert(offsetof(GpuCullParams, subPixelBits) == 284);

struct CullingSettings
{
    bool enableFrustum = true;
    bool enableOcclusion = true;
    bool enableNormalCone = true;
    bool enableSubPixel = true;
    bool freezeCulling = false;
    // false = vkCmdDrawMeshTasksIndirectCount2EXT, true = VK_EXT_device_generated_commands
    bool useDgc = false;
};

struct CullingStats
{
    GpuCullCounters counters{};
    bool historyValid = false;
    std::string invalidationReason = "Startup";
};

// GPU scene update + two-phase GPU instance/group/cluster culling (reverse-Z Hi-Z + wave compaction).
class GpuCulling
{
public:
    static constexpr uint32_t kMaxPhase1Groups = 65536;
    static constexpr uint32_t kMaxPhase2Instances = 65536;
    static constexpr uint32_t kMaxPhase2Rejects = 65536;
    static constexpr uint32_t kMaxVisibleMeshlets = 524288;

    static constexpr vk::DeviceSize kPhase1GroupDispatchOffset = offsetof(GpuCullDispatchArgs, phase1GroupX);
    static constexpr vk::DeviceSize kPhase1DrawOffset = offsetof(GpuCullDispatchArgs, phase1DrawX);
    static constexpr vk::DeviceSize kPhase2InstDispatchOffset = offsetof(GpuCullDispatchArgs, phase2InstX);
    static constexpr vk::DeviceSize kPhase2GroupDispatchOffset = offsetof(GpuCullDispatchArgs, phase2GroupX);
    static constexpr vk::DeviceSize kPhase2DrawOffset = offsetof(GpuCullDispatchArgs, phase2DrawX);

    GpuCulling(const Device& device, const VkAllocator& allocator, const DescriptorManager& descriptorManager);
    ~GpuCulling();

    GpuCulling(const GpuCulling&) = delete;
    GpuCulling& operator=(const GpuCulling&) = delete;
    GpuCulling(GpuCulling&&) = delete;
    GpuCulling& operator=(GpuCulling&&) = delete;

    void init(const ShaderObjects& shaderObjects);
    void onResize();

    // Reads prior slot counters, evaluates Hi-Z history validity / freeze state, and writes GpuCullParams for
    // frameSlot.
    void beginFrame(uint32_t frameSlot, const Camera& camera, const FrameData& frameData, const HiZPyramid& hizPyramid,
                    vk::Extent2D renderExtent);

    // Expands static GpuNodeInstanceLink[] into frameSlot's DeviceOnly GpuNodeInstance[] buffer.
    void recordSceneUpdate(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, const FrameData& frameData) const;

    // Phase 1 culling: clears counters/args, culls instances -> groups -> clusters into visibleMeshlets[].
    void recordPhase1(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, const FrameData& frameData);

    // Phase 2 culling (after Hi-Z Build #1): re-tests Phase 1 Hi-Z rejects against current Hi-Z and appends to
    // visibleMeshlets[].
    void recordPhase2(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, const FrameData& frameData) const;

    // Copies GPU counters to frameSlot's host-cached readback buffer.
    void recordReadback(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot);

    [[nodiscard]] vk::DeviceAddress dispatchArgsAddress(uint32_t frameSlot) const noexcept
    {
        return slots[frameSlot].dispatchArgs.address;
    }
    [[nodiscard]] vk::DeviceAddress visibleMeshletsAddress(uint32_t frameSlot) const noexcept
    {
        return slots[frameSlot].visibleMeshlets.address;
    }
    static constexpr uint32_t kBinOpaque = 0u;
    static constexpr uint32_t kBinAlphaTested = 1u;
    static constexpr uint32_t kBinCount = 2u;
    static constexpr uint32_t kDrawSlotCount = 4u; // phase * 2 + bin

    [[nodiscard]] static constexpr uint32_t drawSlot(uint32_t phase, uint32_t bin) noexcept
    {
        return phase * kBinCount + bin;
    }

    [[nodiscard]] vk::DeviceAddress drawIndirectCommandsAddress(uint32_t frameSlot, uint32_t phase,
                                                                uint32_t bin = 0u) const noexcept
    {
        return slots[frameSlot].drawBuffers[drawSlot(phase, bin)].address +
            offsetof(GpuDrawPhaseBuffer, indirectCommands);
    }
    [[nodiscard]] vk::DeviceAddress drawIndirectCountAddress(uint32_t frameSlot, uint32_t phase,
                                                             uint32_t bin = 0u) const noexcept
    {
        return slots[frameSlot].drawBuffers[drawSlot(phase, bin)].address + offsetof(GpuDrawPhaseBuffer, indirectCount);
    }
    [[nodiscard]] vk::DeviceAddress drawDgcSequencesAddress(uint32_t frameSlot, uint32_t phase,
                                                            uint32_t bin = 0u) const noexcept
    {
        return slots[frameSlot].drawBuffers[drawSlot(phase, bin)].address + offsetof(GpuDrawPhaseBuffer, dgcSequences);
    }
    [[nodiscard]] vk::DeviceAddress drawDgcCountAddress(uint32_t frameSlot, uint32_t phase,
                                                        uint32_t bin = 0u) const noexcept
    {
        return slots[frameSlot].drawBuffers[drawSlot(phase, bin)].address +
            offsetof(GpuDrawPhaseBuffer, dgcSequenceCount);
    }
    [[nodiscard]] uint32_t drawChunkStride() const noexcept
    {
        return std::max(std::min(maxMeshWorkgroupsX, kMaxVisibleMeshlets >> 1u), 1u);
    }

    [[nodiscard]] bool shouldRunPhase2() const noexcept { return frameWillRunPhase2; }
    [[nodiscard]] bool shouldRebuildHiZ() const noexcept { return frameWillRebuildHiZ; }
    [[nodiscard]] bool isUsingDgcThisFrame() const noexcept { return frameUsesDgc; }

    CullingSettings settings;
    [[nodiscard]] const CullingStats& stats() const noexcept { return latestStats; }

private:
    struct FrameSlotResources
    {
        GpuBuffer phase1Groups;
        GpuBuffer phase2Instances;
        GpuBuffer phase2GroupRejects;
        GpuBuffer visibleMeshlets;
        GpuBuffer dispatchArgs;
        // indexed by drawSlot(phase, bin): 0=P1 Opaque, 1=P1 Alpha, 2=P2 Opaque, 3=P2 Alpha
        std::array<GpuBuffer, kDrawSlotCount> drawBuffers;
        HostBuffer params;
        CounterReadback counterReadback;
        bool hasSubmitted = false;
    };

    void destroyBuffers() noexcept;

    const Device& device;
    const VkAllocator& allocator;
    const DescriptorManager& descriptorManager;

    std::array<FrameSlotResources, MAX_FRAMES_IN_FLIGHT> slots;

    vk::raii::ShaderEXT sceneUpdateShader = nullptr;
    vk::raii::ShaderEXT cullInstP1Shader = nullptr;
    vk::raii::ShaderEXT prepP1GroupShader = nullptr;
    vk::raii::ShaderEXT cullGroupsP1Shader = nullptr;
    vk::raii::ShaderEXT buildP1DrawsShader = nullptr;
    vk::raii::ShaderEXT cullInstP2Shader = nullptr;
    vk::raii::ShaderEXT prepP2GroupShader = nullptr;
    vk::raii::ShaderEXT cullClustersP2Shader = nullptr;
    vk::raii::ShaderEXT buildP2DrawsShader = nullptr;

    uint32_t maxMeshWorkgroupsX = 65535;
    uint32_t subPixelBits = 8;

    // history & freeze state
    bool hasPreviousFrame = false;
    bool resizePending = false;
    bool wasOcclusionEnabled = true;
    bool wasFrozen = false;
    bool freezePyramidReady = false;
    bool frameWillRunPhase2 = false;
    bool frameWillRebuildHiZ = true;
    bool frameUsesDgc = false;
    uint64_t lastSceneVersion = 0;
    glm::mat4 lastViewProj{1.0f};
    glm::mat4 lastProj{1.0f};
    glm::vec3 lastCameraPos{0.0f};
    glm::vec3 lastCameraForward{0.0f, 0.0f, -1.0f};
    glm::mat4 frozenCullViewProj{1.0f};
    glm::vec4 frozenCullCameraPos{0.0f};

    CullingStats latestStats;
};
