#pragma once

#include "../Constants.h"
#include "../core/types.hpp"
#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../util/vk_utils.hpp"
#include "vk_shader_objects.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vulkan/vulkan_raii.hpp>

enum class MaterialResolveBin : uint32_t
{
    Background = 0, // depth == 0.0 (sky)
    Standard = 1, // core metallic-roughness GpuMaterial (no extension row, not unlit)
    Unlit = 2, // GpuMaterialFlag::Unlit
    PbrExtended = 3, // sparse GpuMaterialExtension or SpecularGlossiness
    Count = 4,
};
inline constexpr uint32_t kResolveBinCount = static_cast<uint32_t>(MaterialResolveBin::Count);

// Matches GpuMaterialBinCounters in shaders/core/material_bins.slang (32 B).
struct GpuMaterialBinCounters
{
    std::array<uint32_t, kResolveBinCount> binTileCounts{};
    uint32_t overflowCount = 0;
    uint32_t dgcSequenceCount = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(GpuMaterialBinCounters) == 32);
static_assert(offsetof(GpuMaterialBinCounters, dgcSequenceCount) == 20);

// Matches GpuBinDispatchCommand in shaders/core/material_bins.slang (16 B).
struct alignas(16) GpuBinDispatchCommand
{
    uint32_t groupCountX = 0;
    uint32_t groupCountY = 1;
    uint32_t groupCountZ = 1;
    uint32_t pad0 = 0;
};
static_assert(sizeof(GpuBinDispatchCommand) == 16);

// Matches ResolveBinPushData in shaders/core/material_bins.slang (24 B).
struct ResolveBinPushData
{
    vk::DeviceAddress frameRoot = 0;
    vk::DeviceAddress binParams = 0;
    uint32_t binId = 0;
    uint32_t pad0 = 0;
};
static_assert(std::is_trivially_copyable_v<ResolveBinPushData>);
static_assert(sizeof(ResolveBinPushData) == 24);

// Matches ResolveDgcSequence in shaders/core/material_bins.slang (48 B, 16-byte aligned).
struct alignas(16) ResolveDgcSequence
{
    uint32_t shaderIndex = 0;
    uint32_t pad0 = 0;
    ResolveBinPushData pushData{};
    uint32_t groupCountX = 0;
    uint32_t groupCountY = 1;
    uint32_t groupCountZ = 1;
    uint32_t pad1 = 0;
};
static_assert(std::is_trivially_copyable_v<ResolveDgcSequence>);
static_assert(offsetof(ResolveDgcSequence, shaderIndex) == 0);
static_assert(offsetof(ResolveDgcSequence, pushData) == 8);
static_assert(offsetof(ResolveDgcSequence, groupCountX) == 32);
static_assert(sizeof(ResolveDgcSequence) == 48);

// Matches GpuMaterialBinParams in shaders/core/material_bins.slang (64 B).
struct alignas(16) GpuMaterialBinParams
{
    vk::DeviceAddress frameRoot = 0;
    vk::DeviceAddress counters = 0;
    vk::DeviceAddress tileLists = 0;
    vk::DeviceAddress dispatchArgs = 0;
    vk::DeviceAddress dgcSequences = 0;
    uint32_t binIdStorage = kNoneIndex;
    uint32_t binIdSampled = kNoneIndex;
    uint32_t maxTilesPerBin = 0;
    uint32_t tilesX = 0;
    uint32_t tilesY = 0;
    uint32_t pad0 = 0;
};
static_assert(sizeof(GpuMaterialBinParams) == 64);

struct MaterialBinSettings
{
    // true = 8x8 tile classify + per-bin resolve (DispatchIndirect or DGC execution set); false = monolithic
    // vis_resolve
    bool enabled = true;
};

struct MaterialBinStats
{
    GpuMaterialBinCounters counters{};
    uint32_t totalTiles = 0;
    bool usingDgc = false;
};

// M6.1: 8x8 visibility-buffer tile classifier + specialized per-bin compute resolve (DispatchIndirect / DGC).
class MaterialBins
{
public:
    MaterialBins(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager,
                 const ShaderObjects& shaderObjects);
    ~MaterialBins();

    MaterialBins(const MaterialBins&) = delete;
    MaterialBins& operator=(const MaterialBins&) = delete;
    MaterialBins(MaterialBins&&) = delete;
    MaterialBins& operator=(MaterialBins&&) = delete;

    void init();
    void recreate(vk::Extent2D renderExtent);

    // Reads prior slot counters, updates Tracy plots, and refreshes GpuMaterialBinParams for frameSlot.
    void beginFrame(uint32_t frameSlot, vk::DeviceAddress frameRootAddress, bool useDgc);

    // Runs vis_classify (8x8) + vis_build_resolve_args (+ DGC preprocess when useDgc).
    void recordClassify(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, bool useDgc);

    // Runs specialized per-bin resolve (single DGC execution-set execute or 4x DispatchIndirect).
    void recordResolve(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, vk::DeviceAddress frameRootAddress,
                       bool useDgc) const;

    // Copies bin counters to frameSlot's host-cached readback buffer.
    void recordReadback(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot);

    [[nodiscard]] bool isValid() const noexcept { return extent.width > 0 && extent.height > 0; }
    [[nodiscard]] bool isEnabled() const noexcept { return settings.enabled && isValid(); }
    [[nodiscard]] const MaterialBinStats& stats() const noexcept { return latestStats; }

    MaterialBinSettings settings{};

private:
    struct FrameSlotResources
    {
        GpuBuffer tileLists;
        GpuBuffer dispatchArgs;
        GpuBuffer dgcSequences;
        HostBuffer params;
        CounterReadback counterReadback;
        bool hasSubmitted = false;
    };

    void ensureDgcReady();
    void destroyBinImage() noexcept;
    void destroyTileLists() noexcept;
    void destroyDgcResources() noexcept;
    void fillDgcInfo(vk::GeneratedCommandsInfoEXT& info, uint32_t frameSlot) const;

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;
    const ShaderObjects& shaderObjects;

    vk::Format binIdFormat = vk::Format::eR8Uint;
    vk::Extent2D extent{};
    uint32_t tilesX = 0;
    uint32_t tilesY = 0;
    uint32_t maxTilesPerBin = 0;

    // Per-pixel binId image (R8_UINT, or R32_UINT fallback)
    vk::raii::Image binIdImage = nullptr;
    VmaAllocation binIdMemory = nullptr;
    vk::raii::ImageView binIdView = nullptr;
    uint32_t binIdSampled = kNoneIndex;
    uint32_t binIdStorage = kNoneIndex;

    std::array<FrameSlotResources, MAX_FRAMES_IN_FLIGHT> slots;

    // Standard compute shaders (DispatchIndirect path; always safe under GPU-AV)
    vk::raii::ShaderEXT classifyShader = nullptr;
    vk::raii::ShaderEXT buildArgsShader = nullptr;
    std::array<vk::raii::ShaderEXT, kResolveBinCount> binShaders = {nullptr, nullptr, nullptr, nullptr};

    // Lazily created DGC compute execution-set resources (avoids eIndirectBindable under VVL 1.4.363.1 GPU-AV)
    bool dgcInitialized = false;
    std::array<vk::raii::ShaderEXT, kResolveBinCount> dgcBinShaders = {nullptr, nullptr, nullptr, nullptr};
    vk::raii::IndirectExecutionSetEXT indirectExecutionSet = nullptr;
    vk::raii::IndirectCommandsLayoutEXT dgcLayout = nullptr;
    vk::raii::CommandPool statePool = nullptr;
    vk::raii::CommandBuffer stateCommandBuffer = nullptr;
    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> preprocessBuffers = {nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> preprocessMemory = {nullptr, nullptr};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> preprocessAddresses = {0, 0};
    vk::DeviceSize preprocessSize = 0;

    MaterialBinStats latestStats{};
};
