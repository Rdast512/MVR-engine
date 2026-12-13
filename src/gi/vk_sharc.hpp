#pragma once

#include "../Constants.h"
#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../render/debug_view.hpp"
#include "../render/vk_shader_objects.hpp"
#include "../util/vk_utils.hpp"
#include "vk_nrc.hpp"

#include <glm/glm.hpp>

#include <array>
#include <cstdint>

class VkTracyContext;

struct SharcSettings
{
    bool updateCache = true;
    uint32_t capacityLog2 = 20u; // 18..22 (256K..4M entries; default 20 = 1,048,576 = 40 MiB)
    uint32_t downscaleFactor = 5u; // 1..10 (sparse update grid = renderExtent / downscaleFactor)
    uint32_t updateMaxBounces = 4u; // 2..6 bounces with previous-frame SHaRC resampling
    uint32_t accumulationFrameNum = 20u; // temporal accumulation window (1..120)
    uint32_t staleFrameNumMax = 60u; // stale cell eviction threshold (8..256)
    float sceneScale = 30.0f; // world-space voxel density scale (5..100)
    float levelBias = 0.0f; // logarithmic grid level bias (-2..2)
    float roughnessThreshold = 0.4f; // update-only roughness clamp
    float radianceScale = 1000.0f; // quantization scale for u32 atomic accumulation
    bool materialDemodulation = true;
    bool requestClearNextFrame = false;
};

struct SharcStats
{
    bool allocated = false;
    bool activeThisFrame = false;
    uint32_t capacity = 0u;
    uint32_t occupiedCells = 0u;
    vk::Extent2D updateExtent{};
    uint64_t allocatedBufferBytes = 0u;
    uint32_t updatedFrames = 0u;
};

struct SharcUpdateInputs
{
    vk::DeviceAddress frameRootAddress = 0;
    vk::DeviceAddress worldLightsAddress = 0;
    vk::DeviceAddress lightPresampleAddress = 0;
    uint32_t totalLightCount = 0;
    uint32_t frameIndex = 0;
    glm::vec3 sunToLight{0.0f, 1.0f, 0.0f};
    glm::vec3 sunRadiance{0.0f, 0.0f, 0.0f};
    glm::vec3 skyZenithColor{0.18f, 0.42f, 0.85f};
    glm::vec3 skyHorizonColor{0.68f, 0.78f, 0.92f};
    float skyIntensity = 0.85f;
    float maxBounceRadiance = 20.0f;
    bool skyEnabled = true;
    bool enableFireflyClamp = true;
};

// M4.3 SHaRC 1.8.3 Spatial Hash Radiance Cache (pure Vulkan 1.4 compute + 64-bit BDA atomics).
// Lazily allocates DeviceOnly hash/accumulation/resolved buffers when active and retires them cleanly when Off/NRC.
class SharcRadianceCache
{
public:
    SharcRadianceCache(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager);
    ~SharcRadianceCache();

    SharcRadianceCache(const SharcRadianceCache&) = delete;
    SharcRadianceCache& operator=(const SharcRadianceCache&) = delete;
    SharcRadianceCache(SharcRadianceCache&&) = delete;
    SharcRadianceCache& operator=(SharcRadianceCache&&) = delete;

    void init(const ShaderObjects& shaderObjects);
    void release() noexcept;

    void beginFrame(uint32_t frameSlot, vk::Extent2D renderExtent, const glm::vec3& cameraPosition,
                    RadianceCacheMode activeCacheMode, DebugView activeDebugView, bool indirectEnabled,
                    bool unbiasedAccumulation, uint64_t sceneVersion);

    // records optional sharc_clear + sparse sharc_update + sharc_resolve + compute barrier before pathtrace
    void recordUpdateAndResolve(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, const SharcUpdateInputs& inputs,
                                VkTracyContext* tracyCtx);

    [[nodiscard]] bool isReady() const noexcept
    {
        return *updateShader != nullptr && *resolveShader != nullptr && *clearShader != nullptr;
    }
    [[nodiscard]] bool isActiveThisFrame() const noexcept { return activeThisFrame; }
    [[nodiscard]] bool isAllocated() const noexcept { return *hashEntriesBuffer != nullptr; }
    [[nodiscard]] vk::DeviceAddress sharcDataAddress(uint32_t frameSlot) const noexcept
    {
        return sharcDataBuffers[frameSlot].address;
    }
    [[nodiscard]] const SharcStats& stats() const noexcept { return lastStats; }

    SharcSettings settings{};

private:
    void ensureBuffers(uint32_t targetCapacity);
    void releaseBuffers() noexcept;

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;

    vk::raii::ShaderEXT updateShader = nullptr;
    vk::raii::ShaderEXT resolveShader = nullptr;
    vk::raii::ShaderEXT clearShader = nullptr;

    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> sharcDataBuffers{};
    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> occupiedCounterBuffers{};

    // Lazy DeviceOnly SHaRC hash grid buffers (8 B + 16 B + 16 B = 40 B/entry)
    vk::raii::Buffer hashEntriesBuffer = nullptr;
    VmaAllocation hashEntriesMemory = nullptr;
    vk::DeviceAddress hashEntriesAddress = 0;

    vk::raii::Buffer accumulationBuffer = nullptr;
    VmaAllocation accumulationMemory = nullptr;
    vk::DeviceAddress accumulationAddress = 0;

    vk::raii::Buffer resolvedBuffer = nullptr;
    VmaAllocation resolvedMemory = nullptr;
    vk::DeviceAddress resolvedAddress = 0;

    uint32_t allocatedCapacity = 0u;
    vk::Extent2D updateExtent{};
    glm::vec3 prevCameraPosition{0.0f};
    bool hasPrevCamera = false;
    bool activeThisFrame = false;
    bool clearNextFrame = true;
    uint64_t lastSceneVersion = 0u;
    float lastSceneScale = 0.0f;
    float lastLevelBias = 0.0f;
    bool lastMaterialDemod = true;
    SharcStats lastStats{};
};
