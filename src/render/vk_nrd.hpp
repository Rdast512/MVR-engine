#pragma once

#include "../Constants.h"
#include "core/types.hpp"
#include "core/vk_allocator.hpp"
#include "core/vk_descriptors.hpp"
#include "core/vk_device.hpp"
#include "core/vk_frame_sync.hpp"
#include "util/vk_utils.hpp"

#include <array>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>
#include <vulkan/vulkan_raii.hpp>

namespace nrd
{
struct Instance;
}

// NRD v4.17.3 RELAX_DIFFUSE_SPECULAR Vulkan wrapper (D:\Solis RELAX settings).
// Creates classic Vulkan compute pipelines + descriptor sets for NRD's embedded SPIR-V shaders and runs them inside
// Renderer::recordIsolated alongside the engine's descriptor-heap passes. Resources are lazily allocated only while
// DenoiserMode::NrdRelax is active.
class NrdDenoiser
{
public:
    // Mirrors D:\Solis RelaxSettings defaults (Engine/src/Core/Variables.h:236-250)
    struct Settings
    {
        uint32_t maxAccumulatedFrames = 20;
        uint32_t maxFastAccumulatedFrames = 4;
        float diffusePrepassBlurRadius = 30.0f;
        float specularPrepassBlurRadius = 50.0f;
        float minHitDistanceWeight = 0.1f;
        float diffusePhiLuminance = 1.0f;
        float specularPhiLuminance = 1.0f;
        uint32_t atrousIterations = 5;
        float depthThreshold = 0.003f;
        float lobeAngleFraction = 0.5f;
        float roughnessFraction = 0.15f;
        bool isAntiFireflyEnabled = true;

        bool operator==(const Settings&) const = default;
    };

    struct Frame
    {
        glm::mat4 view{1.0f};
        glm::mat4 proj{1.0f};
        glm::vec2 jitterPixels{0.0f};
        float farZ = 1000.0f;
        float frameDeltaMs = 0.0f;
        uint32_t frameNumber = 0;
        uint32_t frameSlot = 0;
        bool isReset = false;
    };

    NrdDenoiser(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager);
    ~NrdDenoiser();

    NrdDenoiser(const NrdDenoiser&) = delete;
    NrdDenoiser& operator=(const NrdDenoiser&) = delete;
    NrdDenoiser(NrdDenoiser&&) = delete;
    NrdDenoiser& operator=(NrdDenoiser&&) = delete;

    // Allocates NRD instance, SPIR-V compute pipelines, pool textures, and IO images for renderExtent (device idle).
    void recreate(vk::Extent2D renderExtent);
    // Releases all NRD GPU resources and descriptor heap indices (device idle).
    void release();
    [[nodiscard]] bool isReady() const noexcept { return instance != nullptr; }

    // Transitions newly created IO and pool images from eUndefined to eGeneral on the main command buffer.
    void recordPendingInit(vk::raii::CommandBuffer& cmd);
    // Runs NRD RELAX dispatches on sdkCmd (classic Vulkan descriptor sets; expects recordIsolated to rebind heaps).
    void evaluate(const vk::raii::CommandBuffer& sdkCmd, const Frame& frame);

    Settings settings;

    // Heap indices written by passes/nrd_prepare.slang and read by passes/nrd_composite.slang
    [[nodiscard]] uint32_t viewZStorageIndex() const noexcept { return viewZ.storageIndex; }
    [[nodiscard]] uint32_t normalRoughnessStorageIndex() const noexcept { return normalRoughness.storageIndex; }
    [[nodiscard]] uint32_t motionStorageIndex() const noexcept { return motion.storageIndex; }
    [[nodiscard]] uint32_t diffInputStorageIndex() const noexcept { return diffRadianceHitDist.storageIndex; }
    [[nodiscard]] uint32_t specInputStorageIndex() const noexcept { return specRadianceHitDist.storageIndex; }
    [[nodiscard]] uint32_t diffOutputSampledIndex() const noexcept { return outDiffRadianceHitDist.sampledIndex; }
    [[nodiscard]] uint32_t specOutputSampledIndex() const noexcept { return outSpecRadianceHitDist.sampledIndex; }

private:
    struct Texture
    {
        vk::raii::Image image = nullptr;
        VmaAllocation memory = nullptr;
        vk::raii::ImageView view = nullptr;
        uint32_t storageIndex = kNoneIndex;
        uint32_t sampledIndex = kNoneIndex;
    };

    void createIoTextures();
    void createPoolTextures();
    void createPipelinesAndDescriptors();
    void destroyTexture(Texture& texture, bool freeHeapSlots);

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;

    nrd::Instance* instance = nullptr;
    vk::Extent2D extent{};
    bool isPendingInit = false;

    glm::mat4 prevView{1.0f};
    glm::mat4 prevProj{1.0f};
    glm::vec2 prevJitterPixels{0.0f};
    bool hasHistory = false;

    Texture viewZ;
    Texture normalRoughness;
    Texture motion;
    Texture diffRadianceHitDist;
    Texture specRadianceHitDist;
    Texture outDiffRadianceHitDist;
    Texture outSpecRadianceHitDist;
    std::vector<Texture> poolTextures;

    vk::raii::Sampler nearestClampSampler = nullptr;
    vk::raii::Sampler linearClampSampler = nullptr;
    vk::raii::DescriptorSetLayout resourcesSetLayout = nullptr;
    vk::raii::DescriptorSetLayout cbSamplersSetLayout = nullptr;
    vk::raii::PipelineLayout pipelineLayout = nullptr;
    std::vector<vk::raii::Pipeline> pipelines;
    vk::raii::DescriptorPool descriptorPool = nullptr;
    vk::raii::DescriptorSet cbSamplersSet = nullptr;
    std::array<std::vector<vk::raii::DescriptorSet>, MAX_FRAMES_IN_FLIGHT> dispatchSets;
    HostBuffer constantBuffer;
    uint32_t cbSlotStride = 0;
    uint32_t setsPerFrame = 0;
};
