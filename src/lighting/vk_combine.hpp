#pragma once

#include "../Constants.h"
#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../render/vk_shader_objects.hpp"
#include "../util/vk_utils.hpp"

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <string_view>

class VkTracyContext;

struct CombineInputs
{
    vk::DeviceAddress frameRootAddress = 0;
    uint32_t frameSlot = 0;
    uint32_t directRadianceSampled = kNoneIndex;
    uint32_t indirectRadianceSampled = kNoneIndex;
    uint32_t directDemodDiffSampled = kNoneIndex;
    uint32_t directDemodSpecSampled = kNoneIndex;
    uint32_t indirectDemodDiffSampled = kNoneIndex;
    uint32_t indirectDemodSpecSampled = kNoneIndex;
    glm::vec3 sunToLight{0.0f, 1.0f, 0.0f};
    glm::vec3 sunRadiance{0.0f, 0.0f, 0.0f};
    glm::vec3 skyZenithColor{0.18f, 0.42f, 0.85f};
    glm::vec3 skyHorizonColor{0.68f, 0.78f, 0.92f};
    float skyIntensity = 0.85f;
    float demodExposure = 1.0f;
    bool directActive = false;
    bool indirectActive = false;
    bool primaryCacheActive = false;
    bool skyEnabled = true;
    bool outputNrdDemod = false;
};

// M4.4 Combine pass (engine_spec.md §11.6).
// Owns combined linear HDR noisyColor (RGBA16F), lazy NRD combined demodulated diff/spec (RGBA16F),
// and lazy 0-bounce primaryCache target (RGBA16F) modulated by Material AO.
class CombinePass
{
public:
    CombinePass(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager);
    ~CombinePass();

    CombinePass(const CombinePass&) = delete;
    CombinePass& operator=(const CombinePass&) = delete;
    CombinePass(CombinePass&&) = delete;
    CombinePass& operator=(CombinePass&&) = delete;

    void init(const ShaderObjects& shaderObjects);
    void recreate(vk::Extent2D renderExtent);
    void release() noexcept;

    void beginFrame(vk::Extent2D renderExtent, bool needNrdDemod, bool needPrimaryCache);
    void recordCombine(const vk::raii::CommandBuffer& cmd, const CombineInputs& inputs, VkTracyContext* tracyCtx) const;

    [[nodiscard]] bool isReady() const noexcept { return *combineShader != nullptr && noisyColor.image != nullptr; }

    [[nodiscard]] vk::Image noisyColorImage() const noexcept { return *noisyColor.image; }
    [[nodiscard]] vk::ImageView noisyColorView() const noexcept { return *noisyColor.view; }
    [[nodiscard]] uint32_t noisyColorSampledHeapIndex() const noexcept { return noisyColor.sampledHeapIndex; }

    [[nodiscard]] uint32_t combinedDemodDiffSampledHeapIndex() const noexcept
    {
        return combinedDemodDiff.sampledHeapIndex;
    }
    [[nodiscard]] uint32_t combinedDemodSpecSampledHeapIndex() const noexcept
    {
        return combinedDemodSpec.sampledHeapIndex;
    }

    [[nodiscard]] vk::Image primaryCacheImage() const noexcept { return *primaryCache.image; }
    [[nodiscard]] uint32_t primaryCacheStorageHeapIndex() const noexcept { return primaryCache.storageHeapIndex; }
    [[nodiscard]] uint32_t primaryCacheSampledHeapIndex() const noexcept { return primaryCache.sampledHeapIndex; }

private:
    struct TargetImage
    {
        vk::raii::Image image = nullptr;
        VmaAllocation memory = nullptr;
        vk::raii::ImageView view = nullptr;
        uint32_t sampledHeapIndex = kNoneIndex;
        uint32_t storageHeapIndex = kNoneIndex;
    };

    void createTargetImage(TargetImage& target, vk::Format format, std::string_view debugName);
    void destroyTargetImage(TargetImage& target) noexcept;
    void ensureCoreTargets(vk::Extent2D renderExtent);
    void ensureNrdTargets();
    void destroyNrdTargets() noexcept;
    void ensurePrimaryCacheTarget();
    void destroyPrimaryCacheTarget() noexcept;

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;

    vk::Extent2D extent{};
    vk::raii::ShaderEXT combineShader = nullptr;
    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> paramsBuffers;

    TargetImage noisyColor; // RGBA16F combined modulated HDR
    TargetImage combinedDemodDiff; // RGBA16F lazy NRD combined demodulated diffuse + hitDist
    TargetImage combinedDemodSpec; // RGBA16F lazy NRD combined demodulated specular + hitDist
    TargetImage primaryCache; // RGBA16F lazy 0-bounce primary radiance cache target
};
