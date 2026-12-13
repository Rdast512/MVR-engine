#pragma once

#include "../Constants.h"
#include "../core/types.hpp"
#include "../core/vk_allocator.hpp"
#include "../core/vk_descriptors.hpp"
#include "../core/vk_device.hpp"
#include "../util/vk_utils.hpp"
#include "vk_shader_objects.hpp"

#include <array>
#include <cstdint>

// Ping-ponged render-resolution §9.2 guide targets + compute visibility resolve pass.
class GBuffer
{
public:
    GBuffer(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager);
    ~GBuffer();

    GBuffer(const GBuffer&) = delete;
    GBuffer& operator=(const GBuffer&) = delete;
    GBuffer(GBuffer&&) = delete;
    GBuffer& operator=(GBuffer&&) = delete;

    void init(const ShaderObjects& shaderObjects);
    void recreate(vk::Extent2D renderExtent);

    struct GuideView
    {
        vk::Image image = nullptr;
        vk::ImageView view = nullptr;
        vk::Format format = vk::Format::eUndefined;
        uint32_t sampledHeapIndex = kNoneIndex;
    };

    // Writes current/previous guide heap indices and extents into frameSlot's GpuTargets buffer.
    void updateTargets(uint32_t frameSlot, uint32_t frameNumber, uint32_t visBufferSampled, uint32_t depthSampled,
                       vk::Extent2D displayExtent, uint32_t denoisedColorSampled = kNoneIndex,
                       uint32_t noisyColorSampled = kNoneIndex);

    // Transitions visBuffer/depth -> compute read and all 7 guide targets -> GENERAL storage write.
    void recordPreResolveBarriers(const vk::raii::CommandBuffer& cmd, uint32_t frameNumber, vk::Image visImage,
                                  vk::Image depthImage) const;
    // Dispatches monolithic 8x8 vis_resolve (fallback when MaterialBins is disabled).
    void recordMonolithicResolve(const vk::raii::CommandBuffer& cmd, vk::DeviceAddress frameRootAddress) const;
    // Transitions all 7 guide targets -> ShaderReadOnlyOptimal for downstream lighting/composite passes.
    void recordPostResolveBarriers(const vk::raii::CommandBuffer& cmd, uint32_t frameNumber) const;
    // Transitions visBuffer/depth -> compute read, runs 8x8 vis_resolve, transitions guide targets -> read-only.
    void recordResolve(const vk::raii::CommandBuffer& cmd, uint32_t frameNumber, vk::DeviceAddress frameRootAddress,
                       vk::Image visImage, vk::Image depthImage) const;

    [[nodiscard]] vk::DeviceAddress targetsAddress(uint32_t frameSlot) const noexcept
    {
        return targetsBuffers[frameSlot].address;
    }
    [[nodiscard]] vk::Image resolvedColorImage() const noexcept { return *resolvedColor.image; }
    [[nodiscard]] uint32_t resolvedColorSampledHeapIndex() const noexcept { return resolvedColor.sampledHeapIndex; }
    [[nodiscard]] GuideView normalRoughness(uint32_t frameNumber) const noexcept;
    [[nodiscard]] GuideView diffuseAlbedo(uint32_t frameNumber) const noexcept;
    [[nodiscard]] GuideView specAlbedo(uint32_t frameNumber) const noexcept;
    [[nodiscard]] GuideView emissive(uint32_t frameNumber) const noexcept;
    [[nodiscard]] GuideView motion(uint32_t frameNumber) const noexcept;
    [[nodiscard]] vk::Extent2D renderExtent() const noexcept { return extent; }
    [[nodiscard]] bool isValid() const noexcept { return extent.width > 0 && extent.height > 0; }

private:
    struct GuideImage
    {
        vk::raii::Image image = nullptr;
        VmaAllocation memory = nullptr;
        vk::raii::ImageView view = nullptr;
        vk::Format format = vk::Format::eUndefined;
        uint32_t sampledHeapIndex = kNoneIndex;
        uint32_t storageHeapIndex = kNoneIndex;
    };

    struct GuideSet
    {
        GuideImage normalRoughness; // RGBA16F
        GuideImage diffuseAlbedo; // RGBA16F
        GuideImage specAlbedo; // RGBA16F
        GuideImage emissive; // R11G11B10F (or RGBA16F fallback)
        GuideImage motion; // RGBA16F
        GuideImage surface; // RGBA32_UINT
    };

    void createGuideImage(GuideImage& target, vk::Format format, std::string_view debugName);
    void destroyGuideImage(GuideImage& target) noexcept;
    void destroyAllImages() noexcept;

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;

    vk::Format emissiveFormat = vk::Format::eB10G11R11UfloatPack32;
    vk::Extent2D extent{};
    std::array<GuideSet, 2> sets;
    GuideImage resolvedColor;

    std::array<HostBuffer, MAX_FRAMES_IN_FLIGHT> targetsBuffers;
    vk::raii::ShaderEXT visResolveShader = nullptr;
};
