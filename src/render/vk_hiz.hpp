#pragma once

#include "core/types.hpp"
#include "core/vk_allocator.hpp"
#include "core/vk_descriptors.hpp"
#include "core/vk_device.hpp"
#include "vk_shader_objects.hpp"

#include <array>
#include <cstdint>

// Matches HiZBuildPushData in shaders/passes/hiz_build.slang (48 B).
struct HiZBuildPushData
{
    uint32_t srcWidth = 0;
    uint32_t srcHeight = 0;
    uint32_t dstWidth = 0;
    uint32_t dstHeight = 0;
    uint32_t srcHeapIndex = kNoneIndex;
    uint32_t dstMip0HeapIndex = kNoneIndex;
    uint32_t dstMip1HeapIndex = kNoneIndex;
    uint32_t dstMip2HeapIndex = kNoneIndex;
    uint32_t mipCountInBatch = 1;
    uint32_t sampleCount = 1;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(HiZBuildPushData) == 48);

// Matches HiZDebugPushData in shaders/passes/hiz_debug.slang (24 B).
struct HiZDebugPushData
{
    vk::DeviceAddress frameRoot = 0;
    uint32_t hizHeapIndex = kNoneIndex;
    uint32_t samplerHeapIndex = kNoneIndex;
    uint32_t maxMip = 0;
    uint32_t pad0 = 0;
};
static_assert(sizeof(HiZDebugPushData) == 24);

// Power-of-two R32_SFLOAT reverse-Z Hi-Z pyramid built 3 mips per compute dispatch.
class HiZPyramid
{
public:
    static constexpr uint32_t kMaxMips = 13;

    HiZPyramid(const Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager);
    ~HiZPyramid();

    HiZPyramid(const HiZPyramid&) = delete;
    HiZPyramid& operator=(const HiZPyramid&) = delete;
    HiZPyramid(HiZPyramid&&) = delete;
    HiZPyramid& operator=(HiZPyramid&&) = delete;

    // Creates MIN-reduction and nearest samplers plus compute & debug shader objects.
    void init(const ShaderObjects& shaderObjects);

    // Rebuilds power-of-two R32_SFLOAT mip chain for renderExtent (prevPow2(w) x prevPow2(h), capped at kMaxMips).
    void recreate(vk::Extent2D renderExtent);

    // Transitions depth -> read-only, builds all Hi-Z mips (3/dispatch), transitions Hi-Z -> read-only & depth back.
    void build(const vk::raii::CommandBuffer& cmd, vk::Image depthImage, uint32_t depthSampledHeapIndex,
               vk::Extent2D depthExtent, vk::SampleCountFlagBits msaaSamples) const;

    // Draws DebugView::HiZPyramid fullscreen visualization (caller holds active render pass).
    void drawDebug(const vk::raii::CommandBuffer& cmd, const ShaderObjects& shaderObjects,
                   vk::DeviceAddress frameRootAddress, vk::Extent2D viewportExtent,
                   vk::SampleCountFlagBits samples) const;

    [[nodiscard]] uint32_t width() const noexcept { return hizWidth; }
    [[nodiscard]] uint32_t height() const noexcept { return hizHeight; }
    [[nodiscard]] uint32_t mipCount() const noexcept { return mips; }
    [[nodiscard]] uint32_t sampledHeapIndex() const noexcept { return sampledSlot; }
    [[nodiscard]] uint32_t minSamplerHeapIndex() const noexcept { return minSamplerSlot; }
    [[nodiscard]] bool isValid() const noexcept { return *hizImage != nullptr && mips > 0; }

private:
    void destroyImageResources() noexcept;

    const Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;

    vk::raii::Image hizImage = nullptr;
    VmaAllocation hizMemory = nullptr;
    uint32_t hizWidth = 0;
    uint32_t hizHeight = 0;
    uint32_t mips = 0;
    mutable bool layoutInitialized = false;

    uint32_t sampledSlot = kNoneIndex;
    std::array<uint32_t, kMaxMips> storageSlots{};
    uint32_t minSamplerSlot = kNoneIndex;
    uint32_t nearestSamplerSlot = kNoneIndex;

    vk::raii::ShaderEXT hizFirstShader = nullptr;
    vk::raii::ShaderEXT hizFirstMsaaShader = nullptr;
    vk::raii::ShaderEXT hizNextShader = nullptr;
    ShaderObjects::FullscreenShaderPair debugShaders;
};
