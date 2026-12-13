#pragma once

#include "../Constants.h"
#include "core/vk_allocator.hpp"
#include "core/vk_device.hpp"
#include "push_data.hpp"
#include "vk_shader_objects.hpp"

#include <array>
#include <cstdint>
#include <vulkan/vulkan_raii.hpp>

class DescriptorManager;

// GPU-driven visibility-buffer DGC executor (VK_EXT_device_generated_commands).
// Consumes GPU-built VisDgcSequence[] + sequenceCountAddress written by cull_build_draws.slang (zero CPU loops).
class DeviceGeneratedCommands
{
public:
    DeviceGeneratedCommands(Device& device, const VkAllocator& allocator, DescriptorManager& descriptorManager,
                            ShaderObjects& shaderObjects);
    ~DeviceGeneratedCommands();

    DeviceGeneratedCommands(const DeviceGeneratedCommands&) = delete;
    DeviceGeneratedCommands& operator=(const DeviceGeneratedCommands&) = delete;
    DeviceGeneratedCommands(DeviceGeneratedCommands&&) = delete;
    DeviceGeneratedCommands& operator=(DeviceGeneratedCommands&&) = delete;

    static constexpr uint32_t kBinCount = 2u; // 0 = Opaque, 1 = AlphaTested
    static constexpr uint32_t kSlotCount = 4u; // phase * 2 + bin

    void init();

    // Runs batched explicit DGC preprocess outside the render pass for both bins (Opaque + AlphaTested) of a phase.
    void recordPreprocessPhase(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t phase,
                               vk::DeviceAddress opaqueSequencesAddress, vk::DeviceAddress opaqueCountAddress,
                               vk::DeviceAddress alphaSequencesAddress, vk::DeviceAddress alphaCountAddress) const;

    // Executes preprocessed DGC commands inside the visibility-buffer render pass for a single (phase, bin).
    void recordExecute(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t phase, uint32_t bin,
                       vk::DeviceAddress sequencesAddress, vk::DeviceAddress sequenceCountAddress) const;

private:
    void createLayout();
    void createStateCommandBuffers();
    void allocatePreprocessBuffers();
    void fillGeneratedCommandsInfo(vk::GeneratedCommandsInfoEXT& info, uint32_t frameSlot, uint32_t phase, uint32_t bin,
                                   vk::DeviceAddress sequencesAddress, vk::DeviceAddress sequenceCountAddress) const;

    Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;
    ShaderObjects& shaderObjects;

    vk::raii::IndirectCommandsLayoutEXT layout = nullptr;
    std::array<std::array<vk::ShaderEXT, 2>, kBinCount> generatedShaders{};
    std::array<vk::GeneratedCommandsShaderInfoEXT, kBinCount> generatedShaderInfos{};
    vk::ShaderStageFlags shaderStages{};

    // stays in recording state; pool declared first so buffers are freed before it
    vk::raii::CommandPool statePool = nullptr;
    std::array<vk::raii::CommandBuffer, kBinCount> stateCommandBuffers = {nullptr, nullptr};

    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> preprocessBuffers = {nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> preprocessMemory = {nullptr, nullptr};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> preprocessAddresses = {0, 0};
    vk::DeviceSize preprocessSlotStride = 0;
};
