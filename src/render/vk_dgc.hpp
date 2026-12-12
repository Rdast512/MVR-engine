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

    void init();

    // Runs explicit DGC preprocess outside the render pass for phase (0 or 1) using GPU-written sequences & count.
    void recordPreprocess(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t phase,
                          vk::DeviceAddress sequencesAddress, vk::DeviceAddress sequenceCountAddress) const;

    // Executes preprocessed DGC commands inside the visibility-buffer render pass.
    void recordExecute(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t phase,
                       vk::DeviceAddress sequencesAddress, vk::DeviceAddress sequenceCountAddress) const;

private:
    void createLayout();
    void createStateCommandBuffer();
    void allocatePreprocessBuffers();
    void fillGeneratedCommandsInfo(vk::GeneratedCommandsInfoEXT& info, uint32_t frameSlot, uint32_t phase,
                                   vk::DeviceAddress sequencesAddress, vk::DeviceAddress sequenceCountAddress) const;

    Device& device;
    const VkAllocator& allocator;
    DescriptorManager& descriptorManager;
    ShaderObjects& shaderObjects;

    vk::raii::IndirectCommandsLayoutEXT layout = nullptr;
    std::array<vk::ShaderEXT, 2> generatedShaders{};
    vk::GeneratedCommandsShaderInfoEXT generatedShaderInfo{};
    vk::ShaderStageFlags shaderStages{};

    // stays in recording state; pool declared first so buffer is freed before it
    vk::raii::CommandPool statePool = nullptr;
    vk::raii::CommandBuffer stateCommandBuffer = nullptr;

    std::array<vk::raii::Buffer, MAX_FRAMES_IN_FLIGHT> preprocessBuffers = {nullptr, nullptr};
    std::array<VmaAllocation, MAX_FRAMES_IN_FLIGHT> preprocessMemory = {nullptr, nullptr};
    std::array<vk::DeviceAddress, MAX_FRAMES_IN_FLIGHT> preprocessAddresses = {0, 0};
    vk::DeviceSize preprocessPhaseStride = 0;
};
