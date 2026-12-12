#include "vk_dgc.hpp"

#include "../static_headers/logger.hpp"
#include "core/vk_descriptors.hpp"
#include "util/debug.hpp"
#include "util/vk_tracy.hpp"
#include "util/vk_utils.hpp"

#include <format>
#include <stdexcept>

namespace
{
    constexpr vk::ShaderStageFlags kDgcMeshStages =
        vk::ShaderStageFlagBits::eMeshEXT | vk::ShaderStageFlagBits::eFragment;

    // NVIDIA 616.92 workaround: keep max sequences per execute <= 95 and each preprocess region 4 KiB aligned.
    constexpr uint32_t kMaxSequencesPerExecute = 95u;
    constexpr vk::DeviceSize kPreprocessPhaseAlignment = 4096u;
    static_assert(kMaxDrawChunks <= kMaxSequencesPerExecute);
} // namespace

DeviceGeneratedCommands::DeviceGeneratedCommands(Device& device, const VkAllocator& allocator,
                                                 DescriptorManager& descriptorManager, ShaderObjects& shaderObjects) :
    device(device), allocator(allocator), descriptorManager(descriptorManager), shaderObjects(shaderObjects)
{
}

DeviceGeneratedCommands::~DeviceGeneratedCommands()
{
    for (uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
        destroyVmaBuffer(allocator.allocator, preprocessBuffers[frame], preprocessMemory[frame], "GPU/DgcPreprocess");
        preprocessAddresses[frame] = 0;
    }
}

void DeviceGeneratedCommands::init()
{
    ZoneScopedN("DeviceGeneratedCommands::init");

    const auto& props = device.capabilities.deviceGeneratedCommands;
    if (props.maxIndirectSequenceCount < kMaxDrawChunks || props.maxIndirectCommandsTokenCount < 2) {
        throw std::runtime_error("DGC sequence/token limits too small");
    }
    if ((props.supportedIndirectCommandsShaderStages & kDgcMeshStages) != kDgcMeshStages) {
        throw std::runtime_error("DGC mesh+fragment stages not in supportedIndirectCommandsShaderStages");
    }
    if (props.maxIndirectCommandsTokenOffset < offsetof(VisDgcSequence, draw)) {
        throw std::runtime_error("DGC maxIndirectCommandsTokenOffset below mesh draw token");
    }
    if (props.maxIndirectCommandsIndirectStride < sizeof(VisDgcSequence)) {
        throw std::runtime_error("DGC maxIndirectCommandsIndirectStride below sequence stride");
    }

    shaderStages = kDgcMeshStages;
    generatedShaders = {*shaderObjects.visDgcShaders.mesh, *shaderObjects.visDgcShaders.fragment};
    generatedShaderInfo = vk::GeneratedCommandsShaderInfoEXT{
        .shaderCount = static_cast<uint32_t>(generatedShaders.size()),
        .pShaders = generatedShaders.data(),
    };

    createLayout();
    createStateCommandBuffer();
    allocatePreprocessBuffers();

    logInfo(std::format("GPU VisBuffer DGC ready (stride={} B, maxChunks={}, preprocessPhaseStride={} B)",
                        sizeof(VisDgcSequence), kMaxDrawChunks, preprocessPhaseStride),
            "DGC");
}

void DeviceGeneratedCommands::createLayout()
{
    const vk::IndirectCommandsPushConstantTokenEXT pushToken{
        .updateRange =
            {
                .stageFlags = vk::ShaderStageFlagBits::eAll,
                .offset = 0,
                .size = static_cast<uint32_t>(sizeof(VisRasterPushData)),
            },
    };

    const std::array tokens = {
        vk::IndirectCommandsLayoutTokenEXT{
            .type = vk::IndirectCommandsTokenTypeEXT::ePushData,
            .data = vk::IndirectCommandsTokenDataEXT{&pushToken},
            .offset = 0,
        },
        vk::IndirectCommandsLayoutTokenEXT{
            .type = vk::IndirectCommandsTokenTypeEXT::eDrawMeshTasks,
            .offset = static_cast<uint32_t>(offsetof(VisDgcSequence, draw)),
        },
    };

    const vk::IndirectCommandsLayoutCreateInfoEXT createInfo{
        .flags = vk::IndirectCommandsLayoutUsageFlagBitsEXT::eExplicitPreprocess,
        .shaderStages = shaderStages,
        .indirectStride = static_cast<uint32_t>(sizeof(VisDgcSequence)),
        .pipelineLayout = nullptr,
        .tokenCount = static_cast<uint32_t>(tokens.size()),
        .pTokens = tokens.data(),
    };

    layout = vk::raii::IndirectCommandsLayoutEXT(device.vkdevice, createInfo);
}

void DeviceGeneratedCommands::createStateCommandBuffer()
{
    statePool = vk::raii::CommandPool(device.vkdevice, {.queueFamilyIndex = device.graphicsIndex});
    setDebugName(device.vkdevice, statePool, "DgcStateCommandPool");

    const vk::CommandBufferAllocateInfo allocInfo{
        .commandPool = *statePool,
        .level = vk::CommandBufferLevel::eSecondary,
        .commandBufferCount = 1u,
    };
    vk::raii::CommandBuffers buffers(device.vkdevice, allocInfo);
    stateCommandBuffer = std::move(buffers[0]);
    setDebugName(device.vkdevice, stateCommandBuffer, "DgcVisStateCommandBuffer");

    // stays in recording state for vkCmdPreprocessGeneratedCommandsEXT
    const vk::CommandBufferInheritanceInfo inheritance{};
    stateCommandBuffer.begin({.pInheritanceInfo = &inheritance});
    shaderObjects.bindVisRasterState(stateCommandBuffer, true);
    stateCommandBuffer.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    stateCommandBuffer.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
}

void DeviceGeneratedCommands::allocatePreprocessBuffers()
{
    const vk::GeneratedCommandsMemoryRequirementsInfoEXT memInfo{
        .pNext = &generatedShaderInfo,
        .indirectCommandsLayout = *layout,
        .maxSequenceCount = kMaxDrawChunks,
        .maxDrawCount = 1u,
    };
    const vk::MemoryRequirements2 req = device.vkdevice.getGeneratedCommandsMemoryRequirementsEXT(memInfo);
    if (req.memoryRequirements.size == 0) {
        preprocessPhaseStride = 0;
        return;
    }

    preprocessPhaseStride = alignUpSize(req.memoryRequirements.size, kPreprocessPhaseAlignment);
    const vk::DeviceSize totalSize = preprocessPhaseStride * 2u; // phase 0 + phase 1

    for (uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
        vk::raii::Buffer buffer(nullptr);
        VmaAllocation memory = nullptr;
        // dedicated allocation guarantees offset 0 so both phase regions are 4 KiB aligned
        createBuffer(totalSize,
                     vk::BufferUsageFlagBits2::ePreprocessBufferEXT | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                     vk::MemoryPropertyFlagBits::eDeviceLocal, buffer, memory, allocator.allocator, device.vkdevice,
                     device.queueFamilyIndices, std::format("DgcPreprocess_{}", frame),
                     VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT);

        preprocessBuffers[frame] = std::move(buffer);
        preprocessMemory[frame] = memory;
        preprocessAddresses[frame] = device.vkdevice.getBufferAddress({.buffer = *preprocessBuffers[frame]});
        tracyResourceAlloc(static_cast<VkBuffer>(*preprocessBuffers[frame]), static_cast<size_t>(totalSize),
                           "GPU/DgcPreprocess");
    }
}

void DeviceGeneratedCommands::fillGeneratedCommandsInfo(vk::GeneratedCommandsInfoEXT& info, uint32_t frameSlot,
                                                        uint32_t phase, vk::DeviceAddress sequencesAddress,
                                                        vk::DeviceAddress sequenceCountAddress) const
{
    info.pNext = &generatedShaderInfo;
    info.shaderStages = shaderStages;
    info.indirectExecutionSet = nullptr;
    info.indirectCommandsLayout = *layout;
    info.indirectAddress = sequencesAddress;
    info.indirectAddressSize = static_cast<vk::DeviceSize>(kMaxDrawChunks) * sizeof(VisDgcSequence);
    info.preprocessAddress = preprocessAddresses[frameSlot] == 0
        ? 0
        : (preprocessAddresses[frameSlot] + static_cast<vk::DeviceSize>(phase) * preprocessPhaseStride);
    info.preprocessSize = preprocessPhaseStride;
    info.maxSequenceCount = kMaxDrawChunks;
    info.sequenceCountAddress = sequenceCountAddress;
    info.maxDrawCount = 1u;
}

void DeviceGeneratedCommands::recordPreprocess(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t phase,
                                               vk::DeviceAddress sequencesAddress,
                                               vk::DeviceAddress sequenceCountAddress) const
{
    ZoneScopedN("DeviceGeneratedCommands::recordPreprocess");
    vk::GeneratedCommandsInfoEXT info{};
    fillGeneratedCommandsInfo(info, frameSlot, phase, sequencesAddress, sequenceCountAddress);
    cmd.preprocessGeneratedCommandsEXT(info, *stateCommandBuffer);

    const vk::MemoryBarrier2 preprocessBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eCommandPreprocessEXT,
        .srcAccessMask = vk::AccessFlagBits2::eCommandPreprocessWriteEXT,
        .dstStageMask = vk::PipelineStageFlagBits2::eCommandPreprocessEXT | vk::PipelineStageFlagBits2::eDrawIndirect,
        .dstAccessMask = vk::AccessFlagBits2::eCommandPreprocessReadEXT | vk::AccessFlagBits2::eIndirectCommandRead,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &preprocessBarrier});
}

void DeviceGeneratedCommands::recordExecute(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t phase,
                                            vk::DeviceAddress sequencesAddress,
                                            vk::DeviceAddress sequenceCountAddress) const
{
    ZoneScopedN("DeviceGeneratedCommands::recordExecute");
    vk::GeneratedCommandsInfoEXT info{};
    fillGeneratedCommandsInfo(info, frameSlot, phase, sequencesAddress, sequenceCountAddress);
    cmd.executeGeneratedCommandsEXT(vk::True, info);
}
