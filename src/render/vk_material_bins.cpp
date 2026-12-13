#include "vk_material_bins.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string_view>

namespace
{
    constexpr vk::DeviceSize kDgcPreprocessAlignment = 4096u;
    constexpr const char* kDgcPreprocessTracyName = "GPU/MaterialBinsDgcPreprocess";
    constexpr const char* kTileListsTracyName = "GPU/MaterialBinTileLists";

    struct ClassifyPushData
    {
        vk::DeviceAddress binParams = 0;
    };
    static_assert(sizeof(ClassifyPushData) == 8);

    [[nodiscard]] uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }

    [[nodiscard]] bool readEnvBool(const char* name, bool defaultValue)
    {
        const char* text = std::getenv(name);
        if (text == nullptr || *text == '\0') {
            return defaultValue;
        }
        const std::string_view sv(text);
        if (sv == "0" || sv == "false" || sv == "off") {
            return false;
        }
        if (sv == "1" || sv == "true" || sv == "on") {
            return true;
        }
        return defaultValue;
    }

    constexpr std::array<const char*, kResolveBinCount> kBinEntries = {
        "visResolveBin0Main",
        "visResolveBin1Main",
        "visResolveBin2Main",
        "visResolveBin3Main",
    };

    constexpr std::array<const char*, kResolveBinCount> kBinNames = {
        "VisResolveBin0_Background",
        "VisResolveBin1_Standard",
        "VisResolveBin2_Unlit",
        "VisResolveBin3_PbrExtended",
    };
} // namespace

MaterialBins::MaterialBins(const Device& deviceIn, const VkAllocator& allocatorIn,
                           DescriptorManager& descriptorManagerIn, const ShaderObjects& shaderObjectsIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn), shaderObjects(shaderObjectsIn)
{
}

MaterialBins::~MaterialBins()
{
    if (latestStats.totalTiles > 0u) {
        const auto& c = latestStats.counters.binTileCounts;
        logInfo(std::format("Last material bin stats ({}): tiles={} [bg={}, std={}, unlit={}, ext={}] overflow={}",
                            latestStats.usingDgc ? "DGC" : "DispatchIndirect", latestStats.totalTiles, c[0], c[1], c[2],
                            c[3], latestStats.counters.overflowCount),
                "MaterialBins");
    }
    destroyDgcResources();
    destroyBinImage();
    destroyTileLists();
    for (FrameSlotResources& slot : slots) {
        destroyGpuBuffer(allocator.allocator, slot.dispatchArgs);
        destroyGpuBuffer(allocator.allocator, slot.dgcSequences);
        destroyHostBuffer(allocator.allocator, slot.params, nullptr);
        destroyCounterReadback(allocator.allocator, slot.counterReadback);
        slot.hasSubmitted = false;
    }
}

void MaterialBins::destroyBinImage() noexcept
{
    if (binIdSampled != kNoneIndex) {
        descriptorManager.freeImageDescriptor(binIdSampled);
        binIdSampled = kNoneIndex;
    }
    if (binIdStorage != kNoneIndex) {
        descriptorManager.freeImageDescriptor(binIdStorage);
        binIdStorage = kNoneIndex;
    }
    binIdView = nullptr;
    destroyVmaImage(allocator.allocator, binIdImage, binIdMemory);
    extent = vk::Extent2D{0, 0};
    tilesX = 0;
    tilesY = 0;
    maxTilesPerBin = 0;
}

void MaterialBins::destroyTileLists() noexcept
{
    for (FrameSlotResources& slot : slots) {
        destroyGpuBuffer(allocator.allocator, slot.tileLists, kTileListsTracyName);
    }
}

void MaterialBins::destroyDgcResources() noexcept
{
    for (uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
        destroyVmaBuffer(allocator.allocator, preprocessBuffers[frame], preprocessMemory[frame],
                         kDgcPreprocessTracyName);
        preprocessAddresses[frame] = 0;
    }
    stateCommandBuffer = nullptr;
    statePool = nullptr;
    dgcLayout = nullptr;
    indirectExecutionSet = nullptr;
    for (auto& shader : dgcBinShaders) {
        shader = nullptr;
    }
    preprocessSize = 0;
    dgcInitialized = false;
}

void MaterialBins::init()
{
    ZoneScopedN("MaterialBins::init");
    settings.enabled = readEnvBool("ENGINE_BINNED_RESOLVE", true);

    const vk::FormatProperties fmtProps = device.physicalDevice.getFormatProperties(vk::Format::eR8Uint);
    const vk::FormatFeatureFlags needed =
        vk::FormatFeatureFlagBits::eStorageImage | vk::FormatFeatureFlagBits::eSampledImage;
    binIdFormat = (fmtProps.optimalTilingFeatures & needed) == needed ? vk::Format::eR8Uint : vk::Format::eR32Uint;

    classifyShader = shaderObjects.createComputeShader("vis_classify.spv", "visClassifyMain", "VisClassify");
    buildArgsShader =
        shaderObjects.createComputeShader("vis_classify.spv", "visBuildResolveArgsMain", "VisBuildResolveArgs");
    for (uint32_t b = 0; b < kResolveBinCount; ++b) {
        binShaders[b] = shaderObjects.createComputeShader("vis_resolve_bin.spv", kBinEntries[b], kBinNames[b]);
    }

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        FrameSlotResources& slot = slots[i];
        slot.dispatchArgs = createGpuBuffer(
            static_cast<vk::DeviceSize>(kResolveBinCount) * sizeof(GpuBinDispatchCommand), BufferMemoryMode::DeviceOnly,
            allocator.allocator, device.vkdevice, device.queueFamilyIndices,
            std::format("MaterialBinDispatchArgs_{}", i), nullptr, vk::BufferUsageFlagBits2::eIndirectBuffer);
        slot.dgcSequences = createGpuBuffer(static_cast<vk::DeviceSize>(kResolveBinCount) * sizeof(ResolveDgcSequence),
                                            BufferMemoryMode::DeviceOnly, allocator.allocator, device.vkdevice,
                                            device.queueFamilyIndices, std::format("MaterialBinDgcSeq_{}", i), nullptr,
                                            vk::BufferUsageFlagBits2::eIndirectBuffer);
        slot.params = createHostBuffer(sizeof(GpuMaterialBinParams), allocator.allocator, device.vkdevice,
                                       device.queueFamilyIndices, std::format("MaterialBinParams_{}", i), nullptr);
        slot.counterReadback = createCounterReadback(
            sizeof(GpuMaterialBinCounters), allocator.allocator, device.vkdevice, device.queueFamilyIndices,
            std::format("MaterialBinCounters_{}", i), vk::BufferUsageFlagBits2::eIndirectBuffer);
    }

    logInfo(
        std::format("MaterialBins ready (enabled={}, binIdFormat={})", settings.enabled, vk::to_string(binIdFormat)),
        "MaterialBins");
}

void MaterialBins::recreate(vk::Extent2D renderExtent)
{
    ZoneScopedN("MaterialBins::recreate");
    destroyBinImage();
    destroyTileLists();
    if (renderExtent.width == 0 || renderExtent.height == 0) {
        return;
    }

    extent = renderExtent;
    tilesX = divCeil(extent.width, 8u);
    tilesY = divCeil(extent.height, 8u);
    maxTilesPerBin = std::max(tilesX * tilesY, 1u);

    allocator.createImage2D(extent.width, extent.height, 1u, vk::SampleCountFlagBits::e1, binIdFormat,
                            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, binIdImage,
                            binIdMemory, "MaterialBinIdMemory");
    setDebugName(device.vkdevice, binIdImage, "MaterialBinId");

    const vk::ImageViewCreateInfo viewInfo{
        .image = *binIdImage,
        .viewType = vk::ImageViewType::e2D,
        .format = binIdFormat,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                             .baseMipLevel = 0,
                             .levelCount = 1,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
    };
    binIdView = vk::raii::ImageView(device.vkdevice, viewInfo);
    binIdSampled = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eSampledImage,
                                                          vk::ImageLayout::eShaderReadOnlyOptimal);
    binIdStorage =
        descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eStorageImage, vk::ImageLayout::eGeneral);

    const vk::DeviceSize tileListBytes =
        static_cast<vk::DeviceSize>(kResolveBinCount) * maxTilesPerBin * sizeof(uint32_t);
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        slots[i].tileLists =
            createGpuBuffer(tileListBytes, BufferMemoryMode::DeviceOnly, allocator.allocator, device.vkdevice,
                            device.queueFamilyIndices, std::format("MaterialBinTileLists_{}", i), kTileListsTracyName);
    }

    logInfo(std::format("MaterialBins resized {}x{} ({}x{} tiles, {} max/bin)", extent.width, extent.height, tilesX,
                        tilesY, maxTilesPerBin),
            "MaterialBins");
}

void MaterialBins::ensureDgcReady()
{
    if (dgcInitialized) {
        return;
    }
    ZoneScopedN("MaterialBins::ensureDgcReady");

    const auto& props = device.capabilities.deviceGeneratedCommands;
    if (props.maxIndirectShaderObjectCount < kResolveBinCount || props.maxIndirectSequenceCount < kResolveBinCount ||
        props.maxIndirectCommandsTokenCount < 3u ||
        (props.supportedIndirectCommandsShaderStages & vk::ShaderStageFlagBits::eCompute) !=
            vk::ShaderStageFlagBits::eCompute) {
        throw std::runtime_error("Device DGC compute execution-set limits too small for MaterialBins");
    }

    // 1. Create indirect-bindable compute shader objects for all 4 bins
    for (uint32_t b = 0; b < kResolveBinCount; ++b) {
        dgcBinShaders[b] = shaderObjects.createComputeShader("vis_resolve_bin.spv", kBinEntries[b],
                                                             std::format("{}_Dgc", kBinNames[b]),
                                                             vk::ShaderCreateFlagBitsEXT::eIndirectBindable);
    }

    // 2. Create VkIndirectExecutionSetEXT (shader objects, descriptor-heap mode -> pSetLayoutInfos must be NULL)
    const vk::ShaderEXT initialShader = *dgcBinShaders[0];
    const vk::IndirectExecutionSetShaderInfoEXT shaderInfo{
        .shaderCount = 1u,
        .pInitialShaders = &initialShader,
        .pSetLayoutInfos = nullptr,
        .maxShaderCount = kResolveBinCount,
        .pushConstantRangeCount = 0u,
        .pPushConstantRanges = nullptr,
    };
    const vk::IndirectExecutionSetCreateInfoEXT execSetInfo{
        .type = vk::IndirectExecutionSetInfoTypeEXT::eShaderObjects,
        .info = vk::IndirectExecutionSetInfoEXT{&shaderInfo},
    };
    indirectExecutionSet = vk::raii::IndirectExecutionSetEXT(device.vkdevice, execSetInfo);

    std::array<vk::WriteIndirectExecutionSetShaderEXT, kResolveBinCount - 1u> writes{};
    for (uint32_t b = 1u; b < kResolveBinCount; ++b) {
        writes[b - 1u] = vk::WriteIndirectExecutionSetShaderEXT{
            .index = b,
            .shader = *dgcBinShaders[b],
        };
    }
    indirectExecutionSet.updateShader(writes);

    // 3. Create IndirectCommandsLayoutEXT: [ExecutionSet(0), PushData(8, 24 B), Dispatch(32)]
    const vk::IndirectCommandsExecutionSetTokenEXT execSetToken{
        .type = vk::IndirectExecutionSetInfoTypeEXT::eShaderObjects,
        .shaderStages = vk::ShaderStageFlagBits::eCompute,
    };
    const vk::IndirectCommandsPushConstantTokenEXT pushToken{
        .updateRange =
            {
                .stageFlags = vk::ShaderStageFlagBits::eAll,
                .offset = 0,
                .size = static_cast<uint32_t>(sizeof(ResolveBinPushData)),
            },
    };
    const std::array tokens = {
        vk::IndirectCommandsLayoutTokenEXT{
            .type = vk::IndirectCommandsTokenTypeEXT::eExecutionSet,
            .data = vk::IndirectCommandsTokenDataEXT{&execSetToken},
            .offset = static_cast<uint32_t>(offsetof(ResolveDgcSequence, shaderIndex)),
        },
        vk::IndirectCommandsLayoutTokenEXT{
            .type = vk::IndirectCommandsTokenTypeEXT::ePushData,
            .data = vk::IndirectCommandsTokenDataEXT{&pushToken},
            .offset = static_cast<uint32_t>(offsetof(ResolveDgcSequence, pushData)),
        },
        vk::IndirectCommandsLayoutTokenEXT{
            .type = vk::IndirectCommandsTokenTypeEXT::eDispatch,
            .offset = static_cast<uint32_t>(offsetof(ResolveDgcSequence, groupCountX)),
        },
    };
    const vk::IndirectCommandsLayoutCreateInfoEXT layoutInfo{
        .flags = vk::IndirectCommandsLayoutUsageFlagBitsEXT::eExplicitPreprocess,
        .shaderStages = vk::ShaderStageFlagBits::eCompute,
        .indirectStride = static_cast<uint32_t>(sizeof(ResolveDgcSequence)),
        .pipelineLayout = nullptr,
        .tokenCount = static_cast<uint32_t>(tokens.size()),
        .pTokens = tokens.data(),
    };
    dgcLayout = vk::raii::IndirectCommandsLayoutEXT(device.vkdevice, layoutInfo);

    // 4. Secondary state command buffer bound with initial compute shader + descriptor heaps
    statePool = vk::raii::CommandPool(device.vkdevice, {.queueFamilyIndex = device.graphicsIndex});
    setDebugName(device.vkdevice, statePool, "MaterialBinsDgcStatePool");
    vk::raii::CommandBuffers stateCmds(device.vkdevice,
                                       vk::CommandBufferAllocateInfo{
                                           .commandPool = *statePool,
                                           .level = vk::CommandBufferLevel::eSecondary,
                                           .commandBufferCount = 1u,
                                       });
    stateCommandBuffer = std::move(stateCmds[0]);
    setDebugName(device.vkdevice, stateCommandBuffer, "MaterialBinsDgcStateCmd");

    const vk::CommandBufferInheritanceInfo inheritance{};
    stateCommandBuffer.begin({.pInheritanceInfo = &inheritance});
    stateCommandBuffer.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *dgcBinShaders[0]);
    stateCommandBuffer.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    stateCommandBuffer.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);

    // 5. Query preprocess memory requirements and allocate 4 KiB-aligned per-frame buffers
    const vk::GeneratedCommandsMemoryRequirementsInfoEXT memInfo{
        .indirectExecutionSet = *indirectExecutionSet,
        .indirectCommandsLayout = *dgcLayout,
        .maxSequenceCount = kResolveBinCount,
        .maxDrawCount = 1u,
    };
    const vk::MemoryRequirements2 req = device.vkdevice.getGeneratedCommandsMemoryRequirementsEXT(memInfo);
    preprocessSize = req.memoryRequirements.size > 0 ? alignUpSize(req.memoryRequirements.size, kDgcPreprocessAlignment)
                                                     : vk::DeviceSize{0};
    if (preprocessSize > 0) {
        for (uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; ++frame) {
            createBuffer(
                preprocessSize,
                vk::BufferUsageFlagBits2::ePreprocessBufferEXT | vk::BufferUsageFlagBits2::eShaderDeviceAddress,
                vk::MemoryPropertyFlagBits::eDeviceLocal, preprocessBuffers[frame], preprocessMemory[frame],
                allocator.allocator, device.vkdevice, device.queueFamilyIndices,
                std::format("MaterialBinsDgcPreprocess_{}", frame), VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT);
            preprocessAddresses[frame] = device.vkdevice.getBufferAddress({.buffer = *preprocessBuffers[frame]});
            tracyResourceAlloc(static_cast<VkBuffer>(*preprocessBuffers[frame]), static_cast<size_t>(preprocessSize),
                               kDgcPreprocessTracyName);
        }
    }

    dgcInitialized = true;
    logInfo(std::format("MaterialBins DGC compute execution set ready (bins={}, stride={} B, preprocess={} B)",
                        kResolveBinCount, sizeof(ResolveDgcSequence), preprocessSize),
            "MaterialBins");
}

void MaterialBins::fillDgcInfo(vk::GeneratedCommandsInfoEXT& info, uint32_t frameSlot) const
{
    const FrameSlotResources& slot = slots[frameSlot];
    info.pNext = nullptr;
    info.shaderStages = vk::ShaderStageFlagBits::eCompute;
    info.indirectExecutionSet = *indirectExecutionSet;
    info.indirectCommandsLayout = *dgcLayout;
    info.indirectAddress = slot.dgcSequences.address;
    info.indirectAddressSize = static_cast<vk::DeviceSize>(kResolveBinCount) * sizeof(ResolveDgcSequence);
    info.preprocessAddress = preprocessAddresses[frameSlot];
    info.preprocessSize = preprocessSize;
    info.maxSequenceCount = kResolveBinCount;
    info.sequenceCountAddress = slot.counterReadback.address + offsetof(GpuMaterialBinCounters, dgcSequenceCount);
    info.maxDrawCount = 1u;
}

void MaterialBins::beginFrame(uint32_t frameSlot, vk::DeviceAddress frameRootAddress, bool useDgc)
{
    if (!isEnabled()) {
        return;
    }
    ZoneScopedN("MaterialBins::beginFrame");

    if (useDgc) {
        ensureDgcReady();
    }

    FrameSlotResources& slot = slots[frameSlot];
    if (slot.hasSubmitted && slot.counterReadback.readback.mapped != nullptr) {
        std::memcpy(&latestStats.counters, slot.counterReadback.readback.mapped, sizeof(GpuMaterialBinCounters));
        latestStats.totalTiles = tilesX * tilesY;
        latestStats.usingDgc = useDgc;
        if (latestStats.counters.overflowCount > 0u) {
            logWarn(std::format("MaterialBins tile list overflowed {} entries", latestStats.counters.overflowCount),
                    "MaterialBins");
        }
#ifdef TRACY_ENABLE
        TracyPlot("Resolve/Bin0Tiles", static_cast<int64_t>(latestStats.counters.binTileCounts[0]));
        TracyPlot("Resolve/Bin1Tiles", static_cast<int64_t>(latestStats.counters.binTileCounts[1]));
        TracyPlot("Resolve/Bin2Tiles", static_cast<int64_t>(latestStats.counters.binTileCounts[2]));
        TracyPlot("Resolve/Bin3Tiles", static_cast<int64_t>(latestStats.counters.binTileCounts[3]));
#endif
    }

    const GpuMaterialBinParams params{
        .frameRoot = frameRootAddress,
        .counters = slot.counterReadback.address,
        .tileLists = slot.tileLists.address,
        .dispatchArgs = slot.dispatchArgs.address,
        .dgcSequences = slot.dgcSequences.address,
        .binIdStorage = binIdStorage,
        .binIdSampled = binIdSampled,
        .maxTilesPerBin = maxTilesPerBin,
        .tilesX = tilesX,
        .tilesY = tilesY,
        .pad0 = 0u,
    };
    std::memcpy(slot.params.mapped, &params, sizeof(GpuMaterialBinParams));
}

void MaterialBins::recordClassify(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, bool useDgc)
{
    if (!isEnabled()) {
        return;
    }
    if (useDgc) {
        ensureDgcReady();
    }

    const FrameSlotResources& slot = slots[frameSlot];
    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};

    // 1. Reset counters & transition binIdImage -> GENERAL storage write
    recordCounterReset(cmd, slot.counterReadback);
    const vk::ImageMemoryBarrier2 binPreBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eNone,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .oldLayout = vk::ImageLayout::eUndefined,
        .newLayout = vk::ImageLayout::eGeneral,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = *binIdImage,
        .subresourceRange = colorRange,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .imageMemoryBarrierCount = 1u,
        .pImageMemoryBarriers = &binPreBarrier,
    });

    // 2. Classify 8x8 tiles into 4 bins + write per-pixel binId
    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *classifyShader);
    const ClassifyPushData push{.binParams = slot.params.address};
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(tilesX, tilesY, 1u);

    // 3. Barrier: classify writes -> buildArgs + resolve reads; binIdImage GENERAL -> ShaderReadOnlyOptimal
    const std::array<vk::BufferMemoryBarrier2, 2> classifyBufBarriers = {
        vk::BufferMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = *slot.counterReadback.counters,
            .offset = 0,
            .size = vk::WholeSize,
        },
        vk::BufferMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = *slot.tileLists.buffer,
            .offset = 0,
            .size = vk::WholeSize,
        },
    };
    const vk::ImageMemoryBarrier2 binPostBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
        .oldLayout = vk::ImageLayout::eGeneral,
        .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = *binIdImage,
        .subresourceRange = colorRange,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .bufferMemoryBarrierCount = static_cast<uint32_t>(classifyBufBarriers.size()),
        .pBufferMemoryBarriers = classifyBufBarriers.data(),
        .imageMemoryBarrierCount = 1u,
        .pImageMemoryBarriers = &binPostBarrier,
    });

    // 4. Build per-bin DispatchIndirect args and compact DGC execution-set sequences
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *buildArgsShader);
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(1u, 1u, 1u);

    const std::array<vk::BufferMemoryBarrier2, 3> argBarriers = {
        vk::BufferMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eDrawIndirect,
            .dstAccessMask = vk::AccessFlagBits2::eIndirectCommandRead,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = *slot.dispatchArgs.buffer,
            .offset = 0,
            .size = vk::WholeSize,
        },
        vk::BufferMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask =
                vk::PipelineStageFlagBits2::eCommandPreprocessEXT | vk::PipelineStageFlagBits2::eDrawIndirect,
            .dstAccessMask = vk::AccessFlagBits2::eCommandPreprocessReadEXT | vk::AccessFlagBits2::eIndirectCommandRead,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = *slot.dgcSequences.buffer,
            .offset = 0,
            .size = vk::WholeSize,
        },
        vk::BufferMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask =
                vk::PipelineStageFlagBits2::eCommandPreprocessEXT | vk::PipelineStageFlagBits2::eDrawIndirect,
            .dstAccessMask = vk::AccessFlagBits2::eCommandPreprocessReadEXT | vk::AccessFlagBits2::eIndirectCommandRead,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = *slot.counterReadback.counters,
            .offset = 0,
            .size = vk::WholeSize,
        },
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .bufferMemoryBarrierCount = static_cast<uint32_t>(argBarriers.size()),
        .pBufferMemoryBarriers = argBarriers.data(),
    });

    // 5. Explicit DGC preprocess when DGC path is active
    if (useDgc && dgcInitialized) {
        vk::GeneratedCommandsInfoEXT info{};
        fillDgcInfo(info, frameSlot);
        cmd.preprocessGeneratedCommandsEXT(info, *stateCommandBuffer);

        const vk::MemoryBarrier2 preprocessBarrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eCommandPreprocessEXT,
            .srcAccessMask = vk::AccessFlagBits2::eCommandPreprocessWriteEXT,
            .dstStageMask =
                vk::PipelineStageFlagBits2::eCommandPreprocessEXT | vk::PipelineStageFlagBits2::eDrawIndirect,
            .dstAccessMask = vk::AccessFlagBits2::eCommandPreprocessReadEXT | vk::AccessFlagBits2::eIndirectCommandRead,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .memoryBarrierCount = 1u,
            .pMemoryBarriers = &preprocessBarrier,
        });
    }
}

void MaterialBins::recordResolve(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot,
                                 vk::DeviceAddress frameRootAddress, bool useDgc) const
{
    if (!isEnabled()) {
        return;
    }

    const FrameSlotResources& slot = slots[frameSlot];
    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);

    if (useDgc && dgcInitialized) {
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *dgcBinShaders[0]);
        vk::GeneratedCommandsInfoEXT info{};
        fillDgcInfo(info, frameSlot);
        cmd.executeGeneratedCommandsEXT(vk::True, info);
        return;
    }

    for (uint32_t b = 0; b < kResolveBinCount; ++b) {
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *binShaders[b]);
        const ResolveBinPushData push{
            .frameRoot = frameRootAddress,
            .binParams = slot.params.address,
            .binId = b,
            .pad0 = 0u,
        };
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
        cmd.dispatchIndirect2KHR(vk::DispatchIndirect2InfoKHR{
            .addressRange = {.address = slot.dispatchArgs.address +
                                 static_cast<vk::DeviceSize>(b) * sizeof(GpuBinDispatchCommand),
                             .size = 12u},
            .addressFlags = vk::AddressCommandFlagBitsKHR::eStorageBufferUsage,
        });
    }
}

void MaterialBins::recordReadback(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot)
{
    if (!isEnabled()) {
        return;
    }
    FrameSlotResources& slot = slots[frameSlot];
    recordCounterReadback(cmd, slot.counterReadback, vk::PipelineStageFlagBits2::eComputeShader);
    slot.hasSubmitted = true;
}
