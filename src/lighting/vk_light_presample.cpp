#include "vk_light_presample.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#include <Rtxdi/RtxdiUtils.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <utility>

namespace
{
    constexpr const char* kRisBufferTracyName = "GPU/RtxdiRisBuffer";

    // Must match LightPdfInitPushData in shaders/passes/light_pdf_mips.slang (32 B)
    struct LightPdfInitPushData
    {
        uint64_t worldLights = 0;
        uint32_t firstLightIndex = 0;
        uint32_t localLightCount = 0;
        uint32_t pdfWidth = 0;
        uint32_t pdfHeight = 0;
        uint32_t dstMipStorage = kNoneIndex;
        uint32_t pad0 = 0;
    };
    static_assert(sizeof(LightPdfInitPushData) == 32);

    // Must match LightPdfDownsamplePushData in shaders/passes/light_pdf_mips.slang (32 B)
    struct LightPdfDownsamplePushData
    {
        uint32_t srcMipSampled = kNoneIndex;
        uint32_t dstMipStorage = kNoneIndex;
        uint32_t srcMipLevel = 0;
        uint32_t srcWidth = 0;
        uint32_t srcHeight = 0;
        uint32_t dstWidth = 0;
        uint32_t dstHeight = 0;
        uint32_t pad0 = 0;
    };
    static_assert(sizeof(LightPdfDownsamplePushData) == 32);

    // Must match RtxdiPresamplePushData in shaders/passes/rtxdi_presample.slang (72 B)
    struct RtxdiPresamplePushData
    {
        uint64_t worldLights = 0;
        uint64_t risBuffer = 0;
        uint64_t regirParams = 0;
        uint32_t totalLightCount = 0;
        uint32_t risBufferCapacity = 0;
        uint32_t firstLocalLight = 0;
        uint32_t localLightCount = 0;
        uint32_t pdfTextureSampled = kNoneIndex;
        uint32_t pdfWidth = 0;
        uint32_t pdfHeight = 0;
        uint32_t tileSize = 0;
        uint32_t tileCount = 0;
        uint32_t risBufferOffset = 0;
        uint32_t regirLightSlotCount = 0;
        uint32_t frameIndex = 0;
    };
    static_assert(sizeof(RtxdiPresamplePushData) == 72);

    [[nodiscard]] constexpr uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }

    void recordComputeBarrier(const vk::raii::CommandBuffer& cmd)
    {
        const vk::MemoryBarrier2 barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite |
                vk::AccessFlagBits2::eShaderSampledRead,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &barrier});
    }
} // namespace

LightPresampler::LightPresampler(const Device& deviceIn, const VkAllocator& allocatorIn,
                                 DescriptorManager& descriptorManagerIn, RetireQueue& retireQueueIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn), retireQueue(retireQueueIn)
{
    pdfStorageSlots.fill(kNoneIndex);
}

LightPresampler::~LightPresampler()
{
    destroyPdfTexture();
    destroyRisBuffer();
    for (HostBuffer& buf : regirParamsBuffers) {
        destroyHostBuffer(allocator.allocator, buf, nullptr);
    }
    for (HostBuffer& buf : presampleParamsBuffers) {
        destroyHostBuffer(allocator.allocator, buf, nullptr);
    }
}

void LightPresampler::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("LightPresampler::init");

    pdfInitShader = shaderObjects.createComputeShader("light_pdf_mips.spv", "lightPdfInitMain", "LightPdfInit");
    pdfDownsampleShader =
        shaderObjects.createComputeShader("light_pdf_mips.spv", "lightPdfDownsampleMain", "LightPdfDownsample");
    presampleLocalShader =
        shaderObjects.createComputeShader("rtxdi_presample.spv", "rtxdiPresampleLocalMain", "RtxdiPresampleLocal");
    presampleRegirShader =
        shaderObjects.createComputeShader("rtxdi_presample.spv", "rtxdiPresampleRegirMain", "RtxdiPresampleRegir");

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        regirParamsBuffers[i] = createHostBuffer(sizeof(ReGIR_Parameters), allocator.allocator, device.vkdevice,
                                                 device.queueFamilyIndices, std::format("RegirParams_{}", i), nullptr);
        std::memset(regirParamsBuffers[i].mapped, 0, sizeof(ReGIR_Parameters));

        presampleParamsBuffers[i] =
            createHostBuffer(sizeof(GpuLightPresampleParams), allocator.allocator, device.vkdevice,
                             device.queueFamilyIndices, std::format("LightPresampleParams_{}", i), nullptr);
        const GpuLightPresampleParams empty{};
        std::memcpy(presampleParamsBuffers[i].mapped, &empty, sizeof(empty));
    }

    // Optional runtime override for validation / benchmarks: ENGINE_LIGHT_PRESAMPLE=uniform|power_ris|regir_ris
    if (const char* envMode = std::getenv("ENGINE_LIGHT_PRESAMPLE"); envMode != nullptr && envMode[0] != '\0') {
        std::string lower(envMode);
        for (char& ch : lower) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        if (lower == "uniform" || lower == "0") {
            settings.mode = LocalLightPresamplingMode::Uniform;
        } else if (lower == "power_ris" || lower == "power" || lower == "1") {
            settings.mode = LocalLightPresamplingMode::PowerRis;
        } else if (lower == "regir_ris" || lower == "regir" || lower == "2") {
            settings.mode = LocalLightPresamplingMode::RegirRis;
        }
        logInfo(std::format("LightPresampler mode overridden via ENGINE_LIGHT_PRESAMPLE={}",
                            localLightPresamplingModeName(settings.mode)),
                "Lighting");
    }

    logInfo("LightPresampler initialized (Power_RIS + ReGIR Onion)", "Lighting");
}

void LightPresampler::retirePdfTexture() noexcept
{
    if (pdfSampledSlot != kNoneIndex) {
        retireQueue.retireImageDescriptor(descriptorManager, std::exchange(pdfSampledSlot, kNoneIndex));
    }
    for (uint32_t& slot : pdfStorageSlots) {
        if (slot != kNoneIndex) {
            retireQueue.retireImageDescriptor(descriptorManager, std::exchange(slot, kNoneIndex));
        }
    }
    retireQueue.retire(std::exchange(pdfImage, nullptr), std::exchange(pdfMemory, nullptr));
    pdfWidth = 0;
    pdfHeight = 0;
    pdfMips = 0;
}

void LightPresampler::retireRisBuffer() noexcept
{
    retireQueue.retire(std::exchange(risBuffer, nullptr), std::exchange(risMemory, nullptr), kRisBufferTracyName);
    risBufferAddr = 0;
    risCapacity = 0;
    localSegment = {};
    regirContext.reset();
    builtWithRegir = false;
}

void LightPresampler::destroyPdfTexture() noexcept
{
    if (pdfSampledSlot != kNoneIndex) {
        descriptorManager.freeImageDescriptor(pdfSampledSlot);
        pdfSampledSlot = kNoneIndex;
    }
    for (uint32_t& slot : pdfStorageSlots) {
        if (slot != kNoneIndex) {
            descriptorManager.freeImageDescriptor(slot);
            slot = kNoneIndex;
        }
    }
    destroyVmaImage(allocator.allocator, pdfImage, pdfMemory);
    pdfWidth = 0;
    pdfHeight = 0;
    pdfMips = 0;
}

void LightPresampler::destroyRisBuffer() noexcept
{
    destroyVmaBuffer(allocator.allocator, risBuffer, risMemory, kRisBufferTracyName);
    risBufferAddr = 0;
    risCapacity = 0;
    localSegment = {};
    regirContext.reset();
    builtWithRegir = false;
}

void LightPresampler::ensurePdfTexture(uint32_t localLightCount)
{
    uint32_t reqW = 0;
    uint32_t reqH = 0;
    uint32_t reqMips = 0;
    rtxdi::ComputePdfTextureSize(std::max(localLightCount, 1u), reqW, reqH, reqMips);
    // Keep at least 2x2 (2 mips) so RTXDI_SamplePdfMipmap's 2x2 fetch loop stays strictly in-bounds
    reqW = std::max(reqW, 2u);
    reqH = std::max(reqH, 2u);
    reqMips = std::clamp(std::max(reqMips, 2u), 2u, kMaxPdfMips);

    if (pdfImage != nullptr && pdfWidth >= reqW && pdfHeight >= reqH && pdfMips >= reqMips) {
        return;
    }

    retirePdfTexture();

    pdfWidth = reqW;
    pdfHeight = reqH;
    pdfMips = reqMips;

    // Written on async compute (light_pdf_mips), read on async compute (rtxdi_presample) and graphics (bounce NEE MIS)
    const bool concurrent = device.queueFamilyIndices.size() > 1u;
    const vk::ImageCreateInfo imageInfo{
        .imageType = vk::ImageType::e2D,
        .format = vk::Format::eR32Sfloat,
        .extent = {pdfWidth, pdfHeight, 1u},
        .mipLevels = pdfMips,
        .arrayLayers = 1u,
        .samples = vk::SampleCountFlagBits::e1,
        .tiling = vk::ImageTiling::eOptimal,
        .usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage,
        .sharingMode = concurrent ? vk::SharingMode::eConcurrent : vk::SharingMode::eExclusive,
        .queueFamilyIndexCount = concurrent ? static_cast<uint32_t>(device.queueFamilyIndices.size()) : 0u,
        .pQueueFamilyIndices = concurrent ? device.queueFamilyIndices.data() : nullptr,
    };
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    allocInfo.priority = 0.9f;
    allocator.allocateImage(imageInfo, allocInfo, pdfImage, pdfMemory, "LightPdfMips");
    setDebugName(device.vkdevice, pdfImage, "LightPdfMips");

    const vk::ImageViewCreateInfo fullViewInfo{
        .image = *pdfImage,
        .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR32Sfloat,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                             .baseMipLevel = 0u,
                             .levelCount = pdfMips,
                             .baseArrayLayer = 0u,
                             .layerCount = 1u},
    };
    pdfSampledSlot = descriptorManager.writeImageDescriptor(fullViewInfo, vk::DescriptorType::eSampledImage,
                                                            vk::ImageLayout::eShaderReadOnlyOptimal);

    for (uint32_t mip = 0; mip < pdfMips; ++mip) {
        const vk::ImageViewCreateInfo mipViewInfo{
            .image = *pdfImage,
            .viewType = vk::ImageViewType::e2D,
            .format = vk::Format::eR32Sfloat,
            .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                 .baseMipLevel = mip,
                                 .levelCount = 1u,
                                 .baseArrayLayer = 0u,
                                 .layerCount = 1u},
        };
        pdfStorageSlots[mip] = descriptorManager.writeImageDescriptor(mipViewInfo, vk::DescriptorType::eStorageImage,
                                                                      vk::ImageLayout::eGeneral);
    }

    logInfo(std::format("LightPdfMips allocated: {}x{} ({} mips, localLights={})", pdfWidth, pdfHeight, pdfMips,
                        localLightCount),
            "Lighting");
}

void LightPresampler::ensureRisResources(bool needRegir)
{
    const uint32_t tileSize = std::clamp(settings.localTileSize, 64u, 4096u);
    const uint32_t tileCount = std::clamp(settings.localTileCount, 8u, 512u);
    const uint32_t lightsPerCell = std::clamp(settings.regirLightsPerCell, 32u, 1024u);
    const uint32_t detailLayers = std::clamp(settings.regirDetailLayers, 1u, 6u);
    const uint32_t coverageLayers = std::clamp(settings.regirCoverageLayers, 1u, 16u);

    const bool matches = (risBuffer != nullptr) && (builtTileSize == tileSize) && (builtTileCount == tileCount) &&
        (!needRegir ||
         (builtWithRegir && builtRegirLightsPerCell == lightsPerCell && builtRegirDetailLayers == detailLayers &&
          builtRegirCoverageLayers == coverageLayers));
    if (matches) {
        return;
    }

    retireRisBuffer();

    rtxdi::RISBufferSegmentAllocator segAlloc;
    // Segment 0 MUST be local Power_RIS tiles (bufferOffset == 0 required by RTXDI_PresampleLocalLights)
    const uint32_t localOffset = segAlloc.AllocateSegment(tileSize * tileCount);
    localSegment = RTXDI_RISBufferSegmentParameters{
        .bufferOffset = localOffset,
        .tileSize = tileSize,
        .tileCount = tileCount,
        .pad1 = 0u,
    };

    if (needRegir) {
        rtxdi::ReGIRStaticParameters staticParams{};
        staticParams.mode = rtxdi::ReGIRMode::Onion;
        staticParams.lightsPerCell = lightsPerCell;
        staticParams.onionParameters.onionDetailLayers = detailLayers;
        staticParams.onionParameters.onionCoverageLayers = coverageLayers;
        regirContext = std::make_unique<rtxdi::ReGIRContext>(staticParams, segAlloc);
    }

    risCapacity = std::max(segAlloc.GetTotalSizeInElements(), 1u);
    const vk::DeviceSize bytes = static_cast<vk::DeviceSize>(risCapacity) * sizeof(uint32_t) * 2u;
    createBuffer(bytes,
                 vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress |
                     vk::BufferUsageFlagBits2::eTransferDst,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, risBuffer, risMemory, allocator.allocator, device.vkdevice,
                 device.queueFamilyIndices, "RtxdiRisBuffer");
    risBufferAddr = device.vkdevice.getBufferAddress({.buffer = *risBuffer});
    tracyResourceAlloc(*risBuffer, bytes, kRisBufferTracyName);

    builtTileSize = tileSize;
    builtTileCount = tileCount;
    builtRegirLightsPerCell = lightsPerCell;
    builtRegirDetailLayers = detailLayers;
    builtRegirCoverageLayers = coverageLayers;
    builtWithRegir = needRegir;

    const uint32_t onionCells = regirContext ? regirContext->GetReGIROnionCalculatedParameters().regirOnionCells : 0u;
    const uint32_t onionSlots = regirContext ? regirContext->GetReGIRLightSlotCount() : 0u;
    logInfo(
        std::format("RtxdiRisBuffer allocated: {} elements ({:.2f} MiB) | Power_RIS={}x{} | ReGIR={} cells ({} slots)",
                    risCapacity, static_cast<double>(bytes) / (1024.0 * 1024.0), tileCount, tileSize, onionCells,
                    onionSlots),
        "Lighting");
}

void LightPresampler::fillRegirParameters(ReGIR_Parameters& outParams, glm::vec3 gridCenter) const noexcept
{
    std::memset(&outParams, 0, sizeof(outParams));
    if (!regirContext) {
        return;
    }

    rtxdi::ReGIRDynamicParameters dyn{};
    dyn.regirCellSize = std::max(settings.regirCellSize, 0.1f);
    dyn.center = {gridCenter.x, gridCenter.y, gridCenter.z};
    dyn.fallbackSamplingMode = rtxdi::LocalLightReGIRFallbackSamplingMode::Power_RIS;
    dyn.presamplingMode = rtxdi::LocalLightReGIRPresamplingMode::Power_RIS;
    dyn.regirSamplingJitter = std::clamp(settings.regirSamplingJitter, 0.0f, 2.0f);
    dyn.regirNumBuildSamples = std::clamp(settings.regirNumBuildSamples, 1u, 32u);
    regirContext->SetDynamicParameters(dyn);

    const rtxdi::ReGIRStaticParameters st = regirContext->GetReGIRStaticParameters();
    const rtxdi::ReGIROnionCalculatedParameters onion = regirContext->GetReGIROnionCalculatedParameters();

    outParams.gridParams.cellsX = st.gridParameters.gridSize.x;
    outParams.gridParams.cellsY = st.gridParameters.gridSize.y;
    outParams.gridParams.cellsZ = st.gridParameters.gridSize.z;

    outParams.commonParams.numRegirBuildSamples = dyn.regirNumBuildSamples;
    outParams.commonParams.risBufferOffset = regirContext->GetReGIRCellOffset();
    outParams.commonParams.lightsPerCell = st.lightsPerCell;
    outParams.commonParams.centerX = dyn.center.x;
    outParams.commonParams.centerY = dyn.center.y;
    outParams.commonParams.centerZ = dyn.center.z;
    // Onion operates on radii while UI cellSize is diameter (matches NVIDIA RTXDI reference FillReGIRConstants)
    outParams.commonParams.cellSize = dyn.regirCellSize * 0.5f;
    outParams.commonParams.localLightSamplingFallbackMode = static_cast<uint32_t>(dyn.fallbackSamplingMode);
    outParams.commonParams.localLightPresamplingMode = static_cast<uint32_t>(dyn.presamplingMode);
    outParams.commonParams.samplingJitter = std::max(0.0f, dyn.regirSamplingJitter * 2.0f);

    outParams.onionParams.cubicRootFactor = onion.regirOnionCubicRootFactor;
    outParams.onionParams.linearFactor = onion.regirOnionLinearFactor;
    const uint32_t numGroups = std::min(static_cast<uint32_t>(onion.regirOnionLayers.size()),
                                        static_cast<uint32_t>(RTXDI_ONION_MAX_LAYER_GROUPS));
    outParams.onionParams.numLayerGroups = numGroups;
    for (uint32_t g = 0; g < numGroups; ++g) {
        outParams.onionParams.layers[g] = onion.regirOnionLayers[g];
        outParams.onionParams.layers[g].innerRadius *= outParams.commonParams.cellSize;
        outParams.onionParams.layers[g].outerRadius *= outParams.commonParams.cellSize;
    }

    const uint32_t numRings =
        std::min(static_cast<uint32_t>(onion.regirOnionRings.size()), static_cast<uint32_t>(RTXDI_ONION_MAX_RINGS));
    for (uint32_t r = 0; r < numRings; ++r) {
        outParams.onionParams.rings[r] = onion.regirOnionRings[r];
    }
}

void LightPresampler::beginFrame(uint32_t frameSlot, uint32_t localLightCount, uint32_t totalLightCount,
                                 glm::vec3 gridCenter)
{
    ZoneScopedN("LightPresampler::beginFrame");
    const uint32_t slot = frameSlot % MAX_FRAMES_IN_FLIGHT;
    currLocalCount = localLightCount;
    currTotalCount = totalLightCount;

    // M6 §4 zero local-light guard: fall back cleanly to Uniform with zero GPU work on sun-only scenes
    if (localLightCount == 0u || settings.mode == LocalLightPresamplingMode::Uniform) {
        activeThisFrame = false;
        activeMode = LocalLightPresamplingMode::Uniform;

        const GpuLightPresampleParams gpuParams{
            .risBuffer = 0u,
            .regirParams = 0u,
            .risBufferCapacity = 0u,
            .localLightSamplingMode = LightPresampleMode::Uniform,
            .localLightCount = localLightCount,
            .totalLightCount = totalLightCount,
            .pdfTextureSampled = kNoneIndex,
        };
        std::memcpy(presampleParamsBuffers[slot].mapped, &gpuParams, sizeof(gpuParams));

        lastStats = LightPresamplingStats{
            .effectiveMode = LocalLightPresamplingMode::Uniform,
            .pdfWidth = pdfWidth,
            .pdfHeight = pdfHeight,
            .pdfMipLevels = pdfMips,
            .risBufferElements = risCapacity,
            .regirCellCount = regirContext ? regirContext->GetReGIROnionCalculatedParameters().regirOnionCells : 0u,
            .regirLightSlots = regirContext ? regirContext->GetReGIRLightSlotCount() : 0u,
            .risBufferBytes = static_cast<vk::DeviceSize>(risCapacity) * sizeof(uint32_t) * 2u,
            .active = false,
        };
        return;
    }

    const bool wantRegir = (settings.mode == LocalLightPresamplingMode::RegirRis);
    ensurePdfTexture(localLightCount);
    ensureRisResources(wantRegir);

    activeMode = wantRegir ? LocalLightPresamplingMode::RegirRis : LocalLightPresamplingMode::PowerRis;
    activeThisFrame = true;

    if (wantRegir && regirContext) {
        ReGIR_Parameters regirGpu{};
        fillRegirParameters(regirGpu, gridCenter);
        std::memcpy(regirParamsBuffers[slot].mapped, &regirGpu, sizeof(regirGpu));
    }

    const GpuLightPresampleParams gpuParams{
        .risBuffer = risBufferAddr,
        .regirParams = wantRegir ? regirParamsBuffers[slot].address : 0u,
        .risBufferCapacity = risCapacity,
        .localLightSamplingMode = static_cast<uint32_t>(activeMode),
        .localLightCount = localLightCount,
        .totalLightCount = totalLightCount,
        .localRisBufferOffset = localSegment.bufferOffset,
        .localRisTileSize = localSegment.tileSize,
        .localRisTileCount = localSegment.tileCount,
        .pdfTextureSampled = pdfSampledSlot,
        .pdfTopMip = (pdfMips > 0u) ? (pdfMips - 1u) : 0u,
        .pdfTexelCount = pdfWidth * pdfHeight,
    };
    std::memcpy(presampleParamsBuffers[slot].mapped, &gpuParams, sizeof(gpuParams));

    lastStats = LightPresamplingStats{
        .effectiveMode = activeMode,
        .pdfWidth = pdfWidth,
        .pdfHeight = pdfHeight,
        .pdfMipLevels = pdfMips,
        .risBufferElements = risCapacity,
        .regirCellCount = regirContext ? regirContext->GetReGIROnionCalculatedParameters().regirOnionCells : 0u,
        .regirLightSlots = regirContext ? regirContext->GetReGIRLightSlotCount() : 0u,
        .risBufferBytes = static_cast<vk::DeviceSize>(risCapacity) * sizeof(uint32_t) * 2u,
        .active = true,
    };
}

ReSTIRDI_LocalLightSamplingMode LightPresampler::rtxdiLocalSamplingMode() const noexcept
{
    switch (activeMode) {
    case LocalLightPresamplingMode::PowerRis:
        return ReSTIRDI_LocalLightSamplingMode::Power_RIS;
    case LocalLightPresamplingMode::RegirRis:
        return ReSTIRDI_LocalLightSamplingMode::ReGIR_RIS;
    default:
        return ReSTIRDI_LocalLightSamplingMode::Uniform;
    }
}

void LightPresampler::recordPresample(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t frameNumber,
                                      vk::DeviceAddress worldLightsAddress, bool onAsyncQueue,
                                      [[maybe_unused]] VkTracyContext* tracyCtx) const
{
    if (!activeThisFrame || currLocalCount == 0u || pdfImage == nullptr || risBufferAddr == 0u) {
        return;
    }

    ZoneScopedN("LightPresample");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
#endif

    // 1. Wait for light_world.slang writes to worldLights[] before building PDF mips
    recordComputeBarrier(cmd);

    // 2. Build local light PDF mip hierarchy (light_pdf_mips.slang)
    {
        ZoneScopedN("LightPdfMips");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneLightPdfMips, *cmd, "GPU_LightPdfMips", gpuTrace);
#endif
        // Transition all mips from Undefined -> General for fresh per-frame overwrite
        const vk::ImageMemoryBarrier2 toGeneral{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
            .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
            .image = *pdfImage,
            .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                 .baseMipLevel = 0u,
                                 .levelCount = pdfMips,
                                 .baseArrayLayer = 0u,
                                 .layerCount = 1u},
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1u, .pImageMemoryBarriers = &toGeneral});

        // Mip 0: Z-curve scatter of worldLights[0..currLocalCount).flux
        const LightPdfInitPushData initPush{
            .worldLights = worldLightsAddress,
            .firstLightIndex = 0u,
            .localLightCount = currLocalCount,
            .pdfWidth = pdfWidth,
            .pdfHeight = pdfHeight,
            .dstMipStorage = pdfStorageSlots[0],
            .pad0 = 0u,
        };
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *pdfInitShader);
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &initPush, .size = sizeof(initPush)}});
        cmd.dispatch(divCeil(pdfWidth, 8u), divCeil(pdfHeight, 8u), 1u);

        // Transition mip 0 -> ShaderReadOnlyOptimal and downsample mip 1 .. pdfMips - 1
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *pdfDownsampleShader);
        uint32_t srcW = pdfWidth;
        uint32_t srcH = pdfHeight;
        for (uint32_t dstMip = 1u; dstMip < pdfMips; ++dstMip) {
            const vk::ImageMemoryBarrier2 mipToRead{
                .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
                .oldLayout = vk::ImageLayout::eGeneral,
                .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
                .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
                .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
                .image = *pdfImage,
                .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                     .baseMipLevel = dstMip - 1u,
                                     .levelCount = 1u,
                                     .baseArrayLayer = 0u,
                                     .layerCount = 1u},
            };
            cmd.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1u, .pImageMemoryBarriers = &mipToRead});

            const uint32_t dstW = std::max(srcW >> 1u, 1u);
            const uint32_t dstH = std::max(srcH >> 1u, 1u);
            const LightPdfDownsamplePushData downPush{
                .srcMipSampled = pdfSampledSlot,
                .dstMipStorage = pdfStorageSlots[dstMip],
                .srcMipLevel = dstMip - 1u,
                .srcWidth = srcW,
                .srcHeight = srcH,
                .dstWidth = dstW,
                .dstHeight = dstH,
                .pad0 = 0u,
            };
            cmd.pushDataEXT(
                vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &downPush, .size = sizeof(downPush)}});
            cmd.dispatch(divCeil(dstW, 8u), divCeil(dstH, 8u), 1u);
            srcW = dstW;
            srcH = dstH;
        }

        // Transition final top mip -> ShaderReadOnlyOptimal so the entire mip chain is readable
        const vk::ImageMemoryBarrier2 topMipToRead{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
            .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
            .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
            .image = *pdfImage,
            .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                 .baseMipLevel = pdfMips - 1u,
                                 .levelCount = 1u,
                                 .baseArrayLayer = 0u,
                                 .layerCount = 1u},
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1u, .pImageMemoryBarriers = &topMipToRead});
    }

    // 3. RTXDI local light presampling (Power_RIS tiles + optional ReGIR Onion cells)
    {
        ZoneScopedN("RtxdiPresample");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneLightPresample, *cmd, "GPU_LightPresample", gpuTrace);
#endif
        const uint32_t slot = frameSlot % MAX_FRAMES_IN_FLIGHT;
        const uint32_t regirSlots = (activeMode == LocalLightPresamplingMode::RegirRis && regirContext)
            ? regirContext->GetReGIRLightSlotCount()
            : 0u;

        const RtxdiPresamplePushData push{
            .worldLights = worldLightsAddress,
            .risBuffer = risBufferAddr,
            .regirParams = (regirSlots > 0u) ? regirParamsBuffers[slot].address : 0u,
            .totalLightCount = currTotalCount,
            .risBufferCapacity = risCapacity,
            .firstLocalLight = 0u,
            .localLightCount = currLocalCount,
            .pdfTextureSampled = pdfSampledSlot,
            .pdfWidth = pdfWidth,
            .pdfHeight = pdfHeight,
            .tileSize = localSegment.tileSize,
            .tileCount = localSegment.tileCount,
            .risBufferOffset = localSegment.bufferOffset,
            .regirLightSlotCount = regirSlots,
            .frameIndex = frameNumber,
        };

        // 3a. Always build Power_RIS local tiles (used directly by Power_RIS and as source/fallback by ReGIR_RIS)
        const uint32_t localTileSamples = localSegment.tileSize * localSegment.tileCount;
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *presampleLocalShader);
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
        cmd.dispatch(divCeil(localTileSamples, 256u), 1u, 1u);

        // 3b. Optional ReGIR Onion spatial grid build (reads Power_RIS tiles -> writes ReGIR segment)
        if (regirSlots > 0u) {
            recordComputeBarrier(cmd);
            cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *presampleRegirShader);
            cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
            cmd.dispatch(divCeil(regirSlots, 256u), 1u, 1u);
        }
    }

    if (!onAsyncQueue) {
        // Serial graphics fallback needs compute->compute barrier before RTXDI direct & bounce NEE read RIS buffer
        recordComputeBarrier(cmd);
    }
}
