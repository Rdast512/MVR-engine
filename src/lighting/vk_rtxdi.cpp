#include "vk_rtxdi.hpp"

#include "../core/vk_asset_buffers.hpp"
#include "../scene/vk_scene.hpp"
#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <utility>
#include <vector>

namespace
{
    constexpr uint32_t kNeighborOffsetCount = 8192u;
    constexpr const char* kWorldLightsTracyName = "GPU/WorldLights";
    constexpr const char* kReservoirsTracyName = "GPU/RtxdiReservoirs";

    constexpr uint32_t kRtxdiOutputCombined = 0u;
    constexpr uint32_t kRtxdiOutputDemodulatedNrd = 1u;

    constexpr uint32_t kRtxdiFlagHistoryValid = 1u << 0;
    constexpr uint32_t kRtxdiFlagWriteResolvedColor = 1u << 1;
    constexpr uint32_t kRtxdiFlagWriteConfidence = 1u << 2;
    constexpr uint32_t kRtxdiFlagWriteRayCount = 1u << 3;

    // Must match LightWorldPushData in shaders/passes/light_world.slang (96 B)
    struct LightWorldPushData
    {
        uint64_t frameRoot = 0;
        uint64_t sourceIndexMap = 0;
        uint64_t emissiveBatches = 0;
        uint64_t outWorldLights = 0;
        uint32_t punctualLocalCount = 0;
        uint32_t emissiveTriCount = 0;
        uint32_t punctualInfiniteCount = 0;
        uint32_t emissiveBatchCount = 0;
        uint32_t totalLightCount = 0;
        uint32_t hasFallbackSun = 0;
        uint32_t pad0 = 0;
        uint32_t pad1 = 0;
        glm::vec3 sunDirection{0.0f, -1.0f, 0.0f};
        float sunIntensity = 0.0f;
        glm::vec3 sunColor{1.0f};
        float sunAngularRadius = 0.0f;
    };
    static_assert(sizeof(LightWorldPushData) == 96);
    static_assert(offsetof(LightWorldPushData, sunDirection) == 64);
    static_assert(offsetof(LightWorldPushData, sunColor) == 80);

    // Must match RtxdiGpuConstants in shaders/lighting/rtxdi_bridge/rab_buffers.slang
    struct RtxdiGpuConstants
    {
        RTXDI_RuntimeParameters runtimeParams{};
        RTXDI_LightBufferParameters lightBufferParams{};
        RTXDI_ReservoirBufferParameters reservoirBufferParams{};
        RTXDI_DIBufferIndices bufferIndices{};
        RTXDI_DIInitialSamplingParameters initialSamplingParams{};
        RTXDI_DITemporalResamplingParameters temporalResamplingParams{};
        RTXDI_BoilingFilterParameters boilingFilterParams{};
        RTXDI_DISpatialResamplingParameters spatialResamplingParams{};
        RTXDI_ShadingParameters shadingParams{};
        RTXDI_RISBufferSegmentParameters localLightRisSegment{};
        RTXDI_RISBufferSegmentParameters envLightRisSegment{};

        uint64_t worldLightsCurr = 0;
        uint64_t worldLightsPrev = 0;
        uint64_t reservoirBuffer = 0;
        uint64_t neighborOffsetsBuffer = 0;
        uint64_t risBuffer = 0;
        uint64_t regirParams = 0;

        uint32_t currTotalLightCount = 0;
        uint32_t prevTotalLightCount = 0;
        uint32_t reservoirCapacity = 0;
        uint32_t neighborOffsetCapacity = 0;

        uint32_t directRadianceStorage = kNoneIndex;
        uint32_t diffuseHitDistStorage = kNoneIndex;
        uint32_t specularHitDistStorage = kNoneIndex;
        uint32_t rayCountStorage = kNoneIndex;

        uint32_t temporalSamplePosStorage = kNoneIndex;
        uint32_t luminanceStorage = kNoneIndex;
        uint32_t outputMode = kRtxdiOutputCombined;
        uint32_t flags = 0;

        float previewExposure = 0.6f;
        float demodExposure = 1.0f;
        uint32_t risBufferCapacity = 0;
        uint32_t pad1 = 0;
    };
    static_assert(offsetof(RtxdiGpuConstants, worldLightsCurr) % 8 == 0);
    static_assert(sizeof(RtxdiGpuConstants) % 16 == 0);

    struct RtxdiDirectPushData
    {
        uint64_t frameRoot = 0;
        uint64_t rtxdiConstants = 0;
    };
    static_assert(sizeof(RtxdiDirectPushData) == 16);

    [[nodiscard]] uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }

    [[nodiscard]] bool usesReservoirs(DirectLightingMode mode) noexcept
    {
        return mode == DirectLightingMode::RestirDiTemporal || mode == DirectLightingMode::RestirDiSpatial ||
            mode == DirectLightingMode::RestirDiTemporalSpatial;
    }

    [[nodiscard]] rtxdi::ReSTIRDI_ResamplingMode toRtxdiResamplingMode(DirectLightingMode mode) noexcept
    {
        switch (mode) {
        case DirectLightingMode::RestirDiTemporal:
            return rtxdi::ReSTIRDI_ResamplingMode::Temporal;
        case DirectLightingMode::RestirDiSpatial:
            return rtxdi::ReSTIRDI_ResamplingMode::Spatial;
        case DirectLightingMode::RestirDiTemporalSpatial:
            return rtxdi::ReSTIRDI_ResamplingMode::TemporalAndSpatial;
        default:
            return rtxdi::ReSTIRDI_ResamplingMode::None;
        }
    }

    // Converts elevation/azimuth (degrees) into unit light-travel direction (pointing downward into the scene).
    [[nodiscard]] glm::vec3 computeSunTravelDirection(float elevationDeg, float azimuthDeg) noexcept
    {
        const float elev = glm::radians(std::clamp(elevationDeg, 2.0f, 89.0f));
        const float azim = glm::radians(azimuthDeg);
        const float cosE = std::cos(elev);
        const glm::vec3 toSun{cosE * std::sin(azim), std::sin(elev), cosE * std::cos(azim)};
        return -glm::normalize(toSun);
    }

    void recordComputeToComputeBarrier(const vk::raii::CommandBuffer& cmd)
    {
        const vk::MemoryBarrier2 barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &barrier});
    }
} // namespace

RtxdiDirectLighting::RtxdiDirectLighting(const Device& deviceIn, const VkAllocator& allocatorIn,
                                         DescriptorManager& descriptorManagerIn, RetireQueue& retireQueueIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn), retireQueue(retireQueueIn),
    presampler(deviceIn, allocatorIn, descriptorManagerIn, retireQueueIn)
{
}

RtxdiDirectLighting::~RtxdiDirectLighting()
{
    destroyAllImages();
    destroyReservoirResources();
    for (uint32_t i = 0; i < 2u; ++i) {
        destroyVmaBuffer(allocator.allocator, worldLightBuffers[i], worldLightMemories[i], kWorldLightsTracyName);
        worldLightAddresses[i] = 0;
    }
    destroyHostBuffer(allocator.allocator, sourceIndexMapBuffer, nullptr);
    destroyHostBuffer(allocator.allocator, emissiveBatchesBuffer, nullptr);
    destroyHostBuffer(allocator.allocator, neighborOffsetsBuffer, nullptr);
    for (HostBuffer& buf : constantsBuffers) {
        destroyHostBuffer(allocator.allocator, buf, nullptr);
    }
}

void RtxdiDirectLighting::retireTargetImage(TargetImage& target) noexcept
{
    if (target.sampledHeapIndex != kNoneIndex) {
        retireQueue.retireImageDescriptor(descriptorManager, std::exchange(target.sampledHeapIndex, kNoneIndex));
    }
    if (target.storageHeapIndex != kNoneIndex) {
        retireQueue.retireImageDescriptor(descriptorManager, std::exchange(target.storageHeapIndex, kNoneIndex));
    }
    retireQueue.retire(std::exchange(target.view, nullptr), std::exchange(target.image, nullptr),
                       std::exchange(target.memory, nullptr));
}

void RtxdiDirectLighting::destroyTargetImage(TargetImage& target) noexcept
{
    if (target.sampledHeapIndex != kNoneIndex) {
        descriptorManager.freeImageDescriptor(target.sampledHeapIndex);
        target.sampledHeapIndex = kNoneIndex;
    }
    if (target.storageHeapIndex != kNoneIndex) {
        descriptorManager.freeImageDescriptor(target.storageHeapIndex);
        target.storageHeapIndex = kNoneIndex;
    }
    target.view = nullptr;
    destroyVmaImage(allocator.allocator, target.image, target.memory);
}

void RtxdiDirectLighting::createTargetImage(TargetImage& target, vk::Format format, std::string_view debugName)
{
    destroyTargetImage(target);
    allocator.createImage2D(extent.width, extent.height, 1u, vk::SampleCountFlagBits::e1, format,
                            vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, target.image,
                            target.memory, std::format("{}Memory", debugName));
    setDebugName(device.vkdevice, target.image, debugName);

    const vk::ImageViewCreateInfo viewInfo{
        .image = *target.image,
        .viewType = vk::ImageViewType::e2D,
        .format = format,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                             .baseMipLevel = 0,
                             .levelCount = 1,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
    };
    target.view = vk::raii::ImageView(device.vkdevice, viewInfo);
    target.sampledHeapIndex = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eSampledImage,
                                                                     vk::ImageLayout::eShaderReadOnlyOptimal);
    target.storageHeapIndex =
        descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eStorageImage, vk::ImageLayout::eGeneral);
}

void RtxdiDirectLighting::retireNrdTargets() noexcept
{
    retireTargetImage(diffuseHitDist);
    retireTargetImage(specularHitDist);
}

void RtxdiDirectLighting::destroyNrdTargets() noexcept
{
    destroyTargetImage(diffuseHitDist);
    destroyTargetImage(specularHitDist);
}

void RtxdiDirectLighting::retireConfidenceTargets() noexcept
{
    retireTargetImage(temporalSamplePos);
    retireTargetImage(luminance[0]);
    retireTargetImage(luminance[1]);
    luminanceInitialized = {false, false};
    confidenceWrittenThisFrame = false;
    confidenceHistoryValidThisFrame = false;
}

void RtxdiDirectLighting::destroyConfidenceTargets() noexcept
{
    destroyTargetImage(temporalSamplePos);
    destroyTargetImage(luminance[0]);
    destroyTargetImage(luminance[1]);
    luminanceInitialized = {false, false};
    confidenceWrittenThisFrame = false;
    confidenceHistoryValidThisFrame = false;
}

void RtxdiDirectLighting::destroyAllImages() noexcept
{
    destroyTargetImage(directRadiance);
    destroyTargetImage(rayCount);
    destroyNrdTargets();
    destroyConfidenceTargets();
    extent = vk::Extent2D{0, 0};
}

void RtxdiDirectLighting::destroyReservoirResources() noexcept
{
    destroyVmaBuffer(allocator.allocator, reservoirBuffer, reservoirMemory, kReservoirsTracyName);
    reservoirAddress = 0;
    reservoirCapacity = 0;
    reservoirBytes = 0;
    reservoirNeedsClear = false;
    rtxdiContext.reset();
}

void RtxdiDirectLighting::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("RtxdiDirectLighting::init");

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        constantsBuffers[i] = createHostBuffer(sizeof(RtxdiGpuConstants), allocator.allocator, device.vkdevice,
                                               device.queueFamilyIndices, std::format("RtxdiConstants_{}", i), nullptr);
    }

    // Stratified low-discrepancy spatial neighbor offset table (matches ReSTIRDI_SpatialSamplingMode default)
    neighborOffsetCount = kNeighborOffsetCount;
    std::vector<uint8_t> packedOffsets(static_cast<size_t>(neighborOffsetCount) * 2u, 0u);
    rtxdi::FillNeighborOffsetBuffer(packedOffsets.data(), neighborOffsetCount,
                                    ReSTIRDI_SpatialSamplingMode::StratifiedLowDiscrepancy);

    neighborOffsetsBuffer =
        createHostBuffer(sizeof(glm::vec2) * static_cast<vk::DeviceSize>(neighborOffsetCount), allocator.allocator,
                         device.vkdevice, device.queueFamilyIndices, "RtxdiNeighborOffsets", nullptr);
    auto* dstOffsets = static_cast<glm::vec2*>(neighborOffsetsBuffer.mapped);
    for (uint32_t i = 0; i < neighborOffsetCount; ++i) {
        const auto ox = static_cast<int8_t>(packedOffsets[static_cast<size_t>(i) * 2u + 0u]);
        const auto oy = static_cast<int8_t>(packedOffsets[static_cast<size_t>(i) * 2u + 1u]);
        dstOffsets[i] = glm::vec2(static_cast<float>(ox), static_cast<float>(oy)) / 127.0f;
    }

    ensureWorldLightCapacity(64u);

    lightWorldShader = shaderObjects.createComputeShader("light_world.spv", "lightWorldMain", "LightWorld");
    streamingRisShader =
        shaderObjects.createComputeShader("rtxdi_direct.spv", "rtxdiStreamingRisMain", "RtxdiStreamingRis");
    initialSampleShader =
        shaderObjects.createComputeShader("rtxdi_direct.spv", "rtxdiInitialSampleMain", "RtxdiInitialSample");
    temporalShader = shaderObjects.createComputeShader("rtxdi_direct.spv", "rtxdiTemporalMain", "RtxdiTemporal");
    spatialShader = shaderObjects.createComputeShader("rtxdi_direct.spv", "rtxdiSpatialMain", "RtxdiSpatial");
    shadeShader = shaderObjects.createComputeShader("rtxdi_direct.spv", "rtxdiShadeMain", "RtxdiShade");
    referenceShader = shaderObjects.createComputeShader("rtxdi_direct.spv", "rtxdiReferenceMain", "RtxdiReference");

    presampler.settings = settings.presampling;
    presampler.init(shaderObjects);
    settings.presampling = presampler.settings;

    logInfo(std::format("RtxdiDirectLighting initialized (mode={}, presample={}, neighborOffsets={})",
                        directLightingModeName(settings.mode), localLightPresamplingModeName(settings.presampling.mode),
                        neighborOffsetCount),
            "Lighting");
}

void RtxdiDirectLighting::recreate(vk::Extent2D renderExtent)
{
    ZoneScopedN("RtxdiDirectLighting::recreate");
    destroyAllImages();
    destroyReservoirResources();
    invalidateHistory();

    if (renderExtent.width == 0 || renderExtent.height == 0) {
        return;
    }

    extent = renderExtent;
    createTargetImage(directRadiance, vk::Format::eR16G16B16A16Sfloat, "DirectRadiance");
    createTargetImage(rayCount, vk::Format::eR16Uint, "RtRayCount");

    if (settings.outputMode == DirectOutputMode::DemodulatedNrd) {
        ensureNrdTargets();
        if (settings.enableConfidenceOutputs) {
            ensureConfidenceTargets();
        }
    }
    if (usesReservoirs(settings.mode)) {
        ensureReservoirResources(extent);
    }

    logInfo(std::format("Recreated RTXDI direct targets {}x{} (reservoirBytes={})", extent.width, extent.height,
                        reservoirBytes),
            "Lighting");
}

void RtxdiDirectLighting::invalidateHistory() noexcept
{
    historyValid = false;
    prevTotalLightCount = 0;
    if (reservoirBuffer != nullptr) {
        reservoirNeedsClear = true;
    }
}

void RtxdiDirectLighting::ensureNrdTargets()
{
    if (!isValid() || diffuseHitDist.image != nullptr) {
        return;
    }
    createTargetImage(diffuseHitDist, vk::Format::eR16G16B16A16Sfloat, "NrdDiffuseHitDist");
    createTargetImage(specularHitDist, vk::Format::eR16G16B16A16Sfloat, "NrdSpecularHitDist");
}

void RtxdiDirectLighting::applyNrdRecommendedRestirDefaults() noexcept
{
    settings.biasCorrection = DirectBiasCorrection::Pairwise;
    settings.enableVisibilityShortcut = false;
    settings.reuseFinalVisibility = false;
    settings.enableMaterialSimilarity = true;
    settings.discountNaiveSamples = true;
}

void RtxdiDirectLighting::ensureConfidenceTargets()
{
    if (!isValid() || temporalSamplePos.image != nullptr) {
        return;
    }
    createTargetImage(temporalSamplePos, vk::Format::eR16G16Sint, "RtxdiTemporalSamplePos");
    createTargetImage(luminance[0], vk::Format::eR16G16Sfloat, "RtxdiLuminance_0");
    createTargetImage(luminance[1], vk::Format::eR16G16Sfloat, "RtxdiLuminance_1");
    luminanceInitialized = {false, false};
}

void RtxdiDirectLighting::ensureWorldLightCapacity(uint32_t requiredLights)
{
    const uint32_t minCap = std::max(requiredLights, 1u);
    if (minCap <= worldLightCapacity && worldLightBuffers[0] != nullptr) {
        return;
    }

    const uint32_t newCap = std::max(minCap, worldLightCapacity * 2u);
    const vk::DeviceSize bytes = sizeof(GpuWorldLight) * static_cast<vk::DeviceSize>(newCap);

    // worldLights is read by graphics and written by async compute -> CONCURRENT sharing
    for (uint32_t i = 0; i < 2u; ++i) {
        retireQueue.retire(std::exchange(worldLightBuffers[i], nullptr), std::exchange(worldLightMemories[i], nullptr),
                           kWorldLightsTracyName);
        createBuffer(bytes,
                     vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress |
                         vk::BufferUsageFlagBits2::eTransferDst,
                     vk::MemoryPropertyFlagBits::eDeviceLocal, worldLightBuffers[i], worldLightMemories[i],
                     allocator.allocator, device.vkdevice, device.queueFamilyIndices, std::format("WorldLights_{}", i));
        worldLightAddresses[i] = device.vkdevice.getBufferAddress({.buffer = *worldLightBuffers[i]});
        tracyResourceAlloc(*worldLightBuffers[i], bytes, kWorldLightsTracyName);
    }

    worldLightCapacity = newCap;
    invalidateHistory();
}

void RtxdiDirectLighting::ensureReservoirResources(vk::Extent2D renderExtent)
{
    if (renderExtent.width == 0 || renderExtent.height == 0) {
        return;
    }

    if (rtxdiContext && rtxdiContext->GetStaticParameters().RenderWidth == renderExtent.width &&
        rtxdiContext->GetStaticParameters().RenderHeight == renderExtent.height && reservoirBuffer != nullptr) {
        return;
    }

    destroyReservoirResources();

    rtxdi::ReSTIRDIStaticParameters staticParams{};
    staticParams.NeighborOffsetCount = neighborOffsetCount;
    staticParams.RenderWidth = renderExtent.width;
    staticParams.RenderHeight = renderExtent.height;
    staticParams.CheckerboardSamplingMode = rtxdi::CheckerboardMode::Off;
    rtxdiContext = std::make_unique<rtxdi::ReSTIRDIContext>(staticParams);

    const RTXDI_ReservoirBufferParameters bufParams = rtxdiContext->GetReservoirBufferParameters();
    reservoirCapacity = rtxdi::c_NumReSTIRDIReservoirBuffers * bufParams.reservoirArrayPitch;
    reservoirBytes = sizeof(RTXDI_PackedDIReservoir) * static_cast<vk::DeviceSize>(reservoirCapacity);

    createBuffer(reservoirBytes,
                 vk::BufferUsageFlagBits2::eStorageBuffer | vk::BufferUsageFlagBits2::eShaderDeviceAddress |
                     vk::BufferUsageFlagBits2::eTransferDst,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, reservoirBuffer, reservoirMemory, allocator.allocator,
                 device.vkdevice, device.queueFamilyIndices, "RtxdiReservoirs");
    reservoirAddress = device.vkdevice.getBufferAddress({.buffer = *reservoirBuffer});
    tracyResourceAlloc(*reservoirBuffer, reservoirBytes, kReservoirsTracyName);
    reservoirNeedsClear = true;
}

void RtxdiDirectLighting::rebuildLightMapIfNeeded(const Scene& scene, const AssetBuffers& assetBuffers,
                                                  uint64_t sceneVersion)
{
    const LightStore& lightStore = scene.lightStore;
    const uint32_t sceneCount = lightStore.uploadedCount();
    if (sceneVersion == cachedSceneVersion && sceneCount == cachedSceneLightCount) {
        return;
    }

    cachedSceneVersion = sceneVersion;
    cachedSceneLightCount = sceneCount;
    sceneLocalCount = 0;
    sceneEmissiveCount = 0;
    sceneInfiniteCount = 0;
    emissiveBatchCount = 0;

    std::vector<uint32_t> localIndices;
    std::vector<uint32_t> infiniteIndices;
    localIndices.reserve(sceneCount);
    infiniteIndices.reserve(sceneCount);

    for (uint32_t i = 0; i < sceneCount; ++i) {
        if (lightStore.uploaded[i].type == GpuLightType::Directional) {
            infiniteIndices.push_back(i);
        } else {
            localIndices.push_back(i);
        }
    }

    sceneLocalCount = static_cast<uint32_t>(localIndices.size());
    sceneInfiniteCount = static_cast<uint32_t>(infiniteIndices.size());

    const uint32_t required = std::max(sceneCount, 1u);
    // Always allocate a fresh table and retire the previous one so in-flight async light_world keeps immutable indices
    retireQueue.retire(std::exchange(sourceIndexMapBuffer, HostBuffer{}));
    sourceIndexMapBuffer =
        createHostBuffer(sizeof(uint32_t) * static_cast<vk::DeviceSize>(required), allocator.allocator, device.vkdevice,
                         device.queueFamilyIndices, "LightSourceMap", nullptr);

    auto* dst = static_cast<uint32_t*>(sourceIndexMapBuffer.mapped);
    for (uint32_t i = 0; i < sceneLocalCount; ++i) {
        dst[i] = localIndices[i];
    }
    for (uint32_t i = 0; i < sceneInfiniteCount; ++i) {
        dst[sceneLocalCount + i] = infiniteIndices[i];
    }

    // Collect compact per-(entity, node, emissive-primitive) expansion batches for light_world.slang
    std::vector<GpuEmissiveLightBatch> batches;
    const ObjectStorage& objects = scene.objectStorage;
    const GeometryStore& geometry = scene.geometryStore;
    uint32_t runningEmissive = 0;
    for (EntityId id = 0; id < objects.size(); ++id) {
        const ModelId modelId = objects.modelIds[id];
        if (modelId == kInvalidModelId || modelId >= assetBuffers.modelAllocations.size()) {
            continue;
        }
        const ModelAllocation& alloc = assetBuffers.modelAllocations[modelId];
        if (alloc.emissiveTriangleCount == 0u) {
            continue;
        }
        for (uint32_t localNode = 0; localNode < alloc.nodes.count; ++localNode) {
            const NodeDraw& node = geometry.nodeDraws[alloc.nodes.first + localNode];
            for (uint32_t p = 0; p < node.primitiveCount; ++p) {
                const uint32_t globalPrim = node.firstPrimitive + p;
                if (globalPrim < alloc.primitives.first || globalPrim >= alloc.primitives.end()) {
                    continue;
                }
                const uint32_t localPrim = globalPrim - alloc.primitives.first;
                if (localPrim >= alloc.emissivePrimRanges.size()) {
                    continue;
                }
                const ElementRange range = alloc.emissivePrimRanges[localPrim];
                if (range.count == 0u) {
                    continue;
                }
                batches.push_back(GpuEmissiveLightBatch{
                    .entityIndex = id,
                    .modelIndex = modelId,
                    .nodeIndex = localNode,
                    .firstEmissiveTri = range.first,
                    .triCount = range.count,
                    .firstWorldLight = runningEmissive,
                });
                runningEmissive += range.count;
            }
        }
    }

    sceneEmissiveCount = runningEmissive;
    emissiveBatchCount = static_cast<uint32_t>(batches.size());
    retireQueue.retire(std::exchange(emissiveBatchesBuffer, HostBuffer{}));
    if (emissiveBatchCount > 0u) {
        emissiveBatchesBuffer = createHostBuffer(
            sizeof(GpuEmissiveLightBatch) * static_cast<vk::DeviceSize>(emissiveBatchCount), allocator.allocator,
            device.vkdevice, device.queueFamilyIndices, "EmissiveLightBatches", nullptr);
        std::memcpy(emissiveBatchesBuffer.mapped, batches.data(),
                    sizeof(GpuEmissiveLightBatch) * static_cast<size_t>(emissiveBatchCount));
    }

    invalidateHistory();
}

glm::vec3 RtxdiDirectLighting::activeSunToLightDir() const noexcept
{
    return -computeSunTravelDirection(settings.fallbackSun.elevationDeg, settings.fallbackSun.azimuthDeg);
}

glm::vec3 RtxdiDirectLighting::activeSunRadiance() const noexcept
{
    if (!fallbackSunActive || settings.fallbackSun.intensity <= 0.0f) {
        return glm::vec3(0.0f);
    }
    return settings.fallbackSun.color * settings.fallbackSun.intensity;
}

void RtxdiDirectLighting::beginFrame(uint32_t frameSlot, uint32_t frameNumber, vk::Extent2D renderExtent,
                                     const Scene& scene, const AssetBuffers& assetBuffers, uint64_t sceneVersion,
                                     glm::vec3 cameraPos, DebugView activeDebugView, bool needWorldLights)
{
    ZoneScopedN("RtxdiDirectLighting::beginFrame");
    const LightStore& lightStore = scene.lightStore;
    presampler.settings = settings.presampling;

    if (settings.mode == DirectLightingMode::Off || renderExtent.width == 0 || renderExtent.height == 0) {
        activeThisFrame = false;
        historyValid = false;
        confidenceWrittenThisFrame = false;
        confidenceHistoryValidThisFrame = false;
        prevMode = DirectLightingMode::Off;

        // Still prepare worldLights & presampling when indirect PT runs with direct lighting disabled
        if (needWorldLights && renderExtent.width > 0 && renderExtent.height > 0) {
            rebuildLightMapIfNeeded(scene, assetBuffers, sceneVersion);
            const uint32_t punctualCount = sceneLocalCount + sceneInfiniteCount;
            fallbackSunActive = settings.fallbackSun.forceEnabled ||
                (settings.fallbackSun.autoWhenNoSceneLights && punctualCount == 0u);
            const uint32_t localCount = sceneLocalCount + sceneEmissiveCount;
            const uint32_t infiniteCount = sceneInfiniteCount + (fallbackSunActive ? 1u : 0u);
            currTotalLightCount = localCount + infiniteCount;
            if (currTotalLightCount > worldLightCapacity) {
                ensureWorldLightCapacity(currTotalLightCount);
            }
            worldLightsActiveThisFrame = (currTotalLightCount > 0u);
            presampler.beginFrame(frameSlot, localCount, currTotalLightCount, cameraPos);
            lastStats = DirectLightingStats{
                .activeMode = DirectLightingMode::Off,
                .sceneLightCount = punctualCount + sceneEmissiveCount,
                .punctualLightCount = punctualCount,
                .emissiveLightCount = sceneEmissiveCount,
                .localLightCount = localCount,
                .infiniteLightCount = infiniteCount,
                .totalLightCount = currTotalLightCount,
                .fallbackSunActive = fallbackSunActive,
                .presampling = presampler.stats(),
            };
        } else {
            worldLightsActiveThisFrame = false;
            currTotalLightCount = 0u;
            presampler.beginFrame(frameSlot, 0u, 0u, cameraPos);
            lastStats = DirectLightingStats{
                .activeMode = DirectLightingMode::Off,
                .sceneLightCount = lightStore.uploadedCount(),
                .punctualLightCount = lightStore.uploadedCount(),
                .presampling = presampler.stats(),
            };
        }
#ifdef TRACY_ENABLE
        TracyPlot("Lights/PunctualCount", static_cast<int64_t>(lastStats.punctualLightCount));
        TracyPlot("Lights/EmissiveTriangleCount", static_cast<int64_t>(lastStats.emissiveLightCount));
#endif
        return;
    }

    activeThisFrame = true;
    worldLightsActiveThisFrame = true;
    if (renderExtent != extent) {
        recreate(renderExtent);
    }

    // Lazily toggle NRD / confidence targets without stalling in-flight frames
    if (settings.outputMode == DirectOutputMode::DemodulatedNrd) {
        ensureNrdTargets();
        if (settings.enableConfidenceOutputs) {
            ensureConfidenceTargets();
        } else if (temporalSamplePos.image != nullptr) {
            retireConfidenceTargets();
        }
    } else if (diffuseHitDist.image != nullptr || temporalSamplePos.image != nullptr) {
        retireNrdTargets();
        retireConfidenceTargets();
    }

    rebuildLightMapIfNeeded(scene, assetBuffers, sceneVersion);

    const uint32_t punctualCount = sceneLocalCount + sceneInfiniteCount;
    fallbackSunActive =
        settings.fallbackSun.forceEnabled || (settings.fallbackSun.autoWhenNoSceneLights && punctualCount == 0u);
    const uint32_t localCount = sceneLocalCount + sceneEmissiveCount;
    const uint32_t infiniteCount = sceneInfiniteCount + (fallbackSunActive ? 1u : 0u);
    currTotalLightCount = localCount + infiniteCount;
    if (currTotalLightCount > worldLightCapacity) {
        ensureWorldLightCapacity(currTotalLightCount);
    }

    presampler.beginFrame(frameSlot, localCount, currTotalLightCount, cameraPos);
    if (fallbackSunActive != prevFallbackSunActive || settings.mode != prevMode ||
        presampler.effectiveMode() != prevPresampleMode) {
        invalidateHistory();
        prevFallbackSunActive = fallbackSunActive;
        prevMode = settings.mode;
        prevPresampleMode = presampler.effectiveMode();
    }

    if (usesReservoirs(settings.mode)) {
        ensureReservoirResources(extent);
    }

    // Only overwrite GBuffer::resolvedColor for Lit / RtDirect / RtRayHeatmap so other G-buffer debug views stay intact
    writeResolvedColorThisFrame = (activeDebugView == DebugView::Lit || activeDebugView == DebugView::RtDirect ||
                                   activeDebugView == DebugView::RtRayHeatmap);
    writeRayCountThisFrame = (activeDebugView == DebugView::RtRayHeatmap);

    RtxdiGpuConstants gpu{};
    if (rtxdiContext) {
        rtxdiContext->SetFrameIndex(frameNumber);
        rtxdiContext->SetResamplingMode(toRtxdiResamplingMode(settings.mode));

        RTXDI_DIInitialSamplingParameters initParams = rtxdiContext->GetInitialSamplingParameters();
        // Keep numLocalLightSamples >= 1 so RTXDI_ComputeInitialSamplingMisData never divides by 0 when only sun exists
        initParams.numLocalLightSamples = std::clamp(settings.initialLocalSamples, 1u, 32u);
        initParams.numInfiniteLightSamples = std::clamp(settings.initialInfiniteSamples, 1u, 16u);
        initParams.numEnvironmentSamples = 0u;
        initParams.numBrdfSamples = 0u;
        initParams.localLightSamplingMode = presampler.rtxdiLocalSamplingMode();
        initParams.enableInitialVisibility = settings.enableInitialVisibility ? 1u : 0u;
        rtxdiContext->SetInitialSamplingParameters(initParams);

        RTXDI_DITemporalResamplingParameters tempParams = rtxdiContext->GetTemporalResamplingParameters();
        tempParams.maxHistoryLength = std::clamp(settings.maxHistoryLength, 1u, 64u);
        // Temporal bias correction supports Off, Basic, Raytraced only (Pairwise is spatial-only per M3 spec §4)
        tempParams.biasCorrectionMode = (settings.biasCorrection == DirectBiasCorrection::Pairwise)
            ? ReSTIRDI_TemporalBiasCorrectionMode::Basic
            : static_cast<ReSTIRDI_TemporalBiasCorrectionMode>(settings.biasCorrection);
        tempParams.depthThreshold = settings.depthThreshold;
        tempParams.normalThreshold = settings.normalThreshold;
        tempParams.enableVisibilityShortcut = settings.enableVisibilityShortcut ? 1u : 0u;
        tempParams.enablePermutationSampling = settings.enablePermutationSampling ? 1u : 0u;
        tempParams.enableFallbackSampling = 1u;
        rtxdiContext->SetTemporalResamplingParameters(tempParams);

        RTXDI_BoilingFilterParameters boilParams = rtxdiContext->GetBoilingFilterParameters();
        boilParams.enableBoilingFilter = settings.enableBoilingFilter ? 1u : 0u;
        boilParams.boilingFilterStrength = std::clamp(settings.boilingFilterStrength, 0.01f, 1.0f);
        rtxdiContext->SetBoilingFilterParameters(boilParams);

        const bool hasTemporal = usesTemporalResampling(settings.mode);
        RTXDI_DISpatialResamplingParameters spatParams = rtxdiContext->GetSpatialResamplingParameters();
        spatParams.numSamples = std::clamp(settings.spatialSamples, 1u, 16u);
        spatParams.numDisocclusionBoostSamples = std::clamp(settings.disocclusionBoostSamples, 0u, 16u);
        spatParams.samplingRadius = std::clamp(settings.spatialRadius, 2.0f, 64.0f);
        spatParams.biasCorrectionMode = static_cast<ReSTIRDI_SpatialBiasCorrectionMode>(settings.biasCorrection);
        spatParams.depthThreshold = settings.depthThreshold;
        spatParams.normalThreshold = settings.normalThreshold;
        // Disocclusion boost and naive-sample discounting assume temporal history (M > 2); disable in spatial-only mode
        spatParams.targetHistoryLength = hasTemporal ? 4u : 0u;
        spatParams.enableMaterialSimilarityTest = settings.enableMaterialSimilarity ? 1u : 0u;
        spatParams.discountNaiveSamples = (hasTemporal && settings.discountNaiveSamples) ? 1u : 0u;
        spatParams.neighborOffsetSamplingMode = ReSTIRDI_SpatialSamplingMode::StratifiedLowDiscrepancy;
        rtxdiContext->SetSpatialResamplingParameters(spatParams);

        RTXDI_ShadingParameters shadeParams = rtxdiContext->GetShadingParameters();
        shadeParams.enableFinalVisibility = settings.enableFinalVisibility ? 1u : 0u;
        shadeParams.reuseFinalVisibility = settings.reuseFinalVisibility ? 1u : 0u;
        shadeParams.finalVisibilityMaxAge = 4u;
        shadeParams.finalVisibilityMaxDistance = 16.0f;
        rtxdiContext->SetShadingParameters(shadeParams);

        gpu.runtimeParams = rtxdiContext->GetRuntimeParams();
        gpu.reservoirBufferParams = rtxdiContext->GetReservoirBufferParameters();
        gpu.bufferIndices = rtxdiContext->GetBufferIndices();
        gpu.initialSamplingParams = rtxdiContext->GetInitialSamplingParameters();
        gpu.temporalResamplingParams = rtxdiContext->GetTemporalResamplingParameters();
        gpu.boilingFilterParams = rtxdiContext->GetBoilingFilterParameters();
        gpu.spatialResamplingParams = rtxdiContext->GetSpatialResamplingParameters();
        gpu.shadingParams = rtxdiContext->GetShadingParameters();
    } else {
        // StreamingRis / Reference path needs runtime/initial/shading params without allocating reservoir pools
        gpu.runtimeParams.neighborOffsetMask = neighborOffsetCount - 1u;
        gpu.runtimeParams.activeCheckerboardField = 0u;
        gpu.runtimeParams.frameIndex = frameNumber;

        gpu.initialSamplingParams = rtxdi::GetDefaultReSTIRDIInitialSamplingParams();
        gpu.initialSamplingParams.numLocalLightSamples = std::clamp(settings.initialLocalSamples, 1u, 32u);
        gpu.initialSamplingParams.numInfiniteLightSamples = std::clamp(settings.initialInfiniteSamples, 1u, 16u);
        gpu.initialSamplingParams.numEnvironmentSamples = 0u;
        gpu.initialSamplingParams.numBrdfSamples = 0u;
        gpu.initialSamplingParams.localLightSamplingMode = presampler.rtxdiLocalSamplingMode();
        gpu.initialSamplingParams.enableInitialVisibility = 0u;

        gpu.shadingParams = rtxdi::GetDefaultReSTIRDIShadingParams();
        gpu.shadingParams.enableFinalVisibility = settings.enableFinalVisibility ? 1u : 0u;
        gpu.shadingParams.reuseFinalVisibility = 0u;
    }

    gpu.lightBufferParams.localLightBufferRegion = RTXDI_LightBufferRegion{
        .firstLightIndex = 0u,
        .numLights = localCount,
        .pad1 = 0u,
        .pad2 = 0u,
    };
    gpu.lightBufferParams.infiniteLightBufferRegion = RTXDI_LightBufferRegion{
        .firstLightIndex = localCount,
        .numLights = infiniteCount,
        .pad1 = 0u,
        .pad2 = 0u,
    };
    gpu.lightBufferParams.environmentLightParams = RTXDI_EnvironmentLightBufferParameters{
        .lightPresent = 0u,
        .lightIndex = RTXDI_INVALID_LIGHT_INDEX,
        .pad1 = 0u,
        .pad2 = 0u,
    };

    gpu.localLightRisSegment = presampler.localRisSegment();
    gpu.envLightRisSegment = RTXDI_RISBufferSegmentParameters{};

    const uint32_t currIdx = frameNumber & 1u;
    const uint32_t prevIdx = currIdx ^ 1u;
    gpu.worldLightsCurr = worldLightAddresses[currIdx];
    gpu.worldLightsPrev = worldLightAddresses[prevIdx];
    gpu.reservoirBuffer = reservoirAddress;
    gpu.neighborOffsetsBuffer = neighborOffsetsBuffer.address;
    gpu.risBuffer = presampler.risBufferAddress();
    gpu.regirParams = presampler.regirParamsAddress(frameSlot);

    gpu.currTotalLightCount = currTotalLightCount;
    gpu.prevTotalLightCount = historyValid ? prevTotalLightCount : 0u;
    gpu.reservoirCapacity = reservoirCapacity;
    gpu.neighborOffsetCapacity = neighborOffsetCount;

    gpu.directRadianceStorage = directRadiance.storageHeapIndex;
    gpu.diffuseHitDistStorage = diffuseHitDist.storageHeapIndex;
    gpu.specularHitDistStorage = specularHitDist.storageHeapIndex;
    gpu.rayCountStorage = rayCount.storageHeapIndex;
    gpu.temporalSamplePosStorage = temporalSamplePos.storageHeapIndex;
    gpu.luminanceStorage = luminance[currIdx].storageHeapIndex;

    gpu.outputMode =
        (settings.outputMode == DirectOutputMode::DemodulatedNrd) ? kRtxdiOutputDemodulatedNrd : kRtxdiOutputCombined;

    // Confidence gradients require temporalSamplePos written by rtxdiTemporalMain
    confidenceWrittenThisFrame = (settings.outputMode == DirectOutputMode::DemodulatedNrd) &&
        settings.enableConfidenceOutputs && usesTemporalResampling(settings.mode) &&
        (temporalSamplePos.storageHeapIndex != kNoneIndex) && (luminance[currIdx].storageHeapIndex != kNoneIndex);
    // Snapshot prior-frame validity before recordDirectLighting flips historyValid = true for the next frame
    confidenceHistoryValidThisFrame = confidenceWrittenThisFrame && historyValid && luminanceInitialized[prevIdx];

    uint32_t flags = 0u;
    if (historyValid) {
        flags |= kRtxdiFlagHistoryValid;
    }
    if (writeResolvedColorThisFrame) {
        flags |= kRtxdiFlagWriteResolvedColor;
    }
    if (confidenceWrittenThisFrame) {
        flags |= kRtxdiFlagWriteConfidence;
    }
    if (writeRayCountThisFrame) {
        flags |= kRtxdiFlagWriteRayCount;
    }
    gpu.flags = flags;
    gpu.previewExposure = std::max(settings.previewExposure, 0.001f);
    gpu.demodExposure = std::max(settings.demodExposure, 1e-4f);
    gpu.risBufferCapacity = presampler.risBufferCapacity();
    gpu.pad1 = 0u;

    std::memcpy(constantsBuffers[frameSlot].mapped, &gpu, sizeof(RtxdiGpuConstants));

    lastStats = DirectLightingStats{
        .activeMode = settings.mode,
        .sceneLightCount = punctualCount + sceneEmissiveCount,
        .punctualLightCount = punctualCount,
        .emissiveLightCount = sceneEmissiveCount,
        .localLightCount = localCount,
        .infiniteLightCount = infiniteCount,
        .totalLightCount = currTotalLightCount,
        .fallbackSunActive = fallbackSunActive,
        .historyValid = historyValid,
        .reservoirBytes = reservoirBytes,
        .presampling = presampler.stats(),
    };

#ifdef TRACY_ENABLE
    TracyPlot("Lights/PunctualCount", static_cast<int64_t>(punctualCount));
    TracyPlot("Lights/EmissiveTriangleCount", static_cast<int64_t>(sceneEmissiveCount));
    TracyPlot("Lighting/TotalLights", static_cast<int64_t>(currTotalLightCount));
    TracyPlot("Lighting/LocalLights", static_cast<int64_t>(localCount));
    TracyPlot("Lighting/InfiniteLights", static_cast<int64_t>(infiniteCount));
#endif
}

void RtxdiDirectLighting::recordLightWorld(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot, uint32_t frameNumber,
                                           vk::DeviceAddress frameRootAddress, bool onAsyncQueue,
                                           [[maybe_unused]] VkTracyContext* tracyCtx) const
{
    if (!worldLightsActiveThisFrame || currTotalLightCount == 0u || *lightWorldShader == nullptr) {
        return;
    }

    const uint32_t currIdx = frameNumber & 1u;
    {
        ZoneScopedN("LightWorld");
#ifdef TRACY_ENABLE
        const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
        TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
        TracyVkNamedZone(gpuCtx, gpuZoneLightWorld, *cmd, "GPU_LightWorld", gpuTrace);
#endif

        const LightWorldPushData push{
            .frameRoot = frameRootAddress,
            .sourceIndexMap = sourceIndexMapBuffer.address,
            .emissiveBatches = (emissiveBatchCount > 0u) ? emissiveBatchesBuffer.address : 0u,
            .outWorldLights = worldLightAddresses[currIdx],
            .punctualLocalCount = sceneLocalCount,
            .emissiveTriCount = sceneEmissiveCount,
            .punctualInfiniteCount = sceneInfiniteCount,
            .emissiveBatchCount = emissiveBatchCount,
            .totalLightCount = currTotalLightCount,
            .hasFallbackSun = fallbackSunActive ? 1u : 0u,
            .pad0 = 0u,
            .pad1 = 0u,
            .sunDirection =
                computeSunTravelDirection(settings.fallbackSun.elevationDeg, settings.fallbackSun.azimuthDeg),
            .sunIntensity = settings.fallbackSun.intensity,
            .sunColor = settings.fallbackSun.color,
            .sunAngularRadius = glm::radians(std::max(settings.fallbackSun.angularRadiusDeg, 0.0f)),
        };

        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *lightWorldShader);
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
        cmd.dispatch(divCeil(currTotalLightCount, 64u), 1u, 1u);
    }

    // Chain light_pdf_mips -> rtxdi_presample on the same async compute queue before rtTimelineSemaphore signal
    if (presampler.isActiveThisFrame()) {
        presampler.recordPresample(cmd, frameSlot, frameNumber, worldLightAddresses[currIdx], onAsyncQueue, tracyCtx);
    } else if (!onAsyncQueue) {
        // Serial graphics fallback needs an explicit compute->compute barrier before RTXDI reads worldLights
        const vk::MemoryBarrier2 barrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &barrier});
    }
}

void RtxdiDirectLighting::recordDirectLighting(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot,
                                               uint32_t frameNumber, vk::DeviceAddress frameRootAddress,
                                               vk::Image resolvedColorImage, [[maybe_unused]] VkTracyContext* tracyCtx)
{
    if (!activeThisFrame || !isValid()) {
        return;
    }

    ZoneScopedN("RtxdiDirect");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneRtxdiDirect, *cmd, "GPU_RtxdiDirect", gpuTrace);
#endif

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
    const uint32_t currIdx = frameNumber & 1u;

    // Collect every storage image touched this frame for one batched pre/post barrier
    std::array<vk::Image, 7> writeImages{};
    uint32_t writeCount = 0u;
    writeImages[writeCount++] = *directRadiance.image;
    if (writeRayCountThisFrame) {
        writeImages[writeCount++] = *rayCount.image;
    }
    if (writeResolvedColorThisFrame && resolvedColorImage != vk::Image{}) {
        writeImages[writeCount++] = resolvedColorImage;
    }
    if (settings.outputMode == DirectOutputMode::DemodulatedNrd && diffuseHitDist.image != nullptr) {
        writeImages[writeCount++] = *diffuseHitDist.image;
        writeImages[writeCount++] = *specularHitDist.image;
        if (confidenceWrittenThisFrame && temporalSamplePos.image != nullptr && luminance[currIdx].image != nullptr) {
            writeImages[writeCount++] = *temporalSamplePos.image;
            writeImages[writeCount++] = *luminance[currIdx].image;
        }
    }

    std::array<vk::ImageMemoryBarrier2, 7> preBarriers{};
    for (uint32_t i = 0; i < writeCount; ++i) {
        preBarriers[i] = vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite | vk::AccessFlagBits2::eShaderStorageRead,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = writeImages[i],
            .subresourceRange = colorRange,
        };
    }
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .imageMemoryBarrierCount = writeCount,
        .pImageMemoryBarriers = preBarriers.data(),
    });

    // Clear reservoir buffer on first use or history invalidation using VK_KHR_device_address_commands
    if (reservoirNeedsClear && reservoirAddress != 0 && reservoirBytes > 0) {
        cmd.fillMemoryKHR(vk::DeviceAddressRangeKHR{.address = reservoirAddress, .size = reservoirBytes},
                          vk::AddressCommandFlagBitsKHR::eStorageBufferUsage, 0u);
        const vk::MemoryBarrier2 clearBarrier{
            .srcStageMask = vk::PipelineStageFlagBits2::eClear,
            .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &clearBarrier});
        reservoirNeedsClear = false;
    }

    // Bind descriptor heaps explicitly (Post-RT runs in a separate primary CB when Async Compute is ON)
    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);

    const RtxdiDirectPushData push{
        .frameRoot = frameRootAddress,
        .rtxdiConstants = constantsBuffers[frameSlot].address,
    };
    const uint32_t gx8 = divCeil(extent.width, 8u);
    const uint32_t gy8 = divCeil(extent.height, 8u);
    const uint32_t gx16 = divCeil(extent.width, 16u);
    const uint32_t gy16 = divCeil(extent.height, 16u);

    const auto dispatchPass = [&](const vk::raii::ShaderEXT& shader, uint32_t gx, uint32_t gy)
    {
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *shader);
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
        cmd.dispatch(gx, gy, 1u);
    };

    switch (settings.mode) {
    case DirectLightingMode::StreamingRis:
        dispatchPass(streamingRisShader, gx8, gy8);
        break;
    case DirectLightingMode::Reference:
        dispatchPass(referenceShader, gx8, gy8);
        break;
    case DirectLightingMode::RestirDiTemporal:
        dispatchPass(initialSampleShader, gx8, gy8);
        recordComputeToComputeBarrier(cmd);
        dispatchPass(temporalShader, gx16, gy16);
        recordComputeToComputeBarrier(cmd);
        dispatchPass(shadeShader, gx8, gy8);
        break;
    case DirectLightingMode::RestirDiSpatial:
        dispatchPass(initialSampleShader, gx8, gy8);
        recordComputeToComputeBarrier(cmd);
        dispatchPass(spatialShader, gx8, gy8);
        recordComputeToComputeBarrier(cmd);
        dispatchPass(shadeShader, gx8, gy8);
        break;
    case DirectLightingMode::RestirDiTemporalSpatial:
        dispatchPass(initialSampleShader, gx8, gy8);
        recordComputeToComputeBarrier(cmd);
        dispatchPass(temporalShader, gx16, gy16);
        recordComputeToComputeBarrier(cmd);
        dispatchPass(spatialShader, gx8, gy8);
        recordComputeToComputeBarrier(cmd);
        dispatchPass(shadeShader, gx8, gy8);
        break;
    case DirectLightingMode::Off:
    case DirectLightingMode::Count:
        break;
    }

    std::array<vk::ImageMemoryBarrier2, 7> postBarriers{};
    for (uint32_t i = 0; i < writeCount; ++i) {
        postBarriers[i] = vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = writeImages[i],
            .subresourceRange = colorRange,
        };
    }
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .imageMemoryBarrierCount = writeCount,
        .pImageMemoryBarriers = postBarriers.data(),
    });

    if (confidenceWrittenThisFrame) {
        luminanceInitialized[currIdx] = true;
    }
    prevTotalLightCount = currTotalLightCount;
    historyValid = true;
}
