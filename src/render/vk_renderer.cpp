#include "vk_renderer.hpp"
#include "../Constants.h"
#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"
#include "../util/vk_utils.hpp"
#include "push_data.hpp"
#if ENGINE_ENABLE_IMGUI
    #include "imgui.h"
    #include "imgui_impl_vulkan.h"
#endif

#include <array>
#include <bit>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <string_view>

namespace
{
    struct AccumulatePushData
    {
        uint32_t noisyColorSampled = kNoneIndex;
        uint32_t accumStorage = kNoneIndex;
        uint32_t outputStorage = kNoneIndex;
        uint32_t sampleIndex = 0;
        uint32_t width = 0;
        uint32_t height = 0;
    };
    static_assert(sizeof(AccumulatePushData) == 24);

    [[nodiscard]] uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }

    [[nodiscard]] NrdVariant toNrdVariant(DenoiserMode mode) noexcept
    {
        switch (mode) {
        case DenoiserMode::NrdReblur:
            return NrdVariant::Reblur;
        case DenoiserMode::NrdRelax:
            return NrdVariant::Relax;
        case DenoiserMode::NrdReference:
            return NrdVariant::Reference;
        default:
            return NrdVariant::Reblur;
        }
    }

    void hashCombine(uint64_t& seed, uint64_t value) noexcept
    {
        seed ^= value + 0x9e3779b97f4a7c15ull + (seed << 6u) + (seed >> 2u);
    }
} // namespace

Renderer::Renderer(Device& device, SwapChain& swapChain, const VkAllocator& allocator, FrameSync& frameSync,
                   const Scene& scene, const AssetBuffers& assetBuffers, FrameData& frameData,
                   DescriptorManager& descriptorManager, ShaderObjects& shaderObjects, Camera& camera,
                   VkTracyContext* tracyContext, VkTracyContext* tracyComputeContext, bool imguiEnabled) :
    device(device), swapChain(swapChain), allocator(allocator), frameSync(frameSync), scene(scene),
    assetBuffers(assetBuffers), frameData(frameData), descriptorManager(descriptorManager),
    shaderObjects(shaderObjects), camera(camera), dgc(device, allocator, descriptorManager, shaderObjects),
    hizPyramid(device, allocator, descriptorManager), gpuCulling(device, allocator, descriptorManager),
    gbuffer(device, allocator, descriptorManager), ptlas(device, allocator),
    rtxdi(device, allocator, descriptorManager), indirectPt(device, allocator, descriptorManager),
    nrc(device, allocator, descriptorManager), dlssRR(device, allocator, descriptorManager),
    nrd(device, allocator, descriptorManager), postProcessor(device, allocator, descriptorManager),
    tracyContext(tracyContext), tracyComputeContext(tracyComputeContext), imguiEnabled(imguiEnabled)
{
    dgc.init();
    hizPyramid.init(shaderObjects);
    gpuCulling.init(shaderObjects);
    gbuffer.init(shaderObjects);
    ptlas.init(shaderObjects);
    rtxdi.init(shaderObjects);
    indirectPt.init(shaderObjects);
    const bool nrcOk = nrc.init(shaderObjects);
    nrc.settings.mode = nrcOk ? RadianceCacheMode::Nrc : RadianceCacheMode::Off;
    nrd.init(shaderObjects);
    postProcessor.init(shaderObjects, frameSync.commandBuffers[0]);
    rtDebugShader = shaderObjects.createComputeShader("rt_debug.spv", "rtDebugMain", "RtDebug");
    accumulateShader = shaderObjects.createComputeShader("accumulate.spv", "accumulateMain", "Accumulate");

    if (const char* envTonemap = std::getenv("ENGINE_TONEMAP"); envTonemap != nullptr && *envTonemap != '\0') {
        const std::string_view tm(envTonemap);
        if (tm == "agx") {
            postProcessor.settings.tonemap = TonemapOperator::AgX;
        } else if (tm == "aces") {
            postProcessor.settings.tonemap = TonemapOperator::Aces;
        } else if (tm == "none" || tm == "linear") {
            postProcessor.settings.tonemap = TonemapOperator::None;
        }
        logInfo(std::format("Initial tonemapper from ENGINE_TONEMAP='{}': {}", tm,
                            tonemapOperatorName(postProcessor.settings.tonemap)),
                "Renderer");
    }
    if (const char* envAutoExp = std::getenv("ENGINE_AUTO_EXPOSURE"); envAutoExp != nullptr && *envAutoExp != '\0') {
        const std::string_view ae(envAutoExp);
        if (ae == "0" || ae == "false" || ae == "off") {
            postProcessor.settings.autoExposure = false;
        } else if (ae == "1" || ae == "true" || ae == "on") {
            postProcessor.settings.autoExposure = true;
        }
    }
    if (const char* envManualEv = std::getenv("ENGINE_MANUAL_EV"); envManualEv != nullptr && *envManualEv != '\0') {
        postProcessor.settings.manualEv = std::strtof(envManualEv, nullptr);
    }

    const bool dlssOk = dlssRR.init();
    denoiseSettings.mode = dlssOk ? DenoiserMode::DlssRR : DenoiserMode::OffNoAA;

    if (const char* envDenoiser = std::getenv("ENGINE_DENOISER"); envDenoiser != nullptr && *envDenoiser != '\0') {
        const std::string_view v(envDenoiser);
        if (v == "dlss" || v == "dlss_rr" || v == "dlssrr") {
            denoiseSettings.mode = dlssOk ? DenoiserMode::DlssRR : DenoiserMode::OffNoAA;
        } else if (v == "reblur" || v == "nrd_reblur" || v == "nrd") {
            denoiseSettings.mode = DenoiserMode::NrdReblur;
        } else if (v == "relax" || v == "nrd_relax") {
            denoiseSettings.mode = DenoiserMode::NrdRelax;
        } else if (v == "nrd_ref" || v == "nrd_reference") {
            denoiseSettings.mode = DenoiserMode::NrdReference;
        } else if (v == "off" || v == "noaa" || v == "no_aa" || v == "0") {
            denoiseSettings.mode = DenoiserMode::OffNoAA;
        } else if (v == "accum" || v == "accumulation") {
            denoiseSettings.mode = DenoiserMode::OffAccumulation;
        }
        logInfo(
            std::format("Initial denoiser from ENGINE_DENOISER='{}': {}", v, denoiserModeName(denoiseSettings.mode)),
            "Renderer");
    }

    if (const char* envQuality = std::getenv("ENGINE_DLSS_QUALITY"); envQuality != nullptr && *envQuality != '\0') {
        const std::string_view q(envQuality);
        if (q == "dlaa") {
            denoiseSettings.dlssQuality = DlssQuality::Dlaa;
        } else if (q == "quality") {
            denoiseSettings.dlssQuality = DlssQuality::Quality;
        } else if (q == "balanced") {
            denoiseSettings.dlssQuality = DlssQuality::Balanced;
        } else if (q == "performance" || q == "perf") {
            denoiseSettings.dlssQuality = DlssQuality::Performance;
        } else if (q == "ultra_performance" || q == "ultraperf") {
            denoiseSettings.dlssQuality = DlssQuality::UltraPerformance;
        }
        logInfo(std::format("Initial DLSS quality from ENGINE_DLSS_QUALITY='{}': {}", q,
                            dlssQualityName(denoiseSettings.dlssQuality)),
                "Renderer");
    }

    if (const char* envDirect = std::getenv("ENGINE_DIRECT_MODE"); envDirect != nullptr && *envDirect != '\0') {
        const std::string_view v(envDirect);
        if (v == "off" || v == "0") {
            rtxdi.settings.mode = DirectLightingMode::Off;
        } else if (v == "ris" || v == "streaming_ris") {
            rtxdi.settings.mode = DirectLightingMode::StreamingRis;
        } else if (v == "temporal") {
            rtxdi.settings.mode = DirectLightingMode::RestirDiTemporal;
        } else if (v == "spatial") {
            rtxdi.settings.mode = DirectLightingMode::RestirDiSpatial;
        } else if (v == "temporal_spatial" || v == "both") {
            rtxdi.settings.mode = DirectLightingMode::RestirDiTemporalSpatial;
        } else if (v == "reference" || v == "ref") {
            rtxdi.settings.mode = DirectLightingMode::Reference;
        }
        logInfo(std::format("Initial direct lighting mode from ENGINE_DIRECT_MODE='{}': {}", v,
                            directLightingModeName(rtxdi.settings.mode)),
                "Renderer");
    }

    if (const char* envIndirect = std::getenv("ENGINE_INDIRECT_MODE"); envIndirect != nullptr && *envIndirect != '\0') {
        const std::string_view v(envIndirect);
        if (v == "off" || v == "0") {
            indirectPt.settings.mode = IndirectLightingMode::Off;
        } else if (v == "raw" || v == "1bounce" || v == "pt" || v == "1") {
            indirectPt.settings.mode = IndirectLightingMode::RawOneBouncePt;
        }
        logInfo(std::format("Initial indirect lighting mode from ENGINE_INDIRECT_MODE='{}': {}", v,
                            indirectLightingModeName(indirectPt.settings.mode)),
                "Renderer");
    }
    if (const char* envBounces = std::getenv("ENGINE_MAX_BOUNCES"); envBounces != nullptr && *envBounces != '\0') {
        indirectPt.settings.maxBounces =
            std::clamp(static_cast<uint32_t>(std::strtoul(envBounces, nullptr, 10)), 1u, 8u);
    }

    if (const char* envCache = std::getenv("ENGINE_RADIANCE_CACHE"); envCache != nullptr && *envCache != '\0') {
        const std::string_view v(envCache);
        if (v == "off" || v == "0" || v == "none") {
            nrc.settings.mode = RadianceCacheMode::Off;
        } else if (v == "nrc" || v == "1" || v == "on") {
            nrc.settings.mode = nrc.isAvailable() ? RadianceCacheMode::Nrc : RadianceCacheMode::Off;
        }
        logInfo(std::format("Initial radiance cache from ENGINE_RADIANCE_CACHE='{}': {}", v,
                            radianceCacheModeName(nrc.settings.mode)),
                "Renderer");
    }

    if (const char* envAsync = std::getenv("ENGINE_ASYNC_COMPUTE"); envAsync != nullptr && *envAsync != '\0') {
        const std::string_view value(envAsync);
        if (value == "0" || value == "false" || value == "off") {
            asyncSettings.enabled = false;
        } else if (value == "1" || value == "true" || value == "on") {
            asyncSettings.enabled = true;
        }
    }
    logInfo(std::format("Async compute for RT/lights: {} (dedicatedComputeQueue={} family={}, occupancyPriority={})",
                        asyncSettings.enabled ? "ON" : "OFF", device.hasDedicatedComputeQueue(), device.computeIndex,
                        device.capabilities.hasComputeOccupancyPriority),
            "Renderer");

    // ENGINE_DEBUG_VIEW=<name> selects an initial debug view for captures and automated runs
    if (const char* envView = std::getenv("ENGINE_DEBUG_VIEW"); envView != nullptr && *envView != '\0') {
        if (const std::optional<DebugView> parsed = findDebugViewByName(envView)) {
            const uint32_t features = availableDebugFeatures();
            if (isDebugViewAvailable(*parsed, features)) {
                debugView.select(*parsed);
                if (const char* envParam = std::getenv("ENGINE_DEBUG_PARAM");
                    envParam != nullptr && *envParam != '\0') {
                    debugView.param = static_cast<uint32_t>(std::strtoul(envParam, nullptr, 10));
                    debugView.sanitize(features);
                }
                logInfo(std::format("Initial debug view: {} (param={})", debugViewSpec(*parsed).name, debugView.param),
                        "Renderer");
            } else {
                logError(std::format("ENGINE_DEBUG_VIEW='{}' unavailable ({})", envView,
                                     debugViewUnavailableReason(*parsed, features)),
                         "Renderer");
            }
        } else {
            logError(std::format("ENGINE_DEBUG_VIEW='{}' is unknown", envView), "Renderer");
        }
    }
}

uint32_t Renderer::availableDebugFeatures() const noexcept
{
    uint32_t features = DebugViewFeature::GeometryRaster | DebugViewFeature::Culling | DebugViewFeature::Material |
        DebugViewFeature::Dlss;
    if (*rtDebugShader != nullptr && device.capabilities.partitionedAccelerationStructure.maxPartitionCount > 0u) {
        features |= DebugViewFeature::RayTracing;
    }
    if (nrc.isAvailable() && nrc.settings.mode == RadianceCacheMode::Nrc) {
        features |= DebugViewFeature::Nrc;
    }
    return features;
}

Renderer::~Renderer()
{
    destroyAccumResources();
    nrc.shutdown();
    nrd.release();
    dlssRR.releaseFeature();
    indirectPt.release();
    destroyAttachment(visBuffer);
    destroyAttachment(depthAttachment);
}

void Renderer::setTracyContext(VkTracyContext* tracyContextIn) { tracyContext = tracyContextIn; }

void Renderer::setTracyComputeContext(VkTracyContext* tracyComputeContextIn)
{
    tracyComputeContext = tracyComputeContextIn;
}

AsyncComputeStatus Renderer::asyncComputeStatus() const noexcept
{
    return AsyncComputeStatus{
        .dedicatedQueueAvailable = device.hasDedicatedComputeQueue(),
        .computeQueueFamily = device.computeIndex,
        .occupancyPrioritySupported = device.capabilities.hasComputeOccupancyPriority,
        .activeThisFrame = asyncActiveThisFrame,
        .timelineValue = frameSync.rtTimelineValue,
    };
}

DenoiserStatus Renderer::denoiserStatus() const noexcept
{
    return DenoiserStatus{
        .activeMode = activeDenoiserMode,
        .dlssAvailable = dlssRR.isAvailable(),
        .renderExtent = renderExtent,
        .displayExtent = swapChain.swapChainExtent,
        .jitterPhaseCount = camera.jitterPhaseCount(),
        .jitterActive = jitterActiveThisFrame,
        .accumulationSamples = accumSampleCount,
        .nrdAllocated = nrd.isReady(),
    };
}

bool Renderer::hasStencilComponent(vk::Format format) noexcept
{
    return format == vk::Format::eD32SfloatS8Uint || format == vk::Format::eD24UnormS8Uint ||
        format == vk::Format::eD16UnormS8Uint;
}

vk::Format Renderer::findDepthFormat() const
{
    // reverse-Z D32_SFLOAT depth precision (sampled by Hi-Z build, visibility resolve, and DLSS-RR HW depth)
    constexpr std::array kCandidates = {vk::Format::eD32Sfloat};
    return findSupportedFormat(device.physicalDevice, kCandidates, vk::ImageTiling::eOptimal,
                               vk::FormatFeatureFlagBits::eDepthStencilAttachment |
                                   vk::FormatFeatureFlagBits::eSampledImage);
}

uint64_t Renderer::computeLightingStateHash() const noexcept
{
    uint64_t h = 0xcbf29ce484222325ull;
    const DirectLightingSettings& s = rtxdi.settings;
    hashCombine(h, frameData.sceneVersion());
    hashCombine(h, static_cast<uint64_t>(s.mode));
    hashCombine(h, static_cast<uint64_t>(s.biasCorrection));
    hashCombine(h, static_cast<uint64_t>(s.initialLocalSamples));
    hashCombine(h, static_cast<uint64_t>(s.initialInfiniteSamples));
    hashCombine(h, static_cast<uint64_t>(s.enableInitialVisibility));
    hashCombine(h, static_cast<uint64_t>(s.enableFinalVisibility));
    hashCombine(h, static_cast<uint64_t>(s.fallbackSun.autoWhenNoSceneLights));
    hashCombine(h, static_cast<uint64_t>(s.fallbackSun.forceEnabled));
    hashCombine(h, std::bit_cast<uint32_t>(s.fallbackSun.elevationDeg));
    hashCombine(h, std::bit_cast<uint32_t>(s.fallbackSun.azimuthDeg));
    hashCombine(h, std::bit_cast<uint32_t>(s.fallbackSun.intensity));
    hashCombine(h, std::bit_cast<uint32_t>(s.fallbackSun.angularRadiusDeg));
    hashCombine(h, std::bit_cast<uint32_t>(s.fallbackSun.color.r));
    hashCombine(h, std::bit_cast<uint32_t>(s.fallbackSun.color.g));
    hashCombine(h, std::bit_cast<uint32_t>(s.fallbackSun.color.b));
    const IndirectLightingSettings& ind = indirectPt.settings;
    hashCombine(h, static_cast<uint64_t>(ind.mode));
    hashCombine(h, static_cast<uint64_t>(ind.maxBounces));
    hashCombine(h, static_cast<uint64_t>(ind.rrStartBounce));
    hashCombine(h, static_cast<uint64_t>(ind.enableFireflyClamp));
    hashCombine(h, std::bit_cast<uint32_t>(ind.maxBounceRadiance));
    hashCombine(h, static_cast<uint64_t>(ind.sky.enabled));
    hashCombine(h, std::bit_cast<uint32_t>(ind.sky.intensity));
    hashCombine(h, std::bit_cast<uint32_t>(ind.sky.zenithColor.r));
    hashCombine(h, std::bit_cast<uint32_t>(ind.sky.zenithColor.g));
    hashCombine(h, std::bit_cast<uint32_t>(ind.sky.zenithColor.b));
    hashCombine(h, std::bit_cast<uint32_t>(ind.sky.horizonColor.r));
    hashCombine(h, std::bit_cast<uint32_t>(ind.sky.horizonColor.g));
    hashCombine(h, std::bit_cast<uint32_t>(ind.sky.horizonColor.b));
    hashCombine(h, static_cast<uint64_t>(nrc.settings.mode));
    hashCombine(h, static_cast<uint64_t>(nrc.settings.trainCache));
    hashCombine(h, static_cast<uint64_t>(nrc.settings.trainingIterations));
    hashCombine(h, std::bit_cast<uint32_t>(nrc.settings.terminationHeuristicThreshold));
    return h;
}

void Renderer::computeSceneBounds(glm::vec3& outMin, glm::vec3& outMax) const noexcept
{
    const ObjectStorage& storage = scene.objectStorage;
    bool hasAny = false;
    glm::vec3 bMin(1e30f);
    glm::vec3 bMax(-1e30f);
    for (EntityId id = 0; id < storage.size(); ++id) {
        if ((storage.flags[id] & EntityFlag::Active) == 0u) {
            continue;
        }
        const glm::vec4 localSphere = storage.localBounds[id];
        if (localSphere.w <= 0.0f) {
            continue;
        }
        const glm::vec4 worldSphere = transformBoundingSphere(computeModelMatrix(storage.transforms[id]), localSphere);
        const glm::vec3 c(worldSphere.x, worldSphere.y, worldSphere.z);
        const glm::vec3 r(worldSphere.w);
        bMin = glm::min(bMin, c - r);
        bMax = glm::max(bMax, c + r);
        hasAny = true;
    }
    if (!hasAny) {
        outMin = glm::vec3(-50.0f);
        outMax = glm::vec3(50.0f);
        return;
    }
    // Pad by 5% + 1 m so all hits lie strictly inside (0,1)^3 and sentinel (0,0,0) stays in the outer margin
    const glm::vec3 extent = glm::max(bMax - bMin, glm::vec3(1.0f));
    const glm::vec3 pad = extent * 0.05f + glm::vec3(1.0f);
    outMin = bMin - pad;
    outMax = bMax + pad;
}

void Renderer::destroyAttachment(AttachmentImage& target)
{
    if (target.sampledHeapIndex != kNoneIndex) {
        descriptorManager.freeImageDescriptor(target.sampledHeapIndex);
        target.sampledHeapIndex = kNoneIndex;
    }
    if (target.storageHeapIndex != kNoneIndex) {
        descriptorManager.freeImageDescriptor(target.storageHeapIndex);
        target.storageHeapIndex = kNoneIndex;
    }
    // view references the image, release it first
    target.view = nullptr;
    destroyVmaImage(allocator.allocator, target.image, target.memory);
}

void Renderer::createAttachment(AttachmentImage& target, const AttachmentDesc& desc)
{
    destroyAttachment(target);
    // visibility-buffer pipeline is strictly single-sample (1x, zero MSAA)
    allocator.createImage2D(desc.extent.width, desc.extent.height, 1, vk::SampleCountFlagBits::e1, desc.format,
                            desc.usage, target.image, target.memory, std::format("{}Memory", desc.debugName));
    setDebugName(device.vkdevice, target.image, desc.debugName);

    vk::raii::CommandBuffer& cmd = frameSync.commandBuffers[0];
    cmd.reset();
    cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    transitionImageLayout(
        &cmd, target.image, vk::ImageLayout::eUndefined, desc.layout,
        {.aspectMask = desc.barrierAspect, .baseMipLevel = 0, .levelCount = 1, .baseArrayLayer = 0, .layerCount = 1});
    submitAndWait(cmd, device.graphicsQueue);
    target.view = createImageView(device.vkdevice, *target.image, desc.format, desc.viewAspect, 1);
}

void Renderer::createVisResources()
{
    if (renderExtent.width == 0 || renderExtent.height == 0) {
        return;
    }
    createAttachment(visBuffer,
                     {.extent = renderExtent,
                      .format = vk::Format::eR32Uint,
                      .usage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eSampled,
                      .viewAspect = vk::ImageAspectFlagBits::eColor,
                      .barrierAspect = vk::ImageAspectFlagBits::eColor,
                      .layout = vk::ImageLayout::eColorAttachmentOptimal,
                      .debugName = "VisBuffer"});

    const vk::ImageViewCreateInfo visViewInfo{
        .image = *visBuffer.image,
        .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR32Uint,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                             .baseMipLevel = 0,
                             .levelCount = 1,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
    };
    visBuffer.sampledHeapIndex = descriptorManager.writeImageDescriptor(visViewInfo, vk::DescriptorType::eSampledImage,
                                                                        vk::ImageLayout::eShaderReadOnlyOptimal);
}

void Renderer::createDepthResources()
{
    if (renderExtent.width == 0 || renderExtent.height == 0) {
        return;
    }
    depthFormat = findDepthFormat();
    logInfo(std::format("Depth format selected: {} (1x, {}x{})", vk::to_string(depthFormat), renderExtent.width,
                        renderExtent.height),
            "Renderer");

    vk::ImageAspectFlags barrierAspect = vk::ImageAspectFlagBits::eDepth;
    if (hasStencilComponent(depthFormat)) {
        barrierAspect |= vk::ImageAspectFlagBits::eStencil;
    }
    createAttachment(depthAttachment,
                     {.extent = renderExtent,
                      .format = depthFormat,
                      .usage = vk::ImageUsageFlagBits::eDepthStencilAttachment | vk::ImageUsageFlagBits::eSampled,
                      .viewAspect = vk::ImageAspectFlagBits::eDepth,
                      .barrierAspect = barrierAspect,
                      .layout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                      .debugName = "DepthImage"});

    const vk::ImageViewCreateInfo depthSampleViewInfo{
        .image = *depthAttachment.image,
        .viewType = vk::ImageViewType::e2D,
        .format = depthFormat,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eDepth,
                             .baseMipLevel = 0,
                             .levelCount = 1,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
    };
    depthAttachment.sampledHeapIndex = descriptorManager.writeImageDescriptor(
        depthSampleViewInfo, vk::DescriptorType::eSampledImage, vk::ImageLayout::eDepthStencilReadOnlyOptimal);
}

void Renderer::destroyAccumResources() noexcept
{
    destroyAttachment(accumBuffer);
    destroyAttachment(accumOutput);
    accumExtent = vk::Extent2D{0u, 0u};
    accumSampleCount = 0u;
}

void Renderer::createAccumResources(vk::Extent2D extent)
{
    destroyAccumResources();
    if (extent.width == 0u || extent.height == 0u) {
        return;
    }

    const auto makeTarget = [&](AttachmentImage& target, vk::Format format, const char* debugName)
    {
        allocator.createImage2D(extent.width, extent.height, 1u, vk::SampleCountFlagBits::e1, format,
                                vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, target.image,
                                target.memory, std::format("{}Memory", debugName));
        setDebugName(device.vkdevice, target.image, debugName);

        const vk::ImageViewCreateInfo viewInfo{
            .image = *target.image,
            .viewType = vk::ImageViewType::e2D,
            .format = format,
            .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                 .baseMipLevel = 0u,
                                 .levelCount = 1u,
                                 .baseArrayLayer = 0u,
                                 .layerCount = 1u},
        };
        target.sampledHeapIndex = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eSampledImage,
                                                                         vk::ImageLayout::eShaderReadOnlyOptimal);
        target.storageHeapIndex = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eStorageImage,
                                                                         vk::ImageLayout::eGeneral);
    };

    makeTarget(accumBuffer, vk::Format::eR32G32B32A32Sfloat, "AccumBuffer");
    makeTarget(accumOutput, vk::Format::eR16G16B16A16Sfloat, "AccumOutput");
    accumExtent = extent;
    accumSampleCount = 0u;
}

void Renderer::recreateRenderResolutionResources(vk::Extent2D newRenderExtent)
{
    renderExtent = newRenderExtent;
    createVisResources();
    createDepthResources();
    hizPyramid.recreate(renderExtent);
    gbuffer.recreate(renderExtent);
    rtxdi.recreate(renderExtent);
    indirectPt.recreate(renderExtent);
    gpuCulling.onResize();
}

void Renderer::updateDenoiserState()
{
    const vk::Extent2D displayExtent = swapChain.swapChainExtent;
    if (displayExtent.width == 0u || displayExtent.height == 0u) {
        return;
    }

    const bool lightingEnabled =
        (rtxdi.settings.mode != DirectLightingMode::Off) || (indirectPt.settings.mode != IndirectLightingMode::Off);
    DenoiserMode targetMode = denoiseSettings.mode;
    if (targetMode == DenoiserMode::DlssRR && !dlssRR.isAvailable()) {
        targetMode = DenoiserMode::OffNoAA;
        denoiseSettings.mode = DenoiserMode::OffNoAA;
    }

    // When both Direct and Indirect Lighting are Off, skip denoising and render natively at display resolution
    const DenoiserMode effectiveMode = lightingEnabled ? targetMode : DenoiserMode::OffNoAA;

    const vk::Extent2D desiredRenderExtent = (effectiveMode == DenoiserMode::DlssRR)
        ? dlssRR.queryOptimalRenderExtent(displayExtent, denoiseSettings.dlssQuality)
        : displayExtent;

    const bool modeChanged = (effectiveMode != activeDenoiserMode);
    const bool dlssNeedsConfig = (effectiveMode == DenoiserMode::DlssRR) &&
        (!dlssRR.isReady() || dlssRR.displayExtent() != displayExtent ||
         dlssRR.activeQuality() != denoiseSettings.dlssQuality);
    const bool nrdNeedsConfig = isNrdDenoiserMode(effectiveMode) &&
        (!nrd.isReady() || nrd.activeExtent() != desiredRenderExtent ||
         nrd.activeVariant() != toNrdVariant(effectiveMode) ||
         nrd.confidenceAllocated() !=
             (effectiveMode == DenoiserMode::NrdRelax && nrd.settings.enableGradientConfidence));
    const bool accumNeedsConfig = (effectiveMode == DenoiserMode::OffAccumulation) && (accumExtent != displayExtent);
    const bool renderExtentChanged = (desiredRenderExtent != renderExtent);

    if (modeChanged || dlssNeedsConfig || nrdNeedsConfig || accumNeedsConfig || renderExtentChanged) {
        device.vkdevice.waitIdle();

        // Release inactive denoiser GPU pools cleanly (0 MB VRAM, 0.00 ms when off)
        if (!isNrdDenoiserMode(effectiveMode) && nrd.isReady()) {
            nrd.release();
        }
        if (effectiveMode != DenoiserMode::OffAccumulation && accumBuffer.image != nullptr) {
            destroyAccumResources();
        }
        if (effectiveMode != DenoiserMode::DlssRR && dlssRR.isReady()) {
            dlssRR.releaseFeature();
        }

        if (effectiveMode == DenoiserMode::DlssRR) {
            if (!dlssRR.configure(displayExtent, denoiseSettings.dlssQuality, frameSync.commandBuffers[0])) {
                logWarn("DLSS-RR configure failed; falling back to Off - No AA", "Renderer");
                denoiseSettings.mode = DenoiserMode::OffNoAA;
                activeDenoiserMode = DenoiserMode::OffNoAA;
                if (renderExtent != displayExtent) {
                    recreateRenderResolutionResources(displayExtent);
                }
                rtxdi.settings.outputMode = DirectOutputMode::Combined;
                rtxdi.settings.enableConfidenceOutputs = false;
                denoiserResetNextFrame = true;
                return;
            }
        } else if (isNrdDenoiserMode(effectiveMode)) {
            const NrdVariant variant = toNrdVariant(effectiveMode);
            if (!nrd.configure(desiredRenderExtent, variant, nrd.settings.enableGradientConfidence)) {
                logWarn("NRD configure failed; falling back to Off - No AA", "Renderer");
                denoiseSettings.mode = DenoiserMode::OffNoAA;
                activeDenoiserMode = DenoiserMode::OffNoAA;
            }
        } else if (effectiveMode == DenoiserMode::OffAccumulation) {
            createAccumResources(displayExtent);
        }

        const vk::Extent2D finalRenderExtent =
            (effectiveMode == DenoiserMode::DlssRR && dlssRR.isReady()) ? dlssRR.renderExtent() : displayExtent;
        if (finalRenderExtent != renderExtent) {
            recreateRenderResolutionResources(finalRenderExtent);
        }

        // Keep RTXDI output format & NRD ReSTIR defaults synchronized with the active denoiser
        if (isNrdDenoiserMode(effectiveMode) && nrd.isReady()) {
            const bool enteringNrd = !isNrdDenoiserMode(activeDenoiserMode);
            if (enteringNrd && denoiseSettings.autoApplyNrdRestirDefaults) {
                rtxdi.applyNrdRecommendedRestirDefaults();
            }
            if (effectiveMode == DenoiserMode::NrdReference) {
                rtxdi.settings.outputMode = DirectOutputMode::Combined;
                rtxdi.settings.enableConfidenceOutputs = false;
            } else {
                rtxdi.settings.outputMode = DirectOutputMode::DemodulatedNrd;
                rtxdi.settings.enableConfidenceOutputs =
                    (effectiveMode == DenoiserMode::NrdRelax && nrd.settings.enableGradientConfidence);
            }
        } else if (modeChanged && isNrdDenoiserMode(activeDenoiserMode)) {
            rtxdi.settings.outputMode = DirectOutputMode::Combined;
            rtxdi.settings.enableConfidenceOutputs = false;
        }

        activeDenoiserMode = effectiveMode;
        denoiserResetNextFrame = true;
        accumSampleCount = 0u;
        rtxdi.invalidateHistory();
    } else if (isNrdDenoiserMode(effectiveMode)) {
        // Keep NRD confidence output flag synced with live UI checkbox
        rtxdi.settings.enableConfidenceOutputs =
            (effectiveMode == DenoiserMode::NrdRelax && nrd.settings.enableGradientConfidence);
    }

    if (denoiseSettings.forceResetHistory) {
        denoiseSettings.forceResetHistory = false;
        denoiserResetNextFrame = true;
        accumSampleCount = 0u;
        rtxdi.invalidateHistory();
    }
}

void Renderer::rebuildSwapchainResources()
{
    frameSync.recreate(static_cast<uint32_t>(swapChain.swapChainImages.size()));
    asyncActiveThisFrame = false;
    wasAsyncActive = false;

    // Release resolution-dependent denoiser resources; updateDenoiserState() recreates them at the new displayExtent
    nrd.release();
    dlssRR.releaseFeature();
    destroyAccumResources();
    renderExtent = vk::Extent2D{0u, 0u};

    updateDenoiserState();
    if (renderExtent.width == 0u || renderExtent.height == 0u) {
        recreateRenderResolutionResources(swapChain.swapChainExtent);
    }

    // aspect ratio follows the new display extent
    camera.setFov(camera.getFovDegrees());
    denoiserResetNextFrame = true;
}

void Renderer::recordAccumulate(const vk::raii::CommandBuffer& cmd)
{
    if (*accumulateShader == nullptr || accumBuffer.image == nullptr || accumOutput.image == nullptr) {
        return;
    }

    ZoneScopedN("Accumulate");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyContext != nullptr && tracyContext->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyContext->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneAccumulate, *cmd, "GPU_Accumulate", gpuTrace);
#endif

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
    const std::array<vk::ImageMemoryBarrier2, 2> preBarriers = {
        vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask =
                (accumSampleCount > 0u) ? vk::AccessFlagBits2::eShaderStorageWrite : vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
            .oldLayout = (accumSampleCount > 0u) ? vk::ImageLayout::eGeneral : vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *accumBuffer.image,
            .subresourceRange = colorRange,
        },
        vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *accumOutput.image,
            .subresourceRange = colorRange,
        },
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{
        .imageMemoryBarrierCount = static_cast<uint32_t>(preBarriers.size()),
        .pImageMemoryBarriers = preBarriers.data(),
    });

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *accumulateShader);

    const AccumulatePushData push{
        .noisyColorSampled = activeNoisySampledIdx,
        .accumStorage = accumBuffer.storageHeapIndex,
        .outputStorage = accumOutput.storageHeapIndex,
        .sampleIndex = accumSampleCount,
        .width = accumExtent.width,
        .height = accumExtent.height,
    };
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(accumExtent.width, 8u), divCeil(accumExtent.height, 8u), 1u);

    const vk::ImageMemoryBarrier2 outToRead{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
        .oldLayout = vk::ImageLayout::eGeneral,
        .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = *accumOutput.image,
        .subresourceRange = colorRange,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1u, .pImageMemoryBarriers = &outToRead});
    ++accumSampleCount;
}

void Renderer::drawFrame()
{
    ZoneScopedN("Renderer::drawFrame");
    vmaSetCurrentFrameIndex(allocator.allocator, frameNumber++);
    allocator.tracyPlotMemoryBudget();
    assetBuffers.tracyPlotResources();
    frameData.tracyPlotResources();

    auto& deviceRef = device.vkdevice;
    auto& graphicsQueue = device.graphicsQueue;
    auto& presentQueue = device.presentQueue;
    auto& swapChainKHR = swapChain.swapChain;
    auto& fence = *frameSync.inFlightFences[currentFrame];
    auto& presentSemaphore = *frameSync.presentCompleteSemaphore[currentFrame];
    auto& preCmd = frameSync.commandBuffers[currentFrame];

    {
        ZoneScopedN("FenceWait");
        while (vk::Result::eTimeout == deviceRef.waitForFences(fence, vk::True, UINT64_MAX))
            ;
        frameSync.waitRtTimeline(frameSync.slotAsyncDoneValue[currentFrame]);
    }

    // Track real frame delta time for temporal eye adaptation
    const auto now = std::chrono::steady_clock::now();
    if (hasLastFrameTime) {
        lastFrameDeltaSec = std::clamp(std::chrono::duration<float>(now - lastFrameTime).count(), 0.001f, 0.25f);
    } else {
        lastFrameDeltaSec = 1.0f / 60.0f;
        hasLastFrameTime = true;
    }
    lastFrameTime = now;
    camera.cameraData.frameDeltaTime = lastFrameDeltaSec;

    // Read completed GPU exposure from this frame slot (zero stall)
    postProcessor.beginFrame(currentFrame);

    // Reconcile runtime denoiser switches & render-vs-display resolution before updating camera/targets
    updateDenoiserState();

    // Feed adapted exposure into NRD exposure-normalized demodulation (D:\Solis lesson, M3.3)
    if (isNrdDenoiserMode(activeDenoiserMode)) {
        const float activeExp = postProcessor.settings.autoExposure
            ? (postProcessor.stats().hasGpuReadback ? postProcessor.stats().exposure : 1.0f)
            : std::exp2(postProcessor.settings.manualEv);
        rtxdi.settings.demodExposure = std::clamp(activeExp, 0.05f, 32.0f);
    }

    // Halton(2, 3) subpixel jitter is required for DLSS-RR and disabled for NRD / Off modes
    jitterActiveThisFrame = (activeDenoiserMode == DenoiserMode::DlssRR && dlssRR.isReady());
    if (jitterActiveThisFrame) {
        ++jitterFrameCounter;
    }

    // after the fence: this slot's camera buffer is no longer read by the GPU
    camera.updateCameraData(currentFrame, renderExtent, swapChain.swapChainExtent, jitterActiveThisFrame,
                            jitterFrameCounter);

    const uint64_t lightingHash = computeLightingStateHash();
    const bool lightingChanged = (lightingHash != lastLightingHash);
    lastLightingHash = lightingHash;

    if (camera.movedThisFrame() || lightingChanged) {
        accumSampleCount = 0u;
    }
    if (camera.cutThisFrame()) {
        denoiserResetNextFrame = true;
        rtxdi.invalidateHistory();
    }

    vk::Result result{};
    uint32_t imageIndex{0};
    {
        ZoneScopedN("AcquireImage");
        auto acquired = swapChainKHR.acquireNextImage(UINT64_MAX, presentSemaphore, nullptr);
        result = acquired.result;
        imageIndex = acquired.value;
    }

    if (result == vk::Result::eErrorOutOfDateKHR) {
        swapChain.recreateSwapChain();
        rebuildSwapchainResources();
        return;
    }

    if (result != vk::Result::eSuccess && result != vk::Result::eSuboptimalKHR) {
        throw std::runtime_error("failed to acquire swap chain image!");
    }
    lastSwapchainImageIndex = imageIndex;

    // keep active debug view valid if runtime toggles disable its backing subsystem
    debugView.sanitize(availableDebugFeatures());

    gpuCulling.beginFrame(currentFrame, camera, frameData, hizPyramid, renderExtent);
    ptlas.beginFrame(currentFrame, frameData, scene, assetBuffers);
    const bool nrcRequested = nrc.isAvailable() && (nrc.settings.mode == RadianceCacheMode::Nrc);
    const bool needWorldLights = (indirectPt.settings.mode != IndirectLightingMode::Off) || nrcRequested;
    rtxdi.beginFrame(currentFrame, frameNumber, renderExtent, scene.lightStore, frameData.sceneVersion(),
                     debugView.view, needWorldLights);
    const bool needNrdDemod =
        isNrdDenoiserMode(activeDenoiserMode) && (activeDenoiserMode != DenoiserMode::NrdReference);
    indirectPt.beginFrame(renderExtent, needNrdDemod, debugView.view);

    const bool isRtDebugView = (debugView.view == DebugView::RtClusters || debugView.view == DebugView::RtHitDistance);
    directRunsThisFrame = rtxdi.isActiveThisFrame() && !isRtDebugView && gbuffer.isValid();
    indirectRunsThisFrame = indirectPt.isActiveThisFrame() && !isRtDebugView && gbuffer.isValid();
    const bool unbiasedAccum =
        (activeDenoiserMode == DenoiserMode::OffAccumulation) && (indirectPt.settings.maxBounces > 1u);

    glm::vec3 sceneMin{};
    glm::vec3 sceneMax{};
    if (nrcRequested) {
        computeSceneBounds(sceneMin, sceneMax);
    }
    nrc.beginFrame(currentFrame, renderExtent, sceneMin, sceneMax, debugView.view, debugView.param,
                   indirectRunsThisFrame, unbiasedAccum);

    runNrcThisFrame = nrc.isActiveThisFrame() && !isRtDebugView && gbuffer.isValid();
    nrcDirectCacheOnlyThisFrame = runNrcThisFrame && nrc.isDirectCacheViewThisFrame();

    const bool lightingRuns = !nrcDirectCacheOnlyThisFrame && (directRunsThisFrame || indirectRunsThisFrame);
    runDlssThisFrame = lightingRuns && (activeDenoiserMode == DenoiserMode::DlssRR) && dlssRR.isReady();
    runNrdThisFrame = lightingRuns && isNrdDenoiserMode(activeDenoiserMode) && nrd.isReady();
    runAccumThisFrame =
        lightingRuns && (activeDenoiserMode == DenoiserMode::OffAccumulation) && (accumOutput.image != nullptr);

    const uint32_t noisySampledIdx = indirectRunsThisFrame
        ? indirectPt.combinedRadianceSampledHeapIndex()
        : (directRunsThisFrame ? rtxdi.directRadianceSampledHeapIndex() : kNoneIndex);
    activeNoisySampledIdx = noisySampledIdx;

    uint32_t denoisedSampledIdx = kNoneIndex;
    if (lightingRuns) {
        if (runDlssThisFrame) {
            denoisedSampledIdx = dlssRR.outputSampledHeapIndex();
        } else if (runNrdThisFrame) {
            denoisedSampledIdx = nrd.outputSampledHeapIndex();
        } else if (runAccumThisFrame) {
            denoisedSampledIdx = accumOutput.sampledHeapIndex;
        } else {
            // Off - No AA: 0.00 ms direct linear HDR passthrough
            denoisedSampledIdx = noisySampledIdx;
        }
    }
    activeDenoisedSampledIdx = denoisedSampledIdx;

    gbuffer.updateTargets(currentFrame, frameNumber, visBuffer.sampledHeapIndex, depthAttachment.sampledHeapIndex,
                          swapChain.swapChainExtent, denoisedSampledIdx, noisySampledIdx);
    {
        ZoneScopedN("UpdateUBO");
        frameData.updateFrame(currentFrame, debugView.packGpu(), gpuCulling.visibleMeshletsAddress(currentFrame),
                              gbuffer.targetsAddress(currentFrame), frameNumber, ptlas.tlasAddress(),
                              ptlas.rayInstancesAddress(), ptlas.instanceCount(),
                              postProcessor.exposureBufferAddress());
    }

    asyncActiveThisFrame = asyncSettings.enabled && device.hasDedicatedComputeQueue() &&
        !frameSync.computeCommandBuffers.empty() && !frameSync.postRtCommandBuffers.empty() &&
        (*frameSync.rtTimelineSemaphore != nullptr);

    // drain any in-flight async work from the other frame slot before switching to serial graphics execution
    if (!asyncActiveThisFrame && wasAsyncActive) {
        frameSync.waitRtTimeline(frameSync.rtTimelineValue);
    }

    deviceRef.resetFences(fence);

    auto& renderSemaphore = *frameSync.renderFinishedSemaphore[imageIndex];
    auto& nrcBeginCmd = frameSync.nrcBeginCommandBuffers[currentFrame];
    auto& nrcTrainCmd = frameSync.nrcTrainCommandBuffers[currentFrame];
    auto& nrcPostCmd = frameSync.nrcPostCommandBuffers[currentFrame];
    auto& dlssCmd = frameSync.dlssCommandBuffers[currentFrame];
    auto& compositeCmd = frameSync.compositeCommandBuffers[currentFrame];

    const auto recordIsolatedDlss = [&]()
    {
        const GBuffer::GuideView diffG = gbuffer.diffuseAlbedo(frameNumber);
        const GBuffer::GuideView specG = gbuffer.specAlbedo(frameNumber);
        const GBuffer::GuideView normG = gbuffer.normalRoughness(frameNumber);
        const GBuffer::GuideView motG = gbuffer.motion(frameNumber);
        const DlssEvalInputs dlssInputs{
            .noisyColorImage = indirectRunsThisFrame ? indirectPt.combinedRadianceImage() : rtxdi.directRadianceImage(),
            .noisyColorView = indirectRunsThisFrame ? indirectPt.combinedRadianceView() : rtxdi.directRadianceView(),
            .noisyColorFormat = vk::Format::eR16G16B16A16Sfloat,
            .depthImage = *depthAttachment.image,
            .depthView = *depthAttachment.view,
            .depthFormat = depthFormat,
            .diffuseAlbedoImage = diffG.image,
            .diffuseAlbedoView = diffG.view,
            .diffuseAlbedoFormat = diffG.format,
            .specAlbedoImage = specG.image,
            .specAlbedoView = specG.view,
            .specAlbedoFormat = specG.format,
            .normalRoughnessImage = normG.image,
            .normalRoughnessView = normG.view,
            .normalRoughnessFormat = normG.format,
            .motionImage = motG.image,
            .motionView = motG.view,
            .motionFormat = motG.format,
            .specHitDistImage = indirectRunsThisFrame ? indirectPt.specHitDistImage() : vk::Image{},
            .specHitDistView = indirectRunsThisFrame ? indirectPt.specHitDistView() : vk::ImageView{},
            .specHitDistFormat = indirectPt.specHitDistFormat(),
            .jitterOffset = camera.cameraData.jitterOffset,
            .worldToView = camera.cameraData.view,
            .viewToClip = camera.cameraData.proj,
            .reset = denoiserResetNextFrame,
        };
        dlssCmd.reset();
        dlssCmd.begin({});
        dlssRR.recordEvaluate(dlssCmd, dlssInputs, tracyContext);
        dlssCmd.end();

        compositeCmd.reset();
        compositeCmd.begin({});
        recordCompositeAndPresent(compositeCmd, imageIndex);
        compositeCmd.end();
    };

    if (asyncActiveThisFrame) {
        auto& computeCmd = frameSync.computeCommandBuffers[currentFrame];
        auto& postCmd = frameSync.postRtCommandBuffers[currentFrame];
        computeCmd.reset();
        preCmd.reset();
        postCmd.reset();

        {
            ZoneScopedN("RecordCommandBuffers");
            computeCmd.begin({});
            recordAsyncComputePasses(computeCmd, true);
            computeCmd.end();

            preCmd.begin({});
            recordPreRtPasses(preCmd);
            preCmd.end();

            if (runNrcThisFrame) {
                nrcBeginCmd.reset();
                nrcBeginCmd.begin({});
                nrc.recordBeginFrame(nrcBeginCmd, currentFrame, tracyContext);
                nrcBeginCmd.end();

                postCmd.begin({});
                recordPostRtPreNrcTrain(postCmd);
                postCmd.end();

                nrcTrainCmd.reset();
                nrcTrainCmd.begin({});
                nrc.recordQueryAndTrain(nrcTrainCmd, tracyContext);
                nrcTrainCmd.end();

                nrcPostCmd.reset();
                nrcPostCmd.begin({});
                recordPostNrcResolveAndDenoise(nrcPostCmd);
                if (!runDlssThisFrame) {
                    recordCompositeAndPresent(nrcPostCmd, imageIndex);
                }
                nrcPostCmd.end();
            } else {
                postCmd.begin({});
                recordPostRtLightingAndDenoise(postCmd);
                if (!runDlssThisFrame) {
                    recordCompositeAndPresent(postCmd, imageIndex);
                }
                postCmd.end();
            }

            if (runDlssThisFrame) {
                recordIsolatedDlss();
            }
        }

        const uint64_t asyncWaitValue = frameSync.lastGfxRtDoneValue;
        const uint64_t rtReadyValue = ++frameSync.rtTimelineValue;
        const uint64_t gfxDoneValue = ++frameSync.rtTimelineValue;
        frameSync.slotAsyncDoneValue[currentFrame] = rtReadyValue;
        frameSync.lastGfxRtDoneValue = gfxDoneValue;

        const vk::SemaphoreSubmitInfo asyncWaitInfo{
            .semaphore = *frameSync.rtTimelineSemaphore,
            .value = asyncWaitValue,
            .stageMask =
                vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eAccelerationStructureBuildKHR,
        };
        const vk::CommandBufferSubmitInfo computeCmdInfo{.commandBuffer = *computeCmd};
        const vk::SemaphoreSubmitInfo asyncSignalInfo{
            .semaphore = *frameSync.rtTimelineSemaphore,
            .value = rtReadyValue,
            .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
        };
        const vk::SubmitInfo2 asyncSubmitInfo{
            .waitSemaphoreInfoCount = asyncWaitValue > 0u ? 1u : 0u,
            .pWaitSemaphoreInfos = asyncWaitValue > 0u ? &asyncWaitInfo : nullptr,
            .commandBufferInfoCount = 1u,
            .pCommandBufferInfos = &computeCmdInfo,
            .signalSemaphoreInfoCount = 1u,
            .pSignalSemaphoreInfos = &asyncSignalInfo,
        };

        // Pre-RT runs with zero waits to overlap async compute and swapchain acquire; Post-RT joins both
        const vk::CommandBufferSubmitInfo preCmdInfo{.commandBuffer = *preCmd};
        std::array<vk::CommandBufferSubmitInfo, 6> postCmdInfos{};
        uint32_t postCmdCount = 0u;
        if (runNrcThisFrame) {
            postCmdInfos[postCmdCount++] = {.commandBuffer = *nrcBeginCmd};
            postCmdInfos[postCmdCount++] = {.commandBuffer = *postCmd};
            postCmdInfos[postCmdCount++] = {.commandBuffer = *nrcTrainCmd};
            postCmdInfos[postCmdCount++] = {.commandBuffer = *nrcPostCmd};
        } else {
            postCmdInfos[postCmdCount++] = {.commandBuffer = *postCmd};
        }
        if (runDlssThisFrame) {
            postCmdInfos[postCmdCount++] = {.commandBuffer = *dlssCmd};
            postCmdInfos[postCmdCount++] = {.commandBuffer = *compositeCmd};
        }

        const std::array<vk::SemaphoreSubmitInfo, 2> postWaitInfos = {
            vk::SemaphoreSubmitInfo{
                .semaphore = *frameSync.rtTimelineSemaphore,
                .value = rtReadyValue,
                .stageMask = vk::PipelineStageFlagBits2::eComputeShader,
            },
            vk::SemaphoreSubmitInfo{
                .semaphore = presentSemaphore,
                .stageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
            },
        };
        // eAllCommands covers TransitionToPresent's dstStage=eNone layout transition and releases RT resources
        const std::array<vk::SemaphoreSubmitInfo, 2> postSignalInfos = {
            vk::SemaphoreSubmitInfo{
                .semaphore = renderSemaphore,
                .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
            },
            vk::SemaphoreSubmitInfo{
                .semaphore = *frameSync.rtTimelineSemaphore,
                .value = gfxDoneValue,
                .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
            },
        };
        const std::array<vk::SubmitInfo2, 2> gfxSubmits = {
            vk::SubmitInfo2{
                .commandBufferInfoCount = 1u,
                .pCommandBufferInfos = &preCmdInfo,
            },
            vk::SubmitInfo2{
                .waitSemaphoreInfoCount = static_cast<uint32_t>(postWaitInfos.size()),
                .pWaitSemaphoreInfos = postWaitInfos.data(),
                .commandBufferInfoCount = postCmdCount,
                .pCommandBufferInfos = postCmdInfos.data(),
                .signalSemaphoreInfoCount = static_cast<uint32_t>(postSignalInfos.size()),
                .pSignalSemaphoreInfos = postSignalInfos.data(),
            },
        };

        {
            ZoneScopedN("QueueSubmit");
            device.computeQueue.submit2(asyncSubmitInfo, nullptr);
            graphicsQueue.submit2(gfxSubmits, fence);
        }
    } else {
        auto& postCmd = frameSync.postRtCommandBuffers[currentFrame];
        preCmd.reset();
        {
            ZoneScopedN("RecordCommandBuffer");
            preCmd.begin({});
            recordPreRtPasses(preCmd);
            recordAsyncComputePasses(preCmd, false);
            if (!runNrcThisFrame) {
                recordPostRtLightingAndDenoise(preCmd);
                if (!runDlssThisFrame) {
                    recordCompositeAndPresent(preCmd, imageIndex);
                }
            }
            preCmd.end();

            if (runNrcThisFrame) {
                nrcBeginCmd.reset();
                nrcBeginCmd.begin({});
                nrc.recordBeginFrame(nrcBeginCmd, currentFrame, tracyContext);
                nrcBeginCmd.end();

                postCmd.reset();
                postCmd.begin({});
                recordPostRtPreNrcTrain(postCmd);
                postCmd.end();

                nrcTrainCmd.reset();
                nrcTrainCmd.begin({});
                nrc.recordQueryAndTrain(nrcTrainCmd, tracyContext);
                nrcTrainCmd.end();

                nrcPostCmd.reset();
                nrcPostCmd.begin({});
                recordPostNrcResolveAndDenoise(nrcPostCmd);
                if (!runDlssThisFrame) {
                    recordCompositeAndPresent(nrcPostCmd, imageIndex);
                }
                nrcPostCmd.end();
            }

            if (runDlssThisFrame) {
                recordIsolatedDlss();
            }
        }
        frameSync.slotAsyncDoneValue[currentFrame] = 0;

        const vk::SemaphoreSubmitInfo waitSemaphoreInfo = {
            .semaphore = presentSemaphore,
            .stageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
        };
        std::array<vk::CommandBufferSubmitInfo, 7> cmdInfos{};
        uint32_t cmdCount = 0u;
        cmdInfos[cmdCount++] = {.commandBuffer = *preCmd};
        if (runNrcThisFrame) {
            cmdInfos[cmdCount++] = {.commandBuffer = *nrcBeginCmd};
            cmdInfos[cmdCount++] = {.commandBuffer = *postCmd};
            cmdInfos[cmdCount++] = {.commandBuffer = *nrcTrainCmd};
            cmdInfos[cmdCount++] = {.commandBuffer = *nrcPostCmd};
        }
        if (runDlssThisFrame) {
            cmdInfos[cmdCount++] = {.commandBuffer = *dlssCmd};
            cmdInfos[cmdCount++] = {.commandBuffer = *compositeCmd};
        }
        // eAllCommands covers TransitionToPresent's dstStage=eNone layout transition before present
        const vk::SemaphoreSubmitInfo signalSemaphoreInfo = {
            .semaphore = renderSemaphore,
            .stageMask = vk::PipelineStageFlagBits2::eAllCommands,
        };
        const vk::SubmitInfo2 submitInfo{
            .waitSemaphoreInfoCount = 1u,
            .pWaitSemaphoreInfos = &waitSemaphoreInfo,
            .commandBufferInfoCount = cmdCount,
            .pCommandBufferInfos = cmdInfos.data(),
            .signalSemaphoreInfoCount = 1u,
            .pSignalSemaphoreInfos = &signalSemaphoreInfo,
        };
        {
            ZoneScopedN("QueueSubmit");
            graphicsQueue.submit2(submitInfo, fence);
        }
    }

    if (runNrcThisFrame) {
        nrc.endFrame(*device.graphicsQueue);
        if (nrc.hostWaitFallbackEnabled()) {
            device.graphicsQueue.waitIdle();
        }
    }
    wasAsyncActive = asyncActiveThisFrame;
    if (runDlssThisFrame || runNrdThisFrame) {
        denoiserResetNextFrame = false;
    }

    const vk::PresentInfoKHR presentInfoKHR{.waitSemaphoreCount = 1,
                                            .pWaitSemaphores = &renderSemaphore,
                                            .swapchainCount = 1,
                                            .pSwapchains = &*swapChainKHR,
                                            .pImageIndices = &imageIndex};
    {
        ZoneScopedN("Present");
        result = presentQueue.presentKHR(presentInfoKHR);
    }

    if (result == vk::Result::eErrorOutOfDateKHR || result == vk::Result::eSuboptimalKHR) {
        swapChain.recreateSwapChain();
        rebuildSwapchainResources();
    } else if (result != vk::Result::eSuccess) {
        throw std::runtime_error("failed to present swap chain image!");
    }

    currentFrame = (currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
}

void Renderer::recordPreRtPasses(const vk::raii::CommandBuffer& cmd)
{
    ZoneScoped;
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyContext != nullptr && tracyContext->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyContext->getHandle() : nullptr;
#endif

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
    vk::ImageAspectFlags depthBarrierAspect = vk::ImageAspectFlagBits::eDepth;
    if (hasStencilComponent(depthFormat)) {
        depthBarrierAspect |= vk::ImageAspectFlagBits::eStencil;
    }
    const vk::ImageSubresourceRange depthRange{depthBarrierAspect, 0, 1, 0, 1};

    // 1. GPU scene update expands static node-instance links into DeviceOnly GpuNodeInstance[]
    {
        ZoneScopedN("SceneUpdate");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneSceneUpdate, *cmd, "GPU_SceneUpdate", gpuTrace);
#endif
        gpuCulling.recordSceneUpdate(cmd, currentFrame, frameData);
    }

    // 2. Prepare shared 1x visBuffer (eDontCare) and 1x depthAttachment (eClear) at renderExtent
    {
        ZoneScopedN("TransitionToRender");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneTransitionToRender, *cmd, "GPU_TransitionToRender", gpuTrace);
#endif
        const std::array<vk::ImageMemoryBarrier2, 2> preRenderBarriers = {
            vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eFragmentShader |
                                        vk::PipelineStageFlagBits2::eComputeShader |
                                        vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .srcAccessMask = vk::AccessFlagBits2::eNone,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                                    .oldLayout = vk::ImageLayout::eUndefined,
                                    .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .image = *visBuffer.image,
                                    .subresourceRange = colorRange},
            vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                        vk::PipelineStageFlagBits2::eLateFragmentTests |
                                        vk::PipelineStageFlagBits2::eComputeShader |
                                        vk::PipelineStageFlagBits2::eFragmentShader,
                                    .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                        vk::PipelineStageFlagBits2::eLateFragmentTests,
                                    .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                                        vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                                    .oldLayout = vk::ImageLayout::eUndefined,
                                    .newLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .image = *depthAttachment.image,
                                    .subresourceRange = depthRange},
        };
        cmd.pipelineBarrier2(
            vk::DependencyInfo{.imageMemoryBarrierCount = static_cast<uint32_t>(preRenderBarriers.size()),
                               .pImageMemoryBarriers = preRenderBarriers.data()});
    }

    const vk::ClearValue clearDepth = vk::ClearDepthStencilValue(0.0f, 0);
    const bool useDgc = gpuCulling.isUsingDgcThisFrame();
    const bool runPhase2 = gpuCulling.shouldRunPhase2();
    const bool rebuildHiZ = gpuCulling.shouldRebuildHiZ();
    const vk::Viewport viewport(0.0f, 0.0f, static_cast<float>(renderExtent.width),
                                static_cast<float>(renderExtent.height), 0.0f, 1.0f);
    const vk::Rect2D scissor(vk::Offset2D(0, 0), renderExtent);

    const auto recordVisPhaseDraw = [&](uint32_t phase)
    {
        shaderObjects.bindVisRasterState(cmd, useDgc);
        cmd.setViewportWithCount(viewport);
        cmd.setScissorWithCount(scissor);
        cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
        cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);

        if (useDgc) {
            dgc.recordExecute(cmd, currentFrame, phase, gpuCulling.drawDgcSequencesAddress(currentFrame, phase),
                              gpuCulling.drawDgcCountAddress(currentFrame, phase));
        } else {
            const VisRasterPushData push{
                .frameRoot = frameData.frameRootAddress(currentFrame),
                .dispatchArgs = gpuCulling.dispatchArgsAddress(currentFrame),
                .param0 = phase,
                .param1 = gpuCulling.drawChunkStride(),
            };
            cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &push, .size = sizeof(push)}});
            cmd.drawMeshTasksIndirectCount2EXT(vk::DrawIndirectCount2InfoKHR{
                .addressRange = {.address = gpuCulling.drawIndirectCommandsAddress(currentFrame, phase),
                                 .size = static_cast<vk::DeviceSize>(kMaxDrawChunks) *
                                     sizeof(vk::DrawMeshTasksIndirectCommandEXT),
                                 .stride = sizeof(vk::DrawMeshTasksIndirectCommandEXT)},
                .addressFlags = vk::AddressCommandFlagBitsKHR::eStorageBufferUsage,
                .countAddressRange = {.address = gpuCulling.drawIndirectCountAddress(currentFrame, phase),
                                      .size = sizeof(uint32_t)},
                .countAddressFlags = vk::AddressCommandFlagBitsKHR::eStorageBufferUsage,
                .maxDrawCount = kMaxDrawChunks,
            });
        }
    };

    // 3. Phase 1 culling + GPU draw-buffer build
    {
        ZoneScopedN("CullPhase1");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneCullPhase1, *cmd, "GPU_CullPhase1", gpuTrace);
#endif
        gpuCulling.recordPhase1(cmd, currentFrame, frameData);
        if (useDgc) {
            dgc.recordPreprocess(cmd, currentFrame, 0u, gpuCulling.drawDgcSequencesAddress(currentFrame, 0u),
                                 gpuCulling.drawDgcCountAddress(currentFrame, 0u));
        }
    }

    // 4. Phase 1 R32_UINT visibility-buffer raster (no clear needed on visBuffer: reverse-Z depth == 0.0 marks empty)
    const vk::RenderingAttachmentInfo phase1VisInfo = {.imageView = visBuffer.view,
                                                       .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                                       .resolveMode = vk::ResolveModeFlagBits::eNone,
                                                       .loadOp = vk::AttachmentLoadOp::eDontCare,
                                                       .storeOp = vk::AttachmentStoreOp::eStore};
    const vk::RenderingAttachmentInfo phase1DepthInfo = {.imageView = depthAttachment.view,
                                                         .imageLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                                         .loadOp = vk::AttachmentLoadOp::eClear,
                                                         .storeOp = vk::AttachmentStoreOp::eStore,
                                                         .clearValue = clearDepth};
    const vk::RenderingInfo phase1RenderingInfo = {.renderArea = {.offset = {0, 0}, .extent = renderExtent},
                                                   .layerCount = 1,
                                                   .colorAttachmentCount = 1,
                                                   .pColorAttachments = &phase1VisInfo,
                                                   .pDepthAttachment = &phase1DepthInfo};

    cmd.beginRendering(phase1RenderingInfo);
    {
        ZoneScopedN("VisRasterPhase1");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneVisRasterPhase1, *cmd, "GPU_VisRasterPhase1", gpuTrace);
#endif
        recordVisPhaseDraw(0u);
    }
    cmd.endRendering();

    // 5. Hi-Z Build #1 (1x depth -> Hi-Z)
    if (rebuildHiZ) {
        ZoneScopedN("HiZBuild1");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneHiZBuild1, *cmd, "GPU_HiZPhase1", gpuTrace);
#endif
        hizPyramid.build(cmd, *depthAttachment.image, depthAttachment.sampledHeapIndex, renderExtent,
                         vk::SampleCountFlagBits::e1);
    }

    // 6. Phase 2 culling + VisBuffer raster (loadOp = eLoad) + Hi-Z Build #2
    if (runPhase2) {
        {
            ZoneScopedN("CullPhase2");
#ifdef TRACY_ENABLE
            TracyVkNamedZone(gpuCtx, gpuZoneCullPhase2, *cmd, "GPU_CullPhase2", gpuTrace);
#endif
            gpuCulling.recordPhase2(cmd, currentFrame, frameData);
            if (useDgc) {
                dgc.recordPreprocess(cmd, currentFrame, 1u, gpuCulling.drawDgcSequencesAddress(currentFrame, 1u),
                                     gpuCulling.drawDgcCountAddress(currentFrame, 1u));
            }
        }

        // serialize Phase 1 visBuffer (and depth when Hi-Z build was skipped under freeze) before Phase 2 eLoad
        std::array<vk::ImageMemoryBarrier2, 2> phase2Barriers = {
            vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .srcAccessMask = vk::AccessFlagBits2::eColorAttachmentWrite,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                    .dstAccessMask = vk::AccessFlagBits2::eColorAttachmentRead |
                                        vk::AccessFlagBits2::eColorAttachmentWrite,
                                    .oldLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                    .newLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .image = *visBuffer.image,
                                    .subresourceRange = colorRange},
            vk::ImageMemoryBarrier2{.srcStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                        vk::PipelineStageFlagBits2::eLateFragmentTests,
                                    .srcAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                                    .dstStageMask = vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                        vk::PipelineStageFlagBits2::eLateFragmentTests,
                                    .dstAccessMask = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
                                        vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                                    .oldLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                    .newLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .image = *depthAttachment.image,
                                    .subresourceRange = depthRange},
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .imageMemoryBarrierCount = rebuildHiZ ? 1u : 2u,
            .pImageMemoryBarriers = phase2Barriers.data(),
        });

        const vk::RenderingAttachmentInfo phase2VisInfo = {.imageView = visBuffer.view,
                                                           .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
                                                           .resolveMode = vk::ResolveModeFlagBits::eNone,
                                                           .loadOp = vk::AttachmentLoadOp::eLoad,
                                                           .storeOp = vk::AttachmentStoreOp::eStore};
        const vk::RenderingAttachmentInfo phase2DepthInfo = {.imageView = depthAttachment.view,
                                                             .imageLayout =
                                                                 vk::ImageLayout::eDepthStencilAttachmentOptimal,
                                                             .loadOp = vk::AttachmentLoadOp::eLoad,
                                                             .storeOp = vk::AttachmentStoreOp::eStore};
        const vk::RenderingInfo phase2RenderingInfo = {.renderArea = {.offset = {0, 0}, .extent = renderExtent},
                                                       .layerCount = 1,
                                                       .colorAttachmentCount = 1,
                                                       .pColorAttachments = &phase2VisInfo,
                                                       .pDepthAttachment = &phase2DepthInfo};

        cmd.beginRendering(phase2RenderingInfo);
        {
            ZoneScopedN("VisRasterPhase2");
#ifdef TRACY_ENABLE
            TracyVkNamedZone(gpuCtx, gpuZoneVisRasterPhase2, *cmd, "GPU_VisRasterPhase2", gpuTrace);
#endif
            recordVisPhaseDraw(1u);
        }
        cmd.endRendering();

        if (rebuildHiZ) {
            ZoneScopedN("HiZBuild2");
#ifdef TRACY_ENABLE
            TracyVkNamedZone(gpuCtx, gpuZoneHiZBuild2, *cmd, "GPU_HiZPhase2", gpuTrace);
#endif
            hizPyramid.build(cmd, *depthAttachment.image, depthAttachment.sampledHeapIndex, renderExtent,
                             vk::SampleCountFlagBits::e1);
        }
    }

    if (frameData.nodeInstanceCount > 0u) {
        gpuCulling.recordReadback(cmd, currentFrame);
    }

    // 7. Compute visibility resolve (8x8): decodes visBuffer + depth -> §9.2 guide targets + resolvedColor
    {
        ZoneScopedN("VisResolve");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneVisResolve, *cmd, "GPU_VisResolve", gpuTrace);
#endif
        gbuffer.recordResolve(cmd, frameNumber, frameData.frameRootAddress(currentFrame), *visBuffer.image,
                              *depthAttachment.image);
    }
}

void Renderer::recordAsyncComputePasses(const vk::raii::CommandBuffer& cmd, bool onAsyncQueue)
{
    ZoneScoped;
    if (onAsyncQueue && device.capabilities.hasComputeOccupancyPriority) {
        // yield SMs to overlapping graphics VisRaster/VisResolve work on the graphics queue
        cmd.setComputeOccupancyPriorityNV(vk::ComputeOccupancyPriorityParametersNV{
            .occupancyPriority = asyncSettings.occupancyPriority,
            .occupancyThrottling = 0.0f,
        });
    }

    {
        ZoneScopedN("AsyncRtPrep");
        VkTracyContext* activeCtx = onAsyncQueue ? tracyComputeContext : tracyContext;
        ptlas.recordUpdate(cmd, currentFrame, frameData.frameRootAddress(currentFrame), activeCtx);
        rtxdi.recordLightWorld(cmd, frameNumber, frameData.frameRootAddress(currentFrame), onAsyncQueue, activeCtx);
    }

    if (onAsyncQueue && tracyComputeContext) {
        ZoneScopedN("TracyVkCollectCompute");
        tracyComputeContext->collect(cmd);
    }
}

void Renderer::recordPostRtLightingAndDenoise(const vk::raii::CommandBuffer& cmd)
{
    ZoneScoped;
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyContext != nullptr && tracyContext->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyContext->getHandle() : nullptr;
#endif

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};

    // 8. Primary-ray RT geometry debug pass (RtClusters / RtHitDistance) after PTLAS timeline join
    const bool runRtDebug = (debugView.view == DebugView::RtClusters || debugView.view == DebugView::RtHitDistance) &&
        (*rtDebugShader != nullptr) && gbuffer.isValid();
    if (runRtDebug) {
        ZoneScopedN("RtDebug");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneRtDebug, *cmd, "GPU_RtDebug", gpuTrace);
#endif
        const vk::Image resolvedImg = gbuffer.resolvedColorImage();
        const vk::ImageMemoryBarrier2 toWrite{
            .srcStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = resolvedImg,
            .subresourceRange = colorRange,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1u, .pImageMemoryBarriers = &toWrite});

        cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
        cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
        cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *rtDebugShader);

        const RtDebugPushData rtPush{.frameRoot = frameData.frameRootAddress(currentFrame)};
        cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0, .data = {.address = &rtPush, .size = sizeof(rtPush)}});
        cmd.dispatch(divCeil(renderExtent.width, 8u), divCeil(renderExtent.height, 8u), 1u);

        const vk::ImageMemoryBarrier2 toRead{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = resolvedImg,
            .subresourceRange = colorRange,
        };
        cmd.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1u, .pImageMemoryBarriers = &toRead});
    } else if ((directRunsThisFrame || indirectRunsThisFrame) && gbuffer.isValid()) {
        // 8b. RTXDI direct lighting (Streaming RIS / ReSTIR DI / Reference) after PTLAS & LightWorld timeline join
        if (directRunsThisFrame) {
            rtxdi.recordDirectLighting(cmd, currentFrame, frameNumber, frameData.frameRootAddress(currentFrame),
                                       gbuffer.resolvedColorImage(), tracyContext);
        }

        // 8b2. M4.1 full-resolution raw uncorrelated 1-bounce (or multi-bounce reference) indirect path tracing
        if (indirectRunsThisFrame) {
            const IndirectTraceInputs ptInputs{
                .frameRootAddress = frameData.frameRootAddress(currentFrame),
                .worldLightsAddress = rtxdi.worldLightsAddress(frameNumber),
                .nrcDataAddress = 0u,
                .renderExtent = renderExtent,
                .totalLightCount = rtxdi.totalLightCount(),
                .directRadianceSampled = directRunsThisFrame ? rtxdi.directRadianceSampledHeapIndex() : kNoneIndex,
                .resolvedColorImage = gbuffer.resolvedColorImage(),
                .sunToLight = rtxdi.activeSunToLightDir(),
                .sunRadiance = rtxdi.activeSunRadiance(),
                .demodExposure = rtxdi.settings.demodExposure,
                .directActive = directRunsThisFrame,
                .writeNrdDemod = runNrdThisFrame && (activeDenoiserMode != DenoiserMode::NrdReference),
                .writeDebugView = (debugView.view == DebugView::RtIndirect),
                .unbiasedAccumulation = runAccumThisFrame,
                .nrcActive = false,
                .nrcDirectCacheView = false,
            };
            indirectPt.recordTrace(cmd, ptInputs, tracyContext);
        }

        // 8c. Active denoiser (NRD or Accumulation runs inline; DLSS-RR runs in its own isolated primary cmdbuf)
        if (runNrdThisFrame) {
            const GBuffer::GuideView normG = gbuffer.normalRoughness(frameNumber);
            const GBuffer::GuideView motG = gbuffer.motion(frameNumber);
            const bool hasConf = directRunsThisFrame && rtxdi.hasConfidenceInputsThisFrame();
            const NrdEvalInputs nrdInputs{
                .frameRootAddress = frameData.frameRootAddress(currentFrame),
                .rawDiffHitDistSampled = directRunsThisFrame ? rtxdi.diffuseHitDistSampledHeapIndex() : kNoneIndex,
                .rawSpecHitDistSampled = directRunsThisFrame ? rtxdi.specularHitDistSampledHeapIndex() : kNoneIndex,
                .indirectDiffHitDistSampled =
                    indirectRunsThisFrame ? indirectPt.indirectDemodDiffSampledHeapIndex() : kNoneIndex,
                .indirectSpecHitDistSampled =
                    indirectRunsThisFrame ? indirectPt.indirectDemodSpecSampledHeapIndex() : kNoneIndex,
                .noisyColorSampled = activeNoisySampledIdx,
                .normalRoughnessImage = normG.image,
                .normalRoughnessView = normG.view,
                .motionImage = motG.image,
                .motionView = motG.view,
                .currLuminanceSampled = hasConf ? rtxdi.luminanceSampledHeapIndex(frameNumber) : kNoneIndex,
                .prevLuminanceSampled = hasConf ? rtxdi.prevLuminanceSampledHeapIndex(frameNumber) : kNoneIndex,
                .temporalSamplePosSampled = hasConf ? rtxdi.temporalSamplePosSampledHeapIndex() : kNoneIndex,
                .view = camera.cameraData.view,
                .prevView = camera.framePrevView,
                .proj = camera.cameraData.proj,
                .prevProj = camera.framePrevProj,
                .jitter = camera.cameraData.jitterOffset,
                .prevJitter = camera.cameraData.prevJitterOffset,
                .demodExposure = rtxdi.settings.demodExposure,
                .frameNumber = frameNumber,
                .historyValid = hasConf && rtxdi.hasConfidenceHistoryThisFrame(),
                .reset = denoiserResetNextFrame,
            };
            nrd.recordDenoise(cmd, currentFrame, nrdInputs, tracyContext);
        } else if (runAccumThisFrame) {
            recordAccumulate(cmd);
        }
    }
}

void Renderer::recordPostRtPreNrcTrain(const vk::raii::CommandBuffer& cmd)
{
    ZoneScoped;
    // Rebind engine descriptor heaps immediately after isolated NRC BeginFrame cmdbuf
    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);

    if (directRunsThisFrame && !nrcDirectCacheOnlyThisFrame) {
        rtxdi.recordDirectLighting(cmd, currentFrame, frameNumber, frameData.frameRootAddress(currentFrame),
                                   gbuffer.resolvedColorImage(), tracyContext);
    }

    if (indirectRunsThisFrame || nrcDirectCacheOnlyThisFrame) {
        const IndirectTraceInputs ptInputs{
            .frameRootAddress = frameData.frameRootAddress(currentFrame),
            .worldLightsAddress = rtxdi.worldLightsAddress(frameNumber),
            .nrcDataAddress = nrc.nrcDataAddress(currentFrame),
            .renderExtent = renderExtent,
            .totalLightCount = rtxdi.totalLightCount(),
            .directRadianceSampled = directRunsThisFrame ? rtxdi.directRadianceSampledHeapIndex() : kNoneIndex,
            .resolvedColorImage = gbuffer.resolvedColorImage(),
            .sunToLight = rtxdi.activeSunToLightDir(),
            .sunRadiance = rtxdi.activeSunRadiance(),
            .demodExposure = rtxdi.settings.demodExposure,
            .directActive = directRunsThisFrame && !nrcDirectCacheOnlyThisFrame,
            .writeNrdDemod = runNrdThisFrame && (activeDenoiserMode != DenoiserMode::NrdReference),
            .writeDebugView = (debugView.view == DebugView::RtIndirect),
            .unbiasedAccumulation = runAccumThisFrame,
            .nrcActive = true,
            .nrcDirectCacheView = nrcDirectCacheOnlyThisFrame,
        };
        indirectPt.recordTrace(cmd, ptInputs, tracyContext);
    }

    const NrcUpdateInputs updateInputs{
        .frameRootAddress = frameData.frameRootAddress(currentFrame),
        .worldLightsAddress = rtxdi.worldLightsAddress(frameNumber),
        .totalLightCount = rtxdi.totalLightCount(),
        .sunToLight = rtxdi.activeSunToLightDir(),
        .sunRadiance = rtxdi.activeSunRadiance(),
        .skyZenithColor = indirectPt.settings.sky.zenithColor,
        .skyHorizonColor = indirectPt.settings.sky.horizonColor,
        .skyIntensity = indirectPt.settings.sky.intensity,
        .maxBounceRadiance = indirectPt.settings.maxBounceRadiance,
        .skyEnabled = indirectPt.settings.sky.enabled,
        .enableFireflyClamp = indirectPt.settings.enableFireflyClamp,
    };
    nrc.recordUpdate(cmd, currentFrame, updateInputs, tracyContext);
}

void Renderer::recordPostNrcResolveAndDenoise(const vk::raii::CommandBuffer& cmd)
{
    ZoneScoped;
    const bool writeNrdDemod = runNrdThisFrame && (activeDenoiserMode != DenoiserMode::NrdReference);
    const NrcResolveInputs resolveInputs{
        .frameRootAddress = frameData.frameRootAddress(currentFrame),
        .renderExtent = renderExtent,
        .indirectRadianceImage = indirectRunsThisFrame ? indirectPt.indirectRadianceImage() : vk::Image{},
        .indirectRadianceStorage = indirectRunsThisFrame ? indirectPt.indirectRadianceStorageHeapIndex() : kNoneIndex,
        .combinedRadianceImage = indirectRunsThisFrame ? indirectPt.combinedRadianceImage() : vk::Image{},
        .combinedRadianceStorage = indirectRunsThisFrame ? indirectPt.combinedRadianceStorageHeapIndex() : kNoneIndex,
        .indirectDemodDiffImage =
            (indirectRunsThisFrame && writeNrdDemod) ? indirectPt.indirectDemodDiffImage() : vk::Image{},
        .indirectDemodDiffStorage =
            (indirectRunsThisFrame && writeNrdDemod) ? indirectPt.indirectDemodDiffStorageHeapIndex() : kNoneIndex,
        .indirectDemodSpecImage =
            (indirectRunsThisFrame && writeNrdDemod) ? indirectPt.indirectDemodSpecImage() : vk::Image{},
        .indirectDemodSpecStorage =
            (indirectRunsThisFrame && writeNrdDemod) ? indirectPt.indirectDemodSpecStorageHeapIndex() : kNoneIndex,
        .indirectDiffFracSampled =
            (indirectRunsThisFrame && writeNrdDemod) ? indirectPt.indirectDiffFracSampledHeapIndex() : kNoneIndex,
        .resolvedColorImage = gbuffer.resolvedColorImage(),
        .demodExposure = rtxdi.settings.demodExposure,
        .maxBounceRadiance = indirectPt.settings.maxBounceRadiance,
        .writeNrdDemod = writeNrdDemod,
        .writeDebugView = (debugView.view == DebugView::NrcCache || debugView.view == DebugView::RtIndirect),
        .directCacheView = nrcDirectCacheOnlyThisFrame,
        .enableFireflyClamp = indirectPt.settings.enableFireflyClamp,
    };
    nrc.recordResolve(cmd, currentFrame, resolveInputs, tracyContext);

    if (nrcDirectCacheOnlyThisFrame) {
        return;
    }

    if (runNrdThisFrame) {
        const GBuffer::GuideView normG = gbuffer.normalRoughness(frameNumber);
        const GBuffer::GuideView motG = gbuffer.motion(frameNumber);
        const bool hasConf = directRunsThisFrame && rtxdi.hasConfidenceInputsThisFrame();
        const NrdEvalInputs nrdInputs{
            .frameRootAddress = frameData.frameRootAddress(currentFrame),
            .rawDiffHitDistSampled = directRunsThisFrame ? rtxdi.diffuseHitDistSampledHeapIndex() : kNoneIndex,
            .rawSpecHitDistSampled = directRunsThisFrame ? rtxdi.specularHitDistSampledHeapIndex() : kNoneIndex,
            .indirectDiffHitDistSampled =
                indirectRunsThisFrame ? indirectPt.indirectDemodDiffSampledHeapIndex() : kNoneIndex,
            .indirectSpecHitDistSampled =
                indirectRunsThisFrame ? indirectPt.indirectDemodSpecSampledHeapIndex() : kNoneIndex,
            .noisyColorSampled = activeNoisySampledIdx,
            .normalRoughnessImage = normG.image,
            .normalRoughnessView = normG.view,
            .motionImage = motG.image,
            .motionView = motG.view,
            .currLuminanceSampled = hasConf ? rtxdi.luminanceSampledHeapIndex(frameNumber) : kNoneIndex,
            .prevLuminanceSampled = hasConf ? rtxdi.prevLuminanceSampledHeapIndex(frameNumber) : kNoneIndex,
            .temporalSamplePosSampled = hasConf ? rtxdi.temporalSamplePosSampledHeapIndex() : kNoneIndex,
            .view = camera.cameraData.view,
            .prevView = camera.framePrevView,
            .proj = camera.cameraData.proj,
            .prevProj = camera.framePrevProj,
            .jitter = camera.cameraData.jitterOffset,
            .prevJitter = camera.cameraData.prevJitterOffset,
            .demodExposure = rtxdi.settings.demodExposure,
            .frameNumber = frameNumber,
            .historyValid = hasConf && rtxdi.hasConfidenceHistoryThisFrame(),
            .reset = denoiserResetNextFrame,
        };
        nrd.recordDenoise(cmd, currentFrame, nrdInputs, tracyContext);
    } else if (runAccumThisFrame) {
        recordAccumulate(cmd);
    }
}

void Renderer::recordCompositeAndPresent(vk::raii::CommandBuffer& cmd, uint32_t imageIndex)
{
    ZoneScoped;
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyContext != nullptr && tracyContext->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyContext->getHandle() : nullptr;
#endif

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
    const bool isHiZDebug = (debugView.view == DebugView::HiZPyramid);

    // 8d. Compute auto exposure (256-bin log2 histogram + temporal adaptation -> DeviceOnly GpuExposure)
    if (activeDenoisedSampledIdx != kNoneIndex) {
        postProcessor.recordAutoExposure(cmd, currentFrame, activeDenoisedSampledIdx, swapChain.swapChainExtent,
                                         lastFrameDeltaSec, camera.cutThisFrame(), tracyContext);
    }

    // 9. Transition acquired swapchain image for final composite + ImGui
    {
        ZoneScopedN("TransitionSwapchain");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneTransitionSwapchain, *cmd, "GPU_TransitionSwapchain", gpuTrace);
#endif
        transitionImageLayout(&cmd, swapChain.swapChainImages[imageIndex], vk::ImageLayout::eUndefined,
                              vk::ImageLayout::eColorAttachmentOptimal, colorRange, VK_QUEUE_FAMILY_IGNORED,
                              VK_QUEUE_FAMILY_IGNORED, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                              vk::PipelineStageFlagBits2::eColorAttachmentOutput, vk::AccessFlagBits2::eNone,
                              vk::AccessFlagBits2::eColorAttachmentWrite);
    }

    // 9b. Display-resolution composite (exposure + AgX/ACES tonemap or debug view) + ImGui directly on swapchain
    {
        const vk::RenderingAttachmentInfo swapColorInfo{
            .imageView = swapChain.swapChainImageViews[imageIndex],
            .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
            .resolveMode = vk::ResolveModeFlagBits::eNone,
            .loadOp = vk::AttachmentLoadOp::eDontCare,
            .storeOp = vk::AttachmentStoreOp::eStore,
        };
        const vk::RenderingInfo compositeRenderingInfo{
            .renderArea = {.offset = {0, 0}, .extent = swapChain.swapChainExtent},
            .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &swapColorInfo,
            .pDepthAttachment = nullptr,
        };

        cmd.beginRendering(compositeRenderingInfo);
        // Rebind engine resource + sampler heaps immediately (required after isolated NGX DLSS-RR evaluation)
        cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
        cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
        if (isHiZDebug) {
            hizPyramid.drawDebug(cmd, shaderObjects, frameData.frameRootAddress(currentFrame),
                                 swapChain.swapChainExtent, vk::SampleCountFlagBits::e1);
        } else {
            postProcessor.recordComposite(cmd, shaderObjects, frameData.frameRootAddress(currentFrame),
                                          swapChain.swapChainExtent, tracyContext);
        }
#if ENGINE_ENABLE_IMGUI
        if (imguiEnabled) {
            ZoneScopedN("RenderImGui");
    #ifdef TRACY_ENABLE
            TracyVkNamedZone(gpuCtx, gpuZoneImGui, *cmd, "GPU_ImGui", gpuTrace);
    #endif
            if (ImGui::GetDrawData() != nullptr) {
                ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), *cmd);
            }
        }
#endif
        cmd.endRendering();
    }

    // 10. Transition swapchain image to present (or copy for automated checks first)
    {
        ZoneScopedN("TransitionToPresent");
#ifdef TRACY_ENABLE
        TracyVkNamedZone(gpuCtx, gpuZoneTransitionToPresent, *cmd, "GPU_TransitionToPresent", gpuTrace);
#endif
        if (pendingSwapchainCopyBuffer) {
            const vk::Buffer dstBuffer = pendingSwapchainCopyBuffer;
            pendingSwapchainCopyBuffer = nullptr;

            transitionImageLayout(&cmd, swapChain.swapChainImages[imageIndex], vk::ImageLayout::eColorAttachmentOptimal,
                                  vk::ImageLayout::eTransferSrcOptimal, colorRange, VK_QUEUE_FAMILY_IGNORED,
                                  VK_QUEUE_FAMILY_IGNORED, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                  vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eColorAttachmentWrite,
                                  vk::AccessFlagBits2::eTransferRead);

            const vk::BufferImageCopy region{
                .bufferOffset = 0,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                     .mipLevel = 0,
                                     .baseArrayLayer = 0,
                                     .layerCount = 1},
                .imageOffset = {0, 0, 0},
                .imageExtent = {swapChain.swapChainExtent.width, swapChain.swapChainExtent.height, 1}};
            cmd.copyImageToBuffer(swapChain.swapChainImages[imageIndex], vk::ImageLayout::eTransferSrcOptimal,
                                  dstBuffer, region);

            transitionImageLayout(&cmd, swapChain.swapChainImages[imageIndex], vk::ImageLayout::eTransferSrcOptimal,
                                  vk::ImageLayout::ePresentSrcKHR, colorRange, VK_QUEUE_FAMILY_IGNORED,
                                  VK_QUEUE_FAMILY_IGNORED, vk::PipelineStageFlagBits2::eCopy,
                                  vk::PipelineStageFlagBits2::eNone, vk::AccessFlagBits2::eTransferRead, {});
        } else {
            transitionImageLayout(&cmd, swapChain.swapChainImages[imageIndex], vk::ImageLayout::eColorAttachmentOptimal,
                                  vk::ImageLayout::ePresentSrcKHR, colorRange, VK_QUEUE_FAMILY_IGNORED,
                                  VK_QUEUE_FAMILY_IGNORED, vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                  vk::PipelineStageFlagBits2::eNone, vk::AccessFlagBits2::eColorAttachmentWrite, {});
        }
    }

    if (tracyContext) {
        ZoneScopedN("TracyVkCollect");
        tracyContext->collect(cmd);
    }
}

void Renderer::waitIdle() const { device.vkdevice.waitIdle(); }
