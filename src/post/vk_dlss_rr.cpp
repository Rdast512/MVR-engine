#include "vk_dlss_rr.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#include <glm/gtc/type_ptr.hpp>

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

// clang-format off
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_defs_dlssd.h>
#include <nvsdk_ngx_params_dlssd.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>
// clang-format on

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <string>

namespace
{
    constexpr char kNgxProjectId[] = "8c2b4f36-2a5e-4d1b-9e4c-3f7a6b0d1e52";
    constexpr char kNgxEngineVersion[] = "0";

    [[nodiscard]] NVSDK_NGX_PerfQuality_Value toNgxPerfQuality(DlssQuality quality) noexcept
    {
        switch (quality) {
        case DlssQuality::Dlaa:
            return NVSDK_NGX_PerfQuality_Value_DLAA;
        case DlssQuality::Quality:
            return NVSDK_NGX_PerfQuality_Value_MaxQuality;
        case DlssQuality::Balanced:
            return NVSDK_NGX_PerfQuality_Value_Balanced;
        case DlssQuality::Performance:
            return NVSDK_NGX_PerfQuality_Value_MaxPerf;
        case DlssQuality::UltraPerformance:
            return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
        }
        return NVSDK_NGX_PerfQuality_Value_MaxQuality;
    }

    void NVSDK_CONV logNgxCallback(const char* message, NVSDK_NGX_Logging_Level /*level*/,
                                   NVSDK_NGX_Feature /*sourceComponent*/)
    {
        if (message == nullptr) {
            return;
        }
        std::string_view text(message);
        while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
            text.remove_suffix(1);
        }
        if (!text.empty()) {
            logInfo(std::string(text), "NGX");
        }
    }

    [[nodiscard]] std::wstring executableDirectoryWide()
    {
#ifdef _WIN32
        std::array<wchar_t, 4096> buf{};
        const DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (len > 0 && len < buf.size()) {
            return std::filesystem::path(std::wstring_view(buf.data(), len)).parent_path().wstring();
        }
#endif
        return std::filesystem::current_path().wstring();
    }

    [[nodiscard]] std::string ngxResultString(NVSDK_NGX_Result result)
    {
        const wchar_t* wide = GetNGXResultAsString(result);
        if (wide == nullptr) {
            return std::format("0x{:08X}", static_cast<uint32_t>(result));
        }
        std::string out;
        for (const wchar_t* p = wide; *p != L'\0'; ++p) {
            out.push_back((*p >= 0 && *p <= 127) ? static_cast<char>(*p) : '?');
        }
        return out;
    }

    [[nodiscard]] NVSDK_NGX_Resource_VK makeNgxImageResource(vk::Image image, vk::ImageView view, vk::Format format,
                                                             vk::Extent2D extent, vk::ImageAspectFlags aspect,
                                                             bool readWrite) noexcept
    {
        const VkImageSubresourceRange range{
            .aspectMask = static_cast<VkImageAspectFlags>(aspect),
            .baseMipLevel = 0u,
            .levelCount = 1u,
            .baseArrayLayer = 0u,
            .layerCount = 1u,
        };
        return NVSDK_NGX_Create_ImageView_Resource_VK(static_cast<VkImageView>(view), static_cast<VkImage>(image),
                                                      range, static_cast<VkFormat>(format), extent.width, extent.height,
                                                      readWrite);
    }
} // namespace

DlssRayReconstruction::DlssRayReconstruction(const Device& deviceIn, const VkAllocator& allocatorIn,
                                             DescriptorManager& descriptorManagerIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn)
{
}

DlssRayReconstruction::~DlssRayReconstruction()
{
    releaseFeature();
    shutdownNgx();
}

void DlssRayReconstruction::createIsolationState()
{
    const vk::DescriptorSetLayoutCreateInfo setLayoutInfo{.bindingCount = 0u, .pBindings = nullptr};
    emptySetLayout = vk::raii::DescriptorSetLayout(device.vkdevice, setLayoutInfo);

    const vk::DescriptorSetLayout rawLayout = *emptySetLayout;
    const vk::PipelineLayoutCreateInfo pipeLayoutInfo{.setLayoutCount = 1u, .pSetLayouts = &rawLayout};
    emptyPipelineLayout = vk::raii::PipelineLayout(device.vkdevice, pipeLayoutInfo);

    const vk::DescriptorPoolSize dummyPoolSize{.type = vk::DescriptorType::eStorageImage, .descriptorCount = 1u};
    const vk::DescriptorPoolCreateInfo poolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = 1u,
        .poolSizeCount = 1u,
        .pPoolSizes = &dummyPoolSize,
    };
    emptyDescPool = vk::raii::DescriptorPool(device.vkdevice, poolInfo);

    const vk::DescriptorSetAllocateInfo allocInfo{
        .descriptorPool = *emptyDescPool,
        .descriptorSetCount = 1u,
        .pSetLayouts = &rawLayout,
    };
    auto sets = vk::raii::DescriptorSets(device.vkdevice, allocInfo);
    emptyDescSet = std::move(sets.front());
}

bool DlssRayReconstruction::init()
{
    ZoneScopedN("DlssRayReconstruction::init");
    if (ngxInitialized) {
        return available;
    }

    if (!device.capabilities.hasBinaryImport || !device.capabilities.hasImageViewHandle) {
        logWarn(std::format("DLSS-RR unavailable: missing NVX extensions (binaryImport={} imageViewHandle={})",
                            device.capabilities.hasBinaryImport, device.capabilities.hasImageViewHandle),
                "DLSS-RR");
        return false;
    }

    const std::wstring exeDir = executableDirectoryWide();

    NVSDK_NGX_FeatureCommonInfo commonInfo{};
    commonInfo.LoggingInfo.LoggingCallback = &logNgxCallback;
    commonInfo.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;
    commonInfo.LoggingInfo.DisableOtherLoggingSinks = true;

    // Use Vulkan loader's C entry points directly (vk::raii dispatchers do not store vkGetInstanceProcAddr)
    NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_Init_with_ProjectID(
        kNgxProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, kNgxEngineVersion, exeDir.c_str(),
        static_cast<VkInstance>(*device.instance), static_cast<VkPhysicalDevice>(*device.physicalDevice),
        static_cast<VkDevice>(*device.vkdevice), vkGetInstanceProcAddr, vkGetDeviceProcAddr, &commonInfo,
        NVSDK_NGX_Version_API);
    if (NVSDK_NGX_FAILED(res)) {
        logWarn(std::format("NVSDK_NGX_VULKAN_Init_with_ProjectID failed: {}", ngxResultString(res)), "DLSS-RR");
        return false;
    }
    ngxInitialized = true;

    res = NVSDK_NGX_VULKAN_GetCapabilityParameters(&ngxParams);
    if (NVSDK_NGX_FAILED(res) || ngxParams == nullptr) {
        logWarn(std::format("NVSDK_NGX_VULKAN_GetCapabilityParameters failed: {}", ngxResultString(res)), "DLSS-RR");
        shutdownNgx();
        return false;
    }

    // Always use NGX C API (NVSDK_NGX_Parameter_*) rather than C++ vtable methods: MSVC vs gnu overload vtable layout
    // differs
    int dlssdAvailable = 0;
    const NVSDK_NGX_Result availRes =
        NVSDK_NGX_Parameter_GetI(ngxParams, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &dlssdAvailable);
    if (NVSDK_NGX_FAILED(availRes) || dlssdAvailable == 0) {
        logWarn(std::format("DLSS-RR (SuperSamplingDenoising) not available on this GPU/driver (res={}, flag={})",
                            ngxResultString(availRes), dlssdAvailable),
                "DLSS-RR");
        shutdownNgx();
        return false;
    }

    createIsolationState();
    available = true;
    logInfo("NGX DLSS-RR initialized and available", "DLSS-RR");
    return true;
}

vk::Extent2D DlssRayReconstruction::queryOptimalRenderExtent(vk::Extent2D displayExtent, DlssQuality quality) const
{
    if (!available || ngxParams == nullptr || displayExtent.width == 0u || displayExtent.height == 0u) {
        return displayExtent;
    }

    void* callbackPtr = nullptr;
    NVSDK_NGX_Result res =
        NVSDK_NGX_Parameter_GetVoidPointer(ngxParams, NVSDK_NGX_Parameter_DLSSDOptimalSettingsCallback, &callbackPtr);
    if (NVSDK_NGX_FAILED(res) || callbackPtr == nullptr) {
        logWarn(std::format("DLSSDOptimalSettingsCallback unavailable ({}), falling back to native extent",
                            ngxResultString(res)),
                "DLSS-RR");
        return displayExtent;
    }

    NVSDK_NGX_Parameter_SetUI(ngxParams, NVSDK_NGX_Parameter_Width, displayExtent.width);
    NVSDK_NGX_Parameter_SetUI(ngxParams, NVSDK_NGX_Parameter_Height, displayExtent.height);
    NVSDK_NGX_Parameter_SetI(ngxParams, NVSDK_NGX_Parameter_PerfQualityValue,
                             static_cast<int>(toNgxPerfQuality(quality)));
    NVSDK_NGX_Parameter_SetI(ngxParams, NVSDK_NGX_Parameter_RTXValue, 0);

    const auto callback = reinterpret_cast<PFN_NVSDK_NGX_DLSS_GetOptimalSettingsCallback>(callbackPtr);
    res = callback(ngxParams);

    unsigned int optW = 0u;
    unsigned int optH = 0u;
    if (NVSDK_NGX_SUCCEED(res)) {
        NVSDK_NGX_Parameter_GetUI(ngxParams, NVSDK_NGX_Parameter_OutWidth, &optW);
        NVSDK_NGX_Parameter_GetUI(ngxParams, NVSDK_NGX_Parameter_OutHeight, &optH);
    }
    if (NVSDK_NGX_FAILED(res) || optW == 0u || optH == 0u) {
        logWarn(std::format("DLSSDOptimalSettingsCallback failed ({}), falling back to native extent",
                            ngxResultString(res)),
                "DLSS-RR");
        return displayExtent;
    }

    return vk::Extent2D{std::clamp(optW, 1u, displayExtent.width), std::clamp(optH, 1u, displayExtent.height)};
}

void DlssRayReconstruction::destroyOutputImage() noexcept
{
    if (outputSampledIdx != kNoneIndex) {
        descriptorManager.freeImageDescriptor(outputSampledIdx);
        outputSampledIdx = kNoneIndex;
    }
    outputView = nullptr;
    destroyVmaImage(allocator.allocator, outputImage, outputMemory);
}

void DlssRayReconstruction::createOutputImage(vk::Extent2D extent)
{
    destroyOutputImage();
    allocator.createImage2D(
        extent.width, extent.height, 1u, vk::SampleCountFlagBits::e1, vk::Format::eR16G16B16A16Sfloat,
        vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferSrc,
        outputImage, outputMemory, "DlssRROutputMemory");
    setDebugName(device.vkdevice, outputImage, "DlssRROutput");

    const vk::ImageViewCreateInfo viewInfo{
        .image = *outputImage,
        .viewType = vk::ImageViewType::e2D,
        .format = vk::Format::eR16G16B16A16Sfloat,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                             .baseMipLevel = 0u,
                             .levelCount = 1u,
                             .baseArrayLayer = 0u,
                             .layerCount = 1u},
    };
    outputView = vk::raii::ImageView(device.vkdevice, viewInfo);
    outputSampledIdx = descriptorManager.writeImageDescriptor(viewInfo, vk::DescriptorType::eSampledImage,
                                                              vk::ImageLayout::eShaderReadOnlyOptimal);
}

void DlssRayReconstruction::releaseFeature()
{
    if (dlssdHandle != nullptr) {
        if (ngxParams != nullptr) {
            NVSDK_NGX_Parameter_SetI(ngxParams, NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 1);
        }
        const NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_ReleaseFeature(dlssdHandle);
        if (NVSDK_NGX_FAILED(res)) {
            logWarn(std::format("NVSDK_NGX_VULKAN_ReleaseFeature failed: {}", ngxResultString(res)), "DLSS-RR");
        }
        dlssdHandle = nullptr;
    }
    destroyOutputImage();
    activeRenderExtent = vk::Extent2D{0u, 0u};
    activeDisplayExtent = vk::Extent2D{0u, 0u};
}

void DlssRayReconstruction::shutdownNgx() noexcept
{
    emptyDescSet = nullptr;
    emptyDescPool = nullptr;
    emptyPipelineLayout = nullptr;
    emptySetLayout = nullptr;

    if (ngxParams != nullptr) {
        NVSDK_NGX_VULKAN_DestroyParameters(ngxParams);
        ngxParams = nullptr;
    }
    if (ngxInitialized) {
        NVSDK_NGX_VULKAN_Shutdown1(static_cast<VkDevice>(*device.vkdevice));
        ngxInitialized = false;
    }
    available = false;
}

bool DlssRayReconstruction::configure(vk::Extent2D displayExtent, DlssQuality quality,
                                      vk::raii::CommandBuffer& oneTimeCmd)
{
    ZoneScopedN("DlssRayReconstruction::configure");
    if (!available || ngxParams == nullptr || displayExtent.width == 0u || displayExtent.height == 0u) {
        return false;
    }

    if (dlssdHandle != nullptr && displayExtent == activeDisplayExtent && quality == currentQuality) {
        return true;
    }

    releaseFeature();

    const vk::Extent2D optRender = queryOptimalRenderExtent(displayExtent, quality);
    createOutputImage(displayExtent);

    NVSDK_NGX_DLSSD_Create_Params createParams{};
    createParams.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
    createParams.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
    createParams.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_HW;
    createParams.InWidth = optRender.width;
    createParams.InHeight = optRender.height;
    createParams.InTargetWidth = displayExtent.width;
    createParams.InTargetHeight = displayExtent.height;
    // Reverse-Z hardware D32_SFLOAT depth + HDR linear noisy color + unjittered low-res motion vectors
    createParams.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
        NVSDK_NGX_DLSS_Feature_Flags_DepthInverted;
    createParams.InPerfQualityValue = toNgxPerfQuality(quality);

    // Default transformer preset (D/E/F automatic selection by driver)
    const unsigned int preset = NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default;
    NVSDK_NGX_Parameter_SetUI(ngxParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA, preset);
    NVSDK_NGX_Parameter_SetUI(ngxParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality, preset);
    NVSDK_NGX_Parameter_SetUI(ngxParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced, preset);
    NVSDK_NGX_Parameter_SetUI(ngxParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance, preset);
    NVSDK_NGX_Parameter_SetUI(ngxParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance,
                              preset);

    oneTimeCmd.reset();
    oneTimeCmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    // Switch driver away from VK_EXT_descriptor_heap before NGX records internal setup passes
    oneTimeCmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *emptyPipelineLayout, 0u, *emptyDescSet, nullptr);
    const NVSDK_NGX_Result res =
        NGX_VULKAN_CREATE_DLSSD_EXT1(static_cast<VkDevice>(*device.vkdevice), static_cast<VkCommandBuffer>(*oneTimeCmd),
                                     0x1u, 0x1u, &dlssdHandle, ngxParams, &createParams);
    submitAndWait(oneTimeCmd, device.graphicsQueue);

    if (NVSDK_NGX_FAILED(res) || dlssdHandle == nullptr) {
        logError(std::format("NGX_VULKAN_CREATE_DLSSD_EXT1 failed: {}", ngxResultString(res)), "DLSS-RR");
        destroyOutputImage();
        return false;
    }

    activeRenderExtent = optRender;
    activeDisplayExtent = displayExtent;
    currentQuality = quality;
    logInfo(std::format("DLSS-RR feature created: {}x{} -> {}x{} ({})", activeRenderExtent.width,
                        activeRenderExtent.height, activeDisplayExtent.width, activeDisplayExtent.height,
                        dlssQualityName(quality)),
            "DLSS-RR");
    return true;
}

void DlssRayReconstruction::recordEvaluate(const vk::raii::CommandBuffer& isolatedCmd, const DlssEvalInputs& inputs,
                                           [[maybe_unused]] VkTracyContext* tracyCtx) const
{
    if (!isReady()) {
        return;
    }

    ZoneScopedN("DlssRR");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneDlssRR, *isolatedCmd, "GPU_DlssRR", gpuTrace);
#endif

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
    const vk::ImageSubresourceRange depthRange{vk::ImageAspectFlagBits::eDepth, 0u, 1u, 0u, 1u};
    const std::array<vk::ImageMemoryBarrier2, 2> preBarriers = {
        vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageWrite | vk::AccessFlagBits2::eShaderStorageRead,
            .oldLayout = vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *outputImage,
            .subresourceRange = colorRange,
        },
        // NGX expects read-only sampled inputs in SHADER_READ_ONLY_OPTIMAL (vis_resolve leaves depth in
        // DEPTH_STENCIL_READ_ONLY)
        vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
            .oldLayout = vk::ImageLayout::eDepthStencilReadOnlyOptimal,
            .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = inputs.depthImage,
            .subresourceRange = depthRange,
        },
    };
    // Serialize prior frame's internal NGX buffer/image writes against this frame's NGX evaluate (in-flight frames)
    const vk::MemoryBarrier2 ngxSyncBarrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eTransfer | vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eTransfer | vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
    };
    isolatedCmd.pipelineBarrier2(vk::DependencyInfo{
        .memoryBarrierCount = 1u,
        .pMemoryBarriers = &ngxSyncBarrier,
        .imageMemoryBarrierCount = static_cast<uint32_t>(preBarriers.size()),
        .pImageMemoryBarriers = preBarriers.data(),
    });

    NVSDK_NGX_Resource_VK colorIn =
        makeNgxImageResource(inputs.noisyColorImage, inputs.noisyColorView, inputs.noisyColorFormat, activeRenderExtent,
                             vk::ImageAspectFlagBits::eColor, false);
    NVSDK_NGX_Resource_VK colorOut = makeNgxImageResource(*outputImage, *outputView, vk::Format::eR16G16B16A16Sfloat,
                                                          activeDisplayExtent, vk::ImageAspectFlagBits::eColor, true);
    NVSDK_NGX_Resource_VK depthIn = makeNgxImageResource(inputs.depthImage, inputs.depthView, inputs.depthFormat,
                                                         activeRenderExtent, vk::ImageAspectFlagBits::eDepth, false);
    NVSDK_NGX_Resource_VK diffuseIn =
        makeNgxImageResource(inputs.diffuseAlbedoImage, inputs.diffuseAlbedoView, inputs.diffuseAlbedoFormat,
                             activeRenderExtent, vk::ImageAspectFlagBits::eColor, false);
    NVSDK_NGX_Resource_VK specIn =
        makeNgxImageResource(inputs.specAlbedoImage, inputs.specAlbedoView, inputs.specAlbedoFormat, activeRenderExtent,
                             vk::ImageAspectFlagBits::eColor, false);
    NVSDK_NGX_Resource_VK normalRoughIn =
        makeNgxImageResource(inputs.normalRoughnessImage, inputs.normalRoughnessView, inputs.normalRoughnessFormat,
                             activeRenderExtent, vk::ImageAspectFlagBits::eColor, false);
    NVSDK_NGX_Resource_VK motionIn = makeNgxImageResource(inputs.motionImage, inputs.motionView, inputs.motionFormat,
                                                          activeRenderExtent, vk::ImageAspectFlagBits::eColor, false);
    NVSDK_NGX_Resource_VK specHitDistIn{};
    const bool hasSpecHitDist = (inputs.specHitDistImage != vk::Image{} && inputs.specHitDistView != vk::ImageView{});
    if (hasSpecHitDist) {
        specHitDistIn = makeNgxImageResource(inputs.specHitDistImage, inputs.specHitDistView, inputs.specHitDistFormat,
                                             activeRenderExtent, vk::ImageAspectFlagBits::eColor, false);
    }

    NVSDK_NGX_VK_DLSSD_Eval_Params evalParams{};
    evalParams.pInColor = &colorIn;
    evalParams.pInOutput = &colorOut;
    evalParams.pInDepth = &depthIn;
    evalParams.pInMotionVectors = &motionIn;
    evalParams.pInDiffuseAlbedo = &diffuseIn;
    evalParams.pInSpecularAlbedo = &specIn;
    evalParams.pInNormals = &normalRoughIn;
    evalParams.pInRoughness = &normalRoughIn;
    if (hasSpecHitDist) {
        evalParams.pInSpecularHitDistance = &specHitDistIn;
    }

    // NGX expects the pixel shift applied to projection (-jitter when primary samples are at pixel + jitter)
    evalParams.InJitterOffsetX = -inputs.jitterOffset.x;
    evalParams.InJitterOffsetY = -inputs.jitterOffset.y;
    evalParams.InMVScaleX = 1.0f;
    evalParams.InMVScaleY = 1.0f;
    evalParams.InRenderSubrectDimensions.Width = activeRenderExtent.width;
    evalParams.InRenderSubrectDimensions.Height = activeRenderExtent.height;
    evalParams.InReset = inputs.reset ? 1 : 0;

    // GLM column-major right-multiply == NGX row-major left-multiply ((M^T)^T = M)
    evalParams.pInWorldToViewMatrix = const_cast<float*>(glm::value_ptr(inputs.worldToView));
    evalParams.pInViewToClipMatrix = const_cast<float*>(glm::value_ptr(inputs.viewToClip));

    // M3 §4: bind empty legacy descriptor set with a real 1-set pipeline layout before NGX evaluate
    isolatedCmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *emptyPipelineLayout, 0u, *emptyDescSet, nullptr);

    const NVSDK_NGX_Result res =
        NGX_VULKAN_EVALUATE_DLSSD_EXT(static_cast<VkCommandBuffer>(*isolatedCmd), dlssdHandle, ngxParams, &evalParams);
    if (NVSDK_NGX_FAILED(res)) {
        logError(std::format("NGX_VULKAN_EVALUATE_DLSSD_EXT failed: {}", ngxResultString(res)), "DLSS-RR");
    }

    const vk::ImageMemoryBarrier2 outToRead{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eFragmentShader | vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
        .oldLayout = vk::ImageLayout::eGeneral,
        .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = *outputImage,
        .subresourceRange = colorRange,
    };
    isolatedCmd.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1u, .pImageMemoryBarriers = &outToRead});
}
