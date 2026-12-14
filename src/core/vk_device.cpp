/**
 * @file vk_device.cpp
 * @brief Vulkan device management: instance, physical-device selection, logical device, and queue setup.
 *
 * This translation unit implements the full Vulkan device initialisation pipeline:
 *   - Vulkan instance creation with SDL3 WSI extensions and optional validation
 *   - VK_EXT_debug_utils messenger registration for validation layer output
 *   - Window-surface creation via SDL3
 *   - Physical-device selection: required extensions/features, then scoring
 *   - Logical-device creation with an exhaustive feature chain (Vulkan 1.1–1.4 +
 *     ray-tracing, mesh shaders, shader objects, present-timing, etc.)
 *   - Queue family resolution with fallback strategies for transfer and compute
 */
#include "vk_device.hpp"
#include <array>
#include <bit>
#include <format>
#include <optional>
#include <span>
#include <string_view>
#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "vulkan/vulkan.hpp"

namespace
{
    // Requested when enableValidationLayers is true.
    constexpr std::array kValidationLayers = {"VK_LAYER_KHRONOS_validation"};

    // Promoted-to-core extensions are enabled through Vulkan1xFeatures and must not be listed here,
    // see docs/vulkan_extensions_reference.md "Promoted-to-Core Features".
    // Newer driver-gated extensions are appended in createLogicalDevice when supported.
    constexpr std::array kRequiredDeviceExtensions = {
        // KHR
        vk::KHRSwapchainExtensionName,
        vk::KHRMaintenance7ExtensionName,
        vk::KHRMaintenance8ExtensionName,
        vk::KHRMaintenance9ExtensionName,
        vk::KHRMaintenance10ExtensionName,
        vk::KHRDeferredHostOperationsExtensionName, // required by KHR_acceleration_structure
        vk::KHRAccelerationStructureExtensionName,
        vk::KHRRayTracingPipelineExtensionName,
        vk::KHRRayQueryExtensionName,
        vk::KHRRayTracingMaintenance1ExtensionName,
        vk::KHRRayTracingPositionFetchExtensionName,
        vk::KHRSwapchainMaintenance1ExtensionName,
        vk::KHRPresentId2ExtensionName, // required by EXT_present_timing and KHR_present_wait2
        vk::KHRPresentWait2ExtensionName,
        vk::KHRCalibratedTimestampsExtensionName, // required by EXT_present_timing
        vk::KHRPresentModeFifoLatestReadyExtensionName,
        vk::KHRCopyMemoryIndirectExtensionName,
        vk::KHRShaderUntypedPointersExtensionName,
        vk::KHRDeviceAddressCommandsExtensionName,
        vk::KHRRobustness2ExtensionName, // shader objects take no VkPipelineRobustnessCreateInfo
        vk::KHRFragmentShaderBarycentricExtensionName, // mesh_debug edge overlay
        vk::KHRShaderMaximalReconvergenceExtensionName,
        vk::KHRShaderSubgroupUniformControlFlowExtensionName,
        vk::KHRDepthClampZeroOneExtensionName,
        // EXT
        vk::EXTOpacityMicromapExtensionName,
        vk::EXTMemoryBudgetExtensionName,
        vk::EXTMemoryPriorityExtensionName,
        vk::EXTMemoryDecompressionExtensionName,
        vk::EXTDescriptorHeapExtensionName,
        vk::EXTMeshShaderExtensionName,
        vk::EXTDeviceGeneratedCommandsExtensionName,
        vk::EXTPageableDeviceLocalMemoryExtensionName,
        vk::EXTShaderObjectExtensionName,
        vk::EXTPresentTimingExtensionName,
        vk::EXTRayTracingInvocationReorderExtensionName,
        vk::EXTExtendedDynamicState3ExtensionName,
        vk::EXTShaderImageAtomicInt64ExtensionName,
        vk::EXTImageViewMinLodExtensionName,
        vk::EXTDynamicRenderingUnusedAttachmentsExtensionName,
        // NV (RTX Mega Geometry: required for unified static/LOD/streaming/animated CLAS + PTLAS)
        vk::NVClusterAccelerationStructureExtensionName,
        vk::NVPartitionedAccelerationStructureExtensionName,
    };

    using QueueFamilyChain =
        vk::StructureChain<vk::QueueFamilyProperties2, vk::QueueFamilyOwnershipTransferPropertiesKHR>;

    [[nodiscard]] bool isExtensionSupported(const std::vector<vk::ExtensionProperties>& available,
                                            std::string_view name)
    {
        return std::ranges::any_of(available, [name](const vk::ExtensionProperties& extension)
                                   { return name == extension.extensionName.data(); });
    }

    // Comma-separated list of unmet requirements; empty when the GPU is usable.
    // Other feature bits are still enforced by vkCreateDevice.
    [[nodiscard]] std::string missingRequirements(const vk::raii::PhysicalDevice& device)
    {
        std::string missing;
        const auto append = [&missing](std::string_view requirement)
        { missing += std::format("{}{}", missing.empty() ? "" : ", ", requirement); };

        const std::vector<vk::ExtensionProperties> available = device.enumerateDeviceExtensionProperties();
        for (const char* extension : kRequiredDeviceExtensions) {
            if (!isExtensionSupported(available, extension)) {
                append(extension);
            }
        }
        // the descriptor heap feature struct may only be queried when its extension exists
        if (isExtensionSupported(available, vk::EXTDescriptorHeapExtensionName) &&
            !device.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceDescriptorHeapFeaturesEXT>()
                 .get<vk::PhysicalDeviceDescriptorHeapFeaturesEXT>()
                 .descriptorHeap) {
            append("descriptorHeap");
        }
        const vk::PhysicalDeviceMemoryProperties memProps = device.getMemoryProperties2().memoryProperties;
        constexpr vk::MemoryPropertyFlags kRebarFlags = vk::MemoryPropertyFlagBits::eDeviceLocal |
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
        bool hasRebarMemory = false;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((memProps.memoryTypes[i].propertyFlags & kRebarFlags) == kRebarFlags) {
                hasRebarMemory = true;
                break;
            }
        }
        if (!hasRebarMemory) {
            append("ReBAR (DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT)");
        }
        return missing;
    }

    // First family accepted by the predicate (index, flags).
    template <typename Predicate>
    [[nodiscard]] std::optional<uint32_t> findFamilyIf(std::span<const vk::QueueFamilyProperties> families,
                                                       Predicate accept)
    {
        for (uint32_t family = 0; family < families.size(); ++family) {
            if (accept(family, families[family].queueFlags)) {
                return family;
            }
        }
        return std::nullopt;
    }

    // First family with all required flags and none of the excluded ones.
    [[nodiscard]] std::optional<uint32_t> findFamily(std::span<const vk::QueueFamilyProperties> families,
                                                     vk::QueueFlags required, vk::QueueFlags excluded = {})
    {
        return findFamilyIf(families, [=](uint32_t, vk::QueueFlags flags)
                            { return (flags & required) == required && !(flags & excluded); });
    }

    void logQueueFamilies(std::span<const QueueFamilyChain> chains)
    {
        for (uint32_t family = 0; family < chains.size(); ++family) {
            const vk::QueueFamilyProperties& properties =
                chains[family].get<vk::QueueFamilyProperties2>().queueFamilyProperties;
            const uint32_t transferTargets =
                chains[family].get<vk::QueueFamilyOwnershipTransferPropertiesKHR>().optimalImageTransferToQueueFamilies;
            std::string targets;
            for (uint32_t target = 0; target < 32; ++target) {
                if (transferTargets & (1u << target)) {
                    targets += std::format("{}{}", targets.empty() ? "" : ",", target);
                }
            }
            logInfo(std::format("Queue family {}: count={} flags={} optimalImageTransferTo=[{}]", family,
                                properties.queueCount, vk::to_string(properties.queueFlags), targets),
                    "Device");
        }
    }
    static VKAPI_ATTR vk::Bool32 VKAPI_CALL debugCallback(vk::DebugUtilsMessageSeverityFlagBitsEXT severity,
                                                          vk::DebugUtilsMessageTypeFlagsEXT type,
                                                          const vk::DebugUtilsMessengerCallbackDataEXT* pCallbackData,
                                                          void*)
    {
        const char* message =
            (pCallbackData != nullptr && pCallbackData->pMessage != nullptr) ? pCallbackData->pMessage : "(null)";
        const char* idName = (pCallbackData != nullptr && pCallbackData->pMessageIdName != nullptr &&
                              *pCallbackData->pMessageIdName != '\0')
            ? pCallbackData->pMessageIdName
            : nullptr;
        const std::string text = (idName != nullptr) ? std::format("[{}] [{}] {}", vk::to_string(type), idName, message)
                                                     : std::format("[{}] {}", vk::to_string(type), message);
        if (severity == vk::DebugUtilsMessageSeverityFlagBitsEXT::eError) {
            logError(text, "Validation");
        } else if (severity == vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning) {
            logWarn(text, "Validation");
        } else {
            logDebug(text, "Validation");
        }
        return vk::False;
    }

    [[nodiscard]] vk::DebugUtilsMessengerCreateInfoEXT makeDebugMessengerCreateInfo()
    {
        // all severities excluding eInfo, all message categories
        constexpr vk::DebugUtilsMessageSeverityFlagsEXT severityFlags =
            vk::DebugUtilsMessageSeverityFlagBitsEXT::eVerbose | vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
            vk::DebugUtilsMessageSeverityFlagBitsEXT::eError;
        constexpr vk::DebugUtilsMessageTypeFlagsEXT messageTypeFlags = vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
            vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance | vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation;
        return {.messageSeverity = severityFlags, .messageType = messageTypeFlags, .pfnUserCallback = &debugCallback};
    }
} // namespace


Device::Device(SDL_Window* window, bool enableValidationLayers) :
    window(window), enableValidationLayers(enableValidationLayers)
{
}

void Device::init()
{
    createInstance();
    setupDebugMessenger();
    createSurface();
    pickPhysicalDevice();
    createLogicalDevice();
}

void Device::createInstance()
{

    constexpr vk::ApplicationInfo appInfo{.pApplicationName = "Hello Triangle",
                                          .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
                                          .pEngineName = "No Engine",
                                          .engineVersion = VK_MAKE_VERSION(1, 0, 0),
                                          .apiVersion = vk::ApiVersion14};

    // WSI extensions required by SDL3
    Uint32 sdlExtensionCount = 0;
    const char* const* sdlExtensions = SDL_Vulkan_GetInstanceExtensions(&sdlExtensionCount);

    // fail early with the missing name instead of a generic instance-creation error
    const std::vector<vk::ExtensionProperties> extensionProperties = context.enumerateInstanceExtensionProperties();
    for (uint32_t i = 0; i < sdlExtensionCount; ++i) {
        if (!isExtensionSupported(extensionProperties, sdlExtensions[i])) {
            throw std::runtime_error("Required SDL3 extension not supported: " + std::string(sdlExtensions[i]));
        }
    }

    std::vector<const char*> extensions(sdlExtensions, sdlExtensions + sdlExtensionCount);
    extensions.insert(extensions.end(),
                      {
                          // always on, not only with validation: object names and labels for RenderDoc / Nsight
                          vk::EXTDebugUtilsExtensionName,
                          // instance side of KHR_swapchain_maintenance1
                          vk::KHRDisplayExtensionName,
                          vk::KHRSurfaceMaintenance1ExtensionName,
                          vk::KHRGetDisplayProperties2ExtensionName,
                          vk::KHRGetSurfaceCapabilities2ExtensionName,
                      });
    // NGX/DLSS checks for these promoted 1.1 instance extensions explicitly
    for (const char* optExt :
         {vk::KHRGetPhysicalDeviceProperties2ExtensionName, vk::KHRExternalMemoryCapabilitiesExtensionName}) {
        if (isExtensionSupported(extensionProperties, optExt)) {
            extensions.push_back(optExt);
        }
    }
    std::string enabledNames;
    for (const char* extension : extensions) {
        enabledNames += std::format("{}{}", enabledNames.empty() ? "" : ", ", extension);
    }
    logInfo(std::format("Enabled instance extensions: {}", enabledNames), "Device");

    // fail early on a missing layer instead of a cryptic driver error
    std::vector<char const*> requiredLayers;
    if (enableValidationLayers) {
        requiredLayers.assign(kValidationLayers.begin(), kValidationLayers.end());
    }
    auto layerProperties = context.enumerateInstanceLayerProperties();
    if (std::ranges::any_of(requiredLayers,
                            [&layerProperties](auto const& requiredLayer)
                            {
                                return std::ranges::none_of(
                                    layerProperties, [requiredLayer](auto const& layerProperty)
                                    { return strcmp(layerProperty.layerName, requiredLayer) == 0; });
                            })) {
        throw std::runtime_error("One or more required layers are not supported!");
    }


    const vk::DebugUtilsMessengerCreateInfoEXT instanceDebugInfo = makeDebugMessengerCreateInfo();
    vk::InstanceCreateInfo createInfo{.pNext = &instanceDebugInfo,
                                      .pApplicationInfo = &appInfo,
                                      .enabledLayerCount = static_cast<uint32_t>(requiredLayers.size()),
                                      .ppEnabledLayerNames = requiredLayers.data(),
                                      .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
                                      .ppEnabledExtensionNames = extensions.data()};

    try {
        instance = vk::raii::Instance(context, createInfo);
    } catch (const vk::SystemError& err) {
        throw std::runtime_error("Failed to create Vulkan instance: " + std::string(err.what()));
    }
}

void Device::setupDebugMessenger()
{
    // VK_EXT_debug_utils is always enabled; attach unconditionally so externally enabled layers (VK_INSTANCE_LAYERS /
    // vkconfig) also route into the engine logger (zero cost when no layer emits messages)
    debugMessenger = instance.createDebugUtilsMessengerEXT(makeDebugMessengerCreateInfo());
}


void Device::createSurface()
{
    VkSurfaceKHR rawSurface = VK_NULL_HANDLE;
    if (!SDL_Vulkan_CreateSurface(window, *instance, nullptr, &rawSurface)) {
        throw std::runtime_error("Failed to create surface");
    }
    surface = vk::raii::SurfaceKHR(instance, rawSurface);
}

vk::SampleCountFlagBits Device::getMaxUsableSampleCount() const
{
    const vk::PhysicalDeviceLimits& limits = capabilities.properties2.properties.limits;
    // only counts usable by both attachment types; e1 is always set, so bit_floor is never 0
    const vk::SampleCountFlags counts = limits.framebufferColorSampleCounts & limits.framebufferDepthSampleCounts;
    return static_cast<vk::SampleCountFlagBits>(std::bit_floor(static_cast<uint32_t>(counts)));
}


void Device::pickPhysicalDevice()
{
    const auto devices = instance.enumeratePhysicalDevices();

    std::optional<size_t> bestIndex;
    uint32_t bestScore = 0;
    for (size_t i = 0; i < devices.size(); ++i) {
        const vk::PhysicalDeviceProperties properties = devices[i].getProperties2().properties;
        const std::string_view name = properties.deviceName.data();
        if (const std::string missing = missingRequirements(devices[i]); !missing.empty()) {
            logInfo(std::format("Skipping GPU {}: missing {}", name, missing), "Device");
            continue;
        }
        // discrete first; max texture size as a rough capability tiebreak
        const uint32_t score = (properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu ? 1000u : 0u) +
            properties.limits.maxImageDimension2D;
        if (!bestIndex || score > bestScore) {
            bestIndex = i;
            bestScore = score;
        }
    }
    if (!bestIndex) {
        throw std::runtime_error("No GPU supports the required Vulkan extensions and features (see log)");
    }
    physicalDevice = devices[*bestIndex];
    logInfo(std::format("Using physical device: {}",
                        std::string_view(physicalDevice.getProperties2().properties.deviceName.data())),
            "Device");
}

void Device::findQueueFamilies(std::span<const vk::QueueFamilyProperties> families)
{
    const auto supportsPresent = [this](uint32_t family)
    { return physicalDevice.getSurfaceSupportKHR(family, *surface) == vk::True; };

    // one family for graphics + present avoids an ownership transfer before present
    const std::optional<uint32_t> graphicsPresent =
        findFamilyIf(families, [&](uint32_t family, vk::QueueFlags flags)
                     { return (flags & vk::QueueFlagBits::eGraphics) && supportsPresent(family); });
    const std::optional<uint32_t> graphics =
        graphicsPresent ? graphicsPresent : findFamily(families, vk::QueueFlagBits::eGraphics);
    const std::optional<uint32_t> present = graphicsPresent
        ? graphicsPresent
        : findFamilyIf(families, [&](uint32_t family, vk::QueueFlags) { return supportsPresent(family); });
    if (!graphics || !present) {
        throw std::runtime_error("Could not find a queue family for graphics or present");
    }
    graphicsIndex = *graphics;
    presentIndex = *present;

    // Dedicated (non-graphics) families let uploads and async compute overlap the frame.
    // Only a missing one falls back: shared non-graphics transfer+compute, any transfer+compute, graphics.
    const vk::QueueFlags transferCompute = vk::QueueFlagBits::eTransfer | vk::QueueFlagBits::eCompute;
    const uint32_t shared = findFamily(families, transferCompute, vk::QueueFlagBits::eGraphics)
                                .or_else([&] { return findFamily(families, transferCompute); })
                                .value_or(graphicsIndex);
    transferIndex = findFamily(families, vk::QueueFlagBits::eTransfer, vk::QueueFlagBits::eGraphics).value_or(shared);
    computeIndex = findFamily(families, vk::QueueFlagBits::eCompute, vk::QueueFlagBits::eGraphics).value_or(shared);
}

void Device::queryCapabilities()
{
    const std::vector<vk::ExtensionProperties> availableExtensions =
        physicalDevice.enumerateDeviceExtensionProperties();
    capabilities.hasComputeOccupancyPriority =
        isExtensionSupported(availableExtensions, vk::NVComputeOccupancyPriorityExtensionName);
    capabilities.hasCooperativeVector = isExtensionSupported(availableExtensions, vk::NVCooperativeVectorExtensionName);
    capabilities.hasBinaryImport = isExtensionSupported(availableExtensions, vk::NVXBinaryImportExtensionName);
    capabilities.hasImageViewHandle = isExtensionSupported(availableExtensions, vk::NVXImageViewHandleExtensionName);
    capabilities.hasPushDescriptor = isExtensionSupported(availableExtensions, vk::KHRPushDescriptorExtensionName);
    capabilities.hasComputeShaderDerivatives =
        isExtensionSupported(availableExtensions, vk::KHRComputeShaderDerivativesExtensionName);
    capabilities.hasMaintenance11 = isExtensionSupported(availableExtensions, vk::KHRMaintenance11ExtensionName);
    logInfo(std::format("Driver-gated extensions: computeOccupancyPriority={} cooperativeVector={} binaryImport={} "
                        "imageViewHandle={} pushDescriptor={} computeShaderDerivatives={} maintenance11={}",
                        capabilities.hasComputeOccupancyPriority, capabilities.hasCooperativeVector,
                        capabilities.hasBinaryImport, capabilities.hasImageViewHandle, capabilities.hasPushDescriptor,
                        capabilities.hasComputeShaderDerivatives, capabilities.hasMaintenance11),
            "Device");

    const vk::PhysicalDeviceMemoryProperties memProps = physicalDevice.getMemoryProperties2().memoryProperties;
    constexpr vk::MemoryPropertyFlags kRebarFlags = vk::MemoryPropertyFlagBits::eDeviceLocal |
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
    vk::DeviceSize maxRebarHeapBytes = 0;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((memProps.memoryTypes[i].propertyFlags & kRebarFlags) == kRebarFlags) {
            maxRebarHeapBytes =
                std::max(maxRebarHeapBytes, memProps.memoryHeaps[memProps.memoryTypes[i].heapIndex].size);
        }
    }
    constexpr vk::DeviceSize kSmallBarThreshold = vk::DeviceSize{256} << 20;
    const double rebarGiB = static_cast<double>(maxRebarHeapBytes) / static_cast<double>(vk::DeviceSize{1} << 30);
    if (maxRebarHeapBytes <= kSmallBarThreshold) {
        logWarn(std::format("ReBAR heap is {:.2f} GiB (<= 256 MiB); enable Resizable BAR in BIOS for full VRAM writes",
                            rebarGiB),
                "Device");
    } else {
        logInfo(std::format("ReBAR heap: {:.2f} GiB (DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT)", rebarGiB), "Device");
    }

    vk::StructureChain<
        vk::PhysicalDeviceProperties2, vk::PhysicalDeviceVulkan11Properties, vk::PhysicalDeviceVulkan12Properties,
        vk::PhysicalDeviceVulkan13Properties, vk::PhysicalDeviceVulkan14Properties,
        vk::PhysicalDeviceDescriptorHeapPropertiesEXT, vk::PhysicalDeviceDescriptorIndexingPropertiesEXT,
        vk::PhysicalDeviceMeshShaderPropertiesEXT, vk::PhysicalDeviceDeviceGeneratedCommandsPropertiesEXT,
        vk::PhysicalDeviceMemoryDecompressionPropertiesEXT, vk::PhysicalDeviceHostImageCopyPropertiesEXT,
        vk::PhysicalDeviceTexelBufferAlignmentPropertiesEXT, vk::PhysicalDeviceAccelerationStructurePropertiesKHR,
        vk::PhysicalDeviceDepthStencilResolveProperties, vk::PhysicalDeviceDriverProperties,
        vk::PhysicalDeviceMaintenance3Properties, vk::PhysicalDeviceMaintenance4Properties,
        vk::PhysicalDeviceMaintenance5Properties, vk::PhysicalDeviceMaintenance6Properties,
        vk::PhysicalDeviceMaintenance7PropertiesKHR, vk::PhysicalDeviceMaintenance9PropertiesKHR,
        vk::PhysicalDeviceMaintenance10PropertiesKHR, vk::PhysicalDeviceRayTracingPipelinePropertiesKHR,
        vk::PhysicalDeviceOpacityMicromapPropertiesEXT, vk::PhysicalDevicePartitionedAccelerationStructurePropertiesNV,
        vk::PhysicalDeviceClusterAccelerationStructurePropertiesNV>
        propertiesChain;
    physicalDevice.getProperties2(&propertiesChain.get<vk::PhysicalDeviceProperties2>());
    capabilities.properties2 = propertiesChain.get<vk::PhysicalDeviceProperties2>();
    capabilities.vulkan11 = propertiesChain.get<vk::PhysicalDeviceVulkan11Properties>();
    capabilities.vulkan12 = propertiesChain.get<vk::PhysicalDeviceVulkan12Properties>();
    capabilities.vulkan13 = propertiesChain.get<vk::PhysicalDeviceVulkan13Properties>();
    capabilities.vulkan14 = propertiesChain.get<vk::PhysicalDeviceVulkan14Properties>();
    capabilities.descriptorHeap = propertiesChain.get<vk::PhysicalDeviceDescriptorHeapPropertiesEXT>();
    capabilities.descriptorIndexing = propertiesChain.get<vk::PhysicalDeviceDescriptorIndexingPropertiesEXT>();
    capabilities.meshShader = propertiesChain.get<vk::PhysicalDeviceMeshShaderPropertiesEXT>();
    capabilities.deviceGeneratedCommands =
        propertiesChain.get<vk::PhysicalDeviceDeviceGeneratedCommandsPropertiesEXT>();
    {
        const auto& dgc = capabilities.deviceGeneratedCommands;
        logInfo(std::format("DGC limits: maxSeq={} maxTokens={} maxTokenOffset={} maxStride={} "
                            "maxPipelines={} maxShaderObjects={} stages={:#x} pipelineBind={:#x} "
                            "shaderBind={:#x} xfb={} multiDrawCount={}",
                            dgc.maxIndirectSequenceCount, dgc.maxIndirectCommandsTokenCount,
                            dgc.maxIndirectCommandsTokenOffset, dgc.maxIndirectCommandsIndirectStride,
                            dgc.maxIndirectPipelineCount, dgc.maxIndirectShaderObjectCount,
                            static_cast<uint32_t>(dgc.supportedIndirectCommandsShaderStages),
                            static_cast<uint32_t>(dgc.supportedIndirectCommandsShaderStagesPipelineBinding),
                            static_cast<uint32_t>(dgc.supportedIndirectCommandsShaderStagesShaderBinding),
                            static_cast<bool>(dgc.deviceGeneratedCommandsTransformFeedback),
                            static_cast<bool>(dgc.deviceGeneratedCommandsMultiDrawIndirectCount)),
                "Device");
    }
    capabilities.memoryDecompression = propertiesChain.get<vk::PhysicalDeviceMemoryDecompressionPropertiesEXT>();
    capabilities.hostImageCopy = propertiesChain.get<vk::PhysicalDeviceHostImageCopyPropertiesEXT>();
    {
        auto& hic = capabilities.hostImageCopy;
        capabilities.hostImageCopySrcLayouts.resize(hic.copySrcLayoutCount);
        capabilities.hostImageCopyDstLayouts.resize(hic.copyDstLayoutCount);

        vk::PhysicalDeviceHostImageCopyProperties layoutProps{
            .copySrcLayoutCount = hic.copySrcLayoutCount,
            .pCopySrcLayouts = capabilities.hostImageCopySrcLayouts.data(),
            .copyDstLayoutCount = hic.copyDstLayoutCount,
            .pCopyDstLayouts = capabilities.hostImageCopyDstLayouts.data(),
        };
        vk::PhysicalDeviceProperties2 props2{.pNext = &layoutProps};
        physicalDevice.getProperties2(&props2);

        hic.copySrcLayoutCount = layoutProps.copySrcLayoutCount;
        hic.copyDstLayoutCount = layoutProps.copyDstLayoutCount;
        hic.pCopySrcLayouts = capabilities.hostImageCopySrcLayouts.data();
        hic.pCopyDstLayouts = capabilities.hostImageCopyDstLayouts.data();

        const bool hasGeneralSrc = std::ranges::find(capabilities.hostImageCopySrcLayouts, vk::ImageLayout::eGeneral) !=
            capabilities.hostImageCopySrcLayouts.end();
        const bool hasGeneralDst = std::ranges::find(capabilities.hostImageCopyDstLayouts, vk::ImageLayout::eGeneral) !=
            capabilities.hostImageCopyDstLayouts.end();

        std::string uuidHex;
        uuidHex.reserve(VK_UUID_SIZE * 2);
        for (const uint8_t byte : hic.optimalTilingLayoutUUID) {
            uuidHex += std::format("{:02x}", byte);
        }
        logInfo(std::format("hostImageCopy: srcLayouts={} dstLayouts={} generalSrc={} generalDst={} "
                            "identicalMemTypes={} uuid={}",
                            hic.copySrcLayoutCount, hic.copyDstLayoutCount, hasGeneralSrc, hasGeneralDst,
                            static_cast<bool>(hic.identicalMemoryTypeRequirements), uuidHex),
                "Device");
    }
    capabilities.texelBufferAlignment = propertiesChain.get<vk::PhysicalDeviceTexelBufferAlignmentPropertiesEXT>();
    capabilities.accelerationStructure = propertiesChain.get<vk::PhysicalDeviceAccelerationStructurePropertiesKHR>();
    capabilities.depthStencilResolve = propertiesChain.get<vk::PhysicalDeviceDepthStencilResolveProperties>();
    capabilities.driverProperties = propertiesChain.get<vk::PhysicalDeviceDriverProperties>();
    capabilities.maintenance3 = propertiesChain.get<vk::PhysicalDeviceMaintenance3Properties>();
    capabilities.maintenance4 = propertiesChain.get<vk::PhysicalDeviceMaintenance4Properties>();
    capabilities.maintenance5 = propertiesChain.get<vk::PhysicalDeviceMaintenance5Properties>();
    {
        const auto& m5 = capabilities.maintenance5;
        logInfo(std::format("maintenance5: earlyCoverageAfterCount={} earlySampleMaskBeforeCount={} "
                            "depthStencilSwizzleOne={} polygonModePointSize={} "
                            "nonStrict1pxParallelogram={} nonStrictWideParallelogram={}",
                            static_cast<bool>(m5.earlyFragmentMultisampleCoverageAfterSampleCounting),
                            static_cast<bool>(m5.earlyFragmentSampleMaskTestBeforeSampleCounting),
                            static_cast<bool>(m5.depthStencilSwizzleOneSupport),
                            static_cast<bool>(m5.polygonModePointSize),
                            static_cast<bool>(m5.nonStrictSinglePixelWideLinesUseParallelogram),
                            static_cast<bool>(m5.nonStrictWideLinesUseParallelogram)),
                "Device");
    }
    capabilities.maintenance6 = propertiesChain.get<vk::PhysicalDeviceMaintenance6Properties>();
    capabilities.maintenance7 = propertiesChain.get<vk::PhysicalDeviceMaintenance7PropertiesKHR>();
    capabilities.maintenance9 = propertiesChain.get<vk::PhysicalDeviceMaintenance9PropertiesKHR>();
    capabilities.maintenance10 = propertiesChain.get<vk::PhysicalDeviceMaintenance10PropertiesKHR>();
    capabilities.rayTracingPipeline = propertiesChain.get<vk::PhysicalDeviceRayTracingPipelinePropertiesKHR>();
    capabilities.opacityMicromap = propertiesChain.get<vk::PhysicalDeviceOpacityMicromapPropertiesEXT>();
    capabilities.partitionedAccelerationStructure =
        propertiesChain.get<vk::PhysicalDevicePartitionedAccelerationStructurePropertiesNV>();
    capabilities.clusterAccelerationStructure =
        propertiesChain.get<vk::PhysicalDeviceClusterAccelerationStructurePropertiesNV>();

    // NVIDIA recommended 64V / 126T clusters: assert device limits satisfy both mesh shader and CLAS bounds
    constexpr uint32_t kClusterMaxVertices = 64;
    constexpr uint32_t kClusterMaxTriangles = 126;
    if (capabilities.meshShader.maxMeshOutputVertices < kClusterMaxVertices ||
        capabilities.meshShader.maxMeshOutputPrimitives < kClusterMaxTriangles ||
        capabilities.clusterAccelerationStructure.maxVerticesPerCluster < kClusterMaxVertices ||
        capabilities.clusterAccelerationStructure.maxTrianglesPerCluster < kClusterMaxTriangles) {
        throw std::runtime_error(
            std::format("Device cluster limits below required {}V/{}T (mesh={}V/{}T, clas={}V/{}T)",
                        kClusterMaxVertices, kClusterMaxTriangles, capabilities.meshShader.maxMeshOutputVertices,
                        capabilities.meshShader.maxMeshOutputPrimitives,
                        capabilities.clusterAccelerationStructure.maxVerticesPerCluster,
                        capabilities.clusterAccelerationStructure.maxTrianglesPerCluster));
    }
    logInfo(
        std::format("Cluster limits: mesh={}V/{}T clas={}V/{}T ptlasMaxPartitions={} ommMaxSubdiv=2state:{}/4state:{}",
                    capabilities.meshShader.maxMeshOutputVertices, capabilities.meshShader.maxMeshOutputPrimitives,
                    capabilities.clusterAccelerationStructure.maxVerticesPerCluster,
                    capabilities.clusterAccelerationStructure.maxTrianglesPerCluster,
                    capabilities.partitionedAccelerationStructure.maxPartitionCount,
                    capabilities.opacityMicromap.maxOpacity2StateSubdivisionLevel,
                    capabilities.opacityMicromap.maxOpacity4StateSubdivisionLevel),
        "Device");
}

void Device::createLogicalDevice()
{
    const std::vector<QueueFamilyChain> queueFamilyChains =
        physicalDevice.getQueueFamilyProperties2<QueueFamilyChain>();
    logQueueFamilies(queueFamilyChains);
    std::vector<vk::QueueFamilyProperties> families;
    families.reserve(queueFamilyChains.size());
    for (const QueueFamilyChain& chain : queueFamilyChains) {
        families.push_back(chain.get<vk::QueueFamilyProperties2>().queueFamilyProperties);
    }
    findQueueFamilies(families);

    queryCapabilities();

    // fields set to true are required; device creation fails if unsupported
    vk::StructureChain<
        vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan11Features, vk::PhysicalDeviceVulkan12Features,
        vk::PhysicalDeviceVulkan13Features, vk::PhysicalDeviceVulkan14Features,
        // EXT
        vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT, vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT,
        vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT, vk::PhysicalDeviceDescriptorHeapFeaturesEXT,
        vk::PhysicalDeviceMeshShaderFeaturesEXT, vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT,
        vk::PhysicalDeviceMemoryPriorityFeaturesEXT, vk::PhysicalDeviceMemoryDecompressionFeaturesEXT,
        vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT, vk::PhysicalDevicePresentTimingFeaturesEXT,
        vk::PhysicalDeviceRayTracingInvocationReorderFeaturesEXT, vk::PhysicalDeviceOpacityMicromapFeaturesEXT,
        vk::PhysicalDeviceShaderObjectFeaturesEXT, vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT,
        vk::PhysicalDeviceImageViewMinLodFeaturesEXT, vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT,
        // KHR
        vk::PhysicalDeviceDeviceAddressCommandsFeaturesKHR, vk::PhysicalDeviceAccelerationStructureFeaturesKHR,
        vk::PhysicalDeviceRayTracingPipelineFeaturesKHR, vk::PhysicalDeviceRayQueryFeaturesKHR,
        vk::PhysicalDeviceRayTracingMaintenance1FeaturesKHR, vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR,
        vk::PhysicalDeviceSwapchainMaintenance1FeaturesKHR, vk::PhysicalDevicePresentId2FeaturesKHR,
        vk::PhysicalDevicePresentWait2FeaturesKHR, vk::PhysicalDeviceMaintenance7FeaturesKHR,
        vk::PhysicalDeviceMaintenance8FeaturesKHR, vk::PhysicalDeviceMaintenance9FeaturesKHR,
        vk::PhysicalDeviceMaintenance10FeaturesKHR, vk::PhysicalDeviceMaintenance11FeaturesKHR,
        vk::PhysicalDeviceCopyMemoryIndirectFeaturesKHR, vk::PhysicalDevicePresentModeFifoLatestReadyFeaturesKHR,
        vk::PhysicalDeviceShaderUntypedPointersFeaturesKHR, vk::PhysicalDeviceRobustness2FeaturesKHR,
        vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR, vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR,
        vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR, vk::PhysicalDeviceDepthClampZeroOneFeaturesKHR,
        vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR,
        // NV
        vk::PhysicalDeviceClusterAccelerationStructureFeaturesNV,
        vk::PhysicalDevicePartitionedAccelerationStructureFeaturesNV,
        vk::PhysicalDeviceComputeOccupancyPriorityFeaturesNV, vk::PhysicalDeviceCooperativeVectorFeaturesNV>
        featureChain = {
            // vk::PhysicalDeviceFeatures2
            {.features =
                 {
                     // required by robustBufferAccess2
                     .robustBufferAccess = true,
                     .sampleRateShading = true,
                     .multiDrawIndirect = true,
                     .samplerAnisotropy = true,
                     // BC7/BC5 KTX2 textures from tools/gltf_ktx2
                     .textureCompressionBC = true,
                     // bindless descriptor-heap storage images (R11G11B10F, RGBA16F, RGBA32_UINT) without SPIR-V format
                     .shaderStorageImageReadWithoutFormat = true,
                     .shaderStorageImageWriteWithoutFormat = true,
                     .shaderInt64 = true,
                     .shaderInt16 = true,
                 }},
            // vk::PhysicalDeviceVulkan11Features
            {
                .storageBuffer16BitAccess = true,
                // raster without DGC: SV_DrawIndex in indirect mesh shader entries
                .shaderDrawParameters = true,
            },
            // vk::PhysicalDeviceVulkan12Features
            // Designators must follow the struct field order (ISO C++).
            {
                // raster without DGC: vkCmdDrawMeshTasksIndirectCountEXT
                .drawIndirectCount = true,
                // mesh.slang: uint8_t* meshletTriangles via PhysicalStorageBuffer
                .storageBuffer8BitAccess = true,
                // SHaRC 64-bit BDA atomics
                .shaderBufferInt64Atomics = true,
                .shaderFloat16 = true,
                .shaderInt8 = true,
                .descriptorIndexing = true,
                .shaderSampledImageArrayNonUniformIndexing = true,
                .shaderStorageBufferArrayNonUniformIndexing = true,
                .descriptorBindingPartiallyBound = true,
                .descriptorBindingVariableDescriptorCount = true,
                .runtimeDescriptorArray = true,
                // Hi-Z min-reduction sampler
                .samplerFilterMinmax = true,
                // SoA float3 / scalar BDA struct packing with slang -fvk-use-scalar-layout
                .scalarBlockLayout = true,
                .shaderSubgroupExtendedTypes = true,
                .hostQueryReset = true,
                .timelineSemaphore = true,
                .bufferDeviceAddress = true,
                .vulkanMemoryModel = true,
                .vulkanMemoryModelDeviceScope = true,
            },
            // vk::PhysicalDeviceVulkan13Features
            {
                .shaderDemoteToHelperInvocation = true,
                .subgroupSizeControl = true,
                .computeFullSubgroups = true,
                .synchronization2 = true,
                .dynamicRendering = true,
                .maintenance4 = true,
            },
            // vk::PhysicalDeviceVulkan14Features
            {
                .globalPriorityQuery = true,
                .shaderSubgroupRotate = true,
                .dynamicRenderingLocalRead = true,
                .maintenance5 = true,
                .maintenance6 = true,
                .hostImageCopy = true,
                // promoted to 1.4: required alongside VK_KHR_push_descriptor for NGX DLSS-RR
                .pushDescriptor = true,
            },
            // vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT
            {.extendedDynamicState = true},
            // vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT
            {.extendedDynamicState2 = true},
            // vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT
            {.extendedDynamicState3PolygonMode = true,
             .extendedDynamicState3RasterizationSamples = true,
             .extendedDynamicState3SampleMask = true,
             .extendedDynamicState3AlphaToCoverageEnable = true,
             .extendedDynamicState3ColorBlendEnable = true,
             .extendedDynamicState3ColorWriteMask = true},
            // vk::PhysicalDeviceDescriptorHeapFeaturesEXT
            {.descriptorHeap = true},
            // vk::PhysicalDeviceMeshShaderFeaturesEXT
            {.taskShader = true, .meshShader = true, .meshShaderQueries = true},
            // vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesEXT
            {.deviceGeneratedCommands = true},
            // vk::PhysicalDeviceMemoryPriorityFeaturesEXT
            {.memoryPriority = true},
            // vk::PhysicalDeviceMemoryDecompressionFeaturesEXT
            {.memoryDecompression = true},
            // vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT
            {.pageableDeviceLocalMemory = true},
            // vk::PhysicalDevicePresentTimingFeaturesEXT
            {.presentTiming = true},
            // vk::PhysicalDeviceRayTracingInvocationReorderFeaturesEXT
            {.rayTracingInvocationReorder = true},
            // vk::PhysicalDeviceOpacityMicromapFeaturesEXT
            {.micromap = true},
            // vk::PhysicalDeviceShaderObjectFeaturesEXT
            {.shaderObject = true},
            // vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT
            {.shaderImageInt64Atomics = true},
            // vk::PhysicalDeviceImageViewMinLodFeaturesEXT
            {.minLod = true},
            // vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT
            {.dynamicRenderingUnusedAttachments = true},
            // vk::PhysicalDeviceDeviceAddressCommandsFeaturesKHR
            {.deviceAddressCommands = true},
            // vk::PhysicalDeviceAccelerationStructureFeaturesKHR
            {.accelerationStructure = true},
            // vk::PhysicalDeviceRayTracingPipelineFeaturesKHR
            {.rayTracingPipeline = true,
             .rayTracingPipelineTraceRaysIndirect = true,
             .rayTraversalPrimitiveCulling = true},
            // vk::PhysicalDeviceRayQueryFeaturesKHR
            {.rayQuery = true},
            // vk::PhysicalDeviceRayTracingMaintenance1FeaturesKHR
            {.rayTracingMaintenance1 = true, .rayTracingPipelineTraceRaysIndirect2 = true},
            // vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR
            {.rayTracingPositionFetch = true},
            // vk::PhysicalDeviceSwapchainMaintenance1FeaturesKHR
            {.swapchainMaintenance1 = true},
            // vk::PhysicalDevicePresentId2FeaturesKHR
            {.presentId2 = true},
            // vk::PhysicalDevicePresentWait2FeaturesKHR
            {.presentWait2 = true},
            // vk::PhysicalDeviceMaintenance7FeaturesKHR
            {.maintenance7 = true},
            // vk::PhysicalDeviceMaintenance8FeaturesKHR
            {.maintenance8 = true},
            // vk::PhysicalDeviceMaintenance9FeaturesKHR
            {.maintenance9 = true},
            // vk::PhysicalDeviceMaintenance10FeaturesKHR
            {.maintenance10 = true},
            // vk::PhysicalDeviceMaintenance11FeaturesKHR (driver-gated)
            {.maintenance11 = true},
            // vk::PhysicalDeviceCopyMemoryIndirectFeaturesKHR
            {.indirectMemoryCopy = true, .indirectMemoryToImageCopy = true},
            // vk::PhysicalDevicePresentModeFifoLatestReadyFeaturesKHR
            {.presentModeFifoLatestReady = true},
            // vk::PhysicalDeviceShaderUntypedPointersFeaturesKHR
            {.shaderUntypedPointers = true},
            // vk::PhysicalDeviceRobustness2FeaturesKHR
            {.robustBufferAccess2 = true, .robustImageAccess2 = true, .nullDescriptor = true},
            // vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR
            {.fragmentShaderBarycentric = true},
            // vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR
            {.shaderMaximalReconvergence = true},
            // vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR
            {.shaderSubgroupUniformControlFlow = true},
            // vk::PhysicalDeviceDepthClampZeroOneFeaturesKHR
            {.depthClampZeroOne = true},
            // vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR (NRD ReLAX ComputeDerivativeGroupQuadsKHR)
            {.computeDerivativeGroupQuads = true},
            // vk::PhysicalDeviceClusterAccelerationStructureFeaturesNV
            {.clusterAccelerationStructure = true},
            // vk::PhysicalDevicePartitionedAccelerationStructureFeaturesNV
            {.partitionedAccelerationStructure = true},
            // vk::PhysicalDeviceComputeOccupancyPriorityFeaturesNV (driver-gated)
            {.computeOccupancyPriority = true},
            // vk::PhysicalDeviceCooperativeVectorFeaturesNV (driver-gated)
            {.cooperativeVector = true},
    };

    std::vector<const char*> enabledExtensions(kRequiredDeviceExtensions.begin(), kRequiredDeviceExtensions.end());
    if (capabilities.hasMaintenance11) {
        enabledExtensions.push_back(vk::KHRMaintenance11ExtensionName);
    } else {
        featureChain.unlink<vk::PhysicalDeviceMaintenance11FeaturesKHR>();
    }
    if (capabilities.hasComputeOccupancyPriority) {
        enabledExtensions.push_back(vk::NVComputeOccupancyPriorityExtensionName);
    } else {
        featureChain.unlink<vk::PhysicalDeviceComputeOccupancyPriorityFeaturesNV>();
    }
    if (capabilities.hasCooperativeVector) {
        enabledExtensions.push_back(vk::NVCooperativeVectorExtensionName);
    } else {
        featureChain.unlink<vk::PhysicalDeviceCooperativeVectorFeaturesNV>();
    }
    if (capabilities.hasBinaryImport) {
        enabledExtensions.push_back(vk::NVXBinaryImportExtensionName);
        // NRC 0.16 queries KHR-suffixed BDA entry points (vkGetBufferDeviceAddressKHR) even on Vulkan 1.4
        enabledExtensions.push_back(vk::KHRBufferDeviceAddressExtensionName);
    }
    if (capabilities.hasImageViewHandle) {
        enabledExtensions.push_back(vk::NVXImageViewHandleExtensionName);
    }
    if (capabilities.hasPushDescriptor) {
        enabledExtensions.push_back(vk::KHRPushDescriptorExtensionName);
    } else {
        featureChain.get<vk::PhysicalDeviceVulkan14Features>().pushDescriptor = vk::False;
    }
    if (capabilities.hasComputeShaderDerivatives) {
        enabledExtensions.push_back(vk::KHRComputeShaderDerivativesExtensionName);
    } else {
        featureChain.unlink<vk::PhysicalDeviceComputeShaderDerivativesFeaturesKHR>();
    }

    // one create info per distinct family; duplicates are a validation error.
    // the same set feeds concurrent sharing, where order does not matter
    queueFamilyIndices = {graphicsIndex, presentIndex, transferIndex, computeIndex};
    std::ranges::sort(queueFamilyIndices);
    const auto duplicates = std::ranges::unique(queueFamilyIndices);
    queueFamilyIndices.erase(duplicates.begin(), duplicates.end());

    // graphics highest priority so async compute/transfer work never starves the frame;
    // request a second lower-priority compute queue for background asset streaming when exposed (M7.4)
    computeFamilyQueueCount = (computeIndex < families.size()) ? families[computeIndex].queueCount : 1u;
    static constexpr float kGraphicsQueuePriority = 1.0f;
    static constexpr float kBackgroundQueuePriority = 0.5f;
    static constexpr std::array<float, 2> kComputeQueuePriorities{0.5f, 0.25f};
    std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos;
    queueCreateInfos.reserve(queueFamilyIndices.size());
    for (const uint32_t family : queueFamilyIndices) {
        if (family == computeIndex && hasDedicatedComputeQueue() && computeFamilyQueueCount >= 2u) {
            queueCreateInfos.push_back(
                {.queueFamilyIndex = family, .queueCount = 2, .pQueuePriorities = kComputeQueuePriorities.data()});
        } else {
            const float* priority = (family == graphicsIndex) ? &kGraphicsQueuePriority : &kBackgroundQueuePriority;
            queueCreateInfos.push_back({.queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = priority});
        }
    }

    vk::DeviceCreateInfo deviceCreateInfo{.pNext = &featureChain.get<vk::PhysicalDeviceFeatures2>(),
                                          .queueCreateInfoCount = static_cast<uint32_t>(queueCreateInfos.size()),
                                          .pQueueCreateInfos = queueCreateInfos.data(),
                                          .enabledExtensionCount = static_cast<uint32_t>(enabledExtensions.size()),
                                          .ppEnabledExtensionNames = enabledExtensions.data()};

    vkdevice = vk::raii::Device(physicalDevice, deviceCreateInfo);

    setDebugName(vkdevice, instance, "Instance");
    setDebugName(vkdevice, physicalDevice, "PhysicalDevice");
    setDebugName(vkdevice, surface, "WindowSurface");
    setDebugName(vkdevice, vkdevice, "LogicalDevice");

    msaaSamples = getMaxUsableSampleCount();

    createQueues();
}

void Device::createQueues()
{
    graphicsQueue = vk::raii::Queue(vkdevice, graphicsIndex, 0);
    presentQueue = vk::raii::Queue(vkdevice, presentIndex, 0);
    transferQueue = vk::raii::Queue(vkdevice, transferIndex, 0);
    computeQueue = vk::raii::Queue(vkdevice, computeIndex, 0);
    if (hasDedicatedComputeQueue() && computeFamilyQueueCount >= 2u) {
        assetComputeQueue = vk::raii::Queue(vkdevice, computeIndex, 1);
        setDebugName(vkdevice, assetComputeQueue, "AssetComputeQueue");
    }

    setDebugName(vkdevice, graphicsQueue, "GraphicsQueue");
    setDebugName(vkdevice, presentQueue, "PresentQueue");
    setDebugName(vkdevice, transferQueue, "TransferQueue");
    setDebugName(vkdevice, computeQueue, "ComputeQueue");

    logInfo(std::format(
                "Queue families: graphics={} present={} transfer={}{} compute={}{} assetCompute={} (distinct {})",
                graphicsIndex, presentIndex, transferIndex, hasDedicatedTransferQueue() ? " (dedicated)" : " (shared)",
                computeIndex, computeIndex != graphicsIndex ? " (async)" : " (shared)",
                hasDedicatedAssetComputeQueue() ? "dedicated[1]" : "aliased", queueFamilyIndices.size()),
            "Device");
}
