#include "vk_nrc.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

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
#include <NrcVk.h>
// clang-format on

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <mutex>
#include <string>
#include <string_view>

namespace
{
    constexpr uint32_t kNrcUpdateFlagSkyEnabled = 1u << 0;
    constexpr uint32_t kNrcUpdateFlagFireflyClamp = 1u << 1;

    constexpr uint32_t kNrcResolveFlagWriteNrdDemod = 1u << 0;
    constexpr uint32_t kNrcResolveFlagWriteDebugView = 1u << 1;
    constexpr uint32_t kNrcResolveFlagDirectCacheView = 1u << 2;
    constexpr uint32_t kNrcResolveFlagFireflyClamp = 1u << 3;
    constexpr uint32_t kNrcResolveFlagWriteGiReservoir = 1u << 4;

    // Mirrored in shaders/gi/nrc.slang (GpuNrcData, scalar layout)
    struct GpuNrcData
    {
        NrcConstants constants{};
        uint64_t counterAddress = 0;
        uint64_t queryPathInfoAddress = 0;
        uint64_t trainingPathInfoAddress = 0;
        uint64_t trainingPathVerticesAddress = 0;
        uint64_t queryRadianceParamsAddress = 0;
        uint64_t queryRadianceAddress = 0;
        uint32_t usedTrainingWidth = 0;
        uint32_t usedTrainingHeight = 0;
        uint32_t maxQueryCount = 0;
        uint32_t maxTrainingVertices = 0;
    };
    static_assert(sizeof(NrcConstants) == 96);
    static_assert(sizeof(GpuNrcData) == 160);
    static_assert(offsetof(GpuNrcData, counterAddress) == 96);
    static_assert(offsetof(GpuNrcData, queryPathInfoAddress) == 104);
    static_assert(offsetof(GpuNrcData, trainingPathInfoAddress) == 112);
    static_assert(offsetof(GpuNrcData, trainingPathVerticesAddress) == 120);
    static_assert(offsetof(GpuNrcData, queryRadianceParamsAddress) == 128);
    static_assert(offsetof(GpuNrcData, queryRadianceAddress) == 136);
    static_assert(offsetof(GpuNrcData, usedTrainingWidth) == 144);
    static_assert(offsetof(GpuNrcData, maxTrainingVertices) == 156);

    // Mirrored in shaders/passes/nrc_update.slang
    struct NrcUpdatePushData
    {
        uint64_t frameRoot = 0;
        uint64_t worldLights = 0;
        uint64_t nrcData = 0;
        uint64_t lightPresample = 0;
        uint32_t totalLightCount = 0;
        uint32_t flags = 0;
        float maxBounceRadiance = 20.0f;
        float skyIntensity = 0.85f;
        glm::vec3 sunToLight{0.0f, 1.0f, 0.0f};
        float pad0 = 0.0f;
        glm::vec3 skyZenithColor{0.18f, 0.42f, 0.85f};
        float pad1 = 0.0f;
        glm::vec3 skyHorizonColor{0.68f, 0.78f, 0.92f};
        float pad2 = 0.0f;
        glm::vec3 sunRadiance{0.0f, 0.0f, 0.0f};
        float pad3 = 0.0f;
    };
    static_assert(sizeof(NrcUpdatePushData) == 112);

    // Mirrored in shaders/passes/nrc_resolve.slang
    struct NrcResolvePushData
    {
        uint64_t frameRoot = 0;
        uint64_t nrcData = 0;
        uint64_t giConstants = 0;
        uint32_t indirectRadianceStorage = kNoneIndex;
        uint32_t primaryCacheStorage = kNoneIndex;
        uint32_t indirectDemodDiffStorage = kNoneIndex;
        uint32_t indirectDemodSpecStorage = kNoneIndex;
        uint32_t indirectDiffFracSampled = kNoneIndex;
        uint32_t flags = 0;
        float demodExposure = 1.0f;
        float maxBounceRadiance = 20.0f;
    };
    static_assert(offsetof(NrcResolvePushData, giConstants) == 16);
    static_assert(offsetof(NrcResolvePushData, indirectRadianceStorage) == 24);
    static_assert(sizeof(NrcResolvePushData) == 56);

    [[nodiscard]] constexpr uint32_t divCeil(uint32_t value, uint32_t divisor) noexcept
    {
        return (value + divisor - 1u) / divisor;
    }

    [[nodiscard]] std::string_view nrcStatusName(nrc::Status status) noexcept
    {
        switch (status) {
        case nrc::Status::OK:
            return "OK";
        case nrc::Status::SDKVersionMismatch:
            return "SDKVersionMismatch";
        case nrc::Status::AlreadyInitialized:
            return "AlreadyInitialized";
        case nrc::Status::SDKNotInitialized:
            return "SDKNotInitialized";
        case nrc::Status::InternalError:
            return "InternalError";
        case nrc::Status::MemoryNotProvided:
            return "MemoryNotProvided";
        case nrc::Status::OutOfMemory:
            return "OutOfMemory";
        case nrc::Status::AllocationFailed:
            return "AllocationFailed";
        case nrc::Status::ErrorParsingJSON:
            return "ErrorParsingJSON";
        case nrc::Status::WrongParameter:
            return "WrongParameter";
        case nrc::Status::UnsupportedDriver:
            return "UnsupportedDriver";
        case nrc::Status::UnsupportedHardware:
            return "UnsupportedHardware";
        }
        return "Unknown";
    }

    void nrcLoggerCallback(const char* message, nrc::LogLevel level)
    {
        if (message == nullptr) {
            return;
        }
        static std::mutex logMutex;
        std::scoped_lock lock(logMutex);
        std::string_view text(message);
        while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
            text.remove_suffix(1);
        }
        if (text.empty()) {
            return;
        }
        if (level == nrc::LogLevel::Error) {
            logError(std::string(text), "NRC");
        } else if (level == nrc::LogLevel::Warning) {
            logWarn(std::string(text), "NRC");
        } else if (level == nrc::LogLevel::Info) {
            logInfo(std::string(text), "NRC");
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

    // Typed function pointers matching MSVC x64 exports in NRC_Vulkan.dll (Windows x64 ABI matches MinGW Clang x64)
    using FnInitialize = nrc::Status (*)(const nrc::GlobalSettings&);
    using FnShutdown = void (*)();
    using FnComputeIdealTrainingDims = nrc_uint2 (*)(const nrc_uint2&, uint32_t, float);
    using FnContextCreate = nrc::Status (*)(VkDevice, VkPhysicalDevice, VkInstance, nrc::vulkan::Context*&);
    using FnContextDestroy = nrc::Status (*)(nrc::vulkan::Context&);
    using FnGetBuffersAllocationInfo = nrc::Status (*)(const nrc::ContextSettings&, nrc::BuffersAllocationInfo&);
    using FnConfigure = nrc::Status (*)(nrc::vulkan::Context*, const nrc::ContextSettings&, const nrc::vulkan::Buffers*,
                                        const char*);
    using FnPopulateShaderConstants = nrc::Status (*)(const nrc::vulkan::Context*, NrcConstants&);
    using FnBeginFrame = nrc::Status (*)(nrc::vulkan::Context*, VkCommandBuffer, const nrc::FrameSettings&);
    using FnQueryAndTrain = nrc::Status (*)(nrc::vulkan::Context*, VkCommandBuffer, float*);
    using FnEndFrame = nrc::Status (*)(nrc::vulkan::Context*, VkQueue);
    using FnGetBufferUsageFlags = VkBufferUsageFlags (*)(const nrc::vulkan::Context*, const nrc::AllocationInfo&);
    using FnGetVulkanDeviceExtensions = uint32_t (*)(char const* const*&);
    using FnGetVulkanInstanceExtensions = uint32_t (*)(char const* const*&);
    using FnGetVulkanDeviceFeatures = uint32_t (*)(char const* const*&);

    struct NrcVulkanApi
    {
#ifdef _WIN32
        HMODULE module = nullptr;
#endif
        FnInitialize initialize = nullptr;
        FnShutdown shutdown = nullptr;
        FnComputeIdealTrainingDims computeIdealTrainingDims = nullptr;
        FnContextCreate contextCreate = nullptr;
        FnContextDestroy contextDestroy = nullptr;
        FnGetBuffersAllocationInfo getBuffersAllocationInfo = nullptr;
        FnConfigure configure = nullptr;
        FnPopulateShaderConstants populateShaderConstants = nullptr;
        FnBeginFrame beginFrame = nullptr;
        FnQueryAndTrain queryAndTrain = nullptr;
        FnEndFrame endFrame = nullptr;
        FnGetBufferUsageFlags getBufferUsageFlags = nullptr;
        FnGetVulkanDeviceExtensions getVulkanDeviceExtensions = nullptr;
        FnGetVulkanInstanceExtensions getVulkanInstanceExtensions = nullptr;
        FnGetVulkanDeviceFeatures getVulkanDeviceFeatures = nullptr;

        [[nodiscard]] bool load(const std::wstring& exeDir)
        {
#ifdef _WIN32
            const std::filesystem::path dllPath = std::filesystem::path(exeDir) / L"NRC_Vulkan.dll";
            module = LoadLibraryW(dllPath.c_str());
            if (module == nullptr) {
                module = LoadLibraryW(L"NRC_Vulkan.dll");
            }
            if (module == nullptr) {
                logWarn(std::format("NRC_Vulkan.dll not found next to executable (GetLastError={})", GetLastError()),
                        "NRC");
                return false;
            }

            const auto resolve = [this]<typename Fn>(Fn& outFn, const char* symbol) -> bool
            {
                const FARPROC proc = GetProcAddress(module, symbol);
                if (proc == nullptr) {
                    logError(std::format("NRC_Vulkan.dll missing export: {}", symbol), "NRC");
                    return false;
                }
                std::memcpy(&outFn, &proc, sizeof(outFn));
                return true;
            };

            const bool ok =
                resolve(initialize, "?Initialize@vulkan@nrc@@YA?AW4Status@2@AEBUGlobalSettings@2@@Z") &&
                resolve(shutdown, "?Shutdown@vulkan@nrc@@YAXXZ") &&
                resolve(computeIdealTrainingDims, "?ComputeIdealTrainingDimensions@nrc@@YA?AUnrc_uint2@@AEBU2@IM@Z") &&
                resolve(contextCreate,
                        "?Create@Context@vulkan@nrc@@SA?AW4Status@3@PEAUVkDevice_T@@PEAUVkPhysicalDevice_T@@"
                        "PEAUVkInstance_T@@AEAPEAV123@@Z") &&
                resolve(contextDestroy, "?Destroy@Context@vulkan@nrc@@SA?AW4Status@3@AEAV123@@Z") &&
                resolve(getBuffersAllocationInfo,
                        "?GetBuffersAllocationInfo@Context@vulkan@nrc@@SA?AW4Status@3@AEBUContextSettings@3@"
                        "AEAUBuffersAllocationInfo@3@@Z") &&
                resolve(configure,
                        "?Configure@Context@vulkan@nrc@@QEAA?AW4Status@3@AEBUContextSettings@3@"
                        "PEBUBuffers@23@PEBD@Z") &&
                resolve(populateShaderConstants,
                        "?PopulateShaderConstants@Context@vulkan@nrc@@QEBA?AW4Status@3@AEAUNrcConstants@@@Z") &&
                resolve(
                    beginFrame,
                    "?BeginFrame@Context@vulkan@nrc@@QEAA?AW4Status@3@PEAUVkCommandBuffer_T@@AEBUFrameSettings@3@@Z") &&
                resolve(queryAndTrain,
                        "?QueryAndTrain@Context@vulkan@nrc@@QEAA?AW4Status@3@PEAUVkCommandBuffer_T@@PEAM@Z") &&
                resolve(endFrame, "?EndFrame@Context@vulkan@nrc@@QEAA?AW4Status@3@PEAUVkQueue_T@@@Z") &&
                resolve(getBufferUsageFlags, "?GetBufferUsageFlags@Context@vulkan@nrc@@QEBAIAEBUAllocationInfo@3@@Z") &&
                resolve(getVulkanDeviceExtensions, "?GetVulkanDeviceExtensions@vulkan@nrc@@YAIAEAPEBQEBD@Z") &&
                resolve(getVulkanInstanceExtensions, "?GetVulkanInstanceExtensions@vulkan@nrc@@YAIAEAPEBQEBD@Z") &&
                resolve(getVulkanDeviceFeatures, "?GetVulkanDeviceFeatures@vulkan@nrc@@YAIAEAPEBQEBD@Z");

            if (!ok) {
                unload();
                return false;
            }
            return true;
#else
            (void)exeDir;
            return false;
#endif
        }

        void unload() noexcept
        {
#ifdef _WIN32
            if (module != nullptr) {
                FreeLibrary(module);
                module = nullptr;
            }
#endif
            initialize = nullptr;
            shutdown = nullptr;
            computeIdealTrainingDims = nullptr;
            contextCreate = nullptr;
            contextDestroy = nullptr;
            getBuffersAllocationInfo = nullptr;
            configure = nullptr;
            populateShaderConstants = nullptr;
            beginFrame = nullptr;
            queryAndTrain = nullptr;
            endFrame = nullptr;
            getBufferUsageFlags = nullptr;
            getVulkanDeviceExtensions = nullptr;
            getVulkanInstanceExtensions = nullptr;
            getVulkanDeviceFeatures = nullptr;
        }
    };
} // namespace

struct NrcRadianceCache::Impl
{
    NrcVulkanApi api{};
    nrc::vulkan::Context* context = nullptr;
    nrc::FrameSettings pendingFrameSettings{};
    bool sdkInitialized = false;
    std::wstring depsDirWide{};
};

NrcRadianceCache::NrcRadianceCache(const Device& deviceIn, const VkAllocator& allocatorIn,
                                   DescriptorManager& descriptorManagerIn) :
    device(deviceIn), allocator(allocatorIn), descriptorManager(descriptorManagerIn), impl(new Impl())
{
}

NrcRadianceCache::~NrcRadianceCache()
{
    shutdown();
    delete impl;
    impl = nullptr;
}

void NrcRadianceCache::createIsolationState()
{
    const vk::DescriptorSetLayoutCreateInfo setLayoutInfo{.bindingCount = 0u, .pBindings = nullptr};
    emptySetLayout = vk::raii::DescriptorSetLayout(device.vkdevice, setLayoutInfo);

    const vk::DescriptorSetLayout rawLayout = *emptySetLayout;
    const vk::PipelineLayoutCreateInfo pipeLayoutInfo{.setLayoutCount = 1u, .pSetLayouts = &rawLayout};
    emptyPipelineLayout = vk::raii::PipelineLayout(device.vkdevice, pipeLayoutInfo);

    const vk::DescriptorPoolSize dummyPoolSize{.type = vk::DescriptorType::eStorageBuffer, .descriptorCount = 1u};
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

bool NrcRadianceCache::init(const ShaderObjects& shaderObjects)
{
    ZoneScopedN("NrcRadianceCache::init");
    if (available) {
        return true;
    }

    if (const char* envWait = std::getenv("ENGINE_NRC_HOST_WAIT"); envWait != nullptr && *envWait != '\0') {
        const std::string_view v(envWait);
        hostWaitFallback = (v == "1" || v == "true" || v == "on");
        if (hostWaitFallback) {
            logInfo("ENGINE_NRC_HOST_WAIT=1 diagnostic fallback enabled", "NRC");
        }
    }

    if (!device.capabilities.hasBinaryImport) {
        logWarn("NRC unavailable: VK_NVX_binary_import is not supported on this device", "NRC");
        settings.mode = RadianceCacheMode::Off;
        lastStats.available = false;
        return false;
    }

    impl->depsDirWide = executableDirectoryWide();
    if (!impl->api.load(impl->depsDirWide)) {
        settings.mode = RadianceCacheMode::Off;
        lastStats.available = false;
        return false;
    }

    // Log NRC SDK Vulkan requirements for diagnostics
    {
        const auto joinStrings = [](char const* const* arr, uint32_t count)
        {
            std::string out;
            for (uint32_t i = 0; i < count; ++i) {
                if (i > 0) {
                    out += ", ";
                }
                out += (arr[i] != nullptr) ? arr[i] : "<null>";
            }
            return out;
        };
        char const* const* devExts = nullptr;
        const uint32_t devExtCount = impl->api.getVulkanDeviceExtensions(devExts);
        char const* const* instExts = nullptr;
        const uint32_t instExtCount = impl->api.getVulkanInstanceExtensions(instExts);
        char const* const* devFeats = nullptr;
        const uint32_t devFeatCount = impl->api.getVulkanDeviceFeatures(devFeats);
        logInfo(
            std::format("NRC 0.16 required device extensions ({}): {}", devExtCount, joinStrings(devExts, devExtCount)),
            "NRC");
        logInfo(std::format("NRC 0.16 required instance extensions ({}): {}", instExtCount,
                            joinStrings(instExts, instExtCount)),
                "NRC");
        logInfo(std::format("NRC 0.16 required device features ({}): {}", devFeatCount,
                            joinStrings(devFeats, devFeatCount)),
                "NRC");
    }

    createIsolationState();
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        nrcDataBuffers[i] = createHostBuffer(sizeof(GpuNrcData), allocator.allocator, device.vkdevice,
                                             device.queueFamilyIndices, std::format("NrcData_{}", i), nullptr);
    }

    updateShader = shaderObjects.createComputeShader("nrc_update.spv", "nrcUpdateMain", "NrcUpdate");
    resolveShader = shaderObjects.createComputeShader("nrc_resolve.spv", "nrcResolveMain", "NrcResolve");

    available = true;
    lastStats.available = true;
    logInfo("NRC 0.16 ready (VK_NVX_binary_import, lazy SDK context, VMA-managed buffers, pause-not-destroy)", "NRC");
    return true;
}

bool NrcRadianceCache::ensureSdkContext()
{
    if (impl->context != nullptr) {
        return true;
    }
    if (!available) {
        return false;
    }

    nrc::GlobalSettings globalSettings{};
    globalSettings.majorVersion = NRC_VERSION_MAJOR;
    globalSettings.minorVersion = NRC_VERSION_MINOR;
    globalSettings.loggerFn = &nrcLoggerCallback;
    globalSettings.enableGPUMemoryAllocation = false; // M4 §4: engine owns/frees NRC buffers via VMA
    globalSettings.enableDebugBuffers = false;
    globalSettings.maxNumFramesInFlight = MAX_FRAMES_IN_FLIGHT;
    globalSettings.depsDirectoryPath = impl->depsDirWide.c_str();

    nrc::Status status = impl->api.initialize(globalSettings);
    if (status != nrc::Status::OK) {
        logError(std::format("nrc::vulkan::Initialize failed: {}", nrcStatusName(status)), "NRC");
        available = false;
        lastStats.available = false;
        return false;
    }
    impl->sdkInitialized = true;

    status = impl->api.contextCreate(static_cast<VkDevice>(*device.vkdevice),
                                     static_cast<VkPhysicalDevice>(*device.physicalDevice),
                                     static_cast<VkInstance>(*device.instance), impl->context);
    if (status != nrc::Status::OK || impl->context == nullptr) {
        logError(std::format("nrc::vulkan::Context::Create failed: {}", nrcStatusName(status)), "NRC");
        impl->api.shutdown();
        impl->sdkInitialized = false;
        available = false;
        lastStats.available = false;
        return false;
    }
    return true;
}

void NrcRadianceCache::destroyOwnedBuffers() noexcept
{
    for (OwnedBuffer& ob : ownedBuffers) {
        destroyVmaBuffer(allocator.allocator, ob.buffer, ob.memory, "GPU/NrcBuffers");
        ob.address = 0;
        ob.size = 0;
        ob.rawMemory = VK_NULL_HANDLE;
        ob.rawOffset = 0;
    }
    lastStats.allocatedBufferBytes = 0;
}

bool NrcRadianceCache::ensureConfigured(vk::Extent2D renderExtent, const glm::vec3& sceneBoundsMin,
                                        const glm::vec3& sceneBoundsMax, bool forceReset)
{
    if (!available || renderExtent.width == 0u || renderExtent.height == 0u) {
        return false;
    }
    if (!ensureSdkContext()) {
        return false;
    }

    // Grow-only Configure (M4 §4): never reconfigure on resolution shrink or per slider drag
    const bool extentGrew = !configured || (renderExtent.width > configuredFrameExtent.width) ||
        (renderExtent.height > configuredFrameExtent.height);
    const bool boundsGrew = !configured || (sceneBoundsMin.x < configuredBoundsMin.x) ||
        (sceneBoundsMin.y < configuredBoundsMin.y) || (sceneBoundsMin.z < configuredBoundsMin.z) ||
        (sceneBoundsMax.x > configuredBoundsMax.x) || (sceneBoundsMax.y > configuredBoundsMax.y) ||
        (sceneBoundsMax.z > configuredBoundsMax.z);

    if (!extentGrew && !boundsGrew && !forceReset) {
        return true;
    }

    // Drain GPU before replacing VMA buffers passed to NRC
    device.vkdevice.waitIdle();

    const vk::Extent2D newFrameExtent{
        std::max(configuredFrameExtent.width, renderExtent.width),
        std::max(configuredFrameExtent.height, renderExtent.height),
    };
    const glm::vec3 newMin = configured ? glm::min(configuredBoundsMin, sceneBoundsMin) : sceneBoundsMin;
    const glm::vec3 newMax = configured ? glm::max(configuredBoundsMax, sceneBoundsMax) : sceneBoundsMax;

    // Size training buffers for up to 8 iterations so runtime trainingIterations (1..8) never requires reconfigure
    const nrc_uint2 frameDims{newFrameExtent.width, newFrameExtent.height};
    const uint32_t maxCapacityIters = std::max(settings.trainingIterations, 8u);
    const nrc_uint2 maxTrainDims = impl->api.computeIdealTrainingDims(frameDims, maxCapacityIters, 0.0f);

    nrc::ContextSettings ctxSettings{};
    ctxSettings.learnIrradiance = false;
    ctxSettings.includeDirectLighting = false; // bounce-1 evaluates X2 direct+emissive; NRC predicts indirect only
    ctxSettings.requestReset = forceReset;
    ctxSettings.sceneBoundsMin = {newMin.x, newMin.y, newMin.z};
    ctxSettings.sceneBoundsMax = {newMax.x, newMax.y, newMax.z};
    ctxSettings.smallestResolvableFeatureSize = std::max(settings.smallestResolvableFeatureSize, 1e-4f);
    ctxSettings.frameDimensions = frameDims;
    ctxSettings.trainingDimensions = maxTrainDims;
    ctxSettings.samplesPerPixel = 1u;
    ctxSettings.maxPathVertices = std::clamp(settings.maxTrainingPathVertices, 3u, 12u);

    nrc::BuffersAllocationInfo allocInfos{};
    nrc::Status status = impl->api.getBuffersAllocationInfo(ctxSettings, allocInfos);
    if (status != nrc::Status::OK) {
        logError(std::format("NRC GetBuffersAllocationInfo failed: {}", nrcStatusName(status)), "NRC");
        return false;
    }

    // Reallocate VMA buffers only when sizes change (manual reset with same sizes reuses existing buffers)
    const bool needRealloc = !configured || extentGrew || (ctxSettings.maxPathVertices != configuredMaxPathVertices);
    if (needRealloc) {
        destroyOwnedBuffers();
        uint64_t totalBytes = 0;

        for (size_t i = 0; i < static_cast<size_t>(nrc::BufferIdx::Count); ++i) {
            const auto idx = static_cast<nrc::BufferIdx>(i);
            const nrc::AllocationInfo& info = allocInfos[idx];
            OwnedBuffer& ob = ownedBuffers[i];
            if (info.elementCount == 0 || info.elementSize == 0) {
                continue;
            }

            const vk::DeviceSize byteSize =
                std::max<vk::DeviceSize>(static_cast<vk::DeviceSize>(info.elementCount) * info.elementSize, 16u);
            const VkBufferUsageFlags sdkUsage = impl->api.getBufferUsageFlags(impl->context, info);
            const VkBufferUsageFlags usage = sdkUsage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

            VkBufferCreateInfo bufInfo{};
            bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufInfo.size = byteSize;
            bufInfo.usage = usage;
            bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo vmaInfo{};
            if (info.useReadbackHeap) {
                vmaInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
                vmaInfo.flags =
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
            } else {
                vmaInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
                vmaInfo.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
            }

            VkBuffer rawBuf = VK_NULL_HANDLE;
            VmaAllocation rawAlloc = nullptr;
            VmaAllocationInfo outAllocInfo{};
            const VkResult res =
                vmaCreateBuffer(allocator.allocator, &bufInfo, &vmaInfo, &rawBuf, &rawAlloc, &outAllocInfo);
            if (res != VK_SUCCESS) {
                logError(std::format("VMA allocation failed for NRC buffer {} ({} B, VkResult={})",
                                     info.debugName != nullptr ? info.debugName : "unnamed", byteSize,
                                     static_cast<int>(res)),
                         "NRC");
                destroyOwnedBuffers();
                return false;
            }

            ob.buffer = vk::raii::Buffer(device.vkdevice, rawBuf);
            ob.memory = rawAlloc;
            ob.size = byteSize;
            ob.rawMemory = outAllocInfo.deviceMemory;
            ob.rawOffset = outAllocInfo.offset;
            ob.address = device.vkdevice.getBufferAddress({.buffer = *ob.buffer});
            if (info.debugName != nullptr) {
                setDebugName(device.vkdevice, ob.buffer, std::format("NRC_{}", info.debugName));
            }
            totalBytes += byteSize;

            logInfo(std::format(
                        "  NRC buffer[{}] '{}': count={} stride={} size={:.2f} MiB shared={} uav={} rb={} usage=0x{:x}",
                        i, info.debugName != nullptr ? info.debugName : "?", info.elementCount, info.elementSize,
                        static_cast<double>(byteSize) / (1024.0 * 1024.0), info.isOnSharedHeap, info.allowUAV,
                        info.useReadbackHeap, usage),
                    "NRC");
        }
        lastStats.allocatedBufferBytes = totalBytes;
    }

    nrc::vulkan::Buffers sdkBuffers{};
    for (size_t i = 0; i < static_cast<size_t>(nrc::BufferIdx::Count); ++i) {
        const auto idx = static_cast<nrc::BufferIdx>(i);
        const OwnedBuffer& ob = ownedBuffers[i];
        if (*ob.buffer != nullptr) {
            sdkBuffers[idx].resource = static_cast<VkBuffer>(*ob.buffer);
            sdkBuffers[idx].allocatedSize = static_cast<size_t>(ob.size);
            sdkBuffers[idx].allocatedOffset = static_cast<size_t>(ob.rawOffset);
            sdkBuffers[idx].memory = ob.rawMemory;
            sdkBuffers[idx].deviceAddress = static_cast<VkDeviceAddress>(ob.address);
        }
    }

    status = impl->api.configure(impl->context, ctxSettings, &sdkBuffers, nullptr);
    if (status != nrc::Status::OK) {
        logError(std::format("NRC Context::Configure failed: {}", nrcStatusName(status)), "NRC");
        return false;
    }

    configured = true;
    configuredFrameExtent = newFrameExtent;
    configuredTrainingExtent = vk::Extent2D{maxTrainDims.x, maxTrainDims.y};
    configuredBoundsMin = newMin;
    configuredBoundsMax = newMax;
    configuredMaxPathVertices = ctxSettings.maxPathVertices;
    maxQueryCount = static_cast<uint32_t>(allocInfos[nrc::BufferIdx::QueryRadiance].elementCount);
    maxTrainingVertices = static_cast<uint32_t>(allocInfos[nrc::BufferIdx::TrainingPathVertices].elementCount);

    ++lastStats.configureCount;
    lastStats.configured = true;
    lastStats.configuredFrameExtent = configuredFrameExtent;
    lastStats.configuredTrainingExtent = configuredTrainingExtent;

    logInfo(std::format("NRC configured (#{}): frame={}x{} trainMax={}x{} maxVerts={} "
                        "bounds=[({:.1f},{:.1f},{:.1f})..({:.1f},{:.1f},{:.1f})] total={:.1f} MiB",
                        lastStats.configureCount, configuredFrameExtent.width, configuredFrameExtent.height,
                        configuredTrainingExtent.width, configuredTrainingExtent.height, configuredMaxPathVertices,
                        newMin.x, newMin.y, newMin.z, newMax.x, newMax.y, newMax.z,
                        static_cast<double>(lastStats.allocatedBufferBytes) / (1024.0 * 1024.0)),
            "NRC");
    return true;
}

void NrcRadianceCache::beginFrame(uint32_t /*frameSlot*/, vk::Extent2D renderExtent, const glm::vec3& sceneBoundsMin,
                                  const glm::vec3& sceneBoundsMax, DebugView activeDebugView, uint32_t debugParam,
                                  bool indirectEnabled, bool unbiasedAccumulation)
{
    ZoneScopedN("NrcRadianceCache::beginFrame");
    const bool isNrcDebug = (activeDebugView == DebugView::NrcCache);
    const bool primaryCacheMode =
        !indirectEnabled && !isNrcDebug && settings.primaryCacheWhenIndirectOff && !unbiasedAccumulation;
    // Pause-not-destroy: when Off (or unbiased multi-bounce Accumulation GT), skip all NRC passes at 0.00 ms
    const bool wantActive = available && (settings.mode == RadianceCacheMode::Nrc) &&
        (indirectEnabled || isNrcDebug || primaryCacheMode) && (!unbiasedAccumulation || isNrcDebug);

    if (!wantActive) {
        activeThisFrame = false;
        directCacheViewThisFrame = false;
        primaryCacheModeThisFrame = false;
        lastStats.activeThisFrame = false;
        lastStats.paused = configured;
        TracyPlot("GI/NrcActive", 0LL);
        return;
    }

    const bool forceReset = settings.requestResetNextFrame;
    settings.requestResetNextFrame = false;

    if (!ensureConfigured(renderExtent, sceneBoundsMin, sceneBoundsMax, forceReset)) {
        activeThisFrame = false;
        directCacheViewThisFrame = false;
        primaryCacheModeThisFrame = false;
        lastStats.activeThisFrame = false;
        lastStats.paused = configured;
        TracyPlot("GI/NrcActive", 0LL);
        return;
    }

    const uint32_t iters = std::clamp(settings.trainingIterations, 1u, 8u);
    const nrc_uint2 activeFrameDims{renderExtent.width, renderExtent.height};
    nrc_uint2 trainDims = impl->api.computeIdealTrainingDims(activeFrameDims, iters, 0.0f);
    trainDims.x = std::clamp(trainDims.x, 1u, configuredTrainingExtent.width);
    trainDims.y = std::clamp(trainDims.y, 1u, configuredTrainingExtent.height);
    usedTrainingExtent = vk::Extent2D{trainDims.x, trainDims.y};

    // DebugView::NrcCache param == 0 or primaryCacheMode queries vertex 0 directly (DirectCacheView)
    primaryCacheModeThisFrame = primaryCacheMode;
    directCacheViewThisFrame = (isNrcDebug && (debugParam == 0u)) || primaryCacheMode;

    nrc::FrameSettings fs{};
    fs.maxExpectedAverageRadianceValue = std::clamp(settings.maxExpectedAverageRadiance, 0.05f, 100.0f);
    fs.skipDeltaVertices = settings.skipDeltaVertices;
    fs.terminationHeuristicThreshold = std::clamp(settings.terminationHeuristicThreshold, 0.0f, 1.0f);
    fs.trainingTerminationHeuristicThreshold = std::clamp(settings.trainingTerminationHeuristicThreshold, 0.01f, 1.0f);
    fs.resolveMode =
        directCacheViewThisFrame ? NrcResolveMode::DirectCacheView : NrcResolveMode::AddQueryResultToOutput;
    fs.trainTheCache = settings.trainCache;
    fs.usedTrainingDimensions = trainDims;
    fs.selfTrainingAttenuation = std::clamp(settings.selfTrainingAttenuation, 0.0f, 1.0f);
    fs.numTrainingIterations = iters;
    fs.learningRate = std::clamp(settings.learningRate, 1e-4f, 5e-2f);
    impl->pendingFrameSettings = fs;

    activeThisFrame = true;
    lastStats.activeThisFrame = true;
    lastStats.paused = false;
    lastStats.usedTrainingExtent = usedTrainingExtent;
    TracyPlot("GI/NrcActive", 1LL);
}

void NrcRadianceCache::uploadGpuNrcData(uint32_t frameSlot)
{
    GpuNrcData gpu{};
    const nrc::Status status = impl->api.populateShaderConstants(impl->context, gpu.constants);
    if (status != nrc::Status::OK) {
        logError(std::format("NRC PopulateShaderConstants failed: {}", nrcStatusName(status)), "NRC");
    }

    gpu.counterAddress = ownedBuffers[static_cast<size_t>(nrc::BufferIdx::Counter)].address;
    gpu.queryPathInfoAddress = ownedBuffers[static_cast<size_t>(nrc::BufferIdx::QueryPathInfo)].address;
    gpu.trainingPathInfoAddress = ownedBuffers[static_cast<size_t>(nrc::BufferIdx::TrainingPathInfo)].address;
    gpu.trainingPathVerticesAddress = ownedBuffers[static_cast<size_t>(nrc::BufferIdx::TrainingPathVertices)].address;
    gpu.queryRadianceParamsAddress = ownedBuffers[static_cast<size_t>(nrc::BufferIdx::QueryRadianceParams)].address;
    gpu.queryRadianceAddress = ownedBuffers[static_cast<size_t>(nrc::BufferIdx::QueryRadiance)].address;
    gpu.usedTrainingWidth = usedTrainingExtent.width;
    gpu.usedTrainingHeight = usedTrainingExtent.height;
    gpu.maxQueryCount = maxQueryCount;
    gpu.maxTrainingVertices = maxTrainingVertices;

    *static_cast<GpuNrcData*>(nrcDataBuffers[frameSlot].mapped) = gpu;
}

void NrcRadianceCache::recordBeginFrame(const vk::raii::CommandBuffer& isolatedCmd, uint32_t frameSlot,
                                        [[maybe_unused]] VkTracyContext* tracyCtx)
{
    if (!activeThisFrame || impl->context == nullptr) {
        return;
    }
    ZoneScopedN("NrcBeginFrame");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneNrcBegin, *isolatedCmd, "GPU_NrcBeginFrame", gpuTrace);
#endif

    // M4 §4: isolate legacy descriptor state in its own primary command buffer
    isolatedCmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *emptyPipelineLayout, 0u, *emptyDescSet, nullptr);

    const nrc::Status status =
        impl->api.beginFrame(impl->context, static_cast<VkCommandBuffer>(*isolatedCmd), impl->pendingFrameSettings);
    if (status != nrc::Status::OK) {
        logError(std::format("NRC BeginFrame failed: {}", nrcStatusName(status)), "NRC");
    }

    // PopulateShaderConstants reflects BeginFrame's FrameSettings (resolveMode, unpack multiplier, heuristic flags)
    uploadGpuNrcData(frameSlot);

    const vk::MemoryBarrier2 afterBegin{
        .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
        .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
    };
    isolatedCmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &afterBegin});
}

void NrcRadianceCache::recordUpdate(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot,
                                    const NrcUpdateInputs& inputs, [[maybe_unused]] VkTracyContext* tracyCtx) const
{
    if (!activeThisFrame || !settings.trainCache || *updateShader == nullptr) {
        return;
    }
    ZoneScopedN("NrcUpdate");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneNrcUpdate, *cmd, "GPU_NrcUpdate", gpuTrace);
#endif

    // Serialize counter/query buffer writes between pathtrace query pass and sparse update pass
    const vk::MemoryBarrier2 preUpdate{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
    };
    cmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &preUpdate});

    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *updateShader);

    uint32_t flags = 0u;
    if (inputs.skyEnabled) {
        flags |= kNrcUpdateFlagSkyEnabled;
    }
    if (inputs.enableFireflyClamp) {
        flags |= kNrcUpdateFlagFireflyClamp;
    }

    const NrcUpdatePushData push{
        .frameRoot = inputs.frameRootAddress,
        .worldLights = inputs.worldLightsAddress,
        .nrcData = nrcDataBuffers[frameSlot].address,
        .lightPresample = inputs.lightPresampleAddress,
        .totalLightCount = inputs.totalLightCount,
        .flags = flags,
        .maxBounceRadiance = inputs.maxBounceRadiance,
        .skyIntensity = inputs.skyIntensity,
        .sunToLight = inputs.sunToLight,
        .skyZenithColor = inputs.skyZenithColor,
        .skyHorizonColor = inputs.skyHorizonColor,
        .sunRadiance = inputs.sunRadiance,
    };
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(usedTrainingExtent.width, 8u), divCeil(usedTrainingExtent.height, 8u), 1u);
}

void NrcRadianceCache::recordQueryAndTrain(const vk::raii::CommandBuffer& isolatedCmd,
                                           [[maybe_unused]] VkTracyContext* tracyCtx)
{
    if (!activeThisFrame || impl->context == nullptr) {
        return;
    }
    ZoneScopedN("NrcInferTrain");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneNrcInferTrain, *isolatedCmd, "GPU_NrcInferTrain", gpuTrace);
#endif

    const vk::MemoryBarrier2 preSdk{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
        .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
    };
    isolatedCmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &preSdk});

    // M4 §4: bind empty legacy descriptor set before NRC CUDA/compute kernels; pass nullptr for loss pointer
    isolatedCmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *emptyPipelineLayout, 0u, *emptyDescSet, nullptr);

    const nrc::Status status =
        impl->api.queryAndTrain(impl->context, static_cast<VkCommandBuffer>(*isolatedCmd), nullptr);
    if (status != nrc::Status::OK) {
        logError(std::format("NRC QueryAndTrain failed: {}", nrcStatusName(status)), "NRC");
    } else if (settings.trainCache) {
        ++lastStats.trainedFrames;
    }

    const vk::MemoryBarrier2 postSdk{
        .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
        .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
    };
    isolatedCmd.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1u, .pMemoryBarriers = &postSdk});
}

void NrcRadianceCache::recordResolve(const vk::raii::CommandBuffer& cmd, uint32_t frameSlot,
                                     const NrcResolveInputs& inputs, [[maybe_unused]] VkTracyContext* tracyCtx) const
{
    if (!activeThisFrame || *resolveShader == nullptr || inputs.renderExtent.width == 0u ||
        inputs.renderExtent.height == 0u) {
        return;
    }
    ZoneScopedN("NrcResolve");
#ifdef TRACY_ENABLE
    const bool gpuTrace = tracyCtx != nullptr && tracyCtx->isActive();
    TracyVkCtx const gpuCtx = gpuTrace ? tracyCtx->getHandle() : nullptr;
    TracyVkNamedZone(gpuCtx, gpuZoneNrcResolve, *cmd, "GPU_NrcResolve", gpuTrace);
#endif

    const vk::ImageSubresourceRange colorRange{vk::ImageAspectFlagBits::eColor, 0u, 1u, 0u, 1u};
    std::array<vk::ImageMemoryBarrier2, 5> preBarriers{};
    uint32_t preCount = 0u;
    const auto pushToGeneral = [&](vk::Image img, bool preserveContents)
    {
        if (img == vk::Image{}) {
            return;
        }
        preBarriers[preCount++] = vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eFragmentShader,
            .srcAccessMask = preserveContents ? vk::AccessFlagBits2::eShaderSampledRead : vk::AccessFlagBits2::eNone,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
            .oldLayout = preserveContents ? vk::ImageLayout::eShaderReadOnlyOptimal : vk::ImageLayout::eUndefined,
            .newLayout = vk::ImageLayout::eGeneral,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = img,
            .subresourceRange = colorRange,
        };
    };

    const bool doGiReservoir = !inputs.directCacheView && inputs.writeGiReservoir && (inputs.giConstantsAddress != 0u);
    if (inputs.directCacheView) {
        pushToGeneral(inputs.primaryCacheImage, false);
    } else if (!doGiReservoir) {
        pushToGeneral(inputs.indirectRadianceImage, true);
        if (inputs.writeNrdDemod) {
            pushToGeneral(inputs.indirectDemodDiffImage, true);
            pushToGeneral(inputs.indirectDemodSpecImage, true);
        }
    }
    if (inputs.writeDebugView) {
        pushToGeneral(inputs.resolvedColorImage, false);
    }
    if (preCount > 0u) {
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .imageMemoryBarrierCount = preCount,
            .pImageMemoryBarriers = preBarriers.data(),
        });
    }

    // Rebind engine resource + sampler heaps immediately after isolated QueryAndTrain cmdbuf
    cmd.bindResourceHeapEXT(descriptorManager.resourceHeapInfo);
    cmd.bindSamplerHeapEXT(descriptorManager.samplerHeapInfo);
    cmd.bindShadersEXT(vk::ShaderStageFlagBits::eCompute, *resolveShader);

    uint32_t flags = 0u;
    if (inputs.writeNrdDemod && !inputs.directCacheView && !doGiReservoir) {
        flags |= kNrcResolveFlagWriteNrdDemod;
    }
    if (inputs.writeDebugView) {
        flags |= kNrcResolveFlagWriteDebugView;
    }
    if (inputs.directCacheView) {
        flags |= kNrcResolveFlagDirectCacheView;
    }
    if (inputs.enableFireflyClamp) {
        flags |= kNrcResolveFlagFireflyClamp;
    }
    if (doGiReservoir) {
        flags |= kNrcResolveFlagWriteGiReservoir;
    }

    const NrcResolvePushData push{
        .frameRoot = inputs.frameRootAddress,
        .nrcData = nrcDataBuffers[frameSlot].address,
        .giConstants = doGiReservoir ? inputs.giConstantsAddress : 0u,
        .indirectRadianceStorage =
            (inputs.directCacheView || doGiReservoir) ? kNoneIndex : inputs.indirectRadianceStorage,
        .primaryCacheStorage = inputs.directCacheView ? inputs.primaryCacheStorage : kNoneIndex,
        .indirectDemodDiffStorage = (inputs.writeNrdDemod && !inputs.directCacheView && !doGiReservoir)
            ? inputs.indirectDemodDiffStorage
            : kNoneIndex,
        .indirectDemodSpecStorage = (inputs.writeNrdDemod && !inputs.directCacheView && !doGiReservoir)
            ? inputs.indirectDemodSpecStorage
            : kNoneIndex,
        .indirectDiffFracSampled = (inputs.writeNrdDemod && !inputs.directCacheView && !doGiReservoir)
            ? inputs.indirectDiffFracSampled
            : kNoneIndex,
        .flags = flags,
        .demodExposure = inputs.demodExposure,
        .maxBounceRadiance = inputs.maxBounceRadiance,
    };
    cmd.pushDataEXT(vk::PushDataInfoEXT{.offset = 0u, .data = {.address = &push, .size = sizeof(push)}});
    cmd.dispatch(divCeil(inputs.renderExtent.width, 8u), divCeil(inputs.renderExtent.height, 8u), 1u);

    std::array<vk::ImageMemoryBarrier2, 5> postBarriers{};
    uint32_t postCount = 0u;
    const auto pushToRead = [&](vk::Image img)
    {
        if (img == vk::Image{}) {
            return;
        }
        postBarriers[postCount++] = vk::ImageMemoryBarrier2{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eFragmentShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderSampledRead,
            .oldLayout = vk::ImageLayout::eGeneral,
            .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = img,
            .subresourceRange = colorRange,
        };
    };

    if (inputs.directCacheView) {
        pushToRead(inputs.primaryCacheImage);
    } else if (!doGiReservoir) {
        pushToRead(inputs.indirectRadianceImage);
        if (inputs.writeNrdDemod) {
            pushToRead(inputs.indirectDemodDiffImage);
            pushToRead(inputs.indirectDemodSpecImage);
        }
    }
    if (inputs.writeDebugView) {
        pushToRead(inputs.resolvedColorImage);
    }
    if (postCount > 0u) {
        cmd.pipelineBarrier2(vk::DependencyInfo{
            .imageMemoryBarrierCount = postCount,
            .pImageMemoryBarriers = postBarriers.data(),
        });
    }
}

void NrcRadianceCache::endFrame(vk::Queue graphicsQueue)
{
    if (!activeThisFrame || impl->context == nullptr) {
        return;
    }
    ZoneScopedN("NrcEndFrame");
    const nrc::Status status = impl->api.endFrame(impl->context, static_cast<VkQueue>(graphicsQueue));
    if (status != nrc::Status::OK) {
        logError(std::format("NRC EndFrame failed: {}", nrcStatusName(status)), "NRC");
    }
}

void NrcRadianceCache::shutdown() noexcept
{
    if (impl == nullptr) {
        return;
    }

    if (impl->context != nullptr && impl->api.contextDestroy != nullptr) {
        (void)impl->api.contextDestroy(*impl->context);
        impl->context = nullptr;
    }
    if (impl->sdkInitialized && impl->api.shutdown != nullptr) {
        impl->api.shutdown();
        impl->sdkInitialized = false;
    }
    destroyOwnedBuffers();
    for (HostBuffer& hb : nrcDataBuffers) {
        destroyHostBuffer(allocator.allocator, hb, nullptr);
    }
    updateShader = nullptr;
    resolveShader = nullptr;
    emptyDescSet = nullptr;
    emptyDescPool = nullptr;
    emptyPipelineLayout = nullptr;
    emptySetLayout = nullptr;

    impl->api.unload();
    available = false;
    configured = false;
    activeThisFrame = false;
    directCacheViewThisFrame = false;
    lastStats = {};
}
