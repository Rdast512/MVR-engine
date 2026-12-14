#include "engine_ui.hpp"

#include "../static_headers/logger.hpp"
#include "../util/debug.hpp"
#include "../util/vk_tracy.hpp"

#if ENGINE_ENABLE_IMGUI
    #include "imgui.h"
    #include "imgui_impl_sdl3.h"
    #include "imgui_impl_vulkan.h"
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <format>
#include <utility>

#if ENGINE_ENABLE_IMGUI
namespace
{
    [[nodiscard]] double toMiB(vk::DeviceSize bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

    // the swapchain is *_SRGB, so ImGui's sRGB-authored colors must be stored linear
    [[nodiscard]] ImVec4 srgbToLinear(const ImVec4& color)
    {
        const auto channel = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
        return {channel(color.x), channel(color.y), channel(color.z), color.w};
    }

    [[nodiscard]] std::string formatSize(vk::DeviceSize bytes)
    {
        constexpr vk::DeviceSize kMiB = 1024 * 1024;
        return bytes >= kMiB ? std::format("{:.1f} MiB", toMiB(bytes))
                             : std::format("{:.1f} KiB", static_cast<double>(bytes) / 1024.0);
    }

    // one row of the asset tree: label | value | size, size column left current for the caller
    template <typename... Args>
    void propertyRow(const char* label, std::format_string<Args...> fmt, Args&&... args)
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TreeNodeEx(
            label, ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanFullWidth);
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(std::format(fmt, std::forward<Args>(args)...).c_str());
        ImGui::TableNextColumn();
    }

    void textureRow(const TextureManager& textures, const char* slot, uint32_t heapIndex)
    {
        if (heapIndex == kNoneIndex) {
            return;
        }
        const std::optional<TextureManager::TextureInfo> info = textures.textureInfo(heapIndex);
        if (!info) {
            propertyRow(slot, "missing (heap {})", heapIndex);
            return;
        }
        propertyRow(slot, "{}", info->name);
        ImGui::TextUnformatted(formatSize(info->bytes).c_str());
    }

    [[nodiscard]] const char* alphaModeName(uint32_t flags)
    {
        switch (flags & GpuMaterialFlag::AlphaModeMask) {
        case GpuMaterialFlag::AlphaMask:
            return "mask";
        case GpuMaterialFlag::AlphaBlend:
            return "blend";
        default:
            return "opaque";
        }
    }

    [[nodiscard]] const char* lightTypeName(uint32_t type)
    {
        switch (type) {
        case 0:
            return "Directional";
        case 2:
            return "Spot";
        default:
            return "Point";
        }
    }

    // distinct textures a material samples, base and extension slots
    [[nodiscard]] std::vector<uint32_t> materialTextures(const MaterialStore::MaterialInfo& info)
    {
        const GpuMaterial& m = info.material;
        const MaterialPbrExtension& e = info.extension;
        std::vector<uint32_t> heapIndices{
            m.baseColorTex,
            m.metalRoughTex,
            m.normalTex,
            m.occlusionTex,
            m.emissiveTex,
            e.specular.tex,
            e.specularColor.tex,
            e.clearcoat.tex,
            e.clearcoatRoughness.tex,
            e.clearcoatNormal.tex,
            e.sheenColor.tex,
            e.sheenRoughness.tex,
            e.transmission.tex,
            e.thickness.tex,
            e.iridescence.tex,
            e.iridescenceThickness.tex,
            e.anisotropy.tex,
            e.diffuseTransmission.tex,
            e.diffuseTransmissionColor.tex,
        };
        std::erase(heapIndices, kNoneIndex);
        std::ranges::sort(heapIndices);
        const auto [first, last] = std::ranges::unique(heapIndices);
        heapIndices.erase(first, last);
        return heapIndices;
    }

    void drawMaterialExtensions(const TextureManager& textures, const MaterialPbrExtension& e)
    {
        const auto has = [&e](uint32_t flag) { return (e.flags & flag) != 0; };
        if (has(MaterialExtFlag::Unlit)) {
            propertyRow("Unlit", "yes");
        }
        if (has(MaterialExtFlag::EmissiveStrength)) {
            propertyRow("Emissive strength", "{:.2f}", e.emissiveStrength);
        }
        if (has(MaterialExtFlag::Ior)) {
            propertyRow("IOR", "{:.3f}", e.ior);
        }
        if (has(MaterialExtFlag::Dispersion)) {
            propertyRow("Dispersion", "{:.3f}", e.dispersion);
        }
        if (has(MaterialExtFlag::Specular)) {
            propertyRow("Specular", "{:.2f}, color ({:.2f}, {:.2f}, {:.2f})", e.specularFactor, e.specularColorFactor.r,
                        e.specularColorFactor.g, e.specularColorFactor.b);
            textureRow(textures, "Specular map", e.specular.tex);
            textureRow(textures, "Specular color map", e.specularColor.tex);
        }
        if (has(MaterialExtFlag::Clearcoat)) {
            propertyRow("Clearcoat", "{:.2f}, roughness {:.2f}", e.clearcoatFactor, e.clearcoatRoughnessFactor);
            textureRow(textures, "Clearcoat map", e.clearcoat.tex);
            textureRow(textures, "Clearcoat roughness map", e.clearcoatRoughness.tex);
            textureRow(textures, "Clearcoat normal map", e.clearcoatNormal.tex);
        }
        if (has(MaterialExtFlag::Sheen)) {
            propertyRow("Sheen", "color ({:.2f}, {:.2f}, {:.2f}), roughness {:.2f}", e.sheenColorFactor.r,
                        e.sheenColorFactor.g, e.sheenColorFactor.b, e.sheenRoughnessFactor);
            textureRow(textures, "Sheen color map", e.sheenColor.tex);
            textureRow(textures, "Sheen roughness map", e.sheenRoughness.tex);
        }
        if (has(MaterialExtFlag::Transmission)) {
            propertyRow("Transmission", "{:.2f}", e.transmissionFactor);
            textureRow(textures, "Transmission map", e.transmission.tex);
        }
        if (has(MaterialExtFlag::Volume)) {
            propertyRow("Volume", "thickness {:.3f}, attenuation distance {:.2f}", e.thicknessFactor,
                        e.attenuationDistance);
            textureRow(textures, "Thickness map", e.thickness.tex);
        }
        if (has(MaterialExtFlag::Iridescence)) {
            propertyRow("Iridescence", "{:.2f}, ior {:.2f}, thickness [{:.0f}, {:.0f}] nm", e.iridescenceFactor,
                        e.iridescenceIor, e.iridescenceThicknessMin, e.iridescenceThicknessMax);
            textureRow(textures, "Iridescence map", e.iridescence.tex);
            textureRow(textures, "Iridescence thickness map", e.iridescenceThickness.tex);
        }
        if (has(MaterialExtFlag::Anisotropy)) {
            propertyRow("Anisotropy", "{:.2f}, rotation {:.2f}", e.anisotropyStrength, e.anisotropyRotation);
            textureRow(textures, "Anisotropy map", e.anisotropy.tex);
        }
        if (has(MaterialExtFlag::DiffuseTransmission)) {
            propertyRow("Diffuse transmission", "{:.2f}", e.diffuseTransmissionFactor);
            textureRow(textures, "Diffuse transmission map", e.diffuseTransmission.tex);
            textureRow(textures, "Diffuse transmission color map", e.diffuseTransmissionColor.tex);
        }
    }
} // namespace
#endif

EngineUi::EngineUi(SDL_Window* window, const Device& device, const SwapChain& swapChain, const Scene& scene,
                   const AssetBuffers& assetBuffers, const TextureManager& textureManager, RebarUploadRing& uploadRing,
                   const AssetStreamer& assetStreamer) :
    window(window), device(device), swapChain(swapChain), scene(scene), assetBuffers(assetBuffers),
    textureManager(textureManager), uploadRing(uploadRing), assetStreamer(assetStreamer)
{
}

EngineUi::~EngineUi() { shutdown(); }

void EngineUi::init()
{
#if ENGINE_ENABLE_IMGUI
    if (!enabled) {
        return;
    }
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
    for (ImVec4& color : ImGui::GetStyle().Colors) {
        color = srgbToLinear(color);
    }
    logInfo("ImGui enabled (ENGINE_ENABLE_IMGUI=1)", "EngineUi");

    createDescriptorPool();
    ImGui_ImplSDL3_InitForVulkan(window);

    ImGui_ImplVulkan_InitInfo initInfo = {};
    initInfo.ApiVersion = VK_API_VERSION_1_4;
    initInfo.Instance = *device.instance;
    initInfo.PhysicalDevice = *device.physicalDevice;
    initInfo.Device = *device.vkdevice;
    initInfo.QueueFamily = device.graphicsIndex;
    initInfo.Queue = *device.graphicsQueue;
    initInfo.DescriptorPool = *descriptorPool;
    const auto imageCount = static_cast<uint32_t>(swapChain.swapChainImages.size());
    initInfo.MinImageCount = std::max<uint32_t>(imageCount, 2);
    initInfo.ImageCount = std::max<uint32_t>(imageCount, initInfo.MinImageCount);
    initInfo.UseDynamicRendering = true;
    colorFormat = static_cast<VkFormat>(swapChain.swapChainImageFormat);
    imguiDepthFormat = VK_FORMAT_UNDEFINED;
    pipelineRenderingInfo = VkPipelineRenderingCreateInfoKHR{};
    pipelineRenderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
    pipelineRenderingInfo.colorAttachmentCount = 1;
    pipelineRenderingInfo.pColorAttachmentFormats = &colorFormat;
    pipelineRenderingInfo.depthAttachmentFormat = imguiDepthFormat;
    pipelineRenderingInfo.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;
    initInfo.PipelineInfoMain.RenderPass = VK_NULL_HANDLE;
    initInfo.PipelineInfoMain.Subpass = 0;
    initInfo.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    initInfo.PipelineInfoMain.PipelineRenderingCreateInfo = pipelineRenderingInfo;
    if (!ImGui_ImplVulkan_Init(&initInfo)) {
        throw std::runtime_error("ImGui_ImplVulkan_Init failed");
    }
    setInputEnabled(false);
#else
    logInfo("ImGui fully disabled (ENGINE_ENABLE_IMGUI=0) — no context, backends, or GPU resources", "EngineUi");
#endif
}

void EngineUi::shutdown()
{
#if ENGINE_ENABLE_IMGUI
    if (ImGui::GetCurrentContext() != nullptr) {
        // backends register their user data only after a successful init
        if (ImGui::GetIO().BackendRendererUserData != nullptr) {
            ImGui_ImplVulkan_Shutdown();
        }
        if (ImGui::GetIO().BackendPlatformUserData != nullptr) {
            ImGui_ImplSDL3_Shutdown();
        }
        ImGui::DestroyContext();
    }
    // clear() destroys the VkDescriptorPool; reset() is vkResetDescriptorPool and leaves the raii handle alive
    descriptorPool.clear();
#endif
}

void EngineUi::createDescriptorPool()
{
#if ENGINE_ENABLE_IMGUI
    // backends need separate sampled image + sampler descriptors, not combined
    constexpr uint32_t kPoolCount = 1000;
    const auto& vkDevice = device.vkdevice;
    const uint32_t imguiSampledImageMin =
        std::max<uint32_t>(IMGUI_IMPL_VULKAN_MINIMUM_SAMPLED_IMAGE_POOL_SIZE, kPoolCount);
    const uint32_t imguiSamplerMin = std::max<uint32_t>(IMGUI_IMPL_VULKAN_MINIMUM_SAMPLER_POOL_SIZE, kPoolCount);
    const std::array poolSizes{
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampler, .descriptorCount = imguiSamplerMin},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampledImage, .descriptorCount = imguiSampledImageMin},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageImage, .descriptorCount = kPoolCount},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eUniformTexelBuffer, .descriptorCount = kPoolCount},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageTexelBuffer, .descriptorCount = kPoolCount},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eUniformBuffer, .descriptorCount = kPoolCount},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageBuffer, .descriptorCount = kPoolCount},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eUniformBufferDynamic, .descriptorCount = kPoolCount},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageBufferDynamic, .descriptorCount = kPoolCount},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eInputAttachment, .descriptorCount = kPoolCount}};

    const uint32_t maxSets = kPoolCount * static_cast<uint32_t>(poolSizes.size());
    const vk::DescriptorPoolCreateInfo poolInfo{.flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                                                .maxSets = maxSets,
                                                .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
                                                .pPoolSizes = poolSizes.data()};
    descriptorPool = vk::raii::DescriptorPool(vkDevice, poolInfo);
    setDebugName(vkDevice, descriptorPool, "ImGuiDescriptorPool");
#endif
}

void EngineUi::processEvent([[maybe_unused]] const SDL_Event& event)
{
#if ENGINE_ENABLE_IMGUI
    // feed ImGui only while open so it cannot steal game input
    if (enabled && uiOpen) {
        ImGui_ImplSDL3_ProcessEvent(&event);
    }
#endif
}

bool EngineUi::handleToggleKey([[maybe_unused]] const SDL_Event& event)
{
#if ENGINE_ENABLE_IMGUI
    if (event.type == SDL_EVENT_KEY_DOWN && event.key.scancode == SDL_SCANCODE_I && !event.key.repeat) {
        // typing 'i' in an ImGui field goes to the widget
        const bool typingInImGui = enabled && uiOpen && ImGui::GetIO().WantTextInput;
        if (!typingInImGui && enabled) {
            setOpen(!uiOpen);
            return true;
        }
    }
#endif
    return false;
}

void EngineUi::setOpen(bool open)
{
    uiOpen = open;
    setInputEnabled(uiOpen);
}

void EngineUi::setInputEnabled([[maybe_unused]] bool inputEnabled)
{
#if ENGINE_ENABLE_IMGUI
    if (!enabled || ImGui::GetCurrentContext() == nullptr) {
        return;
    }
    // the SDL3 backend shows the OS cursor every frame unless cursor changes are off
    constexpr ImGuiConfigFlags kGameFocusFlags = ImGuiConfigFlags_NoMouse | ImGuiConfigFlags_NoMouseCursorChange;
    ImGuiIO& io = ImGui::GetIO();
    if (inputEnabled) {
        io.ConfigFlags &= ~kGameFocusFlags;
    } else {
        io.ConfigFlags |= kGameFocusFlags;
    }
#endif
}

void EngineUi::onSwapchainRecreated()
{
#if ENGINE_ENABLE_IMGUI
    if (enabled) {
        const auto imageCount = static_cast<uint32_t>(swapChain.swapChainImages.size());
        ImGui_ImplVulkan_SetMinImageCount(std::max<uint32_t>(imageCount, 2));
        colorFormat = static_cast<VkFormat>(swapChain.swapChainImageFormat);
    }
#endif
}

void EngineUi::setLoadStatus(std::string message, bool isError)
{
    loadStatus = std::move(message);
    isLoadStatusError = isError;
}

EngineUi::PendingAction EngineUi::drawFrame(
    [[maybe_unused]] const FrameStats& stats, [[maybe_unused]] DebugViewSettings& debugView,
    [[maybe_unused]] uint32_t availableDebugFeatures, [[maybe_unused]] LightingPreset activePreset,
    [[maybe_unused]] CullingSettings& cullingSettings, [[maybe_unused]] const CullingStats& cullingStats,
    [[maybe_unused]] MaterialBinSettings& materialBinSettings,
    [[maybe_unused]] const MaterialBinStats& materialBinStats, [[maybe_unused]] AsyncComputeSettings& asyncSettings,
    [[maybe_unused]] const AsyncComputeStatus& asyncStatus, [[maybe_unused]] const PtlasStats& ptlasStats,
    [[maybe_unused]] DirectLightingSettings& directSettings, [[maybe_unused]] const DirectLightingStats& directStats,
    [[maybe_unused]] IndirectLightingSettings& indirectSettings,
    [[maybe_unused]] const IndirectLightingStats& indirectStats, [[maybe_unused]] RestirGiSettings& restirGiSettings,
    [[maybe_unused]] const RestirGiStats& restirGiStats, [[maybe_unused]] NrcSettings& nrcSettings,
    [[maybe_unused]] const NrcStats& nrcStats, [[maybe_unused]] SharcSettings& sharcSettings,
    [[maybe_unused]] const SharcStats& sharcStats, [[maybe_unused]] DenoiserSettings& denoiserSettings,
    [[maybe_unused]] NrdSettings& nrdSettings, [[maybe_unused]] const DenoiserStatus& denoiserStatus,
    [[maybe_unused]] PostProcessSettings& postSettings, [[maybe_unused]] const PostProcessStats& postStats)
{
    PendingAction action{};
#if ENGINE_ENABLE_IMGUI
    if (!enabled) {
        return action;
    }
    ZoneScopedN("ImGuiCPU");
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();

    drawStatsOverlay(stats, debugView);
    if (uiOpen) {
        if (!hasScannedAssets) {
            scanFolder();
        }
        constexpr ImVec2 kWindowPos{16.0f, 16.0f};
        constexpr ImVec2 kWindowSize{480.0f, 0.0f};
        ImGui::SetNextWindowPos(kWindowPos, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(kWindowSize, ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Engine")) {
            // scope each collapsing panel to its own ImGui ID so shared quick-toggle labels never collide
            const auto runPanel = [](const char* id, auto&& drawFn)
            {
                ImGui::PushID(id);
                drawFn();
                ImGui::PopID();
            };
            runPanel("Load", [&]() { drawLoadPanel(); });
            runPanel("LoadedModels", [&]() { drawLoadedModelsPanel(); });
            runPanel("Assets", [&]() { drawAssetsPanel(); });
            runPanel("DebugView", [&]() { drawDebugViewPanel(debugView, availableDebugFeatures); });
            runPanel("Presets",
                     [&]()
                     {
                         drawLightingPresetsPanel(activePreset, cullingSettings, asyncSettings, asyncStatus,
                                                  directSettings, indirectSettings, nrcSettings, nrcStats, sharcStats,
                                                  denoiserSettings, denoiserStatus, postSettings);
                     });
            runPanel("DirectLighting", [&]() { drawDirectLightingPanel(directSettings, directStats); });
            runPanel("IndirectLighting", [&]()
                     { drawIndirectLightingPanel(indirectSettings, indirectStats, restirGiSettings, restirGiStats); });
            runPanel("RadianceCache",
                     [&]() { drawRadianceCachePanel(nrcSettings, nrcStats, sharcSettings, sharcStats); });
            runPanel("Denoiser", [&]() { drawDenoiserPanel(denoiserSettings, nrdSettings, denoiserStatus); });
            runPanel("PostProcess", [&]() { drawPostProcessPanel(postSettings, postStats); });
            runPanel("Culling",
                     [&]()
                     {
                         drawCullingPanel(cullingSettings, cullingStats, materialBinSettings, materialBinStats,
                                          asyncSettings, asyncStatus, ptlasStats);
                     });
        }
        ImGui::End();
    }
    ImGui::Render();

    action.unload = std::exchange(pendingUnload, std::nullopt);
    action.applyPreset = std::exchange(pendingPreset, std::nullopt);
    if (std::exchange(hasPendingLoad, false) && selectedAssetIndex >= 0 &&
        static_cast<std::size_t>(selectedAssetIndex) < discoveredAssets.size()) {
        action.load = std::make_pair(discoveredAssets[static_cast<std::size_t>(selectedAssetIndex)],
                                     glm::make_vec3(&loadedModelPosition[0]));
    }
#endif
    return action;
}

void EngineUi::drawStatsOverlay([[maybe_unused]] const FrameStats& stats,
                                [[maybe_unused]] const DebugViewSettings& debugView) const
{
#if ENGINE_ENABLE_IMGUI
    constexpr float kMargin = 10.0f;
    constexpr float kBackgroundAlpha = 0.35f;
    constexpr ImGuiWindowFlags kFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
        ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_NoFocusOnAppearing;
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    // pivot (1, 0): anchored by its top-right corner
    ImGui::SetNextWindowPos({viewport->WorkPos.x + viewport->WorkSize.x - kMargin, viewport->WorkPos.y + kMargin},
                            ImGuiCond_Always, {1.0f, 0.0f});
    ImGui::SetNextWindowBgAlpha(kBackgroundAlpha);
    if (ImGui::Begin("##stats", nullptr, kFlags)) {
        ImGui::Text("%.0f FPS  %.2f ms", stats.fps, stats.frameMs);
        // labels screenshots and captures taken in a debug view
        if (const DebugView view = debugView.view; view != DebugView::Lit) {
            const DebugViewSpec& spec = debugViewSpec(view);
            ImGui::Text("View: %s", spec.name);
            if ((spec.controls & DebugViewControl::Channels) != 0u && debugView.channel != DebugViewChannel::Rgb) {
                ImGui::SameLine();
                ImGui::TextDisabled("[%s]", debugViewChannelName(debugView.channel));
            }
            if ((spec.controls & DebugViewControl::Param) != 0u && spec.paramLabel != nullptr) {
                ImGui::SameLine();
                ImGui::TextDisabled("(%s %u)", spec.paramLabel, debugView.param);
            }
        }
    }
    ImGui::End();
#endif
}

void EngineUi::drawLoadPanel()
{
#if ENGINE_ENABLE_IMGUI
    if (!ImGui::CollapsingHeader("Load model", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }

    const ImGuiStyle& style = ImGui::GetStyle();
    const float rescanWidth = ImGui::CalcTextSize("Rescan").x + style.FramePadding.x * 2.0f;
    ImGui::SetNextItemWidth(-(rescanWidth + style.ItemSpacing.x));
    if (ImGui::InputText("##folder", &assetsPathInput[0], IM_ARRAYSIZE(assetsPathInput),
                         ImGuiInputTextFlags_EnterReturnsTrue)) {
        scanFolder();
    }
    ImGui::SetItemTooltip("Folder with one subfolder per model; Enter rescans");
    ImGui::SameLine();
    if (ImGui::Button("Rescan")) {
        scanFolder();
    }

    constexpr float kVisibleRows = 8.0f;
    if (discoveredAssets.empty()) {
        ImGui::TextDisabled("No model folders with a .gltf/.glb found");
    } else if (ImGui::BeginListBox("##models", {-FLT_MIN, kVisibleRows * ImGui::GetTextLineHeightWithSpacing()})) {
        for (std::size_t i = 0; i < discoveredAssets.size(); ++i) {
            const bool isSelected = selectedAssetIndex == static_cast<int>(i);
            const std::string label = discoveredAssets[i].filename().string();
            ImGui::PushID(static_cast<int>(i));
            if (ImGui::Selectable(label.c_str(), isSelected, ImGuiSelectableFlags_AllowDoubleClick)) {
                selectedAssetIndex = static_cast<int>(i);
                hasPendingLoad = ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
            }
            ImGui::PopID();
            if (isSelected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndListBox();
    }

    ImGui::InputFloat3("Position", &loadedModelPosition[0], "%.2f");

    const bool hasSelection =
        selectedAssetIndex >= 0 && static_cast<std::size_t>(selectedAssetIndex) < discoveredAssets.size();
    ImGui::BeginDisabled(!hasSelection);
    if (ImGui::Button("Load")) {
        hasPendingLoad = true;
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Double-click a model to load it directly");
    if (!loadStatus.empty()) {
        constexpr ImVec4 kErrorColor{1.0f, 0.4f, 0.4f, 1.0f};
        ImGui::SameLine();
        if (isLoadStatusError) {
            ImGui::TextColored(kErrorColor, "%s", loadStatus.c_str());
        } else {
            ImGui::TextUnformatted(loadStatus.c_str());
        }
    }

    ImGui::Separator();
    const UploadRingStats ringStats = uploadRing.stats();
    bool gpuDecompressEnabled = uploadRing.getGpuDecompressionEnabled();
    ImGui::BeginDisabled(!ringStats.gpuDecompressSupported);
    if (ImGui::Checkbox("GPU GDeflate decompression", &gpuDecompressEnabled)) {
        uploadRing.setGpuDecompressionEnabled(gpuDecompressEnabled);
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("M7.3 A/B toggle: VK_EXT_memory_decompression on async compute vs CPU libdeflate");
    ImGui::TextDisabled("ReBAR ring %.0f MiB (%s) | decompressed %.1f -> %.1f MiB (%.0f MB/s)",
                        toMiB(ringStats.capacityBytes), ringStats.onAsyncComputeQueue ? "async-compute" : "graphics",
                        toMiB(ringStats.totalCompressedBytes), toMiB(ringStats.totalDecompressedBytes),
                        ringStats.lastBatchThroughputMBps);

    const std::vector<ActiveLoadJobSnapshot> activeJobs = assetStreamer.activeJobs();
    if (!activeJobs.empty()) {
        ImGui::Separator();
        ImGui::Text("Background loads (%zu active, %zu workers)", activeJobs.size(), assetStreamer.workerCount());
        for (const ActiveLoadJobSnapshot& job : activeJobs) {
            const std::string overlay = job.detail.empty()
                ? std::format("{} ({:.1f}s)", assetLoadStageName(job.stage), job.elapsedSeconds)
                : std::format("{}: {} ({:.1f}s)", assetLoadStageName(job.stage), job.detail, job.elapsedSeconds);
            ImGui::Text("%s [%s]", job.name.c_str(), job.isCacheHit ? ".ecache" : "glTF");
            ImGui::ProgressBar(job.progress, ImVec2(-FLT_MIN, 0.0f), overlay.c_str());
        }
    }
#endif
}

void EngineUi::drawLoadedModelsPanel()
{
#if ENGINE_ENABLE_IMGUI
    const ObjectStorage& storage = scene.objectStorage;
    // ### keeps the header id stable while the count changes
    const std::string header = std::format("Loaded models ({})###loaded", storage.size());
    if (!ImGui::CollapsingHeader(header.c_str(), ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }

    const auto [gpuUsedBytes, gpuCapacityBytes] = assetBuffers.assetTotals();
    ImGui::Text("GPU geometry %.1f MiB, %u textures", toMiB(gpuUsedBytes), textureManager.size());
    if (storage.empty()) {
        ImGui::TextDisabled("Nothing loaded");
        return;
    }

    constexpr int kColumnCount = 7;
    constexpr ImGuiTableFlags kTableFlags =
        ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingFixedFit;
    if (!ImGui::BeginTable("##loadedModels", kColumnCount, kTableFlags)) {
        return;
    }
    ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Nodes");
    ImGui::TableSetupColumn("Prims");
    ImGui::TableSetupColumn("Meshlets");
    ImGui::TableSetupColumn("Textures");
    ImGui::TableSetupColumn("Geometry");
    ImGui::TableSetupColumn("##unload");
    ImGui::TableHeadersRow();

    for (EntityId id = 0; id < storage.size(); ++id) {
        ImGui::PushID(static_cast<int>(id));
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(std::filesystem::path(storage.names[id]).filename().string().c_str());
        ImGui::SetItemTooltip("%s", storage.names[id].c_str());
        const ModelId modelId = storage.modelIds[id];
        const bool hasModel = modelId < assetBuffers.modelAllocations.size();
        const ModelAllocation* model = hasModel ? &assetBuffers.modelAllocations[modelId] : nullptr;
        ImGui::TableNextColumn();
        ImGui::Text("%u", model != nullptr ? model->nodes.count : 0);
        ImGui::SetItemTooltip("mesh placements; prims and meshlets are stored once per mesh");
        ImGui::TableNextColumn();
        ImGui::Text("%u", storage.primitiveCounts[id]);
        ImGui::TableNextColumn();
        ImGui::Text("%u", storage.meshletDraws[id].meshletCount);
        ImGui::TableNextColumn();
        ImGui::Text("%zu", model != nullptr ? model->textureRefs.size() : 0);
        ImGui::TableNextColumn();
        if (model != nullptr && model->refCount > 1) {
            ImGui::Text("%.1f MiB x%u", toMiB(assetBuffers.modelGpuBytes(modelId)), model->refCount);
            ImGui::SetItemTooltip("geometry shared by %u entities loaded from the same file", model->refCount);
        } else {
            ImGui::Text("%.1f MiB", toMiB(hasModel ? assetBuffers.modelGpuBytes(modelId) : 0));
        }
        ImGui::TableNextColumn();
        if (ImGui::SmallButton("Unload")) {
            pendingUnload = id;
        }
        ImGui::PopID();
    }
    ImGui::EndTable();
#endif
}

void EngineUi::drawDebugViewPanel([[maybe_unused]] DebugViewSettings& settings,
                                  [[maybe_unused]] uint32_t availableDebugFeatures)
{
#if ENGINE_ENABLE_IMGUI
    if (!ImGui::CollapsingHeader("Debug view")) {
        return;
    }

    const DebugViewSpec& activeSpec = debugViewSpec(settings.view);
    if (ImGui::BeginCombo("View", activeSpec.name)) {
        for (size_t i = 0; i < kDebugViews.size(); ++i) {
            const DebugViewSpec& spec = kDebugViews[i];
            if (i > 0 && spec.category != kDebugViews[i - 1].category) {
                ImGui::SeparatorText(debugViewCategoryName(spec.category));
            }
            const bool isSelected = spec.id == settings.view;
            const bool isAvailable = isDebugViewAvailable(spec.id, availableDebugFeatures);
            ImGui::BeginDisabled(!isAvailable);
            if (ImGui::Selectable(spec.name, isSelected)) {
                settings.select(spec.id);
            }
            ImGui::EndDisabled();
            if (!isAvailable) {
                const std::string reason = debugViewUnavailableReason(spec.id, availableDebugFeatures);
                ImGui::SetItemTooltip("%s", reason.c_str());
            } else if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", spec.description);
            }
            if (isSelected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }

    const DebugViewSpec& spec = debugViewSpec(settings.view);
    if (settings.view != DebugView::Lit) {
        if (ImGui::SmallButton("Reset to Lit")) {
            settings.resetToLit();
        }
        ImGui::SameLine();
        ImGui::TextDisabled("%s", spec.description);
    }

    // declarative per-view controls: new views opt in via DebugViewSpec::controls
    if ((spec.controls & DebugViewControl::Edges) != 0u) {
        ImGui::Checkbox("Triangle edges", &settings.showEdges);
        ImGui::SetItemTooltip("Barycentric wireframe over the debug output");
    }
    if ((spec.controls & DebugViewControl::Channels) != 0u) {
        if (ImGui::BeginCombo("Channel", debugViewChannelName(settings.channel))) {
            for (size_t i = 0; i < kDebugViewChannelNames.size(); ++i) {
                const auto ch = static_cast<DebugViewChannel>(i);
                const bool isSelected = ch == settings.channel;
                if (ImGui::Selectable(kDebugViewChannelNames[i], isSelected)) {
                    settings.channel = ch;
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    }
    if ((spec.controls & DebugViewControl::Scale) != 0u) {
        ImGui::DragFloat("Scale", &settings.scale, 0.05f, 0.001f, 1000.0f, "%.3f", ImGuiSliderFlags_Logarithmic);
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            settings.scale = spec.defaultScale;
        }
        ImGui::SetItemTooltip("Multiplier / exposure (double-click to reset to %.3f)", spec.defaultScale);
    }
    if ((spec.controls & DebugViewControl::Param) != 0u && spec.paramLabel != nullptr) {
        int paramValue = static_cast<int>(settings.param);
        if (ImGui::SliderInt(spec.paramLabel, &paramValue, 0, static_cast<int>(spec.maxParam))) {
            settings.param = static_cast<uint32_t>(std::max(paramValue, 0));
        }
    }
#endif
}

void EngineUi::drawCullingPanel([[maybe_unused]] CullingSettings& cullingSettings,
                                [[maybe_unused]] const CullingStats& cullingStats,
                                [[maybe_unused]] MaterialBinSettings& materialBinSettings,
                                [[maybe_unused]] const MaterialBinStats& materialBinStats,
                                [[maybe_unused]] AsyncComputeSettings& asyncSettings,
                                [[maybe_unused]] const AsyncComputeStatus& asyncStatus,
                                [[maybe_unused]] const PtlasStats& ptlasStats) const
{
#if ENGINE_ENABLE_IMGUI
    if (!ImGui::CollapsingHeader("Culling & Async")) {
        return;
    }

    ImGui::BeginDisabled(!asyncStatus.dedicatedQueueAvailable);
    ImGui::Checkbox("Async compute for RT/lights", &asyncSettings.enabled);
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Runs PTLAS updates and light prep on the dedicated compute queue overlapping stages 1-9; "
                          "OFF runs serially on the graphics queue for A/B profiling");
    ImGui::TextDisabled("Queue: %s | Timeline: %llu | NV occupancy priority: %s",
                        asyncStatus.activeThisFrame ? "Async Compute" : "Graphics (serial)",
                        static_cast<unsigned long long>(asyncStatus.timelineValue),
                        asyncStatus.occupancyPrioritySupported ? "on (0.25)" : "unsupported");
    if (ptlasStats.valid) {
        ImGui::TextDisabled("PTLAS: %u inst, %u part (global %u), %s | last ops: %u (%s)", ptlasStats.rayInstanceCount,
                            ptlasStats.partitionCount, ptlasStats.globalPartitionCapacity,
                            formatSize(ptlasStats.ptlasBytes).c_str(), ptlasStats.lastUpdatedOps,
                            ptlasStats.lastBuildWasFull ? "full" : "in-place");
    } else {
        ImGui::TextDisabled("PTLAS: empty");
    }
    ImGui::Separator();

    ImGui::Checkbox("Freeze culling", &cullingSettings.freezeCulling);
    ImGui::SetItemTooltip("Freezes culling frustum/camera and pauses Hi-Z rebuilds so you can fly around and inspect");

    int drawPath = cullingSettings.useDgc ? 1 : 0;
    ImGui::TextUnformatted("Draw path:");
    ImGui::SameLine();
    if (ImGui::RadioButton("IndirectCount", &drawPath, 0)) {
        cullingSettings.useDgc = false;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("DGC", &drawPath, 1)) {
        cullingSettings.useDgc = true;
    }
    ImGui::SetItemTooltip("Switches between IndirectCount2EXT and VK_EXT_device_generated_commands at frame boundary");

    ImGui::Checkbox("Binned vis resolve (M6.1)", &materialBinSettings.enabled);
    ImGui::SetItemTooltip(
        "8x8 tile classification into Background/Standard/Unlit/PbrExtended bins (OFF uses monolithic vis_resolve)");
    if (materialBinSettings.enabled && materialBinStats.totalTiles > 0u) {
        const auto& b = materialBinStats.counters.binTileCounts;
        ImGui::TextDisabled("Resolve bins (%s): %u tiles [bg=%u std=%u unlit=%u ext=%u]",
                            materialBinStats.usingDgc ? "DGC" : "Indirect", materialBinStats.totalTiles, b[0], b[1],
                            b[2], b[3]);
    }

    ImGui::Checkbox("Frustum", &cullingSettings.enableFrustum);
    ImGui::SameLine();
    ImGui::Checkbox("Occlusion (Hi-Z)", &cullingSettings.enableOcclusion);
    ImGui::Checkbox("Normal cone", &cullingSettings.enableNormalCone);
    ImGui::SameLine();
    ImGui::Checkbox("Sub-pixel", &cullingSettings.enableSubPixel);

    ImGui::Separator();
    ImGui::Text("Hi-Z history: %s (%s)", cullingStats.historyValid ? "Valid" : "Invalidated",
                cullingStats.invalidationReason.c_str());

    const GpuCullCounters& c = cullingStats.counters;
    ImGui::Text("Visible meshlets: %u  (Opaque P1: %u, P2: %u | Alpha P1: %u, P2: %u)", c.totalVisible, c.phase1Visible,
                c.phase2Visible, c.phase1AlphaVisible, c.phase2AlphaVisible);
    ImGui::Text("Groups: P1 %u, P2 rejects %u, culled %u", c.phase1Groups, c.phase2GroupRejects, c.culledGroups);
    ImGui::Text("Culled instances: %u  (P2 candidates: %u)", c.culledInstances, c.phase2Instances);
    ImGui::Text("Culled clusters: frustum %u | cone %u | subpx %u | Hi-Z %u", c.culledClustersFrustum,
                c.culledClustersCone, c.culledClustersSubPixel, c.culledClustersHiZ);
    if (c.overflowCount > 0u) {
        constexpr ImVec4 kErrorColor{1.0f, 0.4f, 0.4f, 1.0f};
        ImGui::TextColored(kErrorColor, "Work buffer overflows: %u", c.overflowCount);
    }
#endif
}

void EngineUi::drawDirectLightingPanel([[maybe_unused]] DirectLightingSettings& directSettings,
                                       [[maybe_unused]] const DirectLightingStats& directStats) const
{
#if ENGINE_ENABLE_IMGUI
    if (!ImGui::CollapsingHeader("Direct Lighting (RTXDI)", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }

    int modeIdx = static_cast<int>(directSettings.mode);
    if (ImGui::BeginCombo("Mode", directLightingModeName(directSettings.mode))) {
        for (int i = 0; i < static_cast<int>(DirectLightingMode::Count); ++i) {
            const auto candidate = static_cast<DirectLightingMode>(i);
            const bool selected = (i == modeIdx);
            if (ImGui::Selectable(directLightingModeName(candidate), selected)) {
                directSettings.mode = candidate;
            }
            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }

    ImGui::TextDisabled("Lights: %u total (%u punctual, %u emissive, %u infinite%s) | Reservoirs: %s | History: %s",
                        directStats.totalLightCount, directStats.punctualLightCount, directStats.emissiveLightCount,
                        directStats.infiniteLightCount, directStats.fallbackSunActive ? ", +sun" : "",
                        formatSize(directStats.reservoirBytes).c_str(), directStats.historyValid ? "valid" : "reset");

    {
        const auto& ps = directStats.presampling;
        int psModeIdx = static_cast<int>(directSettings.presampling.mode);
        constexpr std::array<const char*, 3> kPresampleNames = {"Uniform", "Power_RIS", "ReGIR_RIS"};
        if (ImGui::Combo("Local light presampling", &psModeIdx, kPresampleNames.data(),
                         static_cast<int>(kPresampleNames.size()))) {
            directSettings.presampling.mode = static_cast<LocalLightPresamplingMode>(psModeIdx);
        }
        if (ps.active) {
            ImGui::TextDisabled(
                "Presample: %s | PDF: %ux%u (%u mips) | RIS: %s%s", localLightPresamplingModeName(ps.effectiveMode),
                ps.pdfWidth, ps.pdfHeight, ps.pdfMipLevels, formatSize(ps.risBufferBytes).c_str(),
                ps.regirCellCount > 0u ? std::format(" | ReGIR: {} cells", ps.regirCellCount).c_str() : "");
        } else {
            ImGui::TextDisabled("Presample: %s (inactive — 0 local lights or Uniform)",
                                localLightPresamplingModeName(ps.effectiveMode));
        }
        if (directSettings.presampling.mode == LocalLightPresamplingMode::RegirRis &&
            ImGui::TreeNode("ReGIR Onion Parameters")) {
            ImGui::DragFloat("Cell size (m)", &directSettings.presampling.regirCellSize, 0.1f, 0.25f, 32.0f, "%.2f");
            ImGui::SliderFloat("Sampling jitter", &directSettings.presampling.regirSamplingJitter, 0.0f, 2.0f, "%.2f");
            int buildSamples = static_cast<int>(directSettings.presampling.regirNumBuildSamples);
            if (ImGui::SliderInt("Build samples / slot", &buildSamples, 1, 32)) {
                directSettings.presampling.regirNumBuildSamples = static_cast<uint32_t>(buildSamples);
            }
            ImGui::TreePop();
        }
    }

    if (directSettings.mode == DirectLightingMode::Off) {
        return;
    }

    ImGui::DragFloat("Preview exposure", &directSettings.previewExposure, 0.02f, 0.01f, 20.0f, "%.2f",
                     ImGuiSliderFlags_Logarithmic);

    int outMode = static_cast<int>(directSettings.outputMode);
    ImGui::TextUnformatted("Output:");
    ImGui::SameLine();
    if (ImGui::RadioButton("Combined (DLSS-RR)", &outMode, 0)) {
        directSettings.outputMode = DirectOutputMode::Combined;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Demod (NRD)", &outMode, 1)) {
        directSettings.outputMode = DirectOutputMode::DemodulatedNrd;
    }
    if (directSettings.outputMode == DirectOutputMode::DemodulatedNrd) {
        ImGui::Checkbox("Write NRD confidence inputs", &directSettings.enableConfidenceOutputs);
    }

    if (ImGui::TreeNodeEx("Fallback Sun Light", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Auto when scene has 0 lights", &directSettings.fallbackSun.autoWhenNoSceneLights);
        ImGui::SameLine();
        ImGui::Checkbox("Force ON", &directSettings.fallbackSun.forceEnabled);
        ImGui::SliderFloat("Elevation (deg)", &directSettings.fallbackSun.elevationDeg, 2.0f, 89.0f, "%.1f");
        ImGui::SliderFloat("Azimuth (deg)", &directSettings.fallbackSun.azimuthDeg, -180.0f, 180.0f, "%.1f");
        ImGui::DragFloat("Sun intensity", &directSettings.fallbackSun.intensity, 0.1f, 0.0f, 100.0f, "%.2f");
        ImGui::SliderFloat("Angular radius (deg)", &directSettings.fallbackSun.angularRadiusDeg, 0.0f, 5.0f, "%.2f");
        ImGui::ColorEdit3("Sun color", &directSettings.fallbackSun.color.x);
        ImGui::TreePop();
    }

    if (ImGui::TreeNode("ReSTIR DI Parameters")) {
        int localSamples = static_cast<int>(directSettings.initialLocalSamples);
        if (ImGui::SliderInt("Initial local samples", &localSamples, 1, 32)) {
            directSettings.initialLocalSamples = static_cast<uint32_t>(localSamples);
        }
        int infSamples = static_cast<int>(directSettings.initialInfiniteSamples);
        if (ImGui::SliderInt("Initial infinite samples", &infSamples, 1, 8)) {
            directSettings.initialInfiniteSamples = static_cast<uint32_t>(infSamples);
        }
        ImGui::Checkbox("Initial visibility", &directSettings.enableInitialVisibility);
        ImGui::SameLine();
        ImGui::Checkbox("Final visibility", &directSettings.enableFinalVisibility);

        if (directSettings.mode == DirectLightingMode::RestirDiTemporal ||
            directSettings.mode == DirectLightingMode::RestirDiSpatial ||
            directSettings.mode == DirectLightingMode::RestirDiTemporalSpatial) {
            constexpr std::array<const char*, 4> kBiasNames = {"Off (1/M)", "Basic", "Pairwise (spatial)", "Raytraced"};
            int biasIdx = static_cast<int>(directSettings.biasCorrection);
            if (ImGui::Combo("Bias correction", &biasIdx, kBiasNames.data(), static_cast<int>(kBiasNames.size()))) {
                directSettings.biasCorrection = static_cast<DirectBiasCorrection>(biasIdx);
            }
            int maxHist = static_cast<int>(directSettings.maxHistoryLength);
            if (ImGui::SliderInt("Max temporal history", &maxHist, 1, 32)) {
                directSettings.maxHistoryLength = static_cast<uint32_t>(maxHist);
            }
            int spatSamples = static_cast<int>(directSettings.spatialSamples);
            if (ImGui::SliderInt("Spatial samples", &spatSamples, 1, 8)) {
                directSettings.spatialSamples = static_cast<uint32_t>(spatSamples);
            }
            ImGui::SliderFloat("Spatial radius (px)", &directSettings.spatialRadius, 4.0f, 48.0f, "%.1f");
            ImGui::Checkbox("Boiling filter", &directSettings.enableBoilingFilter);
            ImGui::SameLine();
            ImGui::Checkbox("Permutation", &directSettings.enablePermutationSampling);
            ImGui::Checkbox("Material similarity", &directSettings.enableMaterialSimilarity);
            ImGui::SameLine();
            ImGui::Checkbox("Discount naive", &directSettings.discountNaiveSamples);
            ImGui::Checkbox("Visibility shortcut", &directSettings.enableVisibilityShortcut);
            ImGui::SameLine();
            ImGui::Checkbox("Reuse final vis", &directSettings.reuseFinalVisibility);
        }
        ImGui::TreePop();
    }
#endif
}

void EngineUi::drawLightingPresetsPanel(
    [[maybe_unused]] LightingPreset activePreset, [[maybe_unused]] CullingSettings& cullingSettings,
    [[maybe_unused]] AsyncComputeSettings& asyncSettings, [[maybe_unused]] const AsyncComputeStatus& asyncStatus,
    [[maybe_unused]] DirectLightingSettings& directSettings,
    [[maybe_unused]] IndirectLightingSettings& indirectSettings, [[maybe_unused]] NrcSettings& nrcSettings,
    [[maybe_unused]] const NrcStats& nrcStats, [[maybe_unused]] const SharcStats& sharcStats,
    [[maybe_unused]] DenoiserSettings& denoiserSettings, [[maybe_unused]] const DenoiserStatus& denoiserStatus,
    [[maybe_unused]] PostProcessSettings& postSettings)
{
#if ENGINE_ENABLE_IMGUI
    if (!ImGui::CollapsingHeader("Render & Lighting Presets / Toggles", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }

    ImGui::Text("Active Preset: %s", std::string(lightingPresetName(activePreset)).c_str());

    const auto presetButton = [&](const char* label, LightingPreset preset)
    {
        const bool isCurrent = (activePreset == preset);
        if (isCurrent) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.48f, 0.78f, 1.0f));
        }
        if (ImGui::Button(label)) {
            pendingPreset = preset;
        }
        if (isCurrent) {
            ImGui::PopStyleColor();
        }
    };

    presetButton("Our Default", LightingPreset::OurDefault);
    ImGui::SameLine();
    presetButton("RTXDI (DI+GI)", LightingPreset::RtxdiDiGi);
    ImGui::SameLine();
    presetButton("Solis-Like", LightingPreset::SolisLike);

    // Independent Radiance Cache toggle preserved across all presets
    ImGui::Text("Radiance Cache:");
    ImGui::SameLine();
    int cacheRadio = static_cast<int>(nrcSettings.mode);
    if (ImGui::RadioButton("Off##presetCache", &cacheRadio, static_cast<int>(RadianceCacheMode::Off))) {
        nrcSettings.mode = RadianceCacheMode::Off;
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(!nrcStats.available);
    if (ImGui::RadioButton("NRC##presetCache", &cacheRadio, static_cast<int>(RadianceCacheMode::Nrc))) {
        nrcSettings.mode = RadianceCacheMode::Nrc;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::RadioButton("SHaRC##presetCache", &cacheRadio, static_cast<int>(RadianceCacheMode::Sharc))) {
        nrcSettings.mode = RadianceCacheMode::Sharc;
    }

    ImGui::Separator();
    // Quick §11.7 toggles (0.00 ms when disabled)
    bool directOn = (directSettings.mode != DirectLightingMode::Off);
    if (ImGui::Checkbox("Direct", &directOn)) {
        directSettings.mode = directOn ? DirectLightingMode::StreamingRis : DirectLightingMode::Off;
    }
    ImGui::SameLine();
    bool indirectOn = (indirectSettings.mode != IndirectLightingMode::Off);
    if (ImGui::Checkbox("Indirect", &indirectOn)) {
        indirectSettings.mode = indirectOn ? IndirectLightingMode::RawOneBouncePt : IndirectLightingMode::Off;
    }
    ImGui::SameLine();
    bool denoiseOn =
        (denoiserSettings.mode != DenoiserMode::OffNoAA && denoiserSettings.mode != DenoiserMode::OffAccumulation);
    if (ImGui::Checkbox("Denoiser", &denoiseOn)) {
        denoiserSettings.mode = denoiseOn
            ? (denoiserStatus.dlssAvailable ? DenoiserMode::DlssRR : DenoiserMode::NrdRelax)
            : DenoiserMode::OffNoAA;
    }

    ImGui::BeginDisabled(!asyncStatus.dedicatedQueueAvailable);
    ImGui::Checkbox("Async Compute", &asyncSettings.enabled);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Checkbox("Occlusion Culling", &cullingSettings.enableOcclusion);
    ImGui::SameLine();
    ImGui::Checkbox("DGC", &cullingSettings.useDgc);

    ImGui::Checkbox("Auto Exposure", &postSettings.autoExposure);
    ImGui::SameLine();
    ImGui::TextDisabled("Tonemap: %s", std::string(tonemapOperatorName(postSettings.tonemap)).c_str());
#endif
}

void EngineUi::drawIndirectLightingPanel([[maybe_unused]] IndirectLightingSettings& indirectSettings,
                                         [[maybe_unused]] const IndirectLightingStats& indirectStats,
                                         [[maybe_unused]] RestirGiSettings& restirGiSettings,
                                         [[maybe_unused]] const RestirGiStats& restirGiStats) const
{
#if ENGINE_ENABLE_IMGUI
    if (!ImGui::CollapsingHeader("Indirect Lighting (Path Tracing)", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }

    int modeIdx = static_cast<int>(indirectSettings.mode);
    const std::string activeName(indirectLightingModeName(indirectSettings.mode));
    if (ImGui::BeginCombo("Indirect mode", activeName.c_str())) {
        for (int i = 0; i < static_cast<int>(IndirectLightingMode::Count); ++i) {
            const auto candidate = static_cast<IndirectLightingMode>(i);
            const std::string label(indirectLightingModeName(candidate));
            const bool selected = (i == modeIdx);
            if (ImGui::Selectable(label.c_str(), selected)) {
                indirectSettings.mode = candidate;
            }
            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }

    ImGui::TextDisabled("Active: %s | Bounces: %u | Targets: %s%s",
                        std::string(indirectLightingModeName(indirectStats.activeMode)).c_str(),
                        indirectStats.activeBounces, indirectStats.allocated ? "allocated" : "0 MB",
                        indirectStats.nrdDemodAllocated ? " (+NRD demod)" : "");

    if (indirectSettings.mode == IndirectLightingMode::Off) {
        return;
    }

    if (indirectSettings.mode == IndirectLightingMode::RestirGi) {
        ImGui::TextDisabled("ReSTIR GI: %s | History: %s | Reservoirs: %.2f MiB",
                            restirGiStats.activeThisFrame ? "Active" : "Idle",
                            restirGiStats.historyValid ? "Valid" : "Reset",
                            static_cast<double>(restirGiStats.reservoirBytes) / (1024.0 * 1024.0));

        int giModeIdx = static_cast<int>(restirGiSettings.resamplingMode);
        const std::string giModeName(restirGiResamplingModeName(restirGiSettings.resamplingMode));
        if (ImGui::BeginCombo("GI Resampling", giModeName.c_str())) {
            for (int i = 0; i < static_cast<int>(RestirGiResamplingMode::Count); ++i) {
                const auto candidate = static_cast<RestirGiResamplingMode>(i);
                const std::string label(restirGiResamplingModeName(candidate));
                const bool selected = (i == giModeIdx);
                if (ImGui::Selectable(label.c_str(), selected)) {
                    restirGiSettings.resamplingMode = candidate;
                }
                if (selected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }

        int giBiasIdx = static_cast<int>(restirGiSettings.biasCorrection);
        const std::string giBiasName(restirGiBiasCorrectionName(restirGiSettings.biasCorrection));
        if (ImGui::BeginCombo("GI Bias correction", giBiasName.c_str())) {
            for (int i = 0; i < static_cast<int>(RestirGiBiasCorrection::Count); ++i) {
                const auto candidate = static_cast<RestirGiBiasCorrection>(i);
                const std::string label(restirGiBiasCorrectionName(candidate));
                const bool selected = (i == giBiasIdx);
                if (ImGui::Selectable(label.c_str(), selected)) {
                    restirGiSettings.biasCorrection = candidate;
                }
                if (selected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }

        int giHistory = static_cast<int>(restirGiSettings.maxHistoryLength);
        if (ImGui::SliderInt("GI Max history", &giHistory, 1, 64)) {
            restirGiSettings.maxHistoryLength = static_cast<uint32_t>(giHistory);
        }
        int giAge = static_cast<int>(restirGiSettings.maxReservoirAge);
        if (ImGui::SliderInt("GI Max age", &giAge, 1, 120)) {
            restirGiSettings.maxReservoirAge = static_cast<uint32_t>(giAge);
        }
        int giSpatial = static_cast<int>(restirGiSettings.spatialSamples);
        if (ImGui::SliderInt("GI Spatial samples", &giSpatial, 1, 16)) {
            restirGiSettings.spatialSamples = static_cast<uint32_t>(giSpatial);
        }
        ImGui::SliderFloat("GI Spatial radius", &restirGiSettings.spatialRadius, 2.0f, 64.0f, "%.0f px");
        ImGui::Checkbox("GI Boiling filter", &restirGiSettings.enableBoilingFilter);
        if (restirGiSettings.enableBoilingFilter) {
            ImGui::SliderFloat("GI Boiling strength", &restirGiSettings.boilingFilterStrength, 0.0f, 1.0f, "%.2f");
        }
        ImGui::Checkbox("GI Permutation sampling", &restirGiSettings.enablePermutationSampling);
        ImGui::SameLine();
        ImGui::Checkbox("GI Fallback", &restirGiSettings.enableFallbackSampling);
        ImGui::Checkbox("GI Final visibility ray", &restirGiSettings.enableFinalVisibility);
    } else {
        int maxBounces = static_cast<int>(indirectSettings.maxBounces);
        if (ImGui::SliderInt("Max bounces (1=RT, 2..8=Accum GT)", &maxBounces, 1, 8)) {
            indirectSettings.maxBounces = static_cast<uint32_t>(maxBounces);
        }
        if (indirectSettings.maxBounces > 1u) {
            int rrStart = static_cast<int>(indirectSettings.rrStartBounce);
            if (ImGui::SliderInt("Russian roulette start", &rrStart, 1, 8)) {
                indirectSettings.rrStartBounce = static_cast<uint32_t>(rrStart);
            }
        }
    }

    ImGui::Checkbox("Firefly clamp (off in Accumulation)", &indirectSettings.enableFireflyClamp);
    if (indirectSettings.enableFireflyClamp) {
        ImGui::DragFloat("Max bounce radiance", &indirectSettings.maxBounceRadiance, 0.5f, 1.0f, 500.0f, "%.1f");
    }

    if (ImGui::TreeNodeEx("Sky / Environment", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("Enable sky", &indirectSettings.sky.enabled);
        if (indirectSettings.sky.enabled) {
            ImGui::DragFloat("Sky intensity", &indirectSettings.sky.intensity, 0.05f, 0.0f, 20.0f, "%.2f");
            ImGui::ColorEdit3("Zenith color", &indirectSettings.sky.zenithColor.x);
            ImGui::ColorEdit3("Horizon color", &indirectSettings.sky.horizonColor.x);
        }
        ImGui::TreePop();
    }
#endif
}

void EngineUi::drawRadianceCachePanel([[maybe_unused]] NrcSettings& nrcSettings,
                                      [[maybe_unused]] const NrcStats& nrcStats,
                                      [[maybe_unused]] SharcSettings& sharcSettings,
                                      [[maybe_unused]] const SharcStats& sharcStats) const
{
#if ENGINE_ENABLE_IMGUI
    if (!ImGui::CollapsingHeader("Radiance Cache (NRC / SHaRC)", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }

    int modeIdx = static_cast<int>(nrcSettings.mode);
    const std::string activeName(radianceCacheModeName(nrcSettings.mode));
    if (ImGui::BeginCombo("Cache mode", activeName.c_str())) {
        for (int i = 0; i < static_cast<int>(RadianceCacheMode::Count); ++i) {
            const auto candidate = static_cast<RadianceCacheMode>(i);
            const bool unavailable = (candidate == RadianceCacheMode::Nrc && !nrcStats.available);
            ImGui::BeginDisabled(unavailable);
            const std::string label(radianceCacheModeName(candidate));
            const bool selected = (i == modeIdx);
            if (ImGui::Selectable(label.c_str(), selected)) {
                nrcSettings.mode = candidate;
            }
            if (selected) {
                ImGui::SetItemDefaultFocus();
            }
            ImGui::EndDisabled();
        }
        ImGui::EndCombo();
    }

    if (nrcSettings.mode == RadianceCacheMode::Off) {
        ImGui::TextDisabled("State: Off (0.00 ms) | NRC: %s | SHaRC: %s",
                            nrcStats.paused ? "paused" : (nrcStats.available ? "idle" : "unavailable"),
                            sharcStats.allocated ? "allocated" : "0 MB");
        return;
    }

    if (nrcSettings.mode == RadianceCacheMode::Nrc) {
        if (!nrcStats.available) {
            ImGui::TextDisabled("NRC unavailable (requires VK_NVX_binary_import + NRC_Vulkan.dll)");
            return;
        }
        ImGui::TextDisabled("NRC: %s | Train: %ux%u | Buffers: %.1f MiB | Frames: %u",
                            nrcStats.activeThisFrame ? "Active" : (nrcStats.paused ? "Paused (0 ms)" : "Idle"),
                            nrcStats.usedTrainingExtent.width, nrcStats.usedTrainingExtent.height,
                            static_cast<double>(nrcStats.allocatedBufferBytes) / (1024.0 * 1024.0),
                            nrcStats.trainedFrames);

        ImGui::Checkbox("Train cache", &nrcSettings.trainCache);
        ImGui::Checkbox("Primary cache when Indirect=Off (Material AO)", &nrcSettings.primaryCacheWhenIndirectOff);
        int iters = static_cast<int>(nrcSettings.trainingIterations);
        if (ImGui::SliderInt("Training iterations", &iters, 1, 8)) {
            nrcSettings.trainingIterations = static_cast<uint32_t>(iters);
        }
        ImGui::SliderFloat("Learning rate", &nrcSettings.learningRate, 1e-4f, 2e-2f, "%.4f",
                           ImGuiSliderFlags_Logarithmic);
        ImGui::DragFloat("Expected avg radiance", &nrcSettings.maxExpectedAverageRadiance, 0.1f, 0.1f, 50.0f, "%.2f");
        ImGui::SliderFloat("Query spread threshold", &nrcSettings.terminationHeuristicThreshold, 0.0f, 0.5f, "%.3f");
        ImGui::SliderFloat("Self-training attenuation", &nrcSettings.selfTrainingAttenuation, 0.0f, 1.0f, "%.2f");
        ImGui::Checkbox("Skip delta vertices", &nrcSettings.skipDeltaVertices);
        if (ImGui::Button("Request cache reset")) {
            nrcSettings.requestResetNextFrame = true;
        }
        return;
    }

    if (nrcSettings.mode == RadianceCacheMode::Sharc) {
        const double occPct = (sharcStats.capacity > 0u)
            ? (100.0 * static_cast<double>(sharcStats.occupiedCells) / static_cast<double>(sharcStats.capacity))
            : 0.0;
        ImGui::TextDisabled("SHaRC: %s | Update: %ux%u | Cells: %u / %u (%.1f%%) | %.1f MiB",
                            sharcStats.activeThisFrame ? "Active" : "Idle", sharcStats.updateExtent.width,
                            sharcStats.updateExtent.height, sharcStats.occupiedCells, sharcStats.capacity, occPct,
                            static_cast<double>(sharcStats.allocatedBufferBytes) / (1024.0 * 1024.0));

        ImGui::Checkbox("Update SHaRC cache", &sharcSettings.updateCache);
        ImGui::Checkbox("Material demodulation", &sharcSettings.materialDemodulation);
        int capLog2 = static_cast<int>(sharcSettings.capacityLog2);
        if (ImGui::SliderInt("Capacity (2^N)", &capLog2, 18, 22)) {
            sharcSettings.capacityLog2 = static_cast<uint32_t>(capLog2);
        }
        int downscale = static_cast<int>(sharcSettings.downscaleFactor);
        if (ImGui::SliderInt("Update downscale", &downscale, 1, 10)) {
            sharcSettings.downscaleFactor = static_cast<uint32_t>(downscale);
        }
        int bounces = static_cast<int>(sharcSettings.updateMaxBounces);
        if (ImGui::SliderInt("Update max bounces", &bounces, 2, 6)) {
            sharcSettings.updateMaxBounces = static_cast<uint32_t>(bounces);
        }
        ImGui::SliderFloat("Scene scale", &sharcSettings.sceneScale, 5.0f, 100.0f, "%.1f");
        ImGui::SliderFloat("Grid level bias", &sharcSettings.levelBias, -2.0f, 2.0f, "%.2f");
        int accumFrames = static_cast<int>(sharcSettings.accumulationFrameNum);
        if (ImGui::SliderInt("Accumulation frames", &accumFrames, 1, 120)) {
            sharcSettings.accumulationFrameNum = static_cast<uint32_t>(accumFrames);
        }
        int staleFrames = static_cast<int>(sharcSettings.staleFrameNumMax);
        if (ImGui::SliderInt("Stale eviction frames", &staleFrames, 8, 256)) {
            sharcSettings.staleFrameNumMax = static_cast<uint32_t>(staleFrames);
        }
        ImGui::SliderFloat("Update roughness floor", &sharcSettings.roughnessThreshold, 0.0f, 1.0f, "%.2f");
        if (ImGui::Button("Clear SHaRC cache")) {
            sharcSettings.requestClearNextFrame = true;
        }
    }
#endif
}

void EngineUi::drawDenoiserPanel([[maybe_unused]] DenoiserSettings& denoiserSettings,
                                 [[maybe_unused]] NrdSettings& nrdSettings,
                                 [[maybe_unused]] const DenoiserStatus& denoiserStatus) const
{
#if ENGINE_ENABLE_IMGUI
    if (!ImGui::CollapsingHeader("Denoiser & Upscaling", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }

    constexpr std::array<DenoiserMode, 6> kModes = {
        DenoiserMode::DlssRR,       DenoiserMode::NrdReblur, DenoiserMode::NrdRelax,
        DenoiserMode::NrdReference, DenoiserMode::OffNoAA,   DenoiserMode::OffAccumulation,
    };
    const std::string activeName(denoiserModeName(denoiserSettings.mode));
    if (ImGui::BeginCombo("Denoiser", activeName.c_str())) {
        for (const DenoiserMode m : kModes) {
            const bool unavailable = (m == DenoiserMode::DlssRR && !denoiserStatus.dlssAvailable);
            ImGui::BeginDisabled(unavailable);
            const std::string label =
                unavailable ? std::format("{} (unavailable)", denoiserModeName(m)) : std::string(denoiserModeName(m));
            const bool isSelected = (m == denoiserSettings.mode);
            if (ImGui::Selectable(label.c_str(), isSelected)) {
                denoiserSettings.mode = m;
            }
            if (isSelected) {
                ImGui::SetItemDefaultFocus();
            }
            ImGui::EndDisabled();
        }
        ImGui::EndCombo();
    }

    ImGui::TextDisabled("Active: %s | Render %ux%u -> Display %ux%u | Jitter: %s (%u phases)",
                        std::string(denoiserModeName(denoiserStatus.activeMode)).c_str(),
                        denoiserStatus.renderExtent.width, denoiserStatus.renderExtent.height,
                        denoiserStatus.displayExtent.width, denoiserStatus.displayExtent.height,
                        denoiserStatus.jitterActive ? "Halton" : "off", denoiserStatus.jitterPhaseCount);

    if (denoiserSettings.mode == DenoiserMode::DlssRR && denoiserStatus.dlssAvailable) {
        constexpr std::array<DlssQuality, 5> kQualities = {
            DlssQuality::Dlaa,        DlssQuality::Quality,          DlssQuality::Balanced,
            DlssQuality::Performance, DlssQuality::UltraPerformance,
        };
        const std::string curQ(dlssQualityName(denoiserSettings.dlssQuality));
        if (ImGui::BeginCombo("DLSS quality", curQ.c_str())) {
            for (const DlssQuality q : kQualities) {
                const std::string qLabel(dlssQualityName(q));
                const bool isSelected = (q == denoiserSettings.dlssQuality);
                if (ImGui::Selectable(qLabel.c_str(), isSelected)) {
                    denoiserSettings.dlssQuality = q;
                }
                if (isSelected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    } else if (isNrdDenoiserMode(denoiserSettings.mode)) {
        ImGui::Checkbox("Auto-apply NRD ReSTIR defaults", &denoiserSettings.autoApplyNrdRestirDefaults);
        if (denoiserSettings.mode == DenoiserMode::NrdRelax) {
            ImGui::Checkbox("RTXDI gradient confidence", &nrdSettings.enableGradientConfidence);
        }
        if (denoiserSettings.mode != DenoiserMode::NrdReference) {
            ImGui::Checkbox("Anti-firefly", &nrdSettings.enableAntiFirefly);
            int maxHist = static_cast<int>(nrdSettings.maxAccumulatedFrames);
            if (ImGui::SliderInt("Max history frames", &maxHist, 1, 60)) {
                nrdSettings.maxAccumulatedFrames = static_cast<uint32_t>(maxHist);
            }
            int fastHist = static_cast<int>(nrdSettings.maxFastAccumulatedFrames);
            if (ImGui::SliderInt("Fast history frames", &fastHist, 1, 15)) {
                nrdSettings.maxFastAccumulatedFrames = static_cast<uint32_t>(fastHist);
            }
        }
    } else if (denoiserSettings.mode == DenoiserMode::OffAccumulation) {
        ImGui::TextDisabled("Accumulated samples: %u (auto-resets on camera/light change)",
                            denoiserStatus.accumulationSamples);
    }

    if (ImGui::SmallButton("Reset denoiser history")) {
        denoiserSettings.forceResetHistory = true;
    }
#endif
}

void EngineUi::drawPostProcessPanel([[maybe_unused]] PostProcessSettings& postSettings,
                                    [[maybe_unused]] const PostProcessStats& postStats) const
{
#if ENGINE_ENABLE_IMGUI
    if (!ImGui::CollapsingHeader("Post-Processing (Exposure & Tonemap)", ImGuiTreeNodeFlags_DefaultOpen)) {
        return;
    }

    constexpr std::array<TonemapOperator, 3> kOperators = {
        TonemapOperator::AgX,
        TonemapOperator::Aces,
        TonemapOperator::None,
    };
    const std::string activeOp(tonemapOperatorName(postSettings.tonemap));
    if (ImGui::BeginCombo("Tonemap", activeOp.c_str())) {
        for (const TonemapOperator op : kOperators) {
            const std::string label(tonemapOperatorName(op));
            const bool isSelected = (op == postSettings.tonemap);
            if (ImGui::Selectable(label.c_str(), isSelected)) {
                postSettings.tonemap = op;
            }
            if (isSelected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }
    if (postSettings.tonemap == TonemapOperator::AgX) {
        ImGui::Checkbox("AgX Punchy look", &postSettings.agxPunchy);
    }

    ImGui::Checkbox("Auto exposure", &postSettings.autoExposure);
    if (postStats.hasGpuReadback) {
        ImGui::TextDisabled("Exposure: %.3fx (target %.3fx) | Avg Lum: %.4f | EV100: %.2f | Active px: %u",
                            postStats.exposure, postStats.targetExposure, postStats.avgLuminance, postStats.ev100,
                            postStats.validPixelCount);
    }

    if (postSettings.autoExposure) {
        ImGui::SliderFloat("EV bias (stops)", &postSettings.evBias, -6.0f, 6.0f, "%.2f");
        ImGui::SliderFloat("Key value", &postSettings.keyValue, 0.05f, 0.50f, "%.2f");
        ImGui::SliderFloat("Adapt speed up", &postSettings.speedUp, 0.2f, 12.0f, "%.2f");
        ImGui::SliderFloat("Adapt speed down", &postSettings.speedDown, 0.2f, 12.0f, "%.2f");
        if (ImGui::SmallButton("Reset eye adaptation")) {
            postSettings.forceResetAdaptation = true;
        }
    } else {
        ImGui::SliderFloat("Manual EV (stops)", &postSettings.manualEv, -8.0f, 8.0f, "%.2f");
    }
#endif
}

void EngineUi::drawAssetsPanel() const
{
#if ENGINE_ENABLE_IMGUI
    if (!ImGui::CollapsingHeader("Assets")) {
        return;
    }
    const MaterialStore& materials = scene.materialStore;
    const LightStore& lights = scene.lightStore;
    const ObjectStorage& storage = scene.objectStorage;

    // primitives are stored once per model; every entity of the model draws them
    std::vector<uint32_t> primitiveUses(materials.infos.size(), 0);
    std::vector<uint32_t> entityUses(materials.infos.size(), 0);
    for (const ModelAllocation& model : assetBuffers.modelAllocations) {
        for (uint32_t p = model.primitives.first; p < model.primitives.end(); ++p) {
            const uint32_t materialId = scene.geometryStore.primitiveDraws[p].materialId;
            const uint32_t id = materialId == kNoneIndex ? materials.defaultMaterialId() : materialId;
            if (id < primitiveUses.size()) {
                ++primitiveUses[id];
            }
        }
        for (const uint32_t id : model.materialRefs) {
            entityUses[id] += model.refCount;
        }
    }

    constexpr ImGuiTableFlags kTableFlags =
        ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_Resizable;
    if (!ImGui::BeginTable("##assets", 3, kTableFlags)) {
        return;
    }
    ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch, 1.2f);
    ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed);
    ImGui::TableHeadersRow();
    const ImVec2 swatchSize{ImGui::GetTextLineHeight(), ImGui::GetTextLineHeight()};
    constexpr ImGuiColorEditFlags kSwatchFlags = ImGuiColorEditFlags_NoTooltip | ImGuiColorEditFlags_NoDragDrop;

    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const std::string materialsLabel = std::format("Materials ({})###materials", materials.liveCount());
    const bool isMaterialsOpen = ImGui::TreeNodeEx(materialsLabel.c_str(), ImGuiTreeNodeFlags_SpanFullWidth);
    ImGui::TableNextColumn();
    ImGui::TextDisabled("cache %u hits / %u misses", materials.cacheHits, materials.cacheMisses);
    ImGui::SetItemTooltip("hit: a loaded material identical to a live row reuses it, across models");
    ImGui::TableNextColumn();
    if (isMaterialsOpen) {
        for (uint32_t id = 0; id < materials.infos.size(); ++id) {
            const MaterialStore::MaterialInfo& info = materials.infos[id];
            if (info.isFree) {
                continue;
            }
            const vk::DeviceSize rowBytes =
                sizeof(GpuMaterial) + (info.extensionId != kNoneIndex ? sizeof(GpuMaterialExtension) : 0);
            const GpuMaterial& m = info.material;
            vk::DeviceSize textureBytes = 0;
            for (const uint32_t heapIndex : materialTextures(info)) {
                if (const std::optional<TextureManager::TextureInfo> texture = textureManager.textureInfo(heapIndex)) {
                    textureBytes += texture->bytes;
                }
            }

            ImGui::PushID(static_cast<int>(id));
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            const std::string label = info.name.empty() ? std::format("material {}", id) : info.name;
            const bool isOpen = ImGui::TreeNodeEx(label.c_str(), ImGuiTreeNodeFlags_SpanFullWidth);
            ImGui::TableNextColumn();
            ImGui::ColorButton("##albedo", {m.baseColorFactor.r, m.baseColorFactor.g, m.baseColorFactor.b, 1.0f},
                               kSwatchFlags, swatchSize);
            ImGui::SameLine();
            ImGui::Text("%u objects, %u prims, %u hits", entityUses[id], primitiveUses[id], info.dedupHits);
            ImGui::SetItemTooltip("objects: entities drawing it; prims: unique primitives using it; hits: loads that "
                                  "reused this row instead of adding one (%u models hold it)",
                                  info.refCount);
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(formatSize(rowBytes + textureBytes).c_str());
            ImGui::SetItemTooltip("%s row + %s textures (shared textures count for every material using them)",
                                  formatSize(rowBytes).c_str(), formatSize(textureBytes).c_str());

            if (isOpen) {
                propertyRow("Base color", "({:.2f}, {:.2f}, {:.2f}, {:.2f})", m.baseColorFactor.r, m.baseColorFactor.g,
                            m.baseColorFactor.b, m.baseColorFactor.a);
                if ((m.flags & GpuMaterialFlag::SpecularGlossiness) != 0) {
                    propertyRow("Specular / glossiness", "({:.2f}, {:.2f}, {:.2f}) / {:.2f}", m.specularFactor.r,
                                m.specularFactor.g, m.specularFactor.b, m.glossinessFactor);
                } else {
                    propertyRow("Metallic / roughness", "{:.2f} / {:.2f}", m.metallicFactor, m.roughnessFactor);
                }
                propertyRow("Emissive", "({:.2f}, {:.2f}, {:.2f})", m.emissiveFactor.r, m.emissiveFactor.g,
                            m.emissiveFactor.b);
                propertyRow("Normal scale", "{:.2f}", m.normalScale);
                propertyRow("Occlusion strength", "{:.2f}", m.occlusionStrength);
                propertyRow("Alpha", "{}, cutoff {:.2f}{}", alphaModeName(m.flags), m.alphaCutoff,
                            (m.flags & GpuMaterialFlag::DoubleSided) != 0 ? ", double sided" : "");
                textureRow(textureManager, "Albedo", m.baseColorTex);
                textureRow(textureManager,
                           (m.flags & GpuMaterialFlag::SpecularGlossiness) != 0 ? "Specular-glossiness"
                                                                                : "Metallic-roughness",
                           m.metalRoughTex);
                textureRow(textureManager, "Normal", m.normalTex);
                textureRow(textureManager, "Occlusion", m.occlusionTex);
                textureRow(textureManager, "Emissive map", m.emissiveTex);
                drawMaterialExtensions(textureManager, info.extension);
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
        ImGui::TreePop();
    }

    // warm accent keeps lights apart from material rows
    const ImVec4 lightAccent = srgbToLinear({1.0f, 0.78f, 0.3f, 1.0f});
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::PushStyleColor(ImGuiCol_Text, lightAccent);
    const std::string lightsLabel = std::format("Lights ({})###lights", lights.uploadedCount());
    const bool isLightsOpen = ImGui::TreeNodeEx(lightsLabel.c_str(), ImGuiTreeNodeFlags_SpanFullWidth);
    ImGui::PopStyleColor();
    ImGui::TableNextColumn();
    ImGui::TableNextColumn();
    if (isLightsOpen) {
        for (uint32_t i = 0; i < lights.uploadedCount(); ++i) {
            const GpuLight& light = lights.uploaded[i];
            const bool hasOwner = light.instanceIndex < storage.size();
            const std::string owner =
                hasOwner ? std::filesystem::path(storage.names[light.instanceIndex]).stem().string() : "?";

            ImGui::PushID(static_cast<int>(i));
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::PushStyleColor(ImGuiCol_Text, lightAccent);
            const std::string label = std::format("{} light {}", lightTypeName(light.type), i);
            const bool isOpen = ImGui::TreeNodeEx(label.c_str(), ImGuiTreeNodeFlags_SpanFullWidth);
            ImGui::PopStyleColor();
            ImGui::TableNextColumn();
            ImGui::ColorButton("##color", {light.color.r, light.color.g, light.color.b, 1.0f}, kSwatchFlags,
                               swatchSize);
            ImGui::SameLine();
            ImGui::Text("%.1f, %s", light.intensity, owner.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(formatSize(sizeof(GpuLight)).c_str());

            if (isOpen) {
                propertyRow("Color", "({:.2f}, {:.2f}, {:.2f})", light.color.r, light.color.g, light.color.b);
                propertyRow("Intensity", "{:.2f}", light.intensity);
                if (light.type != 0) {
                    propertyRow("Range", "{}", light.range > 0.0f ? std::format("{:.2f}", light.range) : "infinite");
                }
                if (light.type == 2) {
                    propertyRow("Cone inner / outer", "{:.1f} / {:.1f} deg", glm::degrees(light.innerCone),
                                glm::degrees(light.outerCone));
                }
                // GPU rows are model space; the shader applies the owner's model matrix
                const glm::mat4 model =
                    hasOwner ? computeModelMatrix(storage.transforms[light.instanceIndex]) : glm::mat4{1.0f};
                if (light.type != 0) {
                    const glm::vec3 position{model * glm::vec4(light.position, 1.0f)};
                    propertyRow("Position", "({:.2f}, {:.2f}, {:.2f})", position.x, position.y, position.z);
                }
                if (light.type != 1) {
                    const glm::vec3 direction = glm::normalize(glm::mat3(model) * light.direction);
                    propertyRow("Direction", "({:.2f}, {:.2f}, {:.2f})", direction.x, direction.y, direction.z);
                }
                propertyRow("Owner", "{} (entity {})", owner, light.instanceIndex);
                ImGui::TreePop();
            }
            ImGui::PopID();
        }
        ImGui::TreePop();
    }
    ImGui::EndTable();
#endif
}

void EngineUi::scanFolder()
{
    discoveredAssets.clear();
    selectedAssetIndex = -1;
    hasScannedAssets = true;

    std::filesystem::path rootPath = std::filesystem::path(assetsPathInput).make_preferred();
    if (rootPath.empty()) {
        rootPath = std::filesystem::path(ENGINE_MODELS_DIR).make_preferred();
    }

    std::error_code errorCode;
    if (!std::filesystem::exists(rootPath, errorCode) || !std::filesystem::is_directory(rootPath, errorCode)) {
        logInfo("ImGui scanFolder failed: invalid asset directory", "EngineUi");
        return;
    }

    auto folderContainsModel = [&errorCode](const std::filesystem::path& folder) -> bool
    {
        for (const auto& file : std::filesystem::directory_iterator(
                 folder, std::filesystem::directory_options::skip_permission_denied, errorCode)) {
            if (errorCode || !file.is_regular_file(errorCode)) {
                continue;
            }
            std::string extension = file.path().extension().string();
            std::ranges::transform(extension, extension.begin(), [](unsigned char character) -> char
                                   { return static_cast<char>(std::tolower(character)); });
            // same formats AssetsLoader::loadModel picks from a folder
            if (extension == ".gltf" || extension == ".glb") {
                return true;
            }
        }
        return false;
    };

    for (const auto& entry : std::filesystem::directory_iterator(
             rootPath, std::filesystem::directory_options::skip_permission_denied, errorCode)) {
        if (errorCode) {
            break;
        }
        if (!entry.is_directory(errorCode)) {
            continue;
        }
        auto folderPath = entry.path();
        folderPath.make_preferred();
        if (folderContainsModel(folderPath)) {
            discoveredAssets.emplace_back(std::move(folderPath));
        }
    }

    std::ranges::sort(discoveredAssets);
    if (!discoveredAssets.empty()) {
        selectedAssetIndex = 0;
    }

    logInfo(std::format("ImGui scanFolder found {} model folders", discoveredAssets.size()), "EngineUi");
}
