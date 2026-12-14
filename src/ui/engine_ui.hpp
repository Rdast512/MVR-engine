#pragma once

#include "../Constants.h"
#include "../core/asset_streamer.hpp"
#include "../core/object_storage.hpp"
#include "../core/texture_manager.hpp"
#include "../core/vk_asset_buffers.hpp"
#include "../core/vk_device.hpp"
#include "../core/vk_swapchain.hpp"
#include "../core/vk_upload_ring.hpp"
#include "../render/debug_view.hpp"
#include "../render/vk_culling.hpp"
#include "../render/vk_renderer.hpp"
#include "../scene/vk_scene.hpp"

#include <SDL3/SDL.h>
#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>
#include <vulkan/vulkan_raii.hpp>

// ImGui context, backends, and editor panels; split out of Engine (spec/features/done/engine_ui_split.md).
class EngineUi
{
public:
    struct PendingAction
    {
        std::optional<std::pair<std::filesystem::path, glm::vec3>> load;
        std::optional<EntityId> unload;
        std::optional<LightingPreset> applyPreset;
    };

    struct FrameStats
    {
        float fps = 0.0f;
        float frameMs = 0.0f;
    };

    EngineUi(SDL_Window* window, const Device& device, const SwapChain& swapChain, const Scene& scene,
             const AssetBuffers& assetBuffers, const TextureManager& textureManager, RebarUploadRing& uploadRing,
             const AssetStreamer& assetStreamer);
    ~EngineUi();

    EngineUi(const EngineUi&) = delete;
    EngineUi& operator=(const EngineUi&) = delete;
    EngineUi(EngineUi&&) = delete;
    EngineUi& operator=(EngineUi&&) = delete;

    void init();
    void shutdown();

    void processEvent(const SDL_Event& event);
    // returns true if the I key toggled UI focus
    [[nodiscard]] bool handleToggleKey(const SDL_Event& event);
    void setOpen(bool open);
    [[nodiscard]] bool isOpen() const noexcept { return uiOpen; }
    [[nodiscard]] bool isEnabled() const noexcept { return enabled; }

    void onSwapchainRecreated();
    [[nodiscard]] PendingAction
    drawFrame(const FrameStats& stats, DebugViewSettings& debugView, uint32_t availableDebugFeatures,
              LightingPreset activePreset, CullingSettings& cullingSettings, const CullingStats& cullingStats,
              MaterialBinSettings& materialBinSettings, const MaterialBinStats& materialBinStats,
              AsyncComputeSettings& asyncSettings, const AsyncComputeStatus& asyncStatus, const PtlasStats& ptlasStats,
              DirectLightingSettings& directSettings, const DirectLightingStats& directStats,
              IndirectLightingSettings& indirectSettings, const IndirectLightingStats& indirectStats,
              RestirGiSettings& restirGiSettings, const RestirGiStats& restirGiStats, NrcSettings& nrcSettings,
              const NrcStats& nrcStats, SharcSettings& sharcSettings, const SharcStats& sharcStats,
              DenoiserSettings& denoiserSettings, NrdSettings& nrdSettings, const DenoiserStatus& denoiserStatus,
              PostProcessSettings& postSettings, const PostProcessStats& postStats);
    void setLoadStatus(std::string message, bool isError);
    void scanFolder();

private:
    void createDescriptorPool();
    void setInputEnabled(bool inputEnabled);
    void drawStatsOverlay(const FrameStats& stats, const DebugViewSettings& debugView) const;
    void drawLoadPanel();
    void drawLoadedModelsPanel();
    void drawAssetsPanel() const;
    void drawDebugViewPanel(DebugViewSettings& debugView, uint32_t availableDebugFeatures);
    void drawLightingPresetsPanel(LightingPreset activePreset, CullingSettings& cullingSettings,
                                  AsyncComputeSettings& asyncSettings, const AsyncComputeStatus& asyncStatus,
                                  DirectLightingSettings& directSettings, IndirectLightingSettings& indirectSettings,
                                  NrcSettings& nrcSettings, const NrcStats& nrcStats, const SharcStats& sharcStats,
                                  DenoiserSettings& denoiserSettings, const DenoiserStatus& denoiserStatus,
                                  PostProcessSettings& postSettings);
    void drawCullingPanel(CullingSettings& cullingSettings, const CullingStats& cullingStats,
                          MaterialBinSettings& materialBinSettings, const MaterialBinStats& materialBinStats,
                          AsyncComputeSettings& asyncSettings, const AsyncComputeStatus& asyncStatus,
                          const PtlasStats& ptlasStats) const;
    void drawDirectLightingPanel(DirectLightingSettings& directSettings, const DirectLightingStats& directStats) const;
    void drawIndirectLightingPanel(IndirectLightingSettings& indirectSettings,
                                   const IndirectLightingStats& indirectStats, RestirGiSettings& restirGiSettings,
                                   const RestirGiStats& restirGiStats) const;
    void drawRadianceCachePanel(NrcSettings& nrcSettings, const NrcStats& nrcStats, SharcSettings& sharcSettings,
                                const SharcStats& sharcStats) const;
    void drawDenoiserPanel(DenoiserSettings& denoiserSettings, NrdSettings& nrdSettings,
                           const DenoiserStatus& denoiserStatus) const;
    void drawPostProcessPanel(PostProcessSettings& postSettings, const PostProcessStats& postStats) const;

    bool enabled = (ENGINE_ENABLE_IMGUI != 0);
    bool uiOpen = false;

    SDL_Window* window = nullptr;
    const Device& device;
    const SwapChain& swapChain;
    const Scene& scene;
    const AssetBuffers& assetBuffers;
    const TextureManager& textureManager;
    RebarUploadRing& uploadRing;
    const AssetStreamer& assetStreamer;

    vk::raii::DescriptorPool descriptorPool = nullptr;
    VkFormat colorFormat = VK_FORMAT_UNDEFINED;
    VkFormat imguiDepthFormat = VK_FORMAT_UNDEFINED;
    VkPipelineRenderingCreateInfoKHR pipelineRenderingInfo{};

    std::vector<std::filesystem::path> discoveredAssets;
    int selectedAssetIndex = -1;
    bool hasScannedAssets = false;
    std::array<float, 3> loadedModelPosition{};
    char assetsPathInput[260] = ENGINE_MODELS_DIR;
    std::string loadStatus;
    bool isLoadStatusError = false;
    bool hasPendingLoad = false;
    std::optional<EntityId> pendingUnload;
    std::optional<LightingPreset> pendingPreset;
};
