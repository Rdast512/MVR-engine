#pragma once
#include "../Constants.h"
#include "../render/vk_renderer.hpp"
#include "../render/vk_shader_objects.hpp"
#include "../ui/engine_ui.hpp"
#include "../util/vk_tracy.hpp"
#include "asset_cache.hpp"
#include "asset_streamer.hpp"
#include "assets_loader.hpp"
#include "scene/vk_camera.hpp"
#include "scene/vk_scene.hpp"
#include "texture_manager.hpp"
#include "vk_allocator.hpp"
#include "vk_asset_buffers.hpp"
#include "vk_descriptors.hpp"
#include "vk_device.hpp"
#include "vk_frame_data.hpp"
#include "vk_frame_sync.hpp"
#include "vk_retire_queue.hpp"
#include "vk_swapchain.hpp"
#include "vk_upload_ring.hpp"

#include <chrono>
#include <filesystem>
#include <memory>

#if ENGINE_BUILD_CHECKS
class CheckHarness;
#endif

class Engine
{
    SDL_Window* window = nullptr;
    std::unique_ptr<Device> device;
    std::unique_ptr<VkAllocator> allocator;
    std::unique_ptr<SwapChain> swapChain;
    std::unique_ptr<FrameSync> frameSync;
    std::unique_ptr<RetireQueue> retireQueue;
    std::unique_ptr<RebarUploadRing> uploadRing;
    std::unique_ptr<AssetCache> assetCache;
    std::unique_ptr<AssetStreamer> assetStreamer;
    std::unique_ptr<Scene> scene;
    std::unique_ptr<AssetsLoader> assetsLoader;
    std::unique_ptr<AssetBuffers> assetBuffers;
    std::unique_ptr<FrameData> frameData;
    std::unique_ptr<VkTracyContext> tracyContext;
    std::unique_ptr<VkTracyContext> tracyComputeContext;
    std::unique_ptr<TextureManager> textureManager;
    std::unique_ptr<DescriptorManager> descriptorManager;
    std::unique_ptr<Camera> camera;
    std::unique_ptr<ShaderObjects> shaderObjects;
    std::unique_ptr<Renderer> renderer;
    std::unique_ptr<EngineUi> ui;
#if ENGINE_BUILD_CHECKS
    std::unique_ptr<CheckHarness> checkHarness;
#endif
    bool initialized = false;
    std::chrono::high_resolution_clock::time_point lastTime;
    std::chrono::high_resolution_clock::time_point fpsTime;
    int frameCount = 0;
    float fps = 0.0f;
    float frameMs = 0.0f;

    bool loadModelAsset(const std::filesystem::path& assetPath, glm::vec3 position);
    uint64_t enqueueAsyncModelLoad(const std::filesystem::path& assetPath, glm::vec3 position);
    void commitLoadedAssets();
    void unloadAllModels();
    void loadModelFromUi(const std::filesystem::path& assetPath, glm::vec3 position);
    void unloadModel(EntityId id);
    // waits idle, rebuilds swapchain-sized resources and the ImGui image count
    void recreateSwapchain();

public:
    Engine();
    ~Engine();
    void initialize();
    [[nodiscard]] int run();
    void cleanup();
};
