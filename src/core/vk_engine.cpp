#include "vk_engine.hpp"
#include "../Constants.h"
#include "../static_headers/logger.hpp"
#include "../util/vk_tracy.hpp"
#if ENGINE_BUILD_CHECKS
    #include "../checks/check_harness.hpp"
#endif

#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace
{
    // ENGINE_WINDOW_SIZE=WxH overrides default WIDTH x HEIGHT
    [[nodiscard]] std::pair<int, int> requestedWindowSize()
    {
        const char* text = std::getenv("ENGINE_WINDOW_SIZE");
        if (text == nullptr || *text == '\0') {
            return {static_cast<int>(WIDTH), static_cast<int>(HEIGHT)};
        }
        const std::string_view sv(text);
        const size_t sep = sv.find_first_of("xX");
        int w = 0;
        int h = 0;
        if (sep != std::string_view::npos) {
            const auto r1 = std::from_chars(sv.data(), sv.data() + sep, w);
            const auto r2 = std::from_chars(sv.data() + sep + 1, sv.data() + sv.size(), h);
            if (r1.ec == std::errc{} && r1.ptr == sv.data() + sep && r2.ec == std::errc{} &&
                r2.ptr == sv.data() + sv.size() && w > 0 && h > 0) {
                return {w, h};
            }
        }
        logError(std::format("Invalid ENGINE_WINDOW_SIZE='{}' (expected WxH); using default {}x{}", sv, WIDTH, HEIGHT),
                 "Engine");
        return {static_cast<int>(WIDTH), static_cast<int>(HEIGHT)};
    }

    // ENGINE_FULLSCREEN=1: fullscreen at desktop resolution; overrides ENGINE_WINDOW_SIZE
    [[nodiscard]] bool isFullscreenRequested()
    {
        const char* text = std::getenv("ENGINE_FULLSCREEN");
        return text != nullptr && *text != '\0' && std::string_view(text) != "0";
    }

    // ENGINE_VALIDATION=1: requests VK_LAYER_KHRONOS_validation directly from the engine
    [[nodiscard]] bool isValidationRequested()
    {
        const char* text = std::getenv("ENGINE_VALIDATION");
        return text != nullptr && *text != '\0' && std::string_view(text) != "0";
    }

    // ENGINE_MAX_FRAMES=N: exits cleanly after N rendered frames for automated runs (0 = unlimited)
    [[nodiscard]] std::uint64_t requestedMaxFrames()
    {
        const char* text = std::getenv("ENGINE_MAX_FRAMES");
        if (text == nullptr || *text == '\0') {
            return 0;
        }
        const std::string_view sv(text);
        std::uint64_t count = 0;
        const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), count);
        if (res.ec == std::errc{} && res.ptr == sv.data() + sv.size()) {
            return count;
        }
        logWarn(std::format("Invalid ENGINE_MAX_FRAMES='{}' (expected unsigned integer); running unlimited", sv),
                "Engine");
        return 0;
    }
    [[nodiscard]] bool isAutomatedRunRequested()
    {
        if (requestedMaxFrames() > 0) {
            return true;
        }
#if ENGINE_BUILD_CHECKS
        const char* check = std::getenv("ENGINE_CHECK");
        if (check != nullptr && *check != '\0') {
            return true;
        }
#endif
        return false;
    }
} // namespace

Engine::Engine() = default;
Engine::~Engine() { cleanup(); }

void Engine::initialize()
{
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        throw std::runtime_error("Failed to initialize SDL: " + std::string(SDL_GetError()));
    }

    const auto [windowWidth, windowHeight] = requestedWindowSize();
    const SDL_WindowFlags fullscreenFlag = isFullscreenRequested() ? SDL_WINDOW_FULLSCREEN : 0;
    window = SDL_CreateWindow("Vulkan", windowWidth, windowHeight,
                              SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | fullscreenFlag);

    if (window == nullptr) {
        throw std::runtime_error("Failed to create window");
    }

    if (!isAutomatedRunRequested()) {
        SDL_SetWindowRelativeMouseMode(window, true);
    }

    device = std::make_unique<Device>(window, isValidationRequested());
    device->init();

    allocator = std::make_unique<VkAllocator>(*device);

    descriptorManager = std::make_unique<DescriptorManager>(device->vkdevice, allocator->allocator,
                                                            device->queueFamilyIndices, device->capabilities);
    descriptorManager->init();

    swapChain = std::make_unique<SwapChain>(window, *device);
    swapChain->init();

    frameSync = std::make_unique<FrameSync>(*device);
    retireQueue = std::make_unique<RetireQueue>(*allocator, *frameSync);
    uploadRing = std::make_unique<RebarUploadRing>(*device, *allocator);
    assetCache = std::make_unique<AssetCache>();
    assetStreamer = std::make_unique<AssetStreamer>(*device, *allocator, *assetCache, *uploadRing);

    camera = std::make_unique<Camera>(*swapChain);
    camera->createBuffers(*device, *allocator);

    textureManager = std::make_unique<TextureManager>(*device, *allocator, *descriptorManager, *retireQueue);
    textureManager->init();

    scene = std::make_unique<Scene>();
    assetsLoader = std::make_unique<AssetsLoader>(scene->objectStorage, *textureManager, scene->geometryStore,
                                                  scene->materialStore, scene->lightStore);

    assetBuffers = std::make_unique<AssetBuffers>(*device, *allocator, *frameSync, scene->geometryStore,
                                                  scene->materialStore, scene->lightStore, scene->objectStorage,
                                                  *textureManager, *retireQueue, *assetCache, *uploadRing);
    assetBuffers->init();

    frameData = std::make_unique<FrameData>(*device, *allocator, *assetBuffers, scene->objectStorage, scene->lightStore,
                                            *camera, *retireQueue);
    frameData->init();

    const glm::vec3 initialAssetPos{0.0f, 0.0f, 0.0f};
    const char* envModel = std::getenv("ENGINE_MODEL");
    const std::string startupModel = (envModel != nullptr && *envModel != '\0') ? envModel : MODEL_PATH.string();
    if (!loadModelAsset(startupModel, initialAssetPos)) {
        logError(std::format("Startup model failed to load: {}", startupModel), "Engine");
    }
    // scene is visible immediately
    camera->focusOn(initialAssetPos);

    tracyContext = std::make_unique<VkTracyContext>();
    {
        const vk::CommandBufferAllocateInfo tracySetupCommandBufferAllocateInfo{
            .commandPool = *frameSync->commandPool,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = 1,
        };
        vk::raii::CommandBuffers tracySetupCommandBuffers(device->vkdevice, tracySetupCommandBufferAllocateInfo);
        tracyContext->init(device->instance, device->physicalDevice, device->vkdevice, device->graphicsQueue,
                           tracySetupCommandBuffers.front(), "Graphics Queue");
    }

    if (device->hasDedicatedComputeQueue()) {
        tracyComputeContext = std::make_unique<VkTracyContext>();
        const vk::CommandBufferAllocateInfo tracyComputeSetupInfo{
            .commandPool = *frameSync->computeCommandPool,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = 1,
        };
        vk::raii::CommandBuffers tracyComputeSetupCmds(device->vkdevice, tracyComputeSetupInfo);
        tracyComputeContext->init(device->instance, device->physicalDevice, device->vkdevice, device->computeQueue,
                                  tracyComputeSetupCmds.front(), "Async Compute Queue");
    }

    shaderObjects = std::make_unique<ShaderObjects>(device->vkdevice);
    shaderObjects->init();

    constexpr bool kImGuiEnabled = (ENGINE_ENABLE_IMGUI != 0);
    renderer = std::make_unique<Renderer>(*device, *swapChain, *allocator, *frameSync, *retireQueue, *scene,
                                          *assetBuffers, *frameData, *descriptorManager, *shaderObjects, *camera,
                                          tracyContext.get(), tracyComputeContext.get(), kImGuiEnabled);
    renderer->rebuildSwapchainResources();

    ui = std::make_unique<EngineUi>(window, *device, *swapChain, *scene, *assetBuffers, *textureManager, *uploadRing,
                                    *assetStreamer);
    ui->init();

#if ENGINE_BUILD_CHECKS
    checkHarness = std::make_unique<CheckHarness>();
    checkHarness->afterInit(EngineCheckContext{
        .device = *device,
        .allocator = *allocator,
        .swapChain = *swapChain,
        .frameSync = *frameSync,
        .scene = *scene,
        .assetBuffers = *assetBuffers,
        .frameData = *frameData,
        .camera = *camera,
        .renderer = *renderer,
        .readback = nullptr,
        .loadModel = [this](const std::filesystem::path& assetPath, glm::vec3 position)
        { return loadModelAsset(assetPath, position); },
        .enqueueAsyncLoad = [this](const std::filesystem::path& assetPath, glm::vec3 position)
        { return enqueueAsyncModelLoad(assetPath, position); },
        .hasAsyncLoadsPending = [this]() { return assetStreamer && assetStreamer->hasPendingWork(); },
        .unloadAllModels = [this]() { unloadAllModels(); },
        .setUiOpen = [this](bool open) { ui->setOpen(open); },
        .seed = 0,
        .targetFrames = 4,
        .outputDir = {},
    });
#endif

    initialized = true;
}

int Engine::run()
{
    if (!initialized) {
        initialize();
    }

    bool quit = false;
    int exitCode = 0;
#if ENGINE_BUILD_CHECKS
    if (checkHarness && checkHarness->shouldQuit()) {
        quit = true;
        exitCode = checkHarness->exitCode();
    }
#endif
    bool minimized = false;
    // OS keyboard focus, not ImGui game focus; soft-caps FPS when another window is on top
    bool windowFocused = true;
    lastTime = std::chrono::high_resolution_clock::now();
    fpsTime = lastTime;
    // focused frames rely on swapchain vsync (FIFO)
    constexpr double kUnfocusedTargetMs = 1000.0 / 30.0;
    constexpr float kCameraSpeed = 5.0f;
    auto& deviceRef = device->vkdevice;

    const std::uint64_t maxFrames = requestedMaxFrames();
    std::uint64_t renderedFrames = 0;
    bool checkActive = false;
#if ENGINE_BUILD_CHECKS
    checkActive = (checkHarness != nullptr && checkHarness->isActive());
#endif
    const bool automatedRun = (maxFrames > 0) || checkActive;

    // game focus captures the mouse and hides the cursor; UI focus (I key) frees both
    const auto setGameFocus = [this, automatedRun](bool gameFocused)
    {
        if (automatedRun) {
            return;
        }
        SDL_SetWindowRelativeMouseMode(window, gameFocused);
        if (gameFocused) {
            SDL_HideCursor();
        } else {
            SDL_ShowCursor();
        }
    };
    ui->setOpen(false);
    setGameFocus(true);

    while (!quit) {
        ZoneScopedN("Frame");

        const auto currentTime = std::chrono::high_resolution_clock::now();
        frameCount++;

        // averaged over one second, shown by the ImGui stats overlay
        const auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(currentTime - fpsTime);
        if (duration.count() >= 1000) {
            fps = static_cast<float>(frameCount) * 1000.0f / static_cast<float>(duration.count());
            frameMs = static_cast<float>(duration.count()) / static_cast<float>(frameCount);
            frameCount = 0;
            fpsTime = currentTime;
        }

        {
            ZoneScopedN("EventPoll");
            SDL_Event e{};
            while (SDL_PollEvent(&e) != 0) {
                ui->processEvent(e);

                if (e.type == SDL_EVENT_QUIT) {
                    quit = true;
                } else if (ui->handleToggleKey(e)) {
                    setGameFocus(!ui->isOpen());
                } else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && !ui->isOpen() &&
                           e.button.button == SDL_BUTTON_LEFT) {
                    // SDL may drop relative mode on focus loss until a click
                    setGameFocus(true);
                } else if (e.type == SDL_EVENT_MOUSE_MOTION && !ui->isOpen() && !checkActive) {
                    camera->rotate(-e.motion.xrel, e.motion.yrel);
                } else if (e.type == SDL_EVENT_MOUSE_WHEEL && !ui->isOpen()) {
                    camera->addFov(-e.wheel.y * 2.0f); // scroll up = zoom in (narrower FOV)
                } else if (e.type == SDL_EVENT_WINDOW_FOCUS_GAINED) {
                    windowFocused = true;
                    setGameFocus(!ui->isOpen());
                } else if (e.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
                    windowFocused = false;
                } else if (e.type == SDL_EVENT_WINDOW_RESIZED) {
                    if (swapChain && renderer) {
                        recreateSwapchain();
                    }
                } else if (e.type == SDL_EVENT_WINDOW_MINIMIZED) {
                    minimized = true;
                } else if (e.type == SDL_EVENT_WINDOW_RESTORED) {
                    minimized = false;
                }
            }
        }

        // skip ImGui overlay during automated checks so HUD pixels never contaminate readback captures
        if (ui->isEnabled() && !checkActive) {
            const EngineUi::PendingAction action = ui->drawFrame(
                {.fps = fps, .frameMs = frameMs}, renderer->debugView, renderer->availableDebugFeatures(),
                renderer->activeLightingPreset(), renderer->cullingSettings(), renderer->cullingStats(),
                renderer->materialBinSettings(), renderer->materialBinStats(), renderer->asyncComputeSettings(),
                renderer->asyncComputeStatus(), renderer->ptlasStats(), renderer->directLightingSettings(),
                renderer->directLightingStats(), renderer->indirectLightingSettings(),
                renderer->indirectLightingStats(), renderer->restirGiSettings(), renderer->restirGiStats(),
                renderer->nrcSettings(), renderer->nrcStats(), renderer->sharcSettings(), renderer->sharcStats(),
                renderer->denoiserSettings(), renderer->nrdSettings(), renderer->denoiserStatus(),
                renderer->postProcessSettings(), renderer->postProcessStats());
            if (action.applyPreset) {
                renderer->applyLightingPreset(*action.applyPreset);
            }
            if (action.unload) {
                unloadModel(*action.unload);
            }
            if (action.load) {
                loadModelFromUi(action.load->first, action.load->second);
            }
        }

        if (!minimized && !quit) {
            // M7.4: non-blocking frame-boundary commit of completed background asset loads (at most 1/frame)
            commitLoadedAssets();

            // WASD moves, LShift up, LCtrl down (disabled during deterministic check runs)
            if (!ui->isOpen() && !checkActive) {
                ZoneScopedN("CameraInput");
                const float dt = std::chrono::duration<float>(currentTime - lastTime).count();
                const float step = kCameraSpeed * dt;

                int keyCount = 0;
                const bool* keys = SDL_GetKeyboardState(&keyCount);

                if (keys[SDL_SCANCODE_W]) {
                    camera->moveForward(step);
                }
                if (keys[SDL_SCANCODE_S]) {
                    camera->moveForward(-step);
                }
                if (keys[SDL_SCANCODE_A]) {
                    camera->moveRight(-step);
                }
                if (keys[SDL_SCANCODE_D]) {
                    camera->moveRight(step);
                }
                if (keys[SDL_SCANCODE_LSHIFT]) {
                    camera->moveUp(step);
                }
                if (keys[SDL_SCANCODE_LCTRL]) {
                    camera->moveUp(-step);
                }
            }

#if ENGINE_BUILD_CHECKS
            if (checkActive) {
                checkHarness->beforeFrame();
            }
#endif
            {
                ZoneScopedN("DrawFrame");
                renderer->drawFrame();
            }
            ++renderedFrames;
#if ENGINE_BUILD_CHECKS
            if (checkActive) {
                checkHarness->afterFrame();
                if (checkHarness->shouldQuit()) {
                    quit = true;
                    exitCode = checkHarness->exitCode();
                }
            }
#endif
            if (!quit && maxFrames > 0 && renderedFrames >= maxFrames) {
                logInfo(std::format("Reached ENGINE_MAX_FRAMES={}; exiting cleanly", maxFrames), "Engine");
                quit = true;
            }
        } else {
            ZoneScopedN("MinimizedWait");
            SDL_Delay(100);
        }

        // unfocused windows often lose vsync pacing and burn CPU/GPU
        if (!windowFocused && !minimized && !quit && !automatedRun) {
            ZoneScopedN("UnfocusedFramePacing");
            const auto frameEndTime = std::chrono::high_resolution_clock::now();
            const double elapsedMs = std::chrono::duration<double, std::milli>(frameEndTime - currentTime).count();
            if (elapsedMs < kUnfocusedTargetMs) {
                SDL_Delay(static_cast<Uint32>(kUnfocusedTargetMs - elapsedMs));
            }
        }

        lastTime = currentTime;
        FrameMark;
    }
    deviceRef.waitIdle();
    return exitCode;
}

void Engine::recreateSwapchain()
{
    if (!swapChain || !renderer) {
        return;
    }

    swapChain->recreateSwapChain();
    renderer->rebuildSwapchainResources();
    if (ui) {
        ui->onSwapchainRecreated();
    }
}

bool Engine::loadModelAsset(const std::filesystem::path& assetPath, glm::vec3 position)
{
    ZoneScopedN("Engine::loadModelAsset");
    const std::string name = assetPath.filename().string();
    // same file already on the GPU: a new entity shares its geometry, materials and textures (zero waitIdle)
    const std::optional<std::filesystem::path> modelFile = AssetsLoader::resolveModelPath(assetPath);
    if (modelFile) {
        if (const std::optional<ModelId> model = assetBuffers->findModel(modelFile->string())) {
            assetBuffers->instantiateModel(*model, Transform{.position = position});
            frameData->rebuildNodeInstanceLayout();
            frameData->ensureInstanceCapacity(scene->objectStorage.size());
            return true;
        }
        // M7.2 / M7.3: warm .ecache hit skips glTF parse, meshoptimizer, OMM CPU bake, and BC7/BC5 encode
        if (assetCache && assetCache->isEnabled()) {
            const uint64_t ommHash = OmmBakeConfig::fromEnv().configHash();
            if (uploadRing && uploadRing->isGpuDecompressionActive()) {
                if (std::optional<CompressedCachedModelData> compressed =
                        assetCache->tryLoadCompressed(*modelFile, ommHash)) {
                    try {
                        if (assetBuffers->commitCompressedCachedModel(std::move(*compressed), position)) {
                            frameData->rebuildNodeInstanceLayout();
                            frameData->ensureInstanceCapacity(scene->objectStorage.size());
                            return true;
                        }
                    } catch (const std::exception& error) {
                        logWarn(std::format("GPU GDeflate commit failed for '{}': {}; falling back to cold glTF load",
                                            name, error.what()),
                                "Engine");
                    }
                }
            } else if (std::optional<CachedModelData> cached = assetCache->tryLoad(*modelFile, ommHash)) {
                try {
                    if (assetBuffers->commitCachedModel(std::move(*cached), position)) {
                        frameData->rebuildNodeInstanceLayout();
                        frameData->ensureInstanceCapacity(scene->objectStorage.size());
                        return true;
                    }
                } catch (const std::exception& error) {
                    logWarn(std::format("AssetCache commit failed for '{}': {}; falling back to cold glTF load", name,
                                        error.what()),
                            "Engine");
                }
            }
        }
    }
    std::optional<EntityId> id;
    try {
        id = assetsLoader->loadModel(assetPath.string(), position);
    } catch (const std::exception& error) {
        logError(std::format("Load model {} failed: {}", name, error.what()), "Engine");
    }
    // uploads the new model, or discards what a failed load left in the scratch
    assetBuffers->flushGpuAssets();
    if (!id) {
        return false;
    }
    frameData->rebuildNodeInstanceLayout();
    frameData->ensureInstanceCapacity(scene->objectStorage.size());
    return true;
}

uint64_t Engine::enqueueAsyncModelLoad(const std::filesystem::path& assetPath, glm::vec3 position)
{
    const std::optional<std::filesystem::path> modelFile = AssetsLoader::resolveModelPath(assetPath);
    if (!modelFile) {
        return 0u;
    }
    if (const std::optional<ModelId> model = assetBuffers->findModel(modelFile->string())) {
        assetBuffers->instantiateModel(*model, Transform{.position = position});
        frameData->rebuildNodeInstanceLayout();
        frameData->ensureInstanceCapacity(scene->objectStorage.size());
        return 0u;
    }
    return assetStreamer ? assetStreamer->enqueueLoad(*modelFile, position) : 0u;
}

void Engine::commitLoadedAssets()
{
    if (!assetStreamer) {
        return;
    }
    ZoneScopedN("Engine::commitLoadedAssets");

    for (const CompletedLoadEvent& ev : assetStreamer->popFailedEvents()) {
        if (ui) {
            ui->setLoadStatus(ev.message, true);
        }
    }

    // Commit at most one ready model per frame boundary to guarantee smooth <1 ms frame pacing
    if (std::optional<PreparedAsset> ready = assetStreamer->tryPopReady()) {
        const std::string displayName = ready->displayName;
        const bool wasCacheHit = ready->isCacheHit;
        const bool usedGpuDecomp = ready->usedGpuDecompress;
        const double totalSec = ready->elapsedSeconds;

        const auto commitStart = std::chrono::steady_clock::now();
        AsyncCommitResult commitRes = assetBuffers->commitPreparedModel(std::move(*ready));
        const double commitMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - commitStart).count();

        if (commitRes.entity) {
            if (commitRes.uploadTimelineValue > 0u || !commitRes.textureAcquireBarriers.empty()) {
                renderer->queueUploadDependency(uploadRing->timelineSemaphore(), commitRes.uploadTimelineValue,
                                                std::move(commitRes.textureAcquireBarriers));
            }
            frameData->rebuildNodeInstanceLayout();
            frameData->ensureInstanceCapacity(scene->objectStorage.size());
#ifdef TRACY_ENABLE
            {
                const std::string msg = std::format("CommitAsyncModel {} ({:.2f} ms)", displayName, commitMs);
                TracyMessage(msg.c_str(), msg.size());
            }
#endif
            const char* modeTag = wasCacheHit ? (usedGpuDecomp ? "GPU .ecache" : "CPU .ecache") : "cold glTF";
            logInfo(std::format("Committed async model '{}' ({}, total {:.2f} s, main-thread commit {:.2f} ms)",
                                displayName, modeTag, totalSec, commitMs),
                    "Engine");
            if (ui) {
                ui->setLoadStatus(std::format("Loaded {} in {:.2f} s ({}, commit {:.1f} ms)", displayName, totalSec,
                                              modeTag, commitMs),
                                  false);
            }
        }
    }
}

void Engine::unloadAllModels()
{
    ZoneScopedN("Engine::unloadAllModels");
    ObjectStorage& storage = scene->objectStorage;
    if (storage.empty()) {
        return;
    }
    // Retired buffers, textures, CLAS/BLAS/OMMs, and R5 slots stay alive in RetireQueue until in-flight frames finish
    while (!storage.empty()) {
        const EntityId lastId = static_cast<EntityId>(storage.size() - 1);
        textureManager->release(assetBuffers->eraseEntity(lastId));
    }
    frameData->rebuildNodeInstanceLayout();
#if ENGINE_USE_MIMALLOC
    mi_collect(true);
#endif
}

void Engine::loadModelFromUi(const std::filesystem::path& assetPath, glm::vec3 position)
{
    ZoneScopedN("Engine::loadModelFromUi");
    const std::string name = assetPath.filename().string();
    const std::optional<std::filesystem::path> modelFile = AssetsLoader::resolveModelPath(assetPath);
    if (!modelFile) {
        ui->setLoadStatus(std::format("Failed to resolve {}", name), true);
        return;
    }

    // Already on GPU: O(1) instancing with zero I/O or GPU wait
    if (const std::optional<ModelId> existing = assetBuffers->findModel(modelFile->string())) {
        assetBuffers->instantiateModel(*existing, Transform{.position = position});
        frameData->rebuildNodeInstanceLayout();
        frameData->ensureInstanceCapacity(scene->objectStorage.size());
        ui->setLoadStatus(std::format("Instanced {}", name), false);
        return;
    }

    logInfo(std::format("Async load started: {}", modelFile->string()), "Engine");
#ifdef TRACY_ENABLE
    {
        const std::string msg = std::format("EnqueueAsyncModel {}", modelFile->string());
        TracyMessage(msg.c_str(), msg.size());
    }
#endif
    const uint64_t jobId = assetStreamer ? assetStreamer->enqueueLoad(*modelFile, position) : 0u;
    if (jobId == 0u) {
        ui->setLoadStatus(std::format("Failed to queue {}", name), true);
        return;
    }
    ui->setLoadStatus(std::format("Loading {} in background...", name), false);
}

void Engine::unloadModel(EntityId id)
{
    ZoneScopedN("Engine::unloadModel");
    ObjectStorage& storage = scene->objectStorage;
    if (id >= storage.size()) {
        return;
    }
    const std::string name = std::filesystem::path(storage.names[id]).filename().string();
    // textures and GPU resources retire via RetireQueue when this was the model's last entity (zero waitIdle)
    textureManager->release(assetBuffers->eraseEntity(id));
    frameData->rebuildNodeInstanceLayout();
#if ENGINE_USE_MIMALLOC
    mi_collect(true);
#endif
    logInfo(std::format("Unloaded model {}: {} textures left", name, textureManager->size()), "Engine");
    ui->setLoadStatus(std::format("Unloaded {}", name), false);
}

void Engine::cleanup()
{
    // also runs after a failed initialize(): every step tears down only what exists
    if (!device && window == nullptr && SDL_WasInit(0) == 0) {
        return;
    }
    if (device && *device->vkdevice) {
        device->vkdevice.waitIdle();
    }

    // Drain background Taskflow workers & free any un-committed GPU assets before tearing down Vulkan subsystems
    if (assetStreamer) {
        assetStreamer->shutdown();
        assetStreamer.reset();
    }

#if ENGINE_BUILD_CHECKS
    // release check readback buffers before VmaAllocator / Device teardown
    checkHarness.reset();
#endif

    if (tracyComputeContext) {
        tracyComputeContext->shutdown();
        tracyComputeContext.reset();
    }
    if (tracyContext) {
        tracyContext->shutdown();
        tracyContext.reset();
    }

    ui.reset();

    if (scene) {
        scene->objectStorage.clear();
    }
    logInfo("Object storage cleared", "Engine");
    // command buffers go before the resources they reference
    if (frameSync) {
        frameSync->commandBuffers.clear();
        frameSync->postRtCommandBuffers.clear();
        frameSync->transferCommandBuffer.clear();
        frameSync->computeCommandBuffers.clear();
        frameSync->oneTimeGraphicsCommandBuffer = nullptr;
        frameSync->oneTimeComputeCommandBuffer = nullptr;
    }

    renderer.reset();
    // flush deferred retirements while DescriptorManager, MaterialStore, and VmaAllocator are still alive
    if (retireQueue) {
        retireQueue->flushAll();
    }
    shaderObjects.reset();
    descriptorManager.reset();
    textureManager.reset();
    frameData.reset();
    assetBuffers.reset(); // before assetsLoader: holds refs to its vertex/index vectors
    assetsLoader.reset();
    assetCache.reset();
    uploadRing.reset();
    scene.reset();
    camera.reset();
    retireQueue.reset();
    frameSync.reset();
    logInfo("Resources cleaned up", "Engine");
    swapChain.reset();
    logInfo("Swap chain cleaned up", "Engine");
    allocator.reset();
    logInfo("Allocator cleaned up", "Engine");
    if (window != nullptr) {
        SDL_DestroyWindow(window);
        logInfo("Window destroyed", "Engine");
        window = nullptr;
    }
    SDL_Quit();
    device.reset();
    logInfo("Device cleaned up", "Engine");
    initialized = false;
    logInfo("Engine cleaned up", "Engine");
}
