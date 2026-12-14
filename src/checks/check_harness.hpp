#pragma once

#include "check_readback.hpp"

#include "core/vk_allocator.hpp"
#include "core/vk_asset_buffers.hpp"
#include "core/vk_device.hpp"
#include "core/vk_frame_data.hpp"
#include "core/vk_frame_sync.hpp"
#include "core/vk_swapchain.hpp"
#include "render/vk_renderer.hpp"
#include "scene/vk_camera.hpp"
#include "scene/vk_scene.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

#include <glm/vec3.hpp>

// Read-only engine observers plus thin runtime callbacks exposed to isolated check runners.
struct EngineCheckContext
{
    Device& device;
    VkAllocator& allocator;
    SwapChain& swapChain;
    FrameSync& frameSync;
    Scene& scene;
    AssetBuffers& assetBuffers;
    FrameData& frameData;
    Camera& camera;
    Renderer& renderer;
    CheckReadback* readback = nullptr;

    std::function<bool(const std::filesystem::path&, glm::vec3)> loadModel;
    std::function<uint64_t(const std::filesystem::path&, glm::vec3)> enqueueAsyncLoad;
    std::function<bool()> hasAsyncLoadsPending;
    std::function<void()> unloadAllModels;
    std::function<void(bool)> setUiOpen;

    uint32_t seed = 0;
    uint32_t targetFrames = 4;
    std::filesystem::path outputDir;
};

// Plugin interface implemented by each milestone check runner inside engine_checks.
class ICheckRunner
{
public:
    virtual ~ICheckRunner() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    virtual void onInit(EngineCheckContext& ctx) = 0;
    virtual void onBeforeFrame(EngineCheckContext& ctx, uint64_t frameIndex) = 0;
    virtual void onAfterFrame(EngineCheckContext& ctx, uint64_t frameIndex) = 0;
    [[nodiscard]] virtual bool isFinished() const noexcept = 0;
    [[nodiscard]] virtual bool passed() const noexcept = 0;
};

using CheckRunnerFactory = std::unique_ptr<ICheckRunner> (*)();

// Registers a named check runner plug-in into engine_checks without modifying check_harness.cpp.
void registerCheckRunner(std::string_view name, CheckRunnerFactory factory);

struct CheckRunnerRegistrar
{
    CheckRunnerRegistrar(std::string_view name, CheckRunnerFactory factory) { registerCheckRunner(name, factory); }
};

// Lifecycle coordinator invoked exclusively from Engine (engine_runtime) under #if ENGINE_BUILD_CHECKS.
class CheckHarness
{
public:
    CheckHarness();
    ~CheckHarness();

    CheckHarness(const CheckHarness&) = delete;
    CheckHarness& operator=(const CheckHarness&) = delete;
    CheckHarness(CheckHarness&&) = delete;
    CheckHarness& operator=(CheckHarness&&) = delete;

    // Parses ENGINE_CHECK=<runner>; returns immediately with zero overhead when unset.
    void afterInit(EngineCheckContext ctx);
    void beforeFrame();
    void afterFrame();

    [[nodiscard]] bool isActive() const noexcept { return active; }
    [[nodiscard]] bool shouldQuit() const noexcept { return quitRequested; }
    [[nodiscard]] int exitCode() const noexcept { return checkPassed ? 0 : 1; }

private:
    std::unique_ptr<EngineCheckContext> context;
    std::unique_ptr<CheckReadback> readback;
    std::unique_ptr<ICheckRunner> runner;
    uint64_t frameIndex = 0;
    bool active = false;
    bool quitRequested = false;
    bool checkPassed = true;
    bool summaryLogged = false;
};
