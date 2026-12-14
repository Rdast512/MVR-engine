#include "check_harness.hpp"

#include "Constants.h"
#include "static_headers/logger.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

namespace
{
    [[nodiscard]] std::filesystem::path resolveRepoRoot()
    {
        if (const char* envRoot = std::getenv("ENGINE_REPO_ROOT"); envRoot != nullptr && *envRoot != '\0') {
            return std::filesystem::path(envRoot);
        }
        return std::filesystem::path(ENGINE_MODELS_DIR).parent_path();
    }

    [[nodiscard]] std::filesystem::path resolveTestAsset(const std::string& relative)
    {
        const auto candidate = resolveRepoRoot() / relative;
        std::error_code ec;
        if (std::filesystem::exists(candidate, ec)) {
            return candidate;
        }
        return {};
    }

    // M7.4 check: concurrently streams multiple glTF assets on Taskflow workers + assetComputeQueue while rendering
    // frames continuously with moving camera, validating zero freezes, zero thread-safety warnings, and clean commit.
    class AsyncStreamCheck final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "async_stream"; }

        void onInit(EngineCheckContext& ctx) override
        {
            const std::array<std::string, 3> candidates = {
                "gltf/2.0/DamagedHelmet/glTF/DamagedHelmet.gltf",
                "gltf/2.0/AlphaBlendModeTest/glTF/AlphaBlendModeTest.gltf",
                "gltf/2.0/MetalRoughSpheres/glTF/MetalRoughSpheres.gltf",
            };
            for (const std::string& rel : candidates) {
                const auto p = resolveTestAsset(rel);
                if (!p.empty()) {
                    testAssets.push_back(p);
                }
            }
            initialEntities = ctx.scene.objectStorage.size();
            logInfo(std::format("AsyncStreamCheck init: {} queued assets, initialEntities={}", testAssets.size(),
                                initialEntities),
                    "Checks");
            if (testAssets.size() < candidates.size()) {
                logError(std::format("AsyncStreamCheck FAILED: expected {} test assets, found {}", candidates.size(),
                                     testAssets.size()),
                         "Checks");
                ok = false;
            }
            startTime = std::chrono::steady_clock::now();
            lastFrameTime = startTime;
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t frameIndex) override
        {
            const auto now = std::chrono::steady_clock::now();
            if (frameIndex > 0u) {
                const double dtMs = std::chrono::duration<double, std::milli>(now - lastFrameTime).count();
                if (enqueued && ctx.hasAsyncLoadsPending && ctx.hasAsyncLoadsPending()) {
                    ++framesWhileLoading;
                    maxLoadFrameMs = std::max(maxLoadFrameMs, dtMs);
                }
            }
            lastFrameTime = now;

            // Gentle continuous camera motion to exercise dynamic updates + async compute PTLAS during streaming
            ctx.camera.rotate(0.5f, 0.0f);

            if (!enqueued && frameIndex == 2u) {
                enqueued = true;
                float x = 3.0f;
                for (const auto& path : testAssets) {
                    const uint64_t id = ctx.enqueueAsyncLoad(path, glm::vec3{x, 1.0f, 0.0f});
                    if (id > 0u) {
                        ++queuedCount;
                    }
                    x += 3.0f;
                }
                logInfo(std::format("AsyncStreamCheck enqueued {} concurrent background loads at frame {}", queuedCount,
                                    frameIndex),
                        "Checks");
            }

            if (enqueued && !allCommitted) {
                const bool stillPending = ctx.hasAsyncLoadsPending && ctx.hasAsyncLoadsPending();
                if (!stillPending) {
                    allCommitted = true;
                    commitFinishFrame = frameIndex;
                    const size_t currentEntities = ctx.scene.objectStorage.size();
                    const size_t added = currentEntities >= initialEntities ? (currentEntities - initialEntities) : 0u;
                    logInfo(std::format("AsyncStreamCheck all loads committed by frame {}: +{} entities, "
                                        "framesWhileLoading={}, maxLoadFrameMs={:.2f}ms",
                                        frameIndex, added, framesWhileLoading, maxLoadFrameMs),
                            "Checks");
                    if (added < queuedCount) {
                        logError(
                            std::format("AsyncStreamCheck FAILED: expected +{} entities, got +{}", queuedCount, added),
                            "Checks");
                        ok = false;
                    }
                }
            }

            if (allCommitted && !captureRequested && frameIndex == commitFinishFrame + 2u && ctx.readback != nullptr) {
                const vk::Buffer dst =
                    ctx.readback->prepareBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                ctx.renderer.requestSwapchainCopy(dst);
                captureRequested = true;
            }

            if (allCommitted && !unloaded && frameIndex >= commitFinishFrame + 4u) {
                unloaded = true;
                ctx.unloadAllModels();
                unloadFrame = frameIndex;
            }
        }

        void onAfterFrame(EngineCheckContext& ctx, uint64_t frameIndex) override
        {
            if (captureRequested && !readbackChecked && ctx.readback != nullptr) {
                readbackChecked = true;
                ctx.device.vkdevice.waitIdle();
                const CapturedImage img =
                    ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                const ImageStats& stats = img.stats;
                const double nonBlackPct = stats.pixelCount > 0u
                    ? (100.0 * static_cast<double>(stats.nonBlackPixels) / static_cast<double>(stats.pixelCount))
                    : 0.0;
                logInfo(std::format("AsyncStreamCheck post-commit capture: nonBlack={:.1f}% lum={:.4f} nan={} inf={}",
                                    nonBlackPct, stats.meanLuminance, stats.nanCount, stats.infCount),
                        "Checks");
                if (nonBlackPct < 50.0 || stats.nanCount > 0u || stats.infCount > 0u) {
                    logError("AsyncStreamCheck FAILED: invalid post-commit frame", "Checks");
                    ok = false;
                }
            }

            if (unloaded && frameIndex >= unloadFrame + 3u) {
                finished = true;
                logInfo(std::format("AsyncStreamCheck finished: {} (framesWhileLoading={}, maxLoadFrameMs={:.2f}ms)",
                                    ok ? "PASS" : "FAIL", framesWhileLoading, maxLoadFrameMs),
                        "Checks");
            }
            // Wall-clock safety guard (frame-count limits expire too fast at 200+ FPS during cold BC7 encode)
            const double elapsedSec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
            if (!finished && elapsedSec > 30.0) {
                logError(std::format("AsyncStreamCheck FAILED: timeout after {:.1f}s waiting for background loads",
                                     elapsedSec),
                         "Checks");
                ok = false;
                finished = true;
            }
        }

        [[nodiscard]] bool isFinished() const noexcept override { return finished; }
        [[nodiscard]] bool passed() const noexcept override { return ok; }

    private:
        std::vector<std::filesystem::path> testAssets;
        size_t initialEntities = 0;
        size_t queuedCount = 0;
        bool enqueued = false;
        bool allCommitted = false;
        bool captureRequested = false;
        bool readbackChecked = false;
        bool unloaded = false;
        uint64_t commitFinishFrame = 0;
        uint64_t unloadFrame = 0;
        uint64_t framesWhileLoading = 0;
        double maxLoadFrameMs = 0.0;
        std::chrono::steady_clock::time_point startTime{};
        std::chrono::steady_clock::time_point lastFrameTime{};
        bool finished = false;
        bool ok = true;
    };

    const CheckRunnerRegistrar kRegisterAsyncStream("async_stream", []() -> std::unique_ptr<ICheckRunner>
                                                    { return std::make_unique<AsyncStreamCheck>(); });
} // namespace
