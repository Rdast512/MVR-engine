#include "check_harness.hpp"
#include "pbr_asset_cases.hpp"

#include "Constants.h"
#include "static_headers/logger.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>

namespace
{
    [[nodiscard]] std::string toLowerAscii(std::string_view input)
    {
        std::string out(input.size(), '\0');
        for (size_t i = 0; i < input.size(); ++i) {
            out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(input[i])));
        }
        return out;
    }

    [[nodiscard]] std::vector<std::string> splitFilterTokens(std::string_view raw)
    {
        std::vector<std::string> tokens;
        size_t pos = 0;
        while (pos < raw.size()) {
            const size_t next = raw.find(',', pos);
            const size_t end = (next == std::string_view::npos) ? raw.size() : next;
            std::string_view part = raw.substr(pos, end - pos);
            while (!part.empty() && std::isspace(static_cast<unsigned char>(part.front())) != 0) {
                part.remove_prefix(1);
            }
            while (!part.empty() && std::isspace(static_cast<unsigned char>(part.back())) != 0) {
                part.remove_suffix(1);
            }
            if (!part.empty()) {
                tokens.push_back(toLowerAscii(part));
            }
            if (next == std::string_view::npos) {
                break;
            }
            pos = next + 1;
        }
        return tokens;
    }

    [[nodiscard]] std::filesystem::path resolveRepoRoot()
    {
        if (const char* envRoot = std::getenv("ENGINE_REPO_ROOT"); envRoot != nullptr && *envRoot != '\0') {
            return std::filesystem::path(envRoot);
        }
        return std::filesystem::path(ENGINE_MODELS_DIR).parent_path();
    }

    struct PbrCaseResult
    {
        std::string id;
        std::string group;
        bool passed = false;
        double loadMs = 0.0;
        uint32_t meshlets = 0;
        uint64_t nonBlackPixels = 0;
        uint64_t totalPixels = 0;
        double meanLuminance = 0.0;
        uint64_t nanCount = 0;
        uint64_t infCount = 0;
        std::string pngPath;
        std::string reason;
    };

    class PbrSuiteCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "pbr_suite"; }

        void onInit(EngineCheckContext& ctx) override
        {
            suiteStart = std::chrono::steady_clock::now();
            repoRoot = resolveRepoRoot();
            suiteOutDir = ctx.outputDir / "pbr_suite";
            // default 2 frames per asset (allows double-buffered frame UBOs to settle cleanly)
            const char* envFrames = std::getenv("ENGINE_CHECK_FRAMES");
            framesPerCase = (envFrames != nullptr && *envFrames != '\0') ? std::max(1u, ctx.targetFrames) : 2u;

            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }
            ctx.renderer.debugView.select(DebugView::Lit);

            std::vector<std::string> filterTokens;
            if (const char* envFilter = std::getenv("ENGINE_CHECK_FILTER");
                envFilter != nullptr && *envFilter != '\0') {
                filterTokens = splitFilterTokens(envFilter);
            }

            for (const PbrAssetCase& c : kPbrAssetCases) {
                if (filterTokens.empty()) {
                    cases.push_back(c);
                    continue;
                }
                const std::string idLower = toLowerAscii(c.id);
                const std::string groupLower = toLowerAscii(c.group);
                const bool matched = std::any_of(filterTokens.begin(), filterTokens.end(), [&](const std::string& tok)
                                                 { return idLower == tok || groupLower == tok; });
                if (matched) {
                    cases.push_back(c);
                }
            }

            if (cases.empty()) {
                logError("PbrSuiteCheck matched 0 cases for ENGINE_CHECK_FILTER", "Checks");
                finished = true;
                ok = false;
                return;
            }

            logInfo(std::format("PbrSuiteCheck starting: {} cases, framesPerCase={}, repoRoot='{}', out='{}'",
                                cases.size(), framesPerCase, repoRoot.string(), suiteOutDir.string()),
                    "Checks");
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t) override
        {
            if (finished) {
                return;
            }

            while (!caseLoaded && caseIndex < cases.size()) {
                if (loadCurrentCase(ctx)) {
                    caseLoaded = true;
                    caseFrame = 0;
                    break;
                }
                ++caseIndex;
            }

            if (caseIndex >= cases.size()) {
                finalizeSuite();
                return;
            }

            if (caseFrame + 1 == framesPerCase && ctx.readback != nullptr) {
                const vk::Buffer dst =
                    ctx.readback->prepareBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                ctx.renderer.requestSwapchainCopy(dst);
                capturePending = true;
            }
        }

        void onAfterFrame(EngineCheckContext& ctx, uint64_t) override
        {
            if (finished) {
                return;
            }

            if (capturePending) {
                capturePending = false;
                ctx.device.vkdevice.waitIdle();

                const PbrAssetCase& c = cases[caseIndex];
                const CapturedImage image =
                    ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                const std::filesystem::path pngPath = suiteOutDir / std::format("{}_lit.png", c.id);
                const bool saved = CheckReadback::savePng(pngPath, image);

                const ImageStats& s = image.stats;
                const bool finite = (s.nanCount == 0 && s.infCount == 0);
                const bool nonBlack = (s.nonBlackPixels > 0);
                const bool casePassed = saved && finite && nonBlack;

                std::string reason;
                if (!saved) {
                    reason = "png_write_failed";
                } else if (!finite) {
                    reason = std::format("non_finite(nan={},inf={})", s.nanCount, s.infCount);
                } else if (!nonBlack) {
                    reason = "all_black_frame";
                }

                uint32_t meshletCount = 0;
                if (!ctx.scene.objectStorage.empty()) {
                    meshletCount = ctx.scene.objectStorage.meshletDraws[0].meshletCount;
                }

                results.push_back(PbrCaseResult{
                    .id = std::string(c.id),
                    .group = std::string(c.group),
                    .passed = casePassed,
                    .loadMs = currentLoadMs,
                    .meshlets = meshletCount,
                    .nonBlackPixels = s.nonBlackPixels,
                    .totalPixels = s.pixelCount,
                    .meanLuminance = s.meanLuminance,
                    .nanCount = s.nanCount,
                    .infCount = s.infCount,
                    .pngPath = pngPath.string(),
                    .reason = reason,
                });

                const double nonBlackPct = (s.pixelCount > 0)
                    ? (100.0 * static_cast<double>(s.nonBlackPixels) / static_cast<double>(s.pixelCount))
                    : 0.0;
                const std::string line = std::format("PbrSuite [{}/{}] {:<4} {:<28} group={:<17} load={:6.1f}ms "
                                                     "meshlets={:<5} nonBlack={:5.1f}% lum={:.4f}{}",
                                                     caseIndex + 1, cases.size(), casePassed ? "PASS" : "FAIL", c.id,
                                                     c.group, currentLoadMs, meshletCount, nonBlackPct, s.meanLuminance,
                                                     reason.empty() ? "" : std::format(" reason={}", reason));
                if (casePassed) {
                    logInfo(line, "Checks");
                } else {
                    logError(line, "Checks");
                }

                ++caseIndex;
                caseLoaded = false;
                caseFrame = 0;

                if (caseIndex >= cases.size()) {
                    finalizeSuite();
                }
                return;
            }

            ++caseFrame;
        }

        [[nodiscard]] bool isFinished() const noexcept override { return finished; }
        [[nodiscard]] bool passed() const noexcept override { return ok; }

    private:
        [[nodiscard]] bool loadCurrentCase(EngineCheckContext& ctx)
        {
            const PbrAssetCase& c = cases[caseIndex];
            const std::filesystem::path assetPath = repoRoot / c.relativePath;

            ctx.unloadAllModels();

            if (!std::filesystem::exists(assetPath)) {
                PbrCaseResult failedResult{};
                failedResult.id = std::string(c.id);
                failedResult.group = std::string(c.group);
                failedResult.reason = std::format("missing_file({})", assetPath.string());
                results.push_back(std::move(failedResult));
                logError(std::format("PbrSuite [{}/{}] FAIL {:<28} missing file '{}'", caseIndex + 1, cases.size(),
                                     c.id, assetPath.string()),
                         "Checks");
                return false;
            }

            const auto loadStart = std::chrono::steady_clock::now();
            const bool loaded = ctx.loadModel && ctx.loadModel(assetPath, glm::vec3(0.0f));
            currentLoadMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - loadStart).count();

            if (!loaded || ctx.scene.objectStorage.empty()) {
                PbrCaseResult failedResult{};
                failedResult.id = std::string(c.id);
                failedResult.group = std::string(c.group);
                failedResult.loadMs = currentLoadMs;
                failedResult.reason = "load_failed";
                results.push_back(std::move(failedResult));
                logError(std::format("PbrSuite [{}/{}] FAIL {:<28} load_failed ({:.1f}ms)", caseIndex + 1, cases.size(),
                                     c.id, currentLoadMs),
                         "Checks");
                return false;
            }

            frameCameraForCase(ctx, c);
            return true;
        }

        static void frameCameraForCase(EngineCheckContext& ctx, const PbrAssetCase& c)
        {
            if (c.useExplicitPose) {
                ctx.camera.setNearPlane(0.1f);
                ctx.camera.setFarPlane(1000.0f);
                ctx.camera.lookAt(c.explicitPos, c.explicitTarget);
                return;
            }

            const glm::vec4 bounds = ctx.scene.objectStorage.localBounds[0];
            const glm::vec3 center{bounds.x, bounds.y, bounds.z};
            const float radius = std::max(bounds.w, 1e-4f);
            const float fovRad = glm::radians(ctx.camera.getFovDegrees());
            const float halfSin = std::max(std::sin(fovRad * 0.5f), 0.1f);
            const float distance = (radius / halfSin) * c.distanceScale;

            const glm::vec3 dir =
                (glm::length(c.viewDir) > 1e-4f) ? glm::normalize(c.viewDir) : glm::vec3(0.0f, 0.0f, 1.0f);
            const float nearZ = std::clamp(std::min(distance - radius * 1.15f, distance * 0.02f), 1e-5f, 0.1f);
            const float farZ = std::max(distance + radius * 4.0f, 100.0f);
            ctx.camera.setNearPlane(nearZ);
            ctx.camera.setFarPlane(farZ);
            ctx.camera.lookAt(center + dir * distance, center);
        }

        void finalizeSuite()
        {
            const double totalSec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - suiteStart).count();
            size_t passCount = 0;
            for (const PbrCaseResult& r : results) {
                if (r.passed) {
                    ++passCount;
                }
            }
            const size_t totalCount = results.size();
            ok = (passCount == totalCount && totalCount > 0);
            finished = true;

            std::error_code ec;
            std::filesystem::create_directories(suiteOutDir, ec);
            const std::filesystem::path reportPath = suiteOutDir / "report.txt";
            std::ofstream report(reportPath, std::ios::trunc);
            if (report) {
                report << std::format("PBR Suite Summary: {} ({}/{} passed, {:.2f}s)\n", ok ? "PASS" : "FAIL",
                                      passCount, totalCount, totalSec);
                report << "--------------------------------------------------------------------------------------------"
                          "----------------\n";
                for (const PbrCaseResult& r : results) {
                    const double nonBlackPct = (r.totalPixels > 0)
                        ? (100.0 * static_cast<double>(r.nonBlackPixels) / static_cast<double>(r.totalPixels))
                        : 0.0;
                    report << std::format("{:<4} {:<17} {:<28} load={:6.1f}ms meshlets={:<5} nonBlack={:5.1f}% "
                                          "lum={:.4f} nan={} inf={} {}\n",
                                          r.passed ? "PASS" : "FAIL", r.group, r.id, r.loadMs, r.meshlets, nonBlackPct,
                                          r.meanLuminance, r.nanCount, r.infCount,
                                          r.reason.empty() ? r.pngPath : r.reason);
                }
            }

            logInfo(std::format("PbrSuiteCheck finished: {} ({}/{} passed in {:.2f}s) report='{}'",
                                ok ? "PASS" : "FAIL", passCount, totalCount, totalSec, reportPath.string()),
                    "Checks");
        }

        std::filesystem::path repoRoot;
        std::filesystem::path suiteOutDir;
        std::vector<PbrAssetCase> cases;
        std::vector<PbrCaseResult> results;
        std::chrono::steady_clock::time_point suiteStart{};
        size_t caseIndex = 0;
        uint32_t framesPerCase = 2;
        uint32_t caseFrame = 0;
        double currentLoadMs = 0.0;
        bool caseLoaded = false;
        bool capturePending = false;
        bool finished = false;
        bool ok = false;
    };
    const CheckRunnerRegistrar kPbrSuiteRegistrar{"pbr_suite", []() -> std::unique_ptr<ICheckRunner>
                                                  { return std::make_unique<PbrSuiteCheckRunner>(); }};
} // namespace
