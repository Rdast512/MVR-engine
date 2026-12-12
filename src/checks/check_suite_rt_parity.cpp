#include "check_harness.hpp"

#include "static_headers/logger.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <string_view>

namespace
{
    // M2.4 automated parity check: compares raster DebugView::Meshlets against ray-traced DebugView::RtClusters
    // pixel-for-pixel on Sponza + a mirrored (det < 0) instanced copy, and verifies DebugView::RtHitDistance.
    class RtParityCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "rt_parity"; }

        void onInit(EngineCheckContext& ctx) override
        {
            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }

            // Place a mirrored (det < 0) Sponza miniature inside the courtyard so both normal and mirrored winding
            // paths are verified in the same frame.
            const std::filesystem::path sponzaDir = std::filesystem::path(ENGINE_MODELS_DIR) / "Sponza";
            if (ctx.loadModel && ctx.loadModel(sponzaDir, glm::vec3(0.0f, 1.5f, 0.0f)) &&
                ctx.scene.objectStorage.size() >= 2u) {
                ctx.scene.objectStorage.transforms[1].scale = glm::vec3(-0.2f, 0.2f, 0.2f);
            }

            ctx.camera.focusOn(glm::vec3(0.0f, 1.5f, 0.0f), 6.0f);
            ctx.renderer.debugView.select(DebugView::Meshlets);
            logInfo(std::format("RtParityCheck initialized: entities={} out='{}'", ctx.scene.objectStorage.size(),
                                ctx.outputDir.string()),
                    "Checks");
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t frameIndex) override
        {
            if (finished) {
                return;
            }
            if (frameIndex == 1) {
                ctx.renderer.debugView.select(DebugView::Meshlets);
            } else if (frameIndex == 3) {
                ctx.renderer.debugView.select(DebugView::RtClusters);
            } else if (frameIndex == 5) {
                ctx.renderer.debugView.select(DebugView::RtHitDistance);
            }

            if ((frameIndex == 2 || frameIndex == 4 || frameIndex == 6) && ctx.readback != nullptr) {
                const vk::Buffer dst =
                    ctx.readback->prepareBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                ctx.renderer.requestSwapchainCopy(dst);
                capturePending = true;
            }
        }

        void onAfterFrame(EngineCheckContext& ctx, uint64_t frameIndex) override
        {
            if (finished || !capturePending) {
                return;
            }
            capturePending = false;
            ctx.device.vkdevice.waitIdle();

            CapturedImage image =
                ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
            const std::filesystem::path outDir = ctx.outputDir / "rt_parity";

            if (frameIndex == 2) {
                (void)CheckReadback::savePng(outDir / "meshlets.png", image);
                meshletsImage = std::move(image);
            } else if (frameIndex == 4) {
                (void)CheckReadback::savePng(outDir / "rt_clusters.png", image);
                rtClustersImage = std::move(image);
            } else if (frameIndex == 6) {
                const bool savedDist = CheckReadback::savePng(outDir / "rt_hit_distance.png", image);
                evaluateParity(image, savedDist);
                finished = true;
            }
        }

        [[nodiscard]] bool isFinished() const noexcept override { return finished; }
        [[nodiscard]] bool passed() const noexcept override { return ok; }

    private:
        void evaluateParity(const CapturedImage& hitDistImage, bool savedDist)
        {
            const uint32_t w = meshletsImage.width;
            const uint32_t h = meshletsImage.height;
            if (w == 0u || h == 0u || w != rtClustersImage.width || h != rtClustersImage.height ||
                meshletsImage.rgba8.size() != rtClustersImage.rgba8.size()) {
                logError("RtParityCheck FAILED: captured image dimensions mismatch", "Checks");
                ok = false;
                return;
            }

            const size_t pixelCount = static_cast<size_t>(w) * static_cast<size_t>(h);
            size_t exactOrNearMatch = 0;
            size_t exactMatch = 0;
            double sumAbsDiff = 0.0;

            for (size_t i = 0; i < pixelCount; ++i) {
                const size_t base = i * 4u;
                const int dr = std::abs(static_cast<int>(meshletsImage.rgba8[base + 0u]) -
                                        static_cast<int>(rtClustersImage.rgba8[base + 0u]));
                const int dg = std::abs(static_cast<int>(meshletsImage.rgba8[base + 1u]) -
                                        static_cast<int>(rtClustersImage.rgba8[base + 1u]));
                const int db = std::abs(static_cast<int>(meshletsImage.rgba8[base + 2u]) -
                                        static_cast<int>(rtClustersImage.rgba8[base + 2u]));
                const int maxDiff = std::max({dr, dg, db});
                sumAbsDiff += static_cast<double>(dr + dg + db) / (3.0 * 255.0);
                if (maxDiff == 0) {
                    ++exactMatch;
                }
                if (maxDiff <= 2) {
                    ++exactOrNearMatch;
                }
            }

            const double exactPct = 100.0 * static_cast<double>(exactMatch) / static_cast<double>(pixelCount);
            const double matchPct = 100.0 * static_cast<double>(exactOrNearMatch) / static_cast<double>(pixelCount);
            const double meanAbsDiff = sumAbsDiff / static_cast<double>(pixelCount);

            const ImageStats& distStats = hitDistImage.stats;
            const bool distFinite = (distStats.nanCount == 0u && distStats.infCount == 0u);
            const bool distNonBlack = (distStats.nonBlackPixels > pixelCount / 4u);
            const bool meshNonBlack = (meshletsImage.stats.nonBlackPixels > pixelCount / 4u);
            const bool rtNonBlack = (rtClustersImage.stats.nonBlackPixels > pixelCount / 4u);

            // Allow ~2% sub-pixel edge tie-breaks between fixed-function raster and IEEE-754 ray intersection.
            const bool parityOk = (matchPct >= 97.5);
            ok = savedDist && distFinite && distNonBlack && meshNonBlack && rtNonBlack && parityOk;

            logInfo(std::format("RtParityCheck: {}x{} exact={:.2f}% near(<=2/255)={:.2f}% meanAbsDiff={:.5f} | "
                                "rtHitDist nonBlack={}/{} finite={} -> {}",
                                w, h, exactPct, matchPct, meanAbsDiff, distStats.nonBlackPixels, pixelCount, distFinite,
                                ok ? "PASS" : "FAIL"),
                    "Checks");
        }

        CapturedImage meshletsImage;
        CapturedImage rtClustersImage;
        bool capturePending = false;
        bool finished = false;
        bool ok = false;
    };

    const CheckRunnerRegistrar kRtParityRegistrar{"rt_parity", []() -> std::unique_ptr<ICheckRunner>
                                                  { return std::make_unique<RtParityCheckRunner>(); }};
} // namespace
