#include "check_harness.hpp"
#include "check_readback.hpp"

#include "../static_headers/logger.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <format>
#include <memory>
#include <string_view>

namespace
{
    struct NrcStage
    {
        const char* name;
        DirectLightingMode directMode;
        IndirectLightingMode indirectMode;
        RadianceCacheMode cacheMode;
        uint32_t maxBounces;
        DenoiserMode denoiser;
        DebugView view;
        uint32_t debugParam;
        uint32_t warmupFrames;
    };

    constexpr std::array<NrcStage, 8> kStages = {{
        // 0: 1-bounce baseline (NRC paused/off)
        {"bounce1_no_cache", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Off, 1u, DenoiserMode::DlssRR, DebugView::Lit, 0u, 8u},
        // 1: DebugView::NrcCache DirectCacheView @ X1 (20 frames convergence)
        {"nrc_direct_cache_view", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Nrc, 1u, DenoiserMode::DlssRR, DebugView::NrcCache, 0u, 20u},
        // 2: DebugView::NrcCache Bounce-1 Query Delta
        {"nrc_bounce1_delta_view", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Nrc, 1u, DenoiserMode::DlssRR, DebugView::NrcCache, 1u, 10u},
        // 3: 1-bounce + NRC + DLSS-RR (converged multi-bounce GI)
        {"bounce1_plus_nrc_dlss", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Nrc, 1u, DenoiserMode::DlssRR, DebugView::Lit, 0u, 16u},
        // 4: 6-bounce Accumulation ground truth (NRC automatically paused for unbiased multi-bounce GT)
        {"accum_6bounce_gt", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Off, 6u, DenoiserMode::OffAccumulation, DebugView::Lit, 0u, 32u},
        // 5: 1-bounce + NRC + NRD ReLAX (split diffuse/specular demodulated NRC resolve)
        {"bounce1_plus_nrc_nrd_relax", DirectLightingMode::RestirDiTemporalSpatial,
         IndirectLightingMode::RawOneBouncePt, RadianceCacheMode::Nrc, 1u, DenoiserMode::NrdRelax, DebugView::Lit, 0u,
         10u},
        // 6: Pause-not-destroy toggle Off (0.00 ms, context/buffers retained without destroy)
        {"nrc_pause_off", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Off, 1u, DenoiserMode::DlssRR, DebugView::Lit, 0u, 4u},
        // 7: Resume NRC back ON without reconfigure or errors
        {"nrc_resume_on", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Nrc, 1u, DenoiserMode::DlssRR, DebugView::Lit, 0u, 8u},
    }};

    // M4.2 automated NRC 0.16 check: verifies DirectCacheView convergence, multi-bounce brightening vs 1-bounce-only
    // and proximity to 6-bounce Accumulation ground truth, NRD ReLAX split demodulation, and pause-not-destroy toggle.
    class NrcCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "nrc"; }

        void onInit(EngineCheckContext& ctx) override
        {
            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }
            // Sponza colonnade & shadowed arches so multi-bounce indirect GI stands out clearly
            ctx.camera.lookAt(glm::vec3(-6.0f, 2.2f, 0.3f), glm::vec3(4.0f, 2.0f, -0.5f));
            ctx.renderer.postProcessSettings().autoExposure = false;
            ctx.renderer.postProcessSettings().manualEv = 0.0f;
            ctx.renderer.postProcessSettings().tonemap = TonemapOperator::AgX;

            DirectLightingSettings& ds = ctx.renderer.directLightingSettings();
            ds.fallbackSun.autoWhenNoSceneLights = true;
            ds.fallbackSun.forceEnabled = false;
            ds.fallbackSun.elevationDeg = 76.0f;
            ds.fallbackSun.azimuthDeg = 75.0f;
            ds.fallbackSun.intensity = 10.0f;
            ds.fallbackSun.angularRadiusDeg = 0.5f;

            IndirectLightingSettings& ind = ctx.renderer.indirectLightingSettings();
            ind.sky.enabled = true;
            ind.sky.intensity = 0.85f;
            ind.enableFireflyClamp = true;
            ind.maxBounceRadiance = 20.0f;

            if (!ctx.renderer.nrcStats().available) {
                logError("NrcCheck FAIL: NRC 0.16 is not available on this device", "Checks");
                finished = true;
                ok = false;
                return;
            }

            applyStage(ctx, 0u);
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t /*frameIndex*/) override
        {
            if (finished) {
                return;
            }
            const NrcStage& st = kStages[stageIndex];
            if (stageFrame == st.warmupFrames && ctx.readback != nullptr) {
                const vk::Buffer dst =
                    ctx.readback->prepareBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                ctx.renderer.requestSwapchainCopy(dst);
                capturePending = true;
            }
        }

        void onAfterFrame(EngineCheckContext& ctx, uint64_t /*frameIndex*/) override
        {
            if (finished) {
                return;
            }
            const NrcStage& st = kStages[stageIndex];
            if (capturePending) {
                capturePending = false;
                ctx.device.vkdevice.waitIdle();

                const CapturedImage img =
                    ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                const std::filesystem::path pngPath = ctx.outputDir / "nrc" / std::format("{}.png", st.name);
                const bool saved = CheckReadback::savePng(pngPath, img);
                const ImageStats& stats = img.stats;
                const NrcStats nStats = ctx.renderer.nrcStats();

                const bool finite = (stats.nanCount == 0u && stats.infCount == 0u);
                const bool nonBlack = (stats.nonBlackPixels > stats.pixelCount / 10u);

                bool invariantsOk = true;
                if (stageIndex == 0u) {
                    bounce1OnlyMeanLum = stats.meanLuminance;
                    invariantsOk = !nStats.activeThisFrame;
                } else if (stageIndex == 1u) {
                    directCacheMeanLum = stats.meanLuminance;
                    invariantsOk = nStats.activeThisFrame && nStats.configured && (nStats.trainedFrames >= 15u);
                } else if (stageIndex == 2u) {
                    deltaViewMeanLum = stats.meanLuminance;
                    invariantsOk = nStats.activeThisFrame && (deltaViewMeanLum > 0.0005) &&
                        (stats.nonBlackPixels > stats.pixelCount / 2u);
                } else if (stageIndex == 3u) {
                    bounce1PlusNrcMeanLum = stats.meanLuminance;
                    // Multi-bounce NRC must brighten Sponza beyond 1-bounce-only without exploding
                    const double gain = bounce1PlusNrcMeanLum / std::max(bounce1OnlyMeanLum, 1e-4);
                    invariantsOk = nStats.activeThisFrame && (gain >= 1.02 && gain <= 2.20);
                } else if (stageIndex == 4u) {
                    accum6BounceMeanLum = stats.meanLuminance;
                    // 1-bounce + NRC must track 6-bounce Accumulation ground truth closely
                    const double ratioToGt = bounce1PlusNrcMeanLum / std::max(accum6BounceMeanLum, 1e-4);
                    invariantsOk = !nStats.activeThisFrame && (ratioToGt >= 0.75 && ratioToGt <= 1.35);
                } else if (stageIndex == 5u) {
                    invariantsOk = nStats.activeThisFrame;
                } else if (stageIndex == 6u) {
                    // Pause-not-destroy: NRC stays configured with buffers retained, 0.00 ms inactive
                    configureCountBeforePause = nStats.configureCount;
                    invariantsOk = !nStats.activeThisFrame && nStats.configured && nStats.paused &&
                        (nStats.allocatedBufferBytes > 0u);
                } else if (stageIndex == 7u) {
                    // Resume back ON with zero extra Configure calls
                    invariantsOk = nStats.activeThisFrame && !nStats.paused &&
                        (nStats.configureCount == configureCountBeforePause);
                }

                const bool stageOk = saved && finite && nonBlack && invariantsOk;
                if (!stageOk) {
                    ++failedStages;
                    logError(std::format("NrcCheck FAIL stage='{}' meanLum={:.4f} b1Only={:.4f} b1Nrc={:.4f} "
                                         "gt6={:.4f} cacheView={:.4f} delta={:.4f} active={} cfg={} paused={} "
                                         "cfgCount={} trained={} nonBlack={}/{} invariantsOk={}",
                                         st.name, stats.meanLuminance, bounce1OnlyMeanLum, bounce1PlusNrcMeanLum,
                                         accum6BounceMeanLum, directCacheMeanLum, deltaViewMeanLum,
                                         nStats.activeThisFrame, nStats.configured, nStats.paused,
                                         nStats.configureCount, nStats.trainedFrames, stats.nonBlackPixels,
                                         stats.pixelCount, invariantsOk),
                             "Checks");
                } else {
                    logInfo(std::format("NrcCheck PASS stage='{}' meanLum={:.4f} nonBlack={}/{} active={} paused={} "
                                        "cfgCount={} trained={}",
                                        st.name, stats.meanLuminance, stats.nonBlackPixels, stats.pixelCount,
                                        nStats.activeThisFrame, nStats.paused, nStats.configureCount,
                                        nStats.trainedFrames),
                            "Checks");
                }

                ++stageIndex;
                if (stageIndex >= kStages.size()) {
                    finished = true;
                    ok = (failedStages == 0u);
                    logInfo(std::format("NrcCheck summary: {}/{} stages passed (b1Only={:.4f} b1+NRC={:.4f} "
                                        "gt6Bounce={:.4f} cacheView={:.4f} delta={:.4f})",
                                        kStages.size() - failedStages, kStages.size(), bounce1OnlyMeanLum,
                                        bounce1PlusNrcMeanLum, accum6BounceMeanLum, directCacheMeanLum,
                                        deltaViewMeanLum),
                            "Checks");
                } else {
                    applyStage(ctx, stageIndex);
                }
                return;
            }
            ++stageFrame;
        }

        [[nodiscard]] bool isFinished() const noexcept override { return finished; }
        [[nodiscard]] bool passed() const noexcept override { return ok; }

    private:
        void applyStage(EngineCheckContext& ctx, size_t idx)
        {
            const NrcStage& st = kStages[idx];
            ctx.renderer.directLightingSettings().mode = st.directMode;
            ctx.renderer.indirectLightingSettings().mode = st.indirectMode;
            ctx.renderer.indirectLightingSettings().maxBounces = st.maxBounces;
            ctx.renderer.nrcSettings().mode = st.cacheMode;
            ctx.renderer.denoiserSettings().mode = st.denoiser;
            ctx.renderer.denoiserSettings().dlssQuality = DlssQuality::Quality;
            ctx.renderer.denoiserSettings().forceResetHistory = true;
            ctx.renderer.debugView.select(st.view);
            ctx.renderer.debugView.param = st.debugParam;
            ctx.renderer.debugView.sanitize(ctx.renderer.availableDebugFeatures());
            stageFrame = 0u;
            capturePending = false;
        }

        size_t stageIndex = 0u;
        uint32_t stageFrame = 0u;
        bool capturePending = false;
        bool finished = false;
        bool ok = false;
        uint32_t failedStages = 0u;
        double bounce1OnlyMeanLum = 0.0;
        double directCacheMeanLum = 0.0;
        double deltaViewMeanLum = 0.0;
        double bounce1PlusNrcMeanLum = 0.0;
        double accum6BounceMeanLum = 0.0;
        uint32_t configureCountBeforePause = 0u;
    };

    const CheckRunnerRegistrar kNrcRegistrar{"nrc", []() -> std::unique_ptr<ICheckRunner>
                                             { return std::make_unique<NrcCheckRunner>(); }};
} // namespace
