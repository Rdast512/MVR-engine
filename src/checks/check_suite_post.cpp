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
    struct PostStage
    {
        const char* name;
        DenoiserMode denoiser;
        TonemapOperator tonemap;
        bool agxPunchy;
        bool autoExposure;
        float manualEv;
        float sunIntensity;
        uint32_t warmupFrames;
    };

    constexpr std::array<PostStage, 7> kStages = {{
        {"auto_agx_bright", DenoiserMode::DlssRR, TonemapOperator::AgX, false, true, 0.0f, 30.0f, 8u},
        {"auto_agx_dim", DenoiserMode::DlssRR, TonemapOperator::AgX, false, true, 0.0f, 1.0f, 8u},
        {"auto_aces", DenoiserMode::DlssRR, TonemapOperator::Aces, false, true, 0.0f, 10.0f, 6u},
        {"auto_agx_punchy", DenoiserMode::DlssRR, TonemapOperator::AgX, true, true, 0.0f, 10.0f, 6u},
        {"auto_nrd_reblur_agx", DenoiserMode::NrdReblur, TonemapOperator::AgX, false, true, 0.0f, 10.0f, 8u},
        {"manual_ev_plus2", DenoiserMode::DlssRR, TonemapOperator::AgX, false, false, 2.0f, 10.0f, 5u},
        {"manual_ev_minus2", DenoiserMode::DlssRR, TonemapOperator::AgX, false, false, -2.0f, 10.0f, 5u},
    }};

    // M3.4 automated post-processing check: verifies compute 256-bin log2 auto exposure, temporal adaptation,
    // manual EV override, AgX / AgX Punchy / ACES tonemapping, and exposure-coupled NRD demodulation on Sponza.
    class PostProcessCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "post"; }

        void onInit(EngineCheckContext& ctx) override
        {
            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }
            ctx.camera.lookAt(glm::vec3(-6.0f, 2.2f, 0.3f), glm::vec3(4.0f, 2.0f, -0.5f));

            // Isolate sun-driven auto-exposure contrast from ambient sky floor
            ctx.renderer.indirectLightingSettings().mode = IndirectLightingMode::Off;

            DirectLightingSettings& ds = ctx.renderer.directLightingSettings();
            ds.mode = DirectLightingMode::StreamingRis;
            ds.fallbackSun.autoWhenNoSceneLights = true;
            ds.fallbackSun.forceEnabled = false;
            ds.fallbackSun.elevationDeg = 76.0f;
            ds.fallbackSun.azimuthDeg = 75.0f;
            ds.fallbackSun.angularRadiusDeg = 0.5f;

            applyStage(ctx, 0u);
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t /*frameIndex*/) override
        {
            if (finished) {
                return;
            }
            const PostStage& st = kStages[stageIndex];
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
            const PostStage& st = kStages[stageIndex];
            if (capturePending) {
                capturePending = false;
                ctx.device.vkdevice.waitIdle();

                const CapturedImage img =
                    ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                const std::filesystem::path pngPath = ctx.outputDir / "post" / std::format("{}.png", st.name);
                const bool saved = CheckReadback::savePng(pngPath, img);
                const ImageStats& stats = img.stats;
                const PostProcessStats pStats = ctx.renderer.postProcessStats();

                const bool finite = (stats.nanCount == 0u && stats.infCount == 0u);
                const bool nonBlack = (stats.nonBlackPixels > stats.pixelCount / 8u);
                const bool gpuReadbackOk = pStats.hasGpuReadback && std::isfinite(pStats.exposure) &&
                    pStats.exposure > 0.0f && pStats.validPixelCount > 0u;

                bool stageInvariantsOk = true;
                if (stageIndex == 0u) {
                    brightSunExposure = pStats.exposure;
                    brightSunMeanLum = stats.meanLuminance;
                    // 30x bright sun should drive auto-exposure down below 1.0x
                    stageInvariantsOk = (pStats.exposure < 0.8f);
                } else if (stageIndex == 1u) {
                    // 30x dimmer sun should drive auto-exposure dramatically up while keeping output brightness close
                    const double expRatio = pStats.exposure / std::max(brightSunExposure, 1e-4f);
                    const double lumRatio = stats.meanLuminance / std::max(brightSunMeanLum, 1e-4);
                    stageInvariantsOk = (expRatio > 5.0) && (lumRatio >= 0.65 && lumRatio <= 1.50);
                } else if (stageIndex == 5u) {
                    manualPlus2MeanLum = stats.meanLuminance;
                    const float expected = std::exp2(st.manualEv);
                    stageInvariantsOk = (std::abs(pStats.exposure - expected) / expected < 0.02f);
                } else if (stageIndex == 6u) {
                    const float expected = std::exp2(st.manualEv);
                    stageInvariantsOk = (std::abs(pStats.exposure - expected) / expected < 0.02f) &&
                        (manualPlus2MeanLum > stats.meanLuminance * 1.8);
                }

                const bool stageOk = saved && finite && nonBlack && gpuReadbackOk && stageInvariantsOk;
                if (!stageOk) {
                    ++failedStages;
                    logError(std::format("PostCheck FAIL stage='{}' (tonemap={} autoExp={} exp={:.4f} avgLum={:.4f} "
                                         "ev100={:.2f} validPx={} meanLum={:.4f} nonBlack={}/{} invOk={})",
                                         st.name, tonemapOperatorName(st.tonemap), st.autoExposure, pStats.exposure,
                                         pStats.avgLuminance, pStats.ev100, pStats.validPixelCount, stats.meanLuminance,
                                         stats.nonBlackPixels, stats.pixelCount, stageInvariantsOk),
                             "Checks");
                } else {
                    logInfo(std::format("PostCheck PASS stage='{}' (tonemap={} autoExp={} exp={:.4f} avgLum={:.4f} "
                                        "ev100={:.2f} validPx={} meanLum={:.4f} nonBlack={}/{})",
                                        st.name, tonemapOperatorName(st.tonemap), st.autoExposure, pStats.exposure,
                                        pStats.avgLuminance, pStats.ev100, pStats.validPixelCount, stats.meanLuminance,
                                        stats.nonBlackPixels, stats.pixelCount),
                            "Checks");
                }

                ++stageIndex;
                if (stageIndex >= kStages.size()) {
                    finished = true;
                    ok = (failedStages == 0u);
                    logInfo(std::format("PostCheck summary: {}/{} stages passed (brightExp={:.4f}x, +2EV lum={:.4f})",
                                        kStages.size() - failedStages, kStages.size(), brightSunExposure,
                                        manualPlus2MeanLum),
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
            const PostStage& st = kStages[idx];
            DenoiserSettings& dn = ctx.renderer.denoiserSettings();
            dn.mode = st.denoiser;
            dn.dlssQuality = DlssQuality::Quality;
            dn.forceResetHistory = true;

            ctx.renderer.directLightingSettings().fallbackSun.intensity = st.sunIntensity;

            PostProcessSettings& pp = ctx.renderer.postProcessSettings();
            pp.tonemap = st.tonemap;
            pp.agxPunchy = st.agxPunchy;
            pp.autoExposure = st.autoExposure;
            pp.manualEv = st.manualEv;
            pp.evBias = 0.0f;
            pp.forceResetAdaptation = true;

            ctx.renderer.debugView.select(DebugView::Lit);
            stageFrame = 0u;
        }

        size_t stageIndex = 0u;
        uint32_t stageFrame = 0u;
        uint32_t failedStages = 0u;
        float brightSunExposure = 1.0f;
        double brightSunMeanLum = 0.0;
        double manualPlus2MeanLum = 0.0;
        bool capturePending = false;
        bool finished = false;
        bool ok = false;
    };

    const CheckRunnerRegistrar kPostRegistrar{"post", []() -> std::unique_ptr<ICheckRunner>
                                              { return std::make_unique<PostProcessCheckRunner>(); }};
} // namespace
