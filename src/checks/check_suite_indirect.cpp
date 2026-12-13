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
    struct IndirectStage
    {
        const char* name;
        DirectLightingMode directMode;
        IndirectLightingMode indirectMode;
        uint32_t maxBounces;
        bool skyEnabled;
        DenoiserMode denoiser;
        DebugView view;
        uint32_t debugParam;
        uint32_t warmupFrames;
    };

    constexpr std::array<IndirectStage, 10> kStages = {{
        {"direct_only_dlss", DirectLightingMode::StreamingRis, IndirectLightingMode::Off, 1u, false,
         DenoiserMode::DlssRR, DebugView::Lit, 0u, 8u},
        {"bounce1_nosky_dlss", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt, 1u, false,
         DenoiserMode::DlssRR, DebugView::Lit, 0u, 8u},
        {"bounce1_sky_dlss", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt, 1u, true,
         DenoiserMode::DlssRR, DebugView::Lit, 0u, 8u},
        {"indirect_only_dlss", DirectLightingMode::Off, IndirectLightingMode::RawOneBouncePt, 1u, true,
         DenoiserMode::DlssRR, DebugView::Lit, 0u, 8u},
        {"debug_rt_indirect", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt, 1u, true,
         DenoiserMode::DlssRR, DebugView::RtIndirect, 0u, 3u},
        {"debug_spec_hitdist", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt, 1u, true,
         DenoiserMode::DlssRR, DebugView::RtIndirect, 3u, 3u},
        {"nrd_reblur_1bounce", DirectLightingMode::RestirDiTemporalSpatial, IndirectLightingMode::RawOneBouncePt, 1u,
         true, DenoiserMode::NrdReblur, DebugView::Lit, 0u, 8u},
        {"nrd_relax_1bounce", DirectLightingMode::RestirDiTemporalSpatial, IndirectLightingMode::RawOneBouncePt, 1u,
         true, DenoiserMode::NrdRelax, DebugView::Lit, 0u, 8u},
        {"accum_4bounce_gt", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt, 4u, true,
         DenoiserMode::OffAccumulation, DebugView::Lit, 0u, 24u},
        {"toggle_off_clean", DirectLightingMode::StreamingRis, IndirectLightingMode::Off, 1u, false,
         DenoiserMode::DlssRR, DebugView::Lit, 0u, 4u},
    }};

    // M4.1 automated indirect path-tracing check: verifies 1-bounce color bleeding vs direct-only, sky evaluation,
    // indirect-only mode (Direct=Off), DebugView::RtIndirect, DLSS-RR specHitDist, NRD ReBLUR/ReLAX demodulated
    // direct+indirect, multi-bounce Accumulation ground truth (4 bounces), and lazy 0 MB release on Off.
    class IndirectCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "indirect"; }

        void onInit(EngineCheckContext& ctx) override
        {
            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }
            // Inside Sponza courtyard: sunlit floor + deep shadowed colonnades so bounce-1 color bleeding stands out
            ctx.camera.lookAt(glm::vec3(-6.0f, 2.2f, 0.3f), glm::vec3(4.0f, 2.0f, -0.5f));
            ctx.renderer.postProcessSettings().autoExposure = false;
            ctx.renderer.postProcessSettings().manualEv = 0.0f;
            ctx.renderer.postProcessSettings().tonemap = TonemapOperator::AgX;
            ctx.renderer.nrcSettings().mode = RadianceCacheMode::Off;

            DirectLightingSettings& ds = ctx.renderer.directLightingSettings();
            ds.fallbackSun.autoWhenNoSceneLights = true;
            ds.fallbackSun.forceEnabled = false;
            ds.fallbackSun.elevationDeg = 76.0f;
            ds.fallbackSun.azimuthDeg = 75.0f;
            ds.fallbackSun.intensity = 10.0f;
            ds.fallbackSun.angularRadiusDeg = 0.5f;

            applyStage(ctx, 0u);
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t /*frameIndex*/) override
        {
            if (finished) {
                return;
            }
            const IndirectStage& st = kStages[stageIndex];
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
            const IndirectStage& st = kStages[stageIndex];
            if (capturePending) {
                capturePending = false;
                ctx.device.vkdevice.waitIdle();

                const CapturedImage img =
                    ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                const std::filesystem::path pngPath = ctx.outputDir / "indirect" / std::format("{}.png", st.name);
                const bool saved = CheckReadback::savePng(pngPath, img);
                const ImageStats& stats = img.stats;
                const IndirectLightingStats iStats = ctx.renderer.indirectLightingStats();

                const bool finite = (stats.nanCount == 0u && stats.infCount == 0u);
                const bool nonBlack = (stats.nonBlackPixels > stats.pixelCount / 10u);

                bool invariantsOk = true;
                if (st.indirectMode == IndirectLightingMode::Off) {
                    invariantsOk = !iStats.allocated && !iStats.nrdDemodAllocated &&
                        iStats.activeMode == IndirectLightingMode::Off;
                    if (stageIndex == 0u) {
                        directOnlyMeanLum = stats.meanLuminance;
                    }
                } else {
                    invariantsOk = iStats.allocated && (iStats.activeBounces == st.maxBounces);
                    if (stageIndex == 1u) {
                        // Pure bounce-1 color bleeding (sky OFF) must measurably brighten shadowed Sponza vs
                        // direct-only
                        bounce1NoSkyMeanLum = stats.meanLuminance;
                        bounce1NoSkyNonBlack = stats.nonBlackPixels;
                        invariantsOk = invariantsOk && (bounce1NoSkyMeanLum > directOnlyMeanLum * 1.10);
                    } else if (stageIndex == 2u) {
                        // Adding sky dome must further brighten courtyard & shadowed arches
                        bounce1SkyMeanLum = stats.meanLuminance;
                        invariantsOk = invariantsOk && (bounce1SkyMeanLum > bounce1NoSkyMeanLum * 1.01) &&
                            (stats.nonBlackPixels >= bounce1NoSkyNonBlack);
                    } else if (stageIndex == 8u) {
                        // 4-bounce Accumulation ground truth must match/exceed 1-bounce sky brightness
                        const double ratio = stats.meanLuminance / std::max(bounce1SkyMeanLum, 1e-4);
                        invariantsOk = invariantsOk && (ratio >= 0.85 && ratio <= 2.20);
                    }
                }

                const bool stageOk = saved && finite && nonBlack && invariantsOk;
                if (!stageOk) {
                    ++failedStages;
                    logError(std::format("IndirectCheck FAIL stage='{}' meanLum={:.4f} directOnly={:.4f} "
                                         "b1NoSky={:.4f} b1Sky={:.4f} nonBlack={}/{} alloc={} bounces={} "
                                         "invariantsOk={}",
                                         st.name, stats.meanLuminance, directOnlyMeanLum, bounce1NoSkyMeanLum,
                                         bounce1SkyMeanLum, stats.nonBlackPixels, stats.pixelCount, iStats.allocated,
                                         iStats.activeBounces, invariantsOk),
                             "Checks");
                } else {
                    logInfo(std::format("IndirectCheck PASS stage='{}' meanLum={:.4f} nonBlack={}/{} alloc={} "
                                        "bounces={}",
                                        st.name, stats.meanLuminance, stats.nonBlackPixels, stats.pixelCount,
                                        iStats.allocated, iStats.activeBounces),
                            "Checks");
                }

                ++stageIndex;
                if (stageIndex >= kStages.size()) {
                    finished = true;
                    ok = (failedStages == 0u);
                    logInfo(std::format("IndirectCheck summary: {}/{} stages passed (directOnly={:.4f} "
                                        "b1NoSky={:.4f} b1Sky={:.4f})",
                                        kStages.size() - failedStages, kStages.size(), directOnlyMeanLum,
                                        bounce1NoSkyMeanLum, bounce1SkyMeanLum),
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
            const IndirectStage& st = kStages[idx];
            ctx.renderer.directLightingSettings().mode = st.directMode;

            IndirectLightingSettings& ind = ctx.renderer.indirectLightingSettings();
            ind.mode = st.indirectMode;
            ind.maxBounces = st.maxBounces;
            ind.sky.enabled = st.skyEnabled;
            ind.sky.intensity = 0.85f;

            DenoiserSettings& dn = ctx.renderer.denoiserSettings();
            dn.mode = st.denoiser;
            dn.dlssQuality = DlssQuality::Quality;
            dn.autoApplyNrdRestirDefaults = true;
            dn.forceResetHistory = true;

            ctx.renderer.debugView.select(st.view);
            ctx.renderer.debugView.param = st.debugParam;
            ctx.renderer.debugView.sanitize(ctx.renderer.availableDebugFeatures());
            stageFrame = 0u;
        }

        size_t stageIndex = 0u;
        uint32_t stageFrame = 0u;
        uint32_t failedStages = 0u;
        double directOnlyMeanLum = 0.0;
        double bounce1NoSkyMeanLum = 0.0;
        double bounce1SkyMeanLum = 0.0;
        uint64_t bounce1NoSkyNonBlack = 0u;
        bool capturePending = false;
        bool finished = false;
        bool ok = false;
    };

    const CheckRunnerRegistrar kIndirectRegistrar{"indirect", []() -> std::unique_ptr<ICheckRunner>
                                                  { return std::make_unique<IndirectCheckRunner>(); }};
} // namespace
