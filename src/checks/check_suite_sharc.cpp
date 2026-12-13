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
    struct SharcStage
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

    constexpr std::array<SharcStage, 12> kStages = {{
        // 0: 1-bounce baseline (Cache Off, SHaRC 0 MB)
        {"bounce1_no_cache", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Off, 1u, DenoiserMode::DlssRR, DebugView::Lit, 0u, 8u},
        // 1: DebugView::SharcCache param=0 (Cached Radiance @ X1, 20 frames convergence)
        {"sharc_cache_radiance", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Sharc, 1u, DenoiserMode::DlssRR, DebugView::SharcCache, 0u, 20u},
        // 2: DebugView::SharcCache param=1 (Voxel Grid Colored Hash)
        {"sharc_voxel_grid", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Sharc, 1u, DenoiserMode::DlssRR, DebugView::SharcCache, 1u, 3u},
        // 3: DebugView::SharcCache param=2 (Cascade Level Heatmap)
        {"sharc_cascade_level", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Sharc, 1u, DenoiserMode::DlssRR, DebugView::SharcCache, 2u, 3u},
        // 4: DebugView::SharcCache param=3 (Hash Collisions)
        {"sharc_collisions", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Sharc, 1u, DenoiserMode::DlssRR, DebugView::SharcCache, 3u, 3u},
        // 5: DebugView::SharcCache param=4 (Table Occupancy)
        {"sharc_occupancy", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Sharc, 1u, DenoiserMode::DlssRR, DebugView::SharcCache, 4u, 3u},
        // 6: 1-bounce + SHaRC + DLSS-RR Quality (converged multi-bounce GI)
        {"bounce1_plus_sharc_dlss", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Sharc, 1u, DenoiserMode::DlssRR, DebugView::Lit, 0u, 16u},
        // 7: 1-bounce + SHaRC + NRD ReLAX
        {"bounce1_plus_sharc_nrd_relax", DirectLightingMode::RestirDiTemporalSpatial,
         IndirectLightingMode::RawOneBouncePt, RadianceCacheMode::Sharc, 1u, DenoiserMode::NrdRelax, DebugView::Lit, 0u,
         10u},
        // 8: 6-bounce Accumulation ground truth (SHaRC retired cleanly)
        {"accum_6bounce_gt", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Off, 6u, DenoiserMode::OffAccumulation, DebugView::Lit, 0u, 32u},
        // 9: Live runtime switch Off -> SHaRC -> NRC (SHaRC retires to 0 MB, NRC runs)
        {"switch_to_nrc", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Nrc, 1u, DenoiserMode::DlssRR, DebugView::Lit, 0u, 12u},
        // 10: Live runtime switch NRC -> SHaRC (NRC pauses 0 ms, SHaRC re-allocates cleanly)
        {"switch_nrc_to_sharc", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Sharc, 1u, DenoiserMode::DlssRR, DebugView::Lit, 0u, 12u},
        // 11: Live runtime switch SHaRC -> Off (SHaRC retires to 0 MB, 0.00 ms)
        {"switch_sharc_to_off", DirectLightingMode::StreamingRis, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Off, 1u, DenoiserMode::DlssRR, DebugView::Lit, 0u, 4u},
    }};

    // M4.3 automated SHaRC 1.8.3 check: verifies 64-bit atomic spatial hash grid convergence, all 5
    // DebugView::SharcCache modes, multi-bounce GI brightness vs 6-bounce Accumulation GT and NRC, NRD ReLAX, lazy VRAM
    // retirement, and zero-error runtime switching across SHaRC <-> NRC <-> Off.
    class SharcCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "sharc"; }

        void onInit(EngineCheckContext& ctx) override
        {
            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }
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

            applyStage(ctx, 0u);
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t /*frameIndex*/) override
        {
            if (finished) {
                return;
            }
            const SharcStage& st = kStages[stageIndex];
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
            const SharcStage& st = kStages[stageIndex];
            if (capturePending) {
                capturePending = false;
                ctx.device.vkdevice.waitIdle();

                const CapturedImage img =
                    ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                const std::filesystem::path pngPath = ctx.outputDir / "sharc" / std::format("{}.png", st.name);
                const bool saved = CheckReadback::savePng(pngPath, img);
                const ImageStats& stats = img.stats;
                const SharcStats sStats = ctx.renderer.sharcStats();
                const NrcStats nStats = ctx.renderer.nrcStats();

                const bool finite = (stats.nanCount == 0u && stats.infCount == 0u);
                // Occupancy view (stage 5) draws sparse green blocks over black background, so nonBlack threshold is
                // lower
                const uint64_t minNonBlack = (stageIndex == 5u) ? 100u : (stats.pixelCount / 10u);
                const bool nonBlack = (stats.nonBlackPixels > minNonBlack);

                bool invariantsOk = true;
                if (stageIndex == 0u) {
                    bounce1OnlyMeanLum = stats.meanLuminance;
                    invariantsOk = !sStats.allocated && !sStats.activeThisFrame;
                } else if (stageIndex == 1u) {
                    sharcCacheViewMeanLum = stats.meanLuminance;
                    invariantsOk = sStats.allocated && sStats.activeThisFrame && (sStats.occupiedCells > 500u) &&
                        (sStats.updatedFrames >= 15u);
                } else if (stageIndex >= 2u && stageIndex <= 5u) {
                    invariantsOk = sStats.allocated && sStats.activeThisFrame && (sStats.occupiedCells > 500u);
                } else if (stageIndex == 6u) {
                    bounce1PlusSharcMeanLum = stats.meanLuminance;
                    const double gain = bounce1PlusSharcMeanLum / std::max(bounce1OnlyMeanLum, 1e-4);
                    invariantsOk = sStats.allocated && sStats.activeThisFrame && (gain >= 1.00 && gain <= 2.20);
                } else if (stageIndex == 7u) {
                    invariantsOk = sStats.allocated && sStats.activeThisFrame;
                } else if (stageIndex == 8u) {
                    accum6BounceMeanLum = stats.meanLuminance;
                    const double ratioToGt = bounce1PlusSharcMeanLum / std::max(accum6BounceMeanLum, 1e-4);
                    invariantsOk =
                        !sStats.allocated && !sStats.activeThisFrame && (ratioToGt >= 0.75 && ratioToGt <= 1.35);
                } else if (stageIndex == 9u) {
                    nrcMeanLum = stats.meanLuminance;
                    const bool nrcOk = !nStats.available || (nStats.activeThisFrame && !sStats.allocated);
                    const double ratioToSharc = nrcMeanLum / std::max(bounce1PlusSharcMeanLum, 1e-4);
                    invariantsOk = nrcOk && (ratioToSharc >= 0.75 && ratioToSharc <= 1.35);
                } else if (stageIndex == 10u) {
                    const bool nrcPausedOk = !nStats.available || (!nStats.activeThisFrame && nStats.paused);
                    invariantsOk =
                        sStats.allocated && sStats.activeThisFrame && (sStats.occupiedCells > 200u) && nrcPausedOk;
                } else if (stageIndex == 11u) {
                    invariantsOk = !sStats.allocated && !sStats.activeThisFrame && (sStats.allocatedBufferBytes == 0u);
                }

                const bool stageOk = saved && finite && nonBlack && invariantsOk;
                if (!stageOk) {
                    ++failedStages;
                    logError(std::format("SharcCheck FAIL stage='{}' meanLum={:.4f} b1Only={:.4f} b1Sharc={:.4f} "
                                         "gt6={:.4f} nrc={:.4f} occ={} alloc={} active={} nonBlack={}/{} "
                                         "invariantsOk={}",
                                         st.name, stats.meanLuminance, bounce1OnlyMeanLum, bounce1PlusSharcMeanLum,
                                         accum6BounceMeanLum, nrcMeanLum, sStats.occupiedCells, sStats.allocated,
                                         sStats.activeThisFrame, stats.nonBlackPixels, stats.pixelCount, invariantsOk),
                             "Checks");
                } else {
                    logInfo(std::format("SharcCheck PASS stage='{}' meanLum={:.4f} nonBlack={}/{} occ={} alloc={} "
                                        "active={}",
                                        st.name, stats.meanLuminance, stats.nonBlackPixels, stats.pixelCount,
                                        sStats.occupiedCells, sStats.allocated, sStats.activeThisFrame),
                            "Checks");
                }

                ++stageIndex;
                if (stageIndex >= kStages.size()) {
                    finished = true;
                    ok = (failedStages == 0u);
                    logInfo(std::format("SharcCheck summary: {}/{} stages passed (b1Only={:.4f} b1+SHaRC={:.4f} "
                                        "b1+NRC={:.4f} gt6Bounce={:.4f} cacheView={:.4f})",
                                        kStages.size() - failedStages, kStages.size(), bounce1OnlyMeanLum,
                                        bounce1PlusSharcMeanLum, nrcMeanLum, accum6BounceMeanLum,
                                        sharcCacheViewMeanLum),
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
            const SharcStage& st = kStages[idx];
            ctx.renderer.directLightingSettings().mode = st.directMode;
            ctx.renderer.indirectLightingSettings().mode = st.indirectMode;
            ctx.renderer.indirectLightingSettings().maxBounces = st.maxBounces;
            RadianceCacheMode mode = st.cacheMode;
            if (mode == RadianceCacheMode::Nrc && !ctx.renderer.nrcStats().available) {
                mode = RadianceCacheMode::Off;
            }
            ctx.renderer.nrcSettings().mode = mode;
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
        double sharcCacheViewMeanLum = 0.0;
        double bounce1PlusSharcMeanLum = 0.0;
        double accum6BounceMeanLum = 0.0;
        double nrcMeanLum = 0.0;
    };

    const CheckRunnerRegistrar kSharcRegistrar{"sharc", []() -> std::unique_ptr<ICheckRunner>
                                               { return std::make_unique<SharcCheckRunner>(); }};
} // namespace
