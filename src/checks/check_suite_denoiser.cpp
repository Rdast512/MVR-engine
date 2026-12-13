#include "check_harness.hpp"
#include "check_readback.hpp"

#include "../static_headers/logger.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <memory>
#include <string_view>
#include <vector>

namespace
{
    struct DenoiserStage
    {
        const char* name;
        DenoiserMode denoiser;
        DlssQuality dlssQuality;
        DirectLightingMode directMode;
        bool enableConfidence;
        DebugView view;
        uint32_t warmupFrames;
        bool checkLuminanceParity;
    };

    constexpr std::array<DenoiserStage, 13> kStages = {{
        {"accum_reference", DenoiserMode::OffAccumulation, DlssQuality::Quality, DirectLightingMode::StreamingRis,
         false, DebugView::Lit, 12u, false},
        {"off_noaa", DenoiserMode::OffNoAA, DlssQuality::Quality, DirectLightingMode::StreamingRis, false,
         DebugView::Lit, 2u, true},
        {"dlss_rr_quality", DenoiserMode::DlssRR, DlssQuality::Quality, DirectLightingMode::StreamingRis, false,
         DebugView::Lit, 6u, true},
        {"dlss_rr_dlaa", DenoiserMode::DlssRR, DlssQuality::Dlaa, DirectLightingMode::StreamingRis, false,
         DebugView::Lit, 4u, true},
        {"nrd_reblur", DenoiserMode::NrdReblur, DlssQuality::Quality, DirectLightingMode::RestirDiTemporalSpatial,
         false, DebugView::Lit, 6u, true},
        {"nrd_relax_conf", DenoiserMode::NrdRelax, DlssQuality::Quality, DirectLightingMode::RestirDiTemporalSpatial,
         true, DebugView::Lit, 6u, true},
        {"nrd_reference", DenoiserMode::NrdReference, DlssQuality::Quality, DirectLightingMode::StreamingRis, false,
         DebugView::Lit, 6u, true},
        {"switch_back_dlss", DenoiserMode::DlssRR, DlssQuality::Quality, DirectLightingMode::StreamingRis, false,
         DebugView::Lit, 4u, true},
        {"dlss_input", DenoiserMode::DlssRR, DlssQuality::Quality, DirectLightingMode::StreamingRis, false,
         DebugView::DlssInput, 2u, false},
        {"dlss_motion", DenoiserMode::DlssRR, DlssQuality::Quality, DirectLightingMode::StreamingRis, false,
         DebugView::DlssMotionVectors, 2u, false},
        {"dlss_diffuse_albedo", DenoiserMode::DlssRR, DlssQuality::Quality, DirectLightingMode::StreamingRis, false,
         DebugView::DlssDiffuseAlbedo, 2u, false},
        {"dlss_specular_albedo", DenoiserMode::DlssRR, DlssQuality::Quality, DirectLightingMode::StreamingRis, false,
         DebugView::DlssSpecularAlbedo, 2u, false},
        {"dlss_normals_roughness", DenoiserMode::DlssRR, DlssQuality::Quality, DirectLightingMode::StreamingRis, false,
         DebugView::DlssNormalsRoughness, 2u, false},
    }};

    // M3.3 automated denoiser check: verifies runtime switching across DLSS-RR, NRD ReBLUR, NRD ReLAX (+confidence),
    // NRD Reference, Off-NoAA, Off-Accumulation, Halton jitter + resolution split, and all 5 DebugView::Dlss* views.
    class DenoiserCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "denoiser"; }

        void onInit(EngineCheckContext& ctx) override
        {
            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }
            // Frame Sponza courtyard from inside so sunlit arches, shadowed colonnades, and specular floors are visible
            ctx.camera.lookAt(glm::vec3(-6.0f, 2.2f, 0.3f), glm::vec3(4.0f, 2.0f, -0.5f));
            // Lock manual EV=0 for deterministic luminance parity across denoiser stages
            ctx.renderer.postProcessSettings().autoExposure = false;
            ctx.renderer.postProcessSettings().manualEv = 0.0f;
            ctx.renderer.postProcessSettings().tonemap = TonemapOperator::Aces;
            ctx.renderer.nrcSettings().mode = RadianceCacheMode::Off;

            DirectLightingSettings& ds = ctx.renderer.directLightingSettings();
            ds.fallbackSun.autoWhenNoSceneLights = true;
            ds.fallbackSun.forceEnabled = false;
            ds.fallbackSun.elevationDeg = 76.0f;
            ds.fallbackSun.azimuthDeg = 75.0f;
            ds.fallbackSun.intensity = 10.0f;
            ds.fallbackSun.angularRadiusDeg = 0.5f;
            ds.previewExposure = 1.0f;
            ds.demodExposure = 1.0f;

            applyStage(ctx, 0u);
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t /*frameIndex*/) override
        {
            if (finished) {
                return;
            }
            const DenoiserStage& st = kStages[stageIndex];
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
            const DenoiserStage& st = kStages[stageIndex];
            if (capturePending) {
                capturePending = false;
                ctx.device.vkdevice.waitIdle();

                const CapturedImage img =
                    ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                const std::filesystem::path pngPath = ctx.outputDir / "denoiser" / std::format("{}.png", st.name);
                const bool saved = CheckReadback::savePng(pngPath, img);
                const ImageStats& stats = img.stats;
                const DenoiserStatus dStatus = ctx.renderer.denoiserStatus();

                const bool finite = (stats.nanCount == 0u && stats.infCount == 0u);
                // Motion vectors are near-zero on static camera so non-black check is skipped for DlssMotionVectors
                const bool nonBlack =
                    (st.view == DebugView::DlssMotionVectors) || (stats.nonBlackPixels > stats.pixelCount / 8u);

                bool invariantsOk = true;
                if (st.denoiser == DenoiserMode::DlssRR && dStatus.dlssAvailable) {
                    const bool expectScaled = (st.dlssQuality != DlssQuality::Dlaa);
                    const bool resOk = expectScaled ? (dStatus.renderExtent.width < dStatus.displayExtent.width)
                                                    : (dStatus.renderExtent == dStatus.displayExtent);
                    invariantsOk = invariantsOk && resOk && dStatus.jitterActive && !dStatus.nrdAllocated;
                } else if (isNrdDenoiserMode(st.denoiser)) {
                    invariantsOk = invariantsOk && dStatus.nrdAllocated && !dStatus.jitterActive &&
                        (dStatus.renderExtent == dStatus.displayExtent);
                } else if (st.denoiser == DenoiserMode::OffAccumulation) {
                    invariantsOk = invariantsOk && !dStatus.nrdAllocated && !dStatus.jitterActive &&
                        (dStatus.accumulationSamples >= st.warmupFrames);
                } else {
                    invariantsOk = invariantsOk && !dStatus.nrdAllocated && !dStatus.jitterActive;
                }

                bool parityOk = true;
                if (stageIndex == 0u) {
                    accumReferenceMeanLum = stats.meanLuminance;
                } else if (st.checkLuminanceParity && accumReferenceMeanLum > 0.01) {
                    const double ratio = stats.meanLuminance / accumReferenceMeanLum;
                    parityOk = (ratio >= 0.70 && ratio <= 1.35);
                }

                const bool stageOk = saved && finite && nonBlack && invariantsOk && parityOk;
                if (!stageOk) {
                    ++failedStages;
                    logError(std::format("DenoiserCheck FAIL stage='{}' (mode={} render={}x{} display={}x{} jitter={} "
                                         "nrdAlloc={} accum={} meanLum={:.4f} refLum={:.4f} nonBlack={}/{} "
                                         "invariantsOk={} parityOk={})",
                                         st.name, denoiserModeName(dStatus.activeMode), dStatus.renderExtent.width,
                                         dStatus.renderExtent.height, dStatus.displayExtent.width,
                                         dStatus.displayExtent.height, dStatus.jitterActive, dStatus.nrdAllocated,
                                         dStatus.accumulationSamples, stats.meanLuminance, accumReferenceMeanLum,
                                         stats.nonBlackPixels, stats.pixelCount, invariantsOk, parityOk),
                             "Checks");
                } else {
                    logInfo(std::format("DenoiserCheck PASS stage='{}' (mode={} render={}x{} display={}x{} jitter={} "
                                        "nrdAlloc={} accum={} meanLum={:.4f} nonBlack={}/{})",
                                        st.name, denoiserModeName(dStatus.activeMode), dStatus.renderExtent.width,
                                        dStatus.renderExtent.height, dStatus.displayExtent.width,
                                        dStatus.displayExtent.height, dStatus.jitterActive, dStatus.nrdAllocated,
                                        dStatus.accumulationSamples, stats.meanLuminance, stats.nonBlackPixels,
                                        stats.pixelCount),
                            "Checks");
                }

                ++stageIndex;
                if (stageIndex >= kStages.size()) {
                    finished = true;
                    ok = (failedStages == 0u);
                    logInfo(std::format("DenoiserCheck summary: {}/{} stages passed (accumRefMeanLum={:.4f})",
                                        kStages.size() - failedStages, kStages.size(), accumReferenceMeanLum),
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
            const DenoiserStage& st = kStages[idx];
            DenoiserSettings& dn = ctx.renderer.denoiserSettings();
            dn.mode = st.denoiser;
            dn.dlssQuality = st.dlssQuality;
            dn.autoApplyNrdRestirDefaults = true;
            dn.forceResetHistory = true;

            ctx.renderer.nrdSettings().enableGradientConfidence = st.enableConfidence;
            ctx.renderer.directLightingSettings().mode = st.directMode;

            const uint32_t features = ctx.renderer.availableDebugFeatures();
            if (!isDebugViewAvailable(st.view, features)) {
                logError(
                    std::format("DenoiserCheck stage '{}' view '{}' unavailable", st.name, debugViewSpec(st.view).name),
                    "Checks");
                ++failedStages;
            }
            ctx.renderer.debugView.select(st.view);
            stageFrame = 0u;
        }

        size_t stageIndex = 0u;
        uint32_t stageFrame = 0u;
        uint32_t failedStages = 0u;
        double accumReferenceMeanLum = 0.0;
        bool capturePending = false;
        bool finished = false;
        bool ok = false;
    };

    const CheckRunnerRegistrar kDenoiserRegistrar{"denoiser", []() -> std::unique_ptr<ICheckRunner>
                                                  { return std::make_unique<DenoiserCheckRunner>(); }};

    struct MotionStage
    {
        const char* name;
        DenoiserMode initialDenoiser;
        DenoiserMode denoiser;
        DirectLightingMode initialDirectMode;
        DirectLightingMode directMode;
        DirectBiasCorrection biasCorrection;
        IndirectLightingMode indirectMode;
        RadianceCacheMode cacheMode;
        bool enableConfidence;
        bool fastCuts;
        uint32_t totalFrames;
    };

    constexpr std::array<MotionStage, 10> kMotionStages = {{
        {"ts_relax_conf", DenoiserMode::NrdRelax, DenoiserMode::NrdRelax, DirectLightingMode::RestirDiTemporalSpatial,
         DirectLightingMode::RestirDiTemporalSpatial, DirectBiasCorrection::Pairwise, IndirectLightingMode::Off,
         RadianceCacheMode::Off, true, false, 20u},
        {"ts_to_spatial_relax_conf", DenoiserMode::NrdRelax, DenoiserMode::NrdRelax,
         DirectLightingMode::RestirDiTemporalSpatial, DirectLightingMode::RestirDiSpatial,
         DirectBiasCorrection::Pairwise, IndirectLightingMode::Off, RadianceCacheMode::Off, true, false, 24u},
        {"spatial_relax_raytraced", DenoiserMode::NrdRelax, DenoiserMode::NrdRelax, DirectLightingMode::RestirDiSpatial,
         DirectLightingMode::RestirDiSpatial, DirectBiasCorrection::Raytraced, IndirectLightingMode::Off,
         RadianceCacheMode::Off, true, false, 20u},
        {"spatial_relax_fast_cuts", DenoiserMode::NrdRelax, DenoiserMode::NrdRelax, DirectLightingMode::RestirDiSpatial,
         DirectLightingMode::RestirDiSpatial, DirectBiasCorrection::Pairwise, IndirectLightingMode::Off,
         RadianceCacheMode::Off, true, true, 24u},
        {"spatial_relax_noconf", DenoiserMode::NrdRelax, DenoiserMode::NrdRelax, DirectLightingMode::RestirDiSpatial,
         DirectLightingMode::RestirDiSpatial, DirectBiasCorrection::Pairwise, IndirectLightingMode::Off,
         RadianceCacheMode::Off, false, false, 20u},
        {"spatial_reblur", DenoiserMode::NrdReblur, DenoiserMode::NrdReblur, DirectLightingMode::RestirDiSpatial,
         DirectLightingMode::RestirDiSpatial, DirectBiasCorrection::Pairwise, IndirectLightingMode::Off,
         RadianceCacheMode::Off, false, false, 20u},
        {"dlss_to_relax_nrc_raw", DenoiserMode::DlssRR, DenoiserMode::NrdRelax, DirectLightingMode::StreamingRis,
         DirectLightingMode::StreamingRis, DirectBiasCorrection::Basic, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Nrc, true, false, 24u},
        {"dlss_to_relax_nrc_restirgi", DenoiserMode::DlssRR, DenoiserMode::NrdRelax,
         DirectLightingMode::RestirDiTemporalSpatial, DirectLightingMode::RestirDiTemporalSpatial,
         DirectBiasCorrection::Pairwise, IndirectLightingMode::RestirGi, RadianceCacheMode::Nrc, true, false, 24u},
        {"dlss_to_reblur_nrc_restirgi", DenoiserMode::DlssRR, DenoiserMode::NrdReblur,
         DirectLightingMode::RestirDiTemporalSpatial, DirectLightingMode::RestirDiTemporalSpatial,
         DirectBiasCorrection::Pairwise, IndirectLightingMode::RestirGi, RadianceCacheMode::Nrc, false, false, 24u},
        {"dlss_to_ref_nrc_raw", DenoiserMode::DlssRR, DenoiserMode::NrdReference, DirectLightingMode::StreamingRis,
         DirectLightingMode::StreamingRis, DirectBiasCorrection::Basic, IndirectLightingMode::RawOneBouncePt,
         RadianceCacheMode::Nrc, false, false, 24u},
    }};

    class DenoiserMotionCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "denoiser_motion"; }

        void onInit(EngineCheckContext& ctx) override
        {
            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }
            ctx.renderer.postProcessSettings().autoExposure = true;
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
            const MotionStage& st = kMotionStages[stageIndex];
            // Exercise mid-motion runtime switch (e.g. DLSS-RR -> NRD or Temporal+Spatial -> Spatial)
            if (stageFrame == 3u && st.initialDenoiser != st.denoiser) {
                ctx.renderer.denoiserSettings().mode = st.denoiser;
            }
            if (stageFrame == 6u && st.initialDirectMode != st.directMode) {
                ctx.renderer.directLightingSettings().mode = st.directMode;
            }
            // Smooth camera translation + yaw/pitch motion every frame after frame 0 (plus periodic fast cuts)
            if (stageFrame > 0u) {
                if (st.fastCuts && (stageFrame % 5u == 0u)) {
                    ctx.camera.rotate(350.0f, 0.0f);
                } else {
                    ctx.camera.moveForward(0.08f);
                    ctx.camera.moveRight(0.04f);
                    ctx.camera.rotate(8.0f, 1.5f);
                }
            }

            if ((stageFrame == 4u || stageFrame == st.totalFrames - 1u) && ctx.readback != nullptr) {
                const vk::Buffer dst =
                    ctx.readback->prepareBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                ctx.renderer.requestSwapchainCopy(dst);
                capturePending = true;
                captureIsEnd = (stageFrame == st.totalFrames - 1u);
            }
            frameStart = std::chrono::steady_clock::now();
        }

        void onAfterFrame(EngineCheckContext& ctx, uint64_t /*frameIndex*/) override
        {
            if (finished) {
                return;
            }
            const auto elapsedMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frameStart).count();
            const MotionStage& st = kMotionStages[stageIndex];
            if (stageFrame > 1u) {
                maxFrameMs = std::max(maxFrameMs, elapsedMs);
                sumFrameMs += elapsedMs;
                ++timedFrames;
            }
            if (elapsedMs > 80.0) {
                logWarn(std::format("MotionCheck slow frame stage='{}' f={} elapsed={:.2f}ms", st.name, stageFrame,
                                    elapsedMs),
                        "Checks");
            }

            if (capturePending) {
                capturePending = false;
                ctx.device.vkdevice.waitIdle();

                const CapturedImage img =
                    ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                const std::string tag = captureIsEnd ? "end" : "start";
                const std::filesystem::path pngPath =
                    ctx.outputDir / "denoiser_motion" / std::format("{}_{}.png", st.name, tag);
                (void)CheckReadback::savePng(pngPath, img);

                if (!captureIsEnd) {
                    startRgba = img.rgba8;
                    startMeanLum = img.stats.meanLuminance;
                } else {
                    double absDiffSum = 0.0;
                    const size_t count = std::min(startRgba.size(), img.rgba8.size());
                    for (size_t i = 0; i + 3 < count; i += 4) {
                        absDiffSum += std::abs(static_cast<int>(img.rgba8[i]) - static_cast<int>(startRgba[i]));
                        absDiffSum += std::abs(static_cast<int>(img.rgba8[i + 1]) - static_cast<int>(startRgba[i + 1]));
                        absDiffSum += std::abs(static_cast<int>(img.rgba8[i + 2]) - static_cast<int>(startRgba[i + 2]));
                    }
                    const double meanAbsDiff =
                        (count >= 4) ? (absDiffSum / (static_cast<double>(count / 4) * 3.0)) : 0.0;
                    const double avgMs = (timedFrames > 0u) ? (sumFrameMs / static_cast<double>(timedFrames)) : 0.0;
                    const bool finite = (img.stats.nanCount == 0u && img.stats.infCount == 0u);
                    // Fast camera cuts can land facing a shadowed wall, so only require non-black on smooth motion
                    // stages
                    const bool nonBlack = st.fastCuts ? (img.stats.nonBlackPixels > 0u)
                                                      : (img.stats.nonBlackPixels > img.stats.pixelCount / 8u);
                    const bool moved = (meanAbsDiff > 2.0);
                    const bool stageOk = finite && nonBlack && moved;
                    if (!stageOk) {
                        ++failedStages;
                    }
                    logInfo(std::format("MotionCheck {} stage='{}' avg={:.2f}ms max={:.2f}ms meanAbsDiff={:.2f} "
                                        "startLum={:.4f} endLum={:.4f} nonBlack={}/{}",
                                        stageOk ? "PASS" : "FAIL", st.name, avgMs, maxFrameMs, meanAbsDiff,
                                        startMeanLum, img.stats.meanLuminance, img.stats.nonBlackPixels,
                                        img.stats.pixelCount),
                            "Checks");

                    ++stageIndex;
                    if (stageIndex >= kMotionStages.size()) {
                        finished = true;
                        ok = (failedStages == 0u);
                    } else {
                        applyStage(ctx, stageIndex);
                    }
                    return;
                }
            }
            ++stageFrame;
        }

        [[nodiscard]] bool isFinished() const noexcept override { return finished; }
        [[nodiscard]] bool passed() const noexcept override { return ok; }

    private:
        void applyStage(EngineCheckContext& ctx, size_t idx)
        {
            const MotionStage& st = kMotionStages[idx];
            // Re-frame sunlit courtyard at each stage start so brightness/nonBlack assertions are comparable
            ctx.camera.lookAt(glm::vec3(-6.0f, 2.2f, 0.3f), glm::vec3(4.0f, 2.0f, -0.5f));
            DenoiserSettings& dn = ctx.renderer.denoiserSettings();
            dn.mode = st.initialDenoiser;
            dn.autoApplyNrdRestirDefaults = true;
            dn.forceResetHistory = true;
            ctx.renderer.nrdSettings().enableGradientConfidence = st.enableConfidence;
            ctx.renderer.directLightingSettings().mode = st.initialDirectMode;
            ctx.renderer.directLightingSettings().biasCorrection = st.biasCorrection;
            ctx.renderer.indirectLightingSettings().mode = st.indirectMode;
            ctx.renderer.indirectLightingSettings().maxBounces = 1u;
            ctx.renderer.nrcSettings().mode = st.cacheMode;
            ctx.renderer.debugView.select(DebugView::Lit);

            stageFrame = 0u;
            maxFrameMs = 0.0;
            sumFrameMs = 0.0;
            timedFrames = 0u;
            startRgba.clear();
        }

        size_t stageIndex = 0u;
        uint32_t stageFrame = 0u;
        uint32_t failedStages = 0u;
        std::chrono::steady_clock::time_point frameStart{};
        double maxFrameMs = 0.0;
        double sumFrameMs = 0.0;
        uint32_t timedFrames = 0u;
        std::vector<uint8_t> startRgba;
        double startMeanLum = 0.0;
        bool capturePending = false;
        bool captureIsEnd = false;
        bool finished = false;
        bool ok = false;
    };

    const CheckRunnerRegistrar kDenoiserMotionRegistrar{"denoiser_motion", []() -> std::unique_ptr<ICheckRunner>
                                                        { return std::make_unique<DenoiserMotionCheckRunner>(); }};
} // namespace
