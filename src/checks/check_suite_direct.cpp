#include "check_harness.hpp"

#include "static_headers/logger.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <memory>
#include <string_view>

namespace
{
    struct DirectCheckStage
    {
        const char* name = "";
        DirectLightingMode mode = DirectLightingMode::Off;
        DirectBiasCorrection bias = DirectBiasCorrection::Basic;
        DirectOutputMode outputMode = DirectOutputMode::Combined;
        bool confidence = false;
        DebugView view = DebugView::Lit;
        uint32_t warmupFrames = 2u;
    };

    constexpr std::array<DirectCheckStage, 8> kStages = {{
        {"off", DirectLightingMode::Off, DirectBiasCorrection::Basic, DirectOutputMode::Combined, false, DebugView::Lit,
         1u},
        {"reference", DirectLightingMode::Reference, DirectBiasCorrection::Basic, DirectOutputMode::Combined, false,
         DebugView::Lit, 2u},
        {"streaming_ris", DirectLightingMode::StreamingRis, DirectBiasCorrection::Basic, DirectOutputMode::Combined,
         false, DebugView::Lit, 2u},
        {"restir_temporal", DirectLightingMode::RestirDiTemporal, DirectBiasCorrection::Basic,
         DirectOutputMode::Combined, false, DebugView::Lit, 4u},
        {"restir_spatial", DirectLightingMode::RestirDiSpatial, DirectBiasCorrection::Basic, DirectOutputMode::Combined,
         false, DebugView::Lit, 2u},
        {"restir_temporal_spatial_nrd", DirectLightingMode::RestirDiTemporalSpatial, DirectBiasCorrection::Pairwise,
         DirectOutputMode::DemodulatedNrd, true, DebugView::Lit, 4u},
        {"rt_direct_raytraced", DirectLightingMode::RestirDiTemporalSpatial, DirectBiasCorrection::Raytraced,
         DirectOutputMode::Combined, false, DebugView::RtDirect, 3u},
        {"rt_ray_heatmap", DirectLightingMode::RestirDiTemporalSpatial, DirectBiasCorrection::Raytraced,
         DirectOutputMode::Combined, false, DebugView::RtRayHeatmap, 2u},
    }};

    // M3.2 automated direct-lighting check: exercises all RTXDI modes, bias modes, NRD demod/confidence outputs,
    // and RtDirect / RtRayHeatmap debug views on Sponza, verifying zero NaNs and Reference luminance parity.
    class DirectLightingCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "direct_lighting"; }

        void onInit(EngineCheckContext& ctx) override
        {
            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }
            // Frame Sponza courtyard from inside so sunlit arches, shadowed colonnades, and specular floors are visible
            ctx.camera.lookAt(glm::vec3(-6.0f, 2.2f, 0.3f), glm::vec3(4.0f, 2.0f, -0.5f));
            // Isolate raw RTXDI direct-lighting parity from indirect PT, temporal denoising, and auto-exposure drift
            ctx.renderer.indirectLightingSettings().mode = IndirectLightingMode::Off;
            ctx.renderer.denoiserSettings().mode = DenoiserMode::OffNoAA;
            ctx.renderer.denoiserSettings().autoApplyNrdRestirDefaults = false;
            ctx.renderer.postProcessSettings().autoExposure = false;
            ctx.renderer.postProcessSettings().manualEv = 0.0f;
            ctx.renderer.postProcessSettings().tonemap = TonemapOperator::Aces;

            DirectLightingSettings& s = ctx.renderer.directLightingSettings();
            s.fallbackSun.autoWhenNoSceneLights = true;
            s.fallbackSun.elevationDeg = 76.0f;
            s.fallbackSun.azimuthDeg = 75.0f;
            s.fallbackSun.intensity = 6.0f;
            s.fallbackSun.angularRadiusDeg = 0.0f; // sharp shadows for tight deterministic parity with Reference
            applyStage(ctx, 0u);
            logInfo(std::format("DirectLightingCheck initialized: stages={} out='{}'", kStages.size(),
                                ctx.outputDir.string()),
                    "Checks");
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t /*frameIndex*/) override
        {
            if (finished) {
                return;
            }
            const DirectCheckStage& st = kStages[stageIndex];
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
            const DirectCheckStage& st = kStages[stageIndex];
            if (capturePending) {
                capturePending = false;
                ctx.device.vkdevice.waitIdle();

                const CapturedImage img =
                    ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                const std::filesystem::path pngPath =
                    ctx.outputDir / "direct_lighting" / std::format("{}.png", st.name);
                const bool saved = CheckReadback::savePng(pngPath, img);
                const ImageStats& stats = img.stats;
                const bool finite = (stats.nanCount == 0u && stats.infCount == 0u);
                const bool nonBlack = (stats.nonBlackPixels > stats.pixelCount / 8u);

                bool stageOk = saved && finite && (st.mode == DirectLightingMode::Off || nonBlack);
                if (st.mode == DirectLightingMode::Off) {
                    stageOk = stageOk && !ctx.renderer.getDirectLighting().isActiveThisFrame();
                } else if (st.mode == DirectLightingMode::Reference) {
                    referenceMeanLum = stats.meanLuminance;
                } else if (st.view == DebugView::Lit && referenceMeanLum > 0.01) {
                    const double relDiff = std::abs(stats.meanLuminance - referenceMeanLum) / referenceMeanLum;
                    stageOk = stageOk && (relDiff <= 0.08);
                }

                if (!stageOk) {
                    ++failures;
                }

                const std::string line = std::format(
                    "DirectCheck [{:27}] nonBlack={}/{} meanLum={:.4f} (ref={:.4f}) nan={} inf={} active={} -> {}",
                    st.name, stats.nonBlackPixels, stats.pixelCount, stats.meanLuminance, referenceMeanLum,
                    stats.nanCount, stats.infCount, ctx.renderer.getDirectLighting().isActiveThisFrame(),
                    stageOk ? "PASS" : "FAIL");
                if (stageOk) {
                    logInfo(line, "Checks");
                } else {
                    logError(line, "Checks");
                }

                ++stageIndex;
                stageFrame = 0u;
                if (stageIndex >= kStages.size()) {
                    ok = (failures == 0u);
                    finished = true;
                    logInfo(std::format("DirectLightingCheck summary: {}/{} stages passed -> {}",
                                        kStages.size() - failures, kStages.size(), ok ? "PASS" : "FAIL"),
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
        void applyStage(EngineCheckContext& ctx, size_t idx) const
        {
            const DirectCheckStage& st = kStages[idx];
            // Isolate raw RTXDI direct-lighting parity from indirect PT, temporal denoising, and auto-exposure drift
            ctx.renderer.indirectLightingSettings().mode = IndirectLightingMode::Off;
            ctx.renderer.denoiserSettings().mode = DenoiserMode::OffNoAA;
            ctx.renderer.denoiserSettings().autoApplyNrdRestirDefaults = false;
            ctx.renderer.postProcessSettings().autoExposure = false;
            ctx.renderer.postProcessSettings().manualEv = 0.0f;
            ctx.renderer.postProcessSettings().tonemap = TonemapOperator::Aces;

            DirectLightingSettings& s = ctx.renderer.directLightingSettings();
            s.mode = st.mode;
            s.biasCorrection = st.bias;
            s.outputMode = st.outputMode;
            s.enableConfidenceOutputs = st.confidence;
            ctx.renderer.debugView.select(st.view);
        }

        size_t stageIndex = 0u;
        uint32_t stageFrame = 0u;
        uint32_t failures = 0u;
        double referenceMeanLum = 0.0;
        bool capturePending = false;
        bool finished = false;
        bool ok = false;
    };

    const CheckRunnerRegistrar kDirectLightingRegistrar{"direct_lighting", []() -> std::unique_ptr<ICheckRunner>
                                                        { return std::make_unique<DirectLightingCheckRunner>(); }};
} // namespace
