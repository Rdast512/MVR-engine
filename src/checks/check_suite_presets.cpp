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
    enum class StageKind : uint8_t
    {
        GtAccum = 0,
        Preset,
        CombineDirectOnly,
        CombineDirectPrimaryNrc,
        CombineIndirectOnly,
        CombineEmissiveSkyOnly,
    };

    struct PresetCheckStage
    {
        const char* name = "";
        StageKind kind = StageKind::Preset;
        LightingPreset preset = LightingPreset::OurDefault;
        RadianceCacheMode cacheMode = RadianceCacheMode::Off;
        uint32_t warmupFrames = 8u;
    };

    constexpr std::array<PresetCheckStage, 14> kStages = {{
        {"accum_6bounce_gt", StageKind::GtAccum, LightingPreset::Custom, RadianceCacheMode::Off, 32u},
        {"our_default_nrc", StageKind::Preset, LightingPreset::OurDefault, RadianceCacheMode::Nrc, 14u},
        {"our_default_sharc", StageKind::Preset, LightingPreset::OurDefault, RadianceCacheMode::Sharc, 10u},
        {"our_default_off", StageKind::Preset, LightingPreset::OurDefault, RadianceCacheMode::Off, 6u},
        {"rtxdi_digi_nrc", StageKind::Preset, LightingPreset::RtxdiDiGi, RadianceCacheMode::Nrc, 14u},
        {"rtxdi_digi_sharc", StageKind::Preset, LightingPreset::RtxdiDiGi, RadianceCacheMode::Sharc, 10u},
        {"rtxdi_digi_off", StageKind::Preset, LightingPreset::RtxdiDiGi, RadianceCacheMode::Off, 8u},
        {"solis_like_nrc", StageKind::Preset, LightingPreset::SolisLike, RadianceCacheMode::Nrc, 14u},
        {"solis_like_sharc", StageKind::Preset, LightingPreset::SolisLike, RadianceCacheMode::Sharc, 10u},
        {"solis_like_off", StageKind::Preset, LightingPreset::SolisLike, RadianceCacheMode::Off, 8u},
        {"combine_direct_only", StageKind::CombineDirectOnly, LightingPreset::Custom, RadianceCacheMode::Off, 4u},
        {"combine_direct_primary_nrc", StageKind::CombineDirectPrimaryNrc, LightingPreset::Custom,
         RadianceCacheMode::Nrc, 10u},
        {"combine_indirect_only_restirgi", StageKind::CombineIndirectOnly, LightingPreset::Custom,
         RadianceCacheMode::Sharc, 10u},
        {"combine_emissive_sky_only", StageKind::CombineEmissiveSkyOnly, LightingPreset::Custom, RadianceCacheMode::Off,
         3u},
    }};

    // M4.4 automated check: verifies all 3 lighting presets (Our Default, RTXDI DI+GI, Solis-Like) x all 3 cache
    // modes (NRC, SHaRC, Off), ReSTIR GI lazy allocation + 0 MiB retirement, Material AO primary-cache combine, and
    // zero-sampling disabled stage combinations.
    class PresetsCheckRunner final : public ICheckRunner
    {
    public:
        [[nodiscard]] std::string_view name() const noexcept override { return "presets"; }

        void onInit(EngineCheckContext& ctx) override
        {
            if (ctx.setUiOpen) {
                ctx.setUiOpen(false);
            }
            // Frame Sponza shadowed colonnade + sunlit atrium so multi-bounce GI, ReSTIR GI, and NRD ReLAX are clear
            ctx.camera.lookAt(glm::vec3(-6.0f, 2.2f, 0.3f), glm::vec3(4.0f, 2.0f, -0.5f));

            ctx.renderer.postProcessSettings().autoExposure = false;
            ctx.renderer.postProcessSettings().manualEv = 0.0f;
            ctx.renderer.postProcessSettings().tonemap = TonemapOperator::Aces;

            DirectLightingSettings& ds = ctx.renderer.directLightingSettings();
            ds.fallbackSun.autoWhenNoSceneLights = true;
            ds.fallbackSun.elevationDeg = 76.0f;
            ds.fallbackSun.azimuthDeg = 75.0f;
            ds.fallbackSun.intensity = 6.0f;
            ds.fallbackSun.angularRadiusDeg = 0.27f;

            IndirectLightingSettings& ind = ctx.renderer.indirectLightingSettings();
            ind.sky.enabled = true;
            ind.sky.intensity = 0.85f;
            ind.enableFireflyClamp = true;
            ind.maxBounceRadiance = 20.0f;

            ctx.renderer.nrcSettings().trainCache = true;
            ctx.renderer.nrcSettings().trainingIterations = 4u;
            ctx.renderer.sharcSettings().updateCache = true;

            applyStage(ctx, 0u);
            logInfo(std::format("PresetsCheck initialized: stages={} nrcAvail={} sharcReady={} out='{}'",
                                kStages.size(), ctx.renderer.getNrc().isAvailable(), ctx.renderer.getSharc().isReady(),
                                ctx.outputDir.string()),
                    "Checks");
        }

        void onBeforeFrame(EngineCheckContext& ctx, uint64_t /*frameIndex*/) override
        {
            if (finished) {
                return;
            }
            const PresetCheckStage& st = kStages[stageIndex];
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

            const PresetCheckStage& st = kStages[stageIndex];
            if (capturePending) {
                capturePending = false;
                ctx.device.vkdevice.waitIdle();
                const CapturedImage img =
                    ctx.readback->readPreparedBuffer(ctx.swapChain.swapChainExtent, ctx.swapChain.swapChainImageFormat);
                const std::filesystem::path pngPath = ctx.outputDir / "presets" / std::format("{}.png", st.name);
                const bool saved = CheckReadback::savePng(pngPath, img);
                const ImageStats& stats = img.stats;
                const bool finite = (stats.nanCount == 0u && stats.infCount == 0u);
                const bool nonBlack = (stats.nonBlackPixels > stats.pixelCount / 8u);

                const bool directActive = ctx.renderer.getDirectLighting().isActiveThisFrame();
                const bool indirectActive = ctx.renderer.getIndirectPathTracer().isActiveThisFrame();
                const RestirGiStats giStats = ctx.renderer.restirGiStats();
                const NrcStats nrcStats = ctx.renderer.nrcStats();
                const SharcStats sharcStats = ctx.renderer.sharcStats();
                const DenoiserStatus dStatus = ctx.renderer.denoiserStatus();
                const LightingPreset detectedPreset = ctx.renderer.activeLightingPreset();

                bool stageOk = saved && finite;
                if (st.kind != StageKind::CombineEmissiveSkyOnly) {
                    stageOk = stageOk && nonBlack;
                }

                // Cache assertions
                if (st.cacheMode == RadianceCacheMode::Nrc && ctx.renderer.getNrc().isAvailable()) {
                    stageOk = stageOk && nrcStats.activeThisFrame && !sharcStats.activeThisFrame;
                } else if (st.cacheMode == RadianceCacheMode::Sharc && ctx.renderer.getSharc().isReady()) {
                    stageOk = stageOk && sharcStats.activeThisFrame && !nrcStats.activeThisFrame;
                } else {
                    stageOk = stageOk && !nrcStats.activeThisFrame && !sharcStats.activeThisFrame;
                }

                // Mode-specific assertions
                if (st.kind == StageKind::GtAccum) {
                    gtMeanLum = stats.meanLuminance;
                    stageOk = stageOk && !giStats.allocated && directActive && indirectActive;
                } else if (st.kind == StageKind::Preset) {
                    stageOk = stageOk && (detectedPreset == st.preset) && directActive && indirectActive;
                    if (st.preset == LightingPreset::RtxdiDiGi) {
                        stageOk =
                            stageOk && giStats.activeThisFrame && giStats.allocated && (giStats.reservoirBytes > 0u);
                    } else {
                        // Verify ReSTIR GI is lazily unallocated (0 MiB) when not active
                        stageOk =
                            stageOk && !giStats.activeThisFrame && !giStats.allocated && (giStats.reservoirBytes == 0u);
                    }
                    if (st.preset == LightingPreset::SolisLike) {
                        stageOk = stageOk && (dStatus.activeMode == DenoiserMode::NrdRelax);
                    }
                    // Luminance parity vs 6-bounce GT (verifies no darkening / energy blowup across all presets)
                    if (gtMeanLum > 0.01 && st.cacheMode != RadianceCacheMode::Off) {
                        const double ratio = stats.meanLuminance / gtMeanLum;
                        stageOk = stageOk && (ratio >= 0.70 && ratio <= 1.35);
                    }
                } else if (st.kind == StageKind::CombineDirectOnly) {
                    directOnlyLum = stats.meanLuminance;
                    stageOk = stageOk && directActive && !indirectActive && !giStats.allocated;
                } else if (st.kind == StageKind::CombineDirectPrimaryNrc) {
                    stageOk = stageOk && directActive && !indirectActive && !giStats.allocated;
                    if (ctx.renderer.getNrc().isAvailable()) {
                        stageOk = stageOk && ctx.renderer.getNrc().isPrimaryCacheModeThisFrame() &&
                            (stats.meanLuminance >= directOnlyLum * 0.98);
                    }
                } else if (st.kind == StageKind::CombineIndirectOnly) {
                    stageOk =
                        stageOk && !directActive && indirectActive && giStats.activeThisFrame && giStats.allocated;
                } else if (st.kind == StageKind::CombineEmissiveSkyOnly) {
                    stageOk = stageOk && !directActive && !indirectActive && !giStats.allocated &&
                        (giStats.reservoirBytes == 0u);
                }

                if (!stageOk) {
                    ++failures;
                }

                const std::string line = std::format(
                    "PresetsCheck [{:30}] meanLum={:.4f} (gt={:.4f}) nonBlack={}/{} giAlloc={}({:.1f}M) "
                    "nrc={} sharc={} den={} -> {}",
                    st.name, stats.meanLuminance, gtMeanLum, stats.nonBlackPixels, stats.pixelCount,
                    giStats.allocated ? 1 : 0, static_cast<double>(giStats.reservoirBytes) / (1024.0 * 1024.0),
                    nrcStats.activeThisFrame ? 1 : 0, sharcStats.activeThisFrame ? 1 : 0,
                    denoiserModeName(dStatus.activeMode), stageOk ? "PASS" : "FAIL");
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
                    logInfo(
                        std::format("PresetsCheck summary: {}/{} stages passed (gt={:.4f}, directOnly={:.4f}) -> {}",
                                    kStages.size() - failures, kStages.size(), gtMeanLum, directOnlyLum,
                                    ok ? "PASS" : "FAIL"),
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
            const PresetCheckStage& st = kStages[idx];
            ctx.renderer.debugView.select(DebugView::Lit);

            RadianceCacheMode effectiveCache = st.cacheMode;
            if (effectiveCache == RadianceCacheMode::Nrc && !ctx.renderer.getNrc().isAvailable()) {
                effectiveCache = RadianceCacheMode::Off;
            }
            if (effectiveCache == RadianceCacheMode::Sharc && !ctx.renderer.getSharc().isReady()) {
                effectiveCache = RadianceCacheMode::Off;
            }
            ctx.renderer.nrcSettings().mode = effectiveCache;
            ctx.renderer.nrcSettings().primaryCacheWhenIndirectOff = false;

            if (st.kind == StageKind::GtAccum) {
                ctx.renderer.directLightingSettings().mode = DirectLightingMode::StreamingRis;
                ctx.renderer.indirectLightingSettings().mode = IndirectLightingMode::RawOneBouncePt;
                ctx.renderer.indirectLightingSettings().maxBounces = 6u;
                ctx.renderer.denoiserSettings().mode = DenoiserMode::OffAccumulation;
                ctx.renderer.denoiserSettings().forceResetHistory = true;
            } else if (st.kind == StageKind::Preset) {
                ctx.renderer.applyLightingPreset(st.preset);
                // Re-apply requested cache mode explicitly (applyLightingPreset also preserves it)
                ctx.renderer.nrcSettings().mode = effectiveCache;
            } else if (st.kind == StageKind::CombineDirectOnly) {
                ctx.renderer.directLightingSettings().mode = DirectLightingMode::StreamingRis;
                ctx.renderer.indirectLightingSettings().mode = IndirectLightingMode::Off;
                ctx.renderer.denoiserSettings().mode = DenoiserMode::OffNoAA;
                ctx.renderer.denoiserSettings().forceResetHistory = true;
            } else if (st.kind == StageKind::CombineDirectPrimaryNrc) {
                ctx.renderer.directLightingSettings().mode = DirectLightingMode::StreamingRis;
                ctx.renderer.indirectLightingSettings().mode = IndirectLightingMode::Off;
                ctx.renderer.nrcSettings().mode = effectiveCache;
                ctx.renderer.nrcSettings().primaryCacheWhenIndirectOff = true;
                ctx.renderer.denoiserSettings().mode = DenoiserMode::OffNoAA;
                ctx.renderer.denoiserSettings().forceResetHistory = true;
            } else if (st.kind == StageKind::CombineIndirectOnly) {
                ctx.renderer.directLightingSettings().mode = DirectLightingMode::Off;
                ctx.renderer.indirectLightingSettings().mode = IndirectLightingMode::RestirGi;
                ctx.renderer.indirectLightingSettings().maxBounces = 1u;
                ctx.renderer.nrcSettings().mode = effectiveCache;
                ctx.renderer.denoiserSettings().mode = DenoiserMode::DlssRR;
                ctx.renderer.denoiserSettings().dlssQuality = DlssQuality::Quality;
                ctx.renderer.denoiserSettings().forceResetHistory = true;
            } else if (st.kind == StageKind::CombineEmissiveSkyOnly) {
                ctx.renderer.directLightingSettings().mode = DirectLightingMode::Off;
                ctx.renderer.indirectLightingSettings().mode = IndirectLightingMode::Off;
                ctx.renderer.nrcSettings().mode = RadianceCacheMode::Off;
                ctx.renderer.denoiserSettings().mode = DenoiserMode::OffNoAA;
                ctx.renderer.denoiserSettings().forceResetHistory = true;
            }
        }

        size_t stageIndex = 0u;
        uint32_t stageFrame = 0u;
        uint32_t failures = 0u;
        double gtMeanLum = 0.0;
        double directOnlyLum = 0.0;
        bool capturePending = false;
        bool finished = false;
        bool ok = false;
    };

    const CheckRunnerRegistrar kPresetsRegistrar("presets", []() -> std::unique_ptr<ICheckRunner>
                                                 { return std::make_unique<PresetsCheckRunner>(); });
} // namespace
