#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

// M9 Game Mode settings and GPU contracts (spec/m9/README.md).
// Every feature is independently switchable at frame boundaries and compiled via VK_EXT_shader_object
// specialization constants (IDs 22..28) so 1.0 presets pay 0 ALU/VGPR/VRAM when Game Mode modules are off.

enum class GameIndirectSplitMode : uint8_t
{
    // 1 probabilistic diffuse-or-specular ray/pixel (1.0 default)
    SingleLobe = 0,
    // 1 dedicated diffuse ray + 1 dedicated GGX specular ray on glossy/metallic pixels (eliminates lobe-flip noise)
    SplitDiffuseSpecular,
    // Split diffuse+specular + 2nd independent sample on disoccluded/high-contrast edge pixels
    AdaptiveTwoSpp,
    Count,
};
inline constexpr size_t kGameIndirectSplitModeCount = std::to_underlying(GameIndirectSplitMode::Count);

enum class GameDiDecorrelationMode : uint8_t
{
    // No extra DI stagnancy swap (cleanest single-frame raw image with Denoiser Off)
    Off = 0,
    // Unbiased stagnancy-driven initial-reservoir swap in rtxdi_shade (eliminates ReSTIR DI blotches under DLSS-RR)
    Stagnancy,
    Count,
};
inline constexpr size_t kGameDiDecorrelationModeCount = std::to_underlying(GameDiDecorrelationMode::Count);

// M9F.2 local light tail sampling mode override (Default keeps di.localLightSampling untouched for 1.0 presets)
enum class GameLightSamplingMode : uint8_t
{
    Default = 0,
    PowerRis,
    RegirFixed,
    NeeAt,
    Count,
};
inline constexpr size_t kGameLightSamplingModeCount = std::to_underlying(GameLightSamplingMode::Count);

// M9F Phase D C3: distant emissive tail compromise mode
enum class GameEmissiveTailMode : uint8_t
{
    Full = 0,
    FixtureProxy,
    CullFaint,
    Count,
};
inline constexpr size_t kGameEmissiveTailModeCount = std::to_underlying(GameEmissiveTailMode::Count);

// M9F Phase D C7: thin-walled glass cost/quality tier
enum class GameGlassMode : uint8_t
{
    Full = 0,
    Fast,
    Minimal,
    Count,
};
inline constexpr size_t kGameGlassModeCount = std::to_underlying(GameGlassMode::Count);

// M9F Phase D C9: indirect bounce-1 spatial resolution
enum class GameIndirectResolution : uint8_t
{
    Full = 0,
    Checkerboard,
    Count,
};
inline constexpr size_t kGameIndirectResolutionCount = std::to_underlying(GameIndirectResolution::Count);

[[nodiscard]] constexpr const char* gameEmissiveTailModeLabel(GameEmissiveTailMode mode) noexcept
{
    switch (mode) {
    case GameEmissiveTailMode::Full:
        return "Full";
    case GameEmissiveTailMode::FixtureProxy:
        return "Fixture Proxy";
    case GameEmissiveTailMode::CullFaint:
        return "Cull Faint";
    case GameEmissiveTailMode::Count:
        return "";
    }
    return "";
}

[[nodiscard]] constexpr const char* gameGlassModeLabel(GameGlassMode mode) noexcept
{
    switch (mode) {
    case GameGlassMode::Full:
        return "Full";
    case GameGlassMode::Fast:
        return "Fast (2 Layers / Lambert X2)";
    case GameGlassMode::Minimal:
        return "Minimal (1 Layer / No Shadow Trans.)";
    case GameGlassMode::Count:
        return "";
    }
    return "";
}

[[nodiscard]] constexpr const char* gameIndirectResolutionLabel(GameIndirectResolution mode) noexcept
{
    switch (mode) {
    case GameIndirectResolution::Full:
        return "Full";
    case GameIndirectResolution::Checkerboard:
        return "Checkerboard";
    case GameIndirectResolution::Count:
        return "";
    }
    return "";
}

[[nodiscard]] constexpr const char* gameIndirectSplitModeLabel(GameIndirectSplitMode mode) noexcept
{
    switch (mode) {
    case GameIndirectSplitMode::SingleLobe:
        return "Single Lobe";
    case GameIndirectSplitMode::SplitDiffuseSpecular:
        return "Split Diff + Spec";
    case GameIndirectSplitMode::AdaptiveTwoSpp:
        return "Adaptive 2-SPP";
    case GameIndirectSplitMode::Count:
        return "";
    }
    return "";
}

[[nodiscard]] constexpr const char* gameDiDecorrelationModeLabel(GameDiDecorrelationMode mode) noexcept
{
    switch (mode) {
    case GameDiDecorrelationMode::Off:
        return "Off";
    case GameDiDecorrelationMode::Stagnancy:
        return "Stagnancy";
    case GameDiDecorrelationMode::Count:
        return "";
    }
    return "";
}

[[nodiscard]] constexpr const char* gameLightSamplingModeLabel(GameLightSamplingMode mode) noexcept
{
    switch (mode) {
    case GameLightSamplingMode::Default:
        return "Default (DI Setting)";
    case GameLightSamplingMode::PowerRis:
        return "Power RIS";
    case GameLightSamplingMode::RegirFixed:
        return "ReGIR (Fixed)";
    case GameLightSamplingMode::NeeAt:
        return "NEE-AT Guided";
    case GameLightSamplingMode::Count:
        return "";
    }
    return "";
}

// GpuFrameRoot::gameFlags; mirrored in shaders/types.slang kGameFlag*
namespace GameFlag
{
    inline constexpr uint32_t Stbn = 1u << 0;
    inline constexpr uint32_t DiStagnancy = 1u << 1;
    inline constexpr uint32_t RegirBiasFix = 1u << 2;
    inline constexpr uint32_t DominantLights = 1u << 3;
    inline constexpr uint32_t SplitDiffSpec = 1u << 4;
    inline constexpr uint32_t AdaptiveTwoSpp = 1u << 5;
    inline constexpr uint32_t PathRoughnessReg = 1u << 6;
    inline constexpr uint32_t SharcGlossyBounce2 = 1u << 7;
    inline constexpr uint32_t SharcAntiLeak = 1u << 8;
    inline constexpr uint32_t Psr = 1u << 9;
    inline constexpr uint32_t SecondaryDominant = 1u << 10;
    inline constexpr uint32_t NeeAt = 1u << 11;
    inline constexpr uint32_t SecondaryDiffuseOnly = 1u << 12;
    inline constexpr uint32_t EarlyCacheDiffuse = 1u << 13;
    inline constexpr uint32_t FastSecondaryHit = 1u << 14;
    inline constexpr uint32_t CheckerboardIndirect = 1u << 15;
    inline constexpr uint32_t EmissiveFixtureProxy = 1u << 16;
    inline constexpr uint32_t EmissiveCullFaint = 1u << 17;
    inline constexpr uint32_t PreDenoiserSoftClamp = 1u << 18;
} // namespace GameFlag

// M9F.1 World-space camera-snapped 2-level 3D cascade for deterministic top-K dominant light fixtures
// Level 0 (fine):   16 x 8 x 16 = 2,048 cells @ 1.5 m (24 x 12 x 24 m), snapped in 2-cell (3.0 m) steps
// Level 1 (coarse): 16 x 8 x 16 = 2,048 cells @ 6.0 m (96 x 48 x 96 m), snapped in 2-cell (12.0 m) steps
// Total: 4,096 cells x 16 B = 64 KiB (+ 32 B header), rotation-invariant and L2-resident
inline constexpr uint32_t kDominantGridX = 16;
inline constexpr uint32_t kDominantGridY = 8;
inline constexpr uint32_t kDominantGridZ = 16;
inline constexpr uint32_t kDominantLevelCellCount = kDominantGridX * kDominantGridY * kDominantGridZ;
inline constexpr uint32_t kDominantCascadeLevels = 2;
inline constexpr uint32_t kDominantClusterCount = kDominantLevelCellCount * kDominantCascadeLevels;
inline constexpr uint32_t kDominantMaxLights = 4;
inline constexpr float kDominantFineCellSize = 1.5f;
inline constexpr float kDominantCoarseCellSize = 6.0f;
inline constexpr uint32_t kDominantSnapCells = 2;

struct GameModeSettings
{
    // M9.1: 64x64x64 Spatiotemporal Blue Noise replacing white-noise PCG on primary DI/GI/Glass draws
    bool isStbnEnabled = false;
    // M9.1: Unbiased ReSTIR DI stagnancy decorrelation (shades fresh initial reservoir on stagnant pixels)
    GameDiDecorrelationMode diDecorrelation = GameDiDecorrelationMode::Off;
    float diDecorrelationFactor = 0.5f;
    // M9.2: 1-frame-lagged auto-exposure fed into combine & DLSS-RR InPreExposure (C-H2-1)
    bool isPreExposureEnabled = false;
    // M9.2: Wave-early-out mirror Primary Surface Replacement (PSR) for reflection motion vectors & hit distance
    bool isPsrEnabled = false;
    float psrRoughnessThreshold = 0.04f;
    // M9.3 / M9F.1: World-space cascade deterministic top-K physical light fixtures (0 = off, 1..4)
    uint32_t dominantLocalLights = 0;
    // M9F.1: Evaluate top-2 dominant fixtures deterministically at bounce-1 indirect hits inside the cascade
    bool isSecondaryDominantEnabled = false;
    // M9.3: Eliminates ReGIR +4.7% wall-sconce bias (C-F1-4 power-PDF vs ReGIR-cell-PDF BRDF MIS double count)
    bool isRegirBiasFixEnabled = false;
    // M9F.2: Local light tail sampling override (default | powerRis | regirFixed | neeAt)
    GameLightSamplingMode lightSampling = GameLightSamplingMode::Default;
    // M9.4: Indirect GI lobe splitting & multi-bounce Raw PT controls
    GameIndirectSplitMode indirectSplit = GameIndirectSplitMode::SingleLobe;
    uint32_t indirectBounces = 1;
    // M9.4: Monotonic path-space roughness floor on bounce >= 1 (suppresses glossy caustic fireflies)
    bool isPathRoughnessRegEnabled = false;
    float pathRoughnessFloor = 0.25f;
    // M9.4: Cache hardening (SHaRC glossy-only bounce 2, thin-wall normal offset; NRC annealed steady quiet)
    bool isSharcGlossyBounce2Enabled = false;
    bool isSharcAntiLeakEnabled = false;
    bool isNrcSteadyQuietEnabled = false;
    // M9F Phase D compromise modes & deep opts (spec/m9/m9_followup.md §3 & §5; all off by default for 1.0 presets)
    // C2: pure Lambert NEE on bounce >= 1 (skips glossy specular NEE on secondary vertices)
    bool isSecondaryDiffuseOnly = false;
    // C3: distant emissive tail mode (Full | FixtureProxy | CullFaint)
    GameEmissiveTailMode emissiveTailMode = GameEmissiveTailMode::Full;
    // C4: skip separate Split-Lobe specular bounce above this roughness threshold (1.0 = full)
    float maxSpecTraceRoughness = 1.0f;
    // C5: early cache diffuse termination (matte primary hitting valid SHaRC/NRC cell skips bounce-1 NEE shadow ray)
    bool isEarlyCacheDiffuseEnabled = false;
    // C6 / SO-5: bounce >= 1 skips tangent/normal-map decode and applies +2.0 texture mip bias
    bool isFastSecondaryHitEnabled = false;
    // C7: thin-walled glass cost/quality tier (Full | Fast | Minimal)
    GameGlassMode glassMode = GameGlassMode::Full;
    // C8: smooth soft-knee clamp of indirect radiance against 3x3 spatial median in combine.slang (0 = off)
    float preDenoiserSoftClamp = 0.0f;
    // C9: trace bounce-1 indirect on alternating checkerboard pixels with bilateral fill in combine.slang
    GameIndirectResolution indirectResolution = GameIndirectResolution::Full;
    // SO-8 (V2): compacted KHR Triangle BLAS for static meshes alongside Mega Geometry CLAS
    bool isStaticTriangleBlasEnabled = false;

    bool operator==(const GameModeSettings&) const = default;
};

[[nodiscard]] inline uint32_t packGameFlags(const GameModeSettings& s) noexcept
{
    uint32_t flags = 0;
    if (s.isStbnEnabled) {
        flags |= GameFlag::Stbn;
    }
    if (s.diDecorrelation == GameDiDecorrelationMode::Stagnancy) {
        flags |= GameFlag::DiStagnancy;
    }
    if (s.isRegirBiasFixEnabled || s.lightSampling == GameLightSamplingMode::RegirFixed) {
        flags |= GameFlag::RegirBiasFix;
    }
    if (s.dominantLocalLights > 0) {
        flags |= GameFlag::DominantLights;
    }
    if (s.isSecondaryDominantEnabled && s.dominantLocalLights > 0) {
        flags |= GameFlag::SecondaryDominant;
    }
    if (s.lightSampling == GameLightSamplingMode::NeeAt) {
        flags |= GameFlag::NeeAt;
    }
    if (s.indirectSplit == GameIndirectSplitMode::SplitDiffuseSpecular) {
        flags |= GameFlag::SplitDiffSpec;
    } else if (s.indirectSplit == GameIndirectSplitMode::AdaptiveTwoSpp) {
        flags |= GameFlag::SplitDiffSpec | GameFlag::AdaptiveTwoSpp;
    }
    if (s.isPathRoughnessRegEnabled) {
        flags |= GameFlag::PathRoughnessReg;
    }
    if (s.isSharcGlossyBounce2Enabled) {
        flags |= GameFlag::SharcGlossyBounce2;
    }
    if (s.isSharcAntiLeakEnabled) {
        flags |= GameFlag::SharcAntiLeak;
    }
    if (s.isPsrEnabled) {
        flags |= GameFlag::Psr;
    }
    if (s.isSecondaryDiffuseOnly) {
        flags |= GameFlag::SecondaryDiffuseOnly;
    }
    if (s.isEarlyCacheDiffuseEnabled) {
        flags |= GameFlag::EarlyCacheDiffuse;
    }
    if (s.isFastSecondaryHitEnabled) {
        flags |= GameFlag::FastSecondaryHit;
    }
    if (s.indirectResolution == GameIndirectResolution::Checkerboard) {
        flags |= GameFlag::CheckerboardIndirect;
    }
    if (s.emissiveTailMode == GameEmissiveTailMode::FixtureProxy) {
        flags |= GameFlag::EmissiveFixtureProxy;
    } else if (s.emissiveTailMode == GameEmissiveTailMode::CullFaint) {
        flags |= GameFlag::EmissiveFixtureProxy | GameFlag::EmissiveCullFaint;
    }
    if (s.preDenoiserSoftClamp > 0.0f) {
        flags |= GameFlag::PreDenoiserSoftClamp;
    }
    return flags;
}

// Packs scalar Game Mode parameters into a single uint32_t (GpuFrameRoot::gameParams):
//   bits  0.. 3: dominantLocalLights (0..4)
//   bits  4.. 7: indirectBounces (1..4)
//   bits  8..15: pathRoughnessFloor (unorm8)
//   bits 16..23: diDecorrelationFactor (unorm8)
//   bits 24..31: psrRoughnessThreshold (unorm8)
[[nodiscard]] inline uint32_t packGameParams(const GameModeSettings& s) noexcept
{
    const auto toUnorm8 = [](float value) -> uint32_t {
        return static_cast<uint32_t>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f)) & 0xffu;
    };
    const uint32_t domCount = std::min(s.dominantLocalLights, kDominantMaxLights) & 0xfu;
    const uint32_t bounces = std::clamp(s.indirectBounces, 1u, 4u) & 0xfu;
    const uint32_t roughFloor = toUnorm8(s.pathRoughnessFloor);
    const uint32_t decorr = toUnorm8(s.diDecorrelationFactor);
    const uint32_t psrThresh = toUnorm8(s.psrRoughnessThreshold);
    return domCount | (bounces << 4u) | (roughFloor << 8u) | (decorr << 16u) | (psrThresh << 24u);
}

// Packs Phase D compromise scalar parameters into GpuFrameRoot::gameParams2:
//   bits  0.. 7: maxSpecTraceRoughness (unorm8, 255 = 1.0)
//   bits  8..23: preDenoiserSoftClamp (ufixed8.8, [0..255.996])
[[nodiscard]] inline uint32_t packGameParams2(const GameModeSettings& s) noexcept
{
    const uint32_t maxSpecRough =
        static_cast<uint32_t>(std::lround(std::clamp(s.maxSpecTraceRoughness, 0.0f, 1.0f) * 255.0f)) & 0xffu;
    const uint32_t softClamp =
        static_cast<uint32_t>(std::lround(std::clamp(s.preDenoiserSoftClamp, 0.0f, 255.0f) * 256.0f)) & 0xffffu;
    return maxSpecRough | (softClamp << 8u);
}
