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
} // namespace GameFlag

// 3D view-frustum cluster grid for deterministic top-K dominant local lights (M9.3)
// 16 x 9 x 16 = 2,304 clusters x 16 B = 36 KiB (fits in L1/L2 cache)
inline constexpr uint32_t kDominantGridX = 16;
inline constexpr uint32_t kDominantGridY = 9;
inline constexpr uint32_t kDominantGridZ = 16;
inline constexpr uint32_t kDominantClusterCount = kDominantGridX * kDominantGridY * kDominantGridZ;
inline constexpr uint32_t kDominantMaxLights = 4;
inline constexpr uint32_t kDominantCandidateCount = 256;
inline constexpr float kDominantMinDepth = 0.25f;
inline constexpr float kDominantMaxDepth = 256.0f;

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
    // M9.3: Per-cluster deterministic top-K local lights (0 = off, 1..4 = exact shadow ray each, excluded from RIS)
    uint32_t dominantLocalLights = 0;
    // M9.3: Eliminates ReGIR +4.7% wall-sconce bias (C-F1-4 power-PDF vs ReGIR-cell-PDF BRDF MIS double count)
    bool isRegirBiasFixEnabled = false;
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
    if (s.isRegirBiasFixEnabled) {
        flags |= GameFlag::RegirBiasFix;
    }
    if (s.dominantLocalLights > 0) {
        flags |= GameFlag::DominantLights;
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
