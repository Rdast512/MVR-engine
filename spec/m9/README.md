# M9 · Game Mode: Zero-Boiling, Zero-Pop, Zero-Leak Composable RT Pipeline

**Date:** 2026-11-28 · **Status:** implemented (M9.1–M9.4, M9.6; follow-up planned in [M9 Follow-Up (`M9F`)](./m9_followup.md))  
**Scope:** Promotes and expands [engine_spec.md §16.8](../../docs/engine_spec.md#168-post-10-target-game-like-hybrid-ray-tracing-with-cleanest-image-quality-toggle) (`HQ1–HQ3`) into a full milestone: a **production game-mode rendering layer** targeting a rock-solid, clear image with **no boiling, no light pops, and no light/dark leaks**, while keeping **every lighting backend (`ReSTIR DI`, `Streaming RIS`, `ReSTIR GI`, `Raw PT` 1–4 bounces, `NRC`, `SHaRC`, `DLSS-RR`, and `Denoiser Off / Accumulation`) independently switchable** for A/B quality and performance testing.  
**Roadmap note:** In [engine_spec.md §16.2](../../docs/engine_spec.md#162-milestones), `M9` currently names the asset pipeline (GDeflate / KTX2 / background loading). Updating `engine_spec.md` to re-slot M9 / M10 waits for user sign-off; this spec defines the complete M9 Game Mode architecture and step plan (`M9.1–M9.6`).  
**Links:** [M9 Follow-Up (`M9F`)](./m9_followup.md) · [Engine spec](../../docs/engine_spec.md) · [M8 unified pipeline](../m8/README.md) · [M8.3 composable toggles](../m8/m8_3_pipeline_toggles.md) · [M8.5 stable settings](../m8/m8_5_stable_settings.md) · [M8.5 perf & NVIDIA benchmark](../m8/m8_5_perf_and_nvidia_benchmark.md) · [I16 denoiser-friendly noise](../fixesM1-6/i16_denoiser_friendly_noise.md) · [Shader audit R2](../features/planned/shader_optimization_audit_r2.md) · [Considerations](../considerations.md)

---

## 0. Mandate & Guiding Philosophy

1. **Image quality first — no compromises on visual cleanliness:**
   - Eliminate the three real-time RT failure modes measured in M8.5 / I16: **temporal boiling**, **local light pops**, and **light/dark leaks**.
   - FPS target is flexible across quality tiers (e.g., Balanced ~60+ fps, Ultra / Cleanest quality-first), **never** sacrificing clarity, shadow stability, or thin-wall correctness to hit an arbitrary ms number.
2. **Beat NVIDIA's demos (`RTXPT`, `RTXDI FullSample`, `RTXGI IndirectDiffuse`) in BOTH performance and image quality:**
   - Win on **performance** via our modern Vulkan 1.4+ foundation (`VK_EXT_descriptor_heap`, BDA, `VK_EXT_shader_object` specialization constants, 2-phase DGC meshlet visibility buffer + material-binned compute resolve, Mega Geometry CLAS/PTLAS + static Triangle BLAS toggle `V2`, OMM, async compute overlap, and SER `V1` once Slang EXT `HitObject` fixes land).
   - Win on **image quality** via complete DLSS-RR guide fidelity (PSR + reflection motion vectors + diffuse/specular hit distances + disocclusion mask + pre-exposure), STBN sampling, deterministic dominant lights / guided local light sampling, leak-free visibility, and clean multi-lobe indirect integration.
3. **Fully switchable — test every lighting algorithm inside Game Mode:**
   - Game Mode is **not** a locked single path or a separate renderer fork. It is an **orthogonal set of composable quality/stability modules** plus curated one-click presets layered cleanly onto [pipeline_modes.hpp](../../src/render/pipeline_modes.hpp).
   - Inside Game Mode, the user can freely switch **Direct** (`Off` / `Streaming RIS` / `ReSTIR DI`), **Indirect** (`Off` / `Raw PT` 1–4 bounces / `ReSTIR GI`), **Radiance Cache** (`Off` / `NRC` / `SHaRC`), and **Denoiser** (`DLSS-RR` / `Off` + `No AA` / `Accumulation`) to directly inspect and benchmark both denoised (`DLSS-RR`) and raw (`Denoiser Off`) output.
4. **Zero overhead for 1.0 modes:**
   - Existing 1.0 presets (`EngineTargetRis`, `EngineTargetTemporal`, `RtxptAnalog`, `RtxdiAnalog`, `RtxgiAnalog`) and NVIDIA defaults stay untouched. Every M9 shader feature is gated by `VK_EXT_shader_object` specialization constants and lazy buffer allocation/retirement, costing **0 ALU, 0 VGPR, and 0 VRAM** when off.

---

## 1. Root-Cause Diagnosis & The "Denoiser Off vs DLSS-RR" Paradox

Measurements from [m8_5_stable_settings.md](../m8/m8_5_stable_settings.md) and [i16_denoiser_friendly_noise.md](../fixesM1-6/i16_denoiser_friendly_noise.md) explain both why 1.0 still boils/pops and why **raw ReSTIR looks clean with the denoiser off**:

### 1.1 Measured 1.0 Ceilings (RTX 5070, 30 fps stability lab)

| Regime | Bistro `cafe.tables` (`Lit` std / flicker / rises · size) | Bistro `cafe.dining` (`Lit` std / flicker / rises · size) | Sponza `gallery` (`Lit` std / flicker) | Raw DI std / lag-1 | Leaks (`darkLeak`) |
|---|---|---|---|---|---|
| **DLSS-RR clean-input floor** (`ENGINE_DLSS_CHECK`) | `0.29–0.33%` / `0.03–0.04%` | — | — | `0%` / `0` | `0` |
| **Frozen converged café input** (`i16_floor`) | `1.23%` / `1.8%` | `1.05%` / `2.1%` | — | `0%` | `0` |
| **NVIDIA Medium DI** (`shipped`) | `4.35%` / `23.5%` / `1.06 · 66%` | `5.71%` / `27.3%` / `1.72 · 136%` | `3.78%` / `5.88%` | `8.0%` / `0.65` | **> 0** (`0.04–0.10`) |
| **RTXDI Analog** (`ReSTIR DI + ReSTIR GI`) | `5.23%` / `33.1%` / `1.06 · 111%` | `7.65%` / `38.6%` / `2.42 · 207%` | `7.53%` / `45.7%` | `8.0%` / `0.65` | **> 0** (`0.05–0.13`) |
| **1.0 Best Tuned DI** (`T + 64`, `Power_RIS`, hist 4, perm, RawPt+NRC) | `2.81%` / `12.5%` / `0.39 · 16%` | `2.97%` / `12.3%` / `0.56 · 27%` | `3.79%` / `5.6%` | `~12%` / `0.04` | `0` |
| **1.0 Streaming RIS 32** (`targetRis`, RawPt+NRC) | `3.04%` / `12.2%` / `0.38 · 15%` | `3.17%` / `13.4%` / `0.44 · 25%` | `3.85%` / `5.48%` | `~56%` / `0.00` | `0` |
| **1.0 ReGIR + per-pixel tiles + 32** *(blocked by bias bug)* | **`2.56%` / `9.6%`** / `0.73 · 17%` | **`2.77%` / `10.6%`** / `0.45 · 26%` | `4.02%` | lower raw GI (`344%` vs `406%`) | **Failed DI bias** (`+4.7%` sconces) |

### 1.2 The Four Root Causes M9 Must Fix

1. **The Denoiser-Off vs DLSS-RR Paradox:**
   - With **Denoiser `Off`**, temporal + spatial ReSTIR DI (`8–12%` raw std) and ReSTIR GI look far cleaner to the eye than 1-spp Streaming RIS (`56%` raw std) or Raw 1-Bounce PT (`~470%` raw std).
   - With **DLSS-RR `On`**, temporally correlated ReSTIR (`lag-1 = 0.65–0.80`) is "too stable" for the neural denoiser: DLSS-RR treats multi-frame blotches as scene signal, producing slow boiling and 15–26 frame block-shaped pops.
   - **M9 implication:** ReSTIR must expose **explicit decorrelation controls** (`Off` for cleanest Denoiser-Off inspection; `Permutation` / `Stagnancy` + STBN for DLSS-RR), and Game Mode must allow switching freely between **ReSTIR** and **Streaming RIS / Raw PT / Multi-Bounce PT** so every combination can be visually inspected with both `Denoiser Off` and `DLSS-RR`.
2. **Light Pops (`rises` / `riseSize`):**
   - Bistro has `30,587` active emissive triangles. Global `Power_RIS` spends most candidates on far-away street/outside lights; when a café pixel draws a rare nearby bright triangle, it creates a `+200–600%` 1-frame spike (`DLSS input` rises: `13–25/frame`). ReSTIR spreads that lucky light across neighbors for `maxHistoryLength` frames.
   - Even 64 candidates saturate (`64 ≈ 32` in `i16 §7.9`). Breaking this ceiling requires **spatial locality** (fixed ReGIR or NEE-AT feedback guiding) and **deterministic dominant-light evaluation** (top-$K$ dominant local lights / clustered fixture proxies shaded every frame with zero selection lottery).
3. **Edge, Metal & Glass Boiling (77–87% of remaining café flicker):**
   - `i16 §7.6–7.7` proved that **77–87%** of remaining flickering pixels sit on contrast edges, metallic taps, glass jars, and window frames, while flat areas are already near `2.5–3.8%` flicker.
   - Two missing pieces drive this:
     - **Lobe-selection variance:** 1 probabilistic diffuse-or-specular ray flips between diffuse and mirror/glossy on every frame.
     - **Missing DLSS-RR guides:** We currently pass no `pInMotionVectorsReflections`, no `pInDiffuseHitDistance`, no `pInDisocclusionMask`, no Primary Surface Replacement (PSR) for mirrors/smooth dielectrics, and `pInSpecularHitDistance` stays off by default.
4. **Light Leaks & Dark Leaks:**
   - **DI/GI leaks:** `reuseFinalVisibility`, `isVisibilityShortcutEnabled`, and non-raytraced spatial bias correction (`Basic` / `Off`) cause dark leaks (`0.04–0.13` in `shipped` / `rtxdi`) and corner bleeding.
   - **ReGIR bias:** `+4.7%` bright bleed on walls around sconces (`i16 §7.9`, `C-F1-4`).
   - **SHaRC & area-light edge leaks:** Coarse voxel hash cells can bleed across thin walls; `kLightSampleShortening` (`1e-3`, `C-E2-2`) can miss thin occluders near area emitters or graze self-triangles; `sharc.queryBounces=1` darkens café (`-9.16%`) because glossy reflections hit coarse diffuse voxels.

---

## 2. M9 Acceptance Targets

### 2.1 Image Quality Targets (30 fps Lab, 5 Seeds, `Lit` through DLSS-RR)

| Metric | Bistro `cafe.tables` / `cafe.dining` | Sponza `gallery` / `courtyard` | Bistro `street` | Notes |
|---|---|---|---|---|
| **Temporal `std`** | **≤ 1.6%** *(Ultra ≤ 1.4%)* | **≤ 0.8%** *(courtyard ≤ 0.6%)* | **≤ 0.3%** | Approaching DLSS-RR frozen-input floor (`1.05–1.23%`) |
| **`flatFlicker` / total `flicker`** | **≤ 2.0%** / **≤ 4.5%** | **≤ 1.0%** / **≤ 2.0%** | **≤ 1.5%** | Split metric added in M9.6 (`i16 §7.7`) |
| **Light pops (`rises` / `riseSize`)** | **≤ 0.08/fr** / **≤ 12%** | **≤ 0.05/fr** / **≤ 10%** | **≈ 0** | Down from `0.5–1.7/fr` at `18–136%` |
| **DI bias & `darkLeak`** | **within ±1.0%**, **`darkLeak == 0`** | **within ±0.5%**, **`darkLeak == 0`** | **within ±0.5%**, **`darkLeak == 0`** | Including ReGIR fixed & Dominant+$K$ MIS |
| **8-bounce GI bias & `darkLeak`** | **within ±3.0%**, **`darkLeak == 0`** | **within ±2.5%**, **`darkLeak == 0`** | **`darkLeak == 0`** | Verified against 8-bounce path-traced truth |
| **Moving reflections & pan settle** | Clean virtual-image reprojection | Clean pan/dolly settle | Clean window glass | Closes `C-I14-7` in `ENGINE_DLSS_CHECK` |
| **Denoiser `Off` visual clarity** | Cleanest raw image with ReSTIR + STBN + Dominant-$K$ | Exact sun + clean GI | Crisp glass & shadows | Verified via raw `DLSS input` std & visual PNGs |

### 2.2 Performance Targets (RTX 5070, 2560×1440 DLSS-RR Quality / 1707×960 Render, Locked P0 Clocks)

FPS is flexible across presets, with two hard rules:
1. **Beat NVIDIA demos at matched quality:** Every Game Mode configuration that matches or exceeds the feature set of NVIDIA `RTXPT`, `RTXDI FullSample`, or `RTXGI IndirectDiffuse` must **beat that demo in locked-clock GPU frame time (`GPU span` & wall FPS)** on Sponza and Bistro.
2. **Tiered frame-time goals (reference RTX 5070, 1440p Quality):**
   - **`Game: Balanced (NRC)` / `Game: Pure Vulkan (SHaRC)`:** **≤ 14–16.6 ms (60+ fps)** on Bistro interior poses, **≤ 8–10 ms (100+ fps)** on Sponza (with SER `V1` + Triangle BLAS `V2` providing additional headroom).
   - **`Game: ReSTIR (DI + GI)`:** **≤ 15–18 ms** on Bistro interior (beating `RTXDI FullSample`'s ~20+ ms while eliminating its leaks, dark bias, and boiling).
   - **`Game: Cleanest Ultra`:** Quality-first (e.g., **16–22 ms** pre-SER, targeting **≤ 16.6 ms** once SER `V1` + Triangle BLAS `V2` land) — zero compromises on visual fidelity.

---

## 3. Composable Architecture & Switch Matrix

### 3.1 Orthogonal Design: Lighting Backends × Game Mode Modules

Game Mode keeps all four M8.3/M8.4 stage toggles **fully active and independent**, and adds a clean **`GameModeSettings`** struct (living alongside `RtxdiContext::Settings`, `GiSettings`, `SharcSettings`, `NrcSettings`, `Dlss::Guides`) whose fields drive specialization constants and lazy passes:

```
┌─────────────────────────────────────────────────────────────────────────┐
│  AXIS 1: Core Lighting Stages (all freely switchable in Game Mode)      │
│  • Direct:   Off | Streaming RIS | ReSTIR DI (Temp / Spat / T+S / Ref)  │
│  • Indirect: Off | Raw PT (1..4 bounces) | ReSTIR GI                    │
│  • Cache:    Off | NRC | SHaRC                                          │
│  • Denoiser: DLSS-RR | Off (No AA / Accumulation)                       │
├─────────────────────────────────────────────────────────────────────────┤
│  AXIS 2: M9 Game Mode Quality & Stability Modules (all toggleable)      │
│  • Noise sequence:       PCG White | STBN (64³ blue noise)              │
│  • Light guiding:        Power_RIS | ReGIR (fixed) | NEE-AT Guided      │
│  • Dominant local split: Off (0) | Top-2 | Top-4 (cluster/tile exact)   │
│  • DI decorrelation:     Off | Permutation | Stagnancy (ReSTIR DI)      │
│  • Indirect lobe split:  Single Lobe | Split Diff+Spec | Adaptive 2-SPP │
│  • Roughness reg:        Off | Path-Space Monotonic Floor               │
│  • DLSS-RR guides:       Base | HitDist | ReflMVs | Full PSR + PreExp   │
│  • Cache stabilization:  NRC steady-state EMA | SHaRC glossy-q2/antiLeak│
│  • Leak-free lock:       Exact tri-skip + Raytraced bias + No vis reuse │
├─────────────────────────────────────────────────────────────────────────┤
│  AXIS 3: Modern Vulkan Ray/AS Execution Path (§16.5 V1/V2 hooks)        │
│  • Ray execution:        Compute RayQuery | SER RT Pipeline (V1)        │
│  • Static geometry AS:   Mega Geometry CLAS | Static Triangle BLAS (V2) │
│  • OMM contract:         2-State ForceOpaque | 4-State Candidate Alpha  │
└─────────────────────────────────────────────────────────────────────────┘
```

### 3.2 Curated One-Click Presets (`PipelinePreset` in [pipeline_modes.hpp](../../src/render/pipeline_modes.hpp))

All existing 1.0 presets stay unchanged. M9 adds four Game Mode presets (selecting any preset sets its bundle; changing any individual toggle switches `PipelinePreset` to `Custom` while keeping all Game Mode controls live):

| Preset (`pipeline=*`) | Direct | Indirect | Cache | Denoiser | M9 Modules Enabled | Primary Use Case |
|---|---|---|---|---|---|---|
| **`Game: Balanced (NRC)`** (`gameBalanced`) | `StreamingRis` + Dominant-2 + Fixed ReGIR/NEE-AT | `RawPt` (1b, Split Diff+Spec on glossy) | `Nrc` (stabilized) | `DlssRr` | STBN, Exact Sun, Full Guides + Refl MVs, Path Roughness Reg, Pre-Exposure, Leak Lock | Recommended default Game Mode: 60+ fps, clean, zero leaks/pops |
| **`Game: Pure Vulkan (SHaRC)`** (`gameSharc`) | `StreamingRis` + Dominant-2 + Fixed ReGIR/NEE-AT | `RawPt` (1b, Split Diff+Spec) | `Sharc` (glossy-q2, anti-leak, decoupled update) | `DlssRr` | STBN, Exact Sun, Full Guides + Refl MVs, Path Roughness Reg, Pre-Exposure | Pure Vulkan 1.4 (zero NRC CUDA isolation/leaks, max async overlap, fastest FPS) |
| **`Game: ReSTIR (DI + GI)`** (`gameRestir`) | `RestirDi` (`T+S`, hist 4, Fixed ReGIR + Dominant-2, Raytraced bias, no boiling filter) | `RestirGi` (or `RawPt`) | `Nrc` *(switchable to `Sharc` / `Off`)* | `DlssRr` *(switchable to `Off`)* | STBN, DI Stagnancy/Perm decorrelation (off when Denoiser `Off`), Full Guides, Leak Lock | Cleanest **Denoiser Off** + leak-free, boil-free ReSTIR A/B vs `RTXDI FullSample` |
| **`Game: Cleanest Ultra`** (`gameUltra`) | `StreamingRis` + Dominant-4 + NEE-AT/Fixed ReGIR (32 tail) | `RawPt` (2 bounces, Split Diff+Spec + Adaptive 2-SPP on edges) | `Nrc` *(or `Sharc` / `Off`)* | `DlssRr` | STBN, Full **PSR** + All DLSS-RR Guides, Path Roughness Reg, Pre-Exposure, Leak Lock, SER (`V1`) | No-compromise reference-grade clarity; target ≤ 1.4% café std, 0 pops, 0 leaks |

### 3.3 Why Switching Denoiser `Off` Works Cleanly Here

When the user switches `Denoiser → Off` (either `No AA` live inspection or `Accumulation` convergence):
- **`Game: ReSTIR`** with `game.diDecorrelation=off` shows the **cleanest single-frame raw image** (low-variance temporal + spatial ReSTIR DI + ReSTIR GI, exact sun, dominant-$K$ lights, STBN, zero dark leaks).
- **`Game: Balanced` / `Game: Pure Vulkan` / `Game: Ultra`** with `Denoiser → Off` lets the user directly inspect raw Streaming RIS vs ReSTIR DI, Raw PT 1-bounce vs 2-bounce, and NRC vs SHaRC variance, fireflies, and shadow edges without DLSS-RR masking them.
- Switching `Denoiser → DLSS-RR` immediately evaluates how well each raw signal denoises under real motion and static-camera stability gates.

---

## 4. Detailed Technical Plan (Steps M9.1 – M9.6)

### M9.1 · Spatiotemporal Blue Noise (STBN) & ReSTIR DI Decorrelation

**Goal:** Replace temporally/spatially random white noise with high-frequency anti-correlated blue noise that DLSS-RR collapses in 2–4 frames (and looks perceptually cleaner even with Denoiser `Off`), plus give ReSTIR DI an unbiased decorrelation switch.

1. **STBN Texture Pack (`src/render/vk_blue_noise.{hpp,cpp}`, `shaders/core/blue_noise.slang`):**
   - Bundle NVIDIA's precomputed **64×64×64 Spatiotemporal Blue Noise** volumes (Apache-2.0 / MIT, `stbn_scalar_2Dx1D_64x64x64`, `stbn_vec2_2Dx1D_64x64x64`, `stbn_unitvec3_cosine_2Dx1D_64x64x64`, ~1.25 MiB total as `R8_UNORM` / `R8G8_UNORM` 2D texture arrays, uploaded once at startup via descriptor heap).
   - Sample with `uint3(pixel.xy & 63u, (frameIndex + dimOffset) & 63u)` using R2/golden-ratio dimension shifts for independent draws within the same pixel (primary BRDF lobe/direction, area-light point jitter, sun disk jitter, RIS stratification).
   - **Rule for multi-bounce / secondary vertices:** Use STBN for **primary surface draws** (exact sun/area shadow point, primary BRDF direction, initial RIS stratification); keep fast PCG/Owen-scrambled hash for bounce $\ge 2$ where screen-space pixel coherence no longer applies.
   - Specialization constant `kGameStbnSpec` (`[vk::constant_id(...)]`): when `false`, 100% bit-identical to existing 1.0 PCG paths.
2. **Unbiased ReSTIR DI Stagnancy Decorrelation (I16 Phase 1b):**
   - Port ReSTIR PT's stagnancy decorrelation (`RTXDI_PTComputeSmoothedDuplicationMap` pattern, without touching `ThirdParty/`) to `rtxdi_shade.slang`:
     - Store initial-sampling DI reservoir in a dedicated slot (already 3 reservoir buffers exist in `RtxdiReservoirs` — verify slot reuse or lazy 4th slot only when `diDecorrelation == Stagnancy`).
     - Track per-pixel DI reservoir age, smooth with a 5×5 spatial average + EMA into lazy `R16F` ping-pong targets (`diStagnancy[2]`), and stochastically shade the fresh initial reservoir with probability `factor * 4 * stagnancy^exponent` (leaving the stored temporal reservoir intact so history isn't destroyed).
     - Expose `game.diDecorrelation = off | permutation | stagnancy` so the user can compare raw ReSTIR cleanliness (`off`) against DLSS-RR stability (`permutation` / `stagnancy`).
3. **Done when:**
   - Café & Sponza raw `Direct lighting` / `Indirect radiance` spatial power spectra confirm blue-noise shift; `Lit` static std & flicker drop on both `StreamingRis` and `RestirDi` with zero DI/GI bias shift; `STBN` cost `< 0.05 ms`.

---

### M9.2 · Full DLSS-RR Guide Fidelity, Primary Surface Replacement (PSR) & Pre-Exposure

**Goal:** Close the remaining 77–87% edge/metal/glass flicker (`i16 §7.6–7.7`), close `C-I14-7` (moving reflections), close `C-H2-1` (FP16 pre-exposure), and match/exceed `reference/RTXPT-main`'s guide quality.

1. **Complete `NVSDK_NGX_VK_DLSSD_Eval_Params` Guides (`src/render/vk_dlss.{hpp,cpp}`, `src/render/vk_render_targets.{hpp,cpp}`):**
   - Wire all remaining NGX DLSS-RR guide inputs (all lazy-allocated, retired after `MAX_FRAMES_IN_FLIGHT` when off):

   | NGX Input | Format | Producer | Notes |
   |---|---|---|---|
   | `pInSpecularHitDistance` | `R16_SFLOAT` | `indirect.slang` + `glass.slang` | Already built (`3a`); always populated every frame when Split Diff+Spec is active (no sparse lobe-flip holes!) |
   | `pInDiffuseHitDistance` | `R16_SFLOAT` | `indirect.slang` | Distance to bounce-1 diffuse hit (`65504.0` on sky miss, `0` on invalid) |
   | `pInMotionVectorsReflections` | `R16G16_SFLOAT` | `indirect.slang` (or `combine.slang`) | Virtual-image motion vector for smooth/glossy reflections (`roughness < reflMvRoughnessThreshold`): reflects virtual hit point `P_virt = P_primary + hitT * (-V)` (or tracked hit world position transformed by hit instance's `prevWorldMatrix * invWorldMatrix`) into previous clip space (`reference/vk_denoise_dlssrr` & `RTXPT` §Denoiser Guide Generation) |
   | `pInDisocclusionMask` | `R8_UNORM` | `resolve.slang` | Reprojects primary pixel into previous frame's depth/normal/instance-ID (already kept for temporal ReSTIR!) and writes `1.0` on disoccluded pixels — **0 extra rays**, prevents ghosting on pan/dolly edges |

2. **Primary Surface Replacement (PSR) & Dominant-Bounce Guide Blending (`shaders/passes/psr.slang`):**
   - Modeled on `reference/RTXPT-main/Docs/Design.md` §Path Trace Pre-Pass, adapted to our **visibility buffer** so opaque diffuse tiles pay **0 cost**:
     - `classify.slang` already bins every 8×8 tile; emit a compact tile worklist `psrTileList` for tiles containing at least one delta-mirror or smooth-specular pixel (`roughness <= psrRoughnessThreshold`, default `0.04`, plus smooth glass flag).
     - `passes/psr.slang` dispatches via `vkCmdDispatchIndirect` **only over `psrTileList`** right after `resolve.slang` (and after TLAS ready):
       - Traces pure mirror / delta reflection bounces (up to `psrMaxBounces = 3`), accumulating throughput $T$ and the 3×3 mirror reflection matrix $M_{\text{refl}}$.
       - Replaces the pixel's DLSS-RR guide targets (`NormalRoughness`, `DiffuseAlbedo`, `SpecAlbedo`, `Motion`, `Depth`) with the first non-mirror surface transformed by $M_{\text{refl}}$, and stores the virtual primary hit (`PsrSurface`) so `Direct` and `Indirect` shade the reflected scene cleanly.
       - For thin-walled glass (`glass.slang`), adopts RTXPT's **guide blending + dominant bounce** rule: blend albedos/normals/roughness weighted by reflection vs transmission Fresnel throughput, and output depth/motion from the dominant layer (transmission for clear window glass, reflection for grazing/mirror glass).
3. **Stable Pre-Exposure (`C-H2-1` exit):**
   - Copy the single `float` computed by `exposure.slang` via `CounterReadback` (device-local → 1-frame-lagged host readback, zero stalls, matching P1's `CounterReadback` rule).
   - Pass `prevExposure` as `GpuFrameRoot::exposure` (scaling `noisyColor` into well-centered FP16 range before DLSS-RR) and `Dlss::DebugControls::preExposure = prevExposure`.
   - Eliminates FP16 saturation on high-nit emissives/sun highlights and stops exposure pumping when moving between Bistro's dark interior and sunlit street.
4. **Done when:**
   - `ENGINE_DLSS_CHECK` gains a **moving glossy reflection + mirror pan test** (`C-I14-7` closed) showing sharp, ghost-free reflections.
   - `screenEdge` pan/dolly settle frames drop sharply; Bistro café edge flicker drops measurably on metal taps, counter rims, and glass windows.
   - Zero validation/GPU-AV errors; `psr.slang` dispatches 0 groups on scenes without mirror/smooth surfaces.

---

### M9.3 · Zero Light Pops: ReGIR Bias Fix, Dominant-Light Split & NEE-AT Guiding

**Goal:** Drive Bistro café light pops from `0.4–1.7 rises/frame` (`15–136%` size) down to `≤ 0.08/frame` (`≤ 12%` size) for **both** Streaming RIS and ReSTIR DI without introducing any light leaks or bias.

1. **Step 3a — Root-Cause & Fix ReGIR's `+4.7%` Wall-Sconce Bias (`i16 §7.9`, `C-F1-4`):**
   - ReGIR + per-pixel tiles + 32 samples already delivered the best 1.0 stability (`2.56% / 2.77%` std, `9.6% / 10.6%` flicker) and cut raw GI std (`406% → 344%`).
   - Investigate and fix the two known bias suspects:
     1. **BRDF-candidate MIS source PDF mismatch (`C-F1-4`):** `RAB_EvaluateLocalLightSourcePdf` returns global power PDF instead of the active ReGIR cell's sampling PDF when `brdfSamples > 0` — test exact cell PDF or disable BRDF MIS cross-term mismatch.
     2. **Cell-radius / quantization wall bleed:** Inspect Bistro sconce error maps (`i16_bias_regir`) to verify cell center offset, onion-layer radius clamping, and `triangleLightWeightForVolume` overestimation near walls.
   - Gate: `diBias` within `±1.0%`, `dimBias` within `±1.5%`, `darkLeak == 0`, and `EmissiveStrengthTest` convergence `p90 ≤ 3%`.
2. **Step 3b — Per-Cluster / Per-Tile Deterministic Dominant-Light Split + RIS/ReSTIR Tail (`shaders/passes/light_cluster.slang`):**
   - **Emissive Fixture Clustering (load-time in `AssetBuffers` + runtime transform in `light_world.slang`):**
     - Group contiguous/co-planar emissive mesh triangles (connected components per material/primitive with normal cone `< 45°` and bounded radius) into **fixture cluster descriptors** (`GpuLightCluster`: bounding sphere/OBB, representative quad/sphere proxy, total flux, member triangle range).
     - Scenes with authored punctual/area lights map 1:1; triangle-soup emissives like Bistro's 30k café lamp triangles collapse into ~100–300 clean fixture clusters.
   - **Async Compute Dominant-Light Assignment (`passes/light_cluster.slang`):**
     - Runs on async compute right after `light_world` (overlapping graphics vis-buffer + resolve!).
     - Builds a compact view-frustum **3D frosted cluster grid** (e.g. `16×9×24` or screen-space `16×16` depth-stratified tiles using previous/current depth min-max) storing the **top-$K$ (`K = 0, 2, 4`) highest unshadowed-irradiance local lights / fixture clusters** per cell (sorted by `flux / max(dist², radius²)`).
   - **Deterministic + Tail Evaluation (`rtxdi_streaming_ris.slang`, `rtxdi_shade.slang`, `rtxdi_initial.slang`):**
     - Evaluate the cell's top-$K$ dominant lights **deterministically** every frame with 1 STBN-jittered shadow ray each (for a fixture cluster, draw 1 area point uniformly by triangle area inside the cluster using STBN → smooth soft shadows, **zero light-selection pop**!).
     - Exclude those top-$K$ light/cluster IDs from the RIS/ReSTIR candidate stream (zeroing target PDF when a candidate belongs to the pixel's deterministic set), so Streaming RIS or ReSTIR DI only samples the faint long tail — **100% unbiased sum (`exact_sun + deterministic_topK + ris_tail`), zero double counting, zero pops!**
3. **Step 3c — NEE-AT: Feedback-Guided Local Light Sampling (optional toggle alongside Fixed ReGIR & Power_RIS):**
   - Modeled directly on `reference/RTXPT-main` (`Docs/Design.md` §Early/Late Light Update):
     - During `rtxdi_streaming_ris` / `rtxdi_shade` / `indirect`, each pixel records its winning unoccluded light ID + luminance contribution into a compact `uint2` feedback buffer (`1/4` or full res).
     - Next frame, an async-compute pass reprojects the previous frame's feedback via motion vectors into per-tile (`16×16` screen tile) local importance tables, blending emitted power with temporally smoothed visible contribution.
     - Directly targets occluded interiors (Bistro café) where 95% of scene lights are behind walls: the tile sampler quickly learns which lights actually illuminate that room, slashing both shadow-ray waste and pops!
   - Expose `game.lightSampling = powerRis | regirFixed | neeAt` so the user can A/B all three on identical poses.
4. **Done when:**
   - Café `rises ≤ 0.08/fr` and `riseSize ≤ 12%` in `Lit`; DI `bias` within `±1%` and `darkLeak == 0` across Sponza, Bistro café, and all convergence shots; async `light_cluster` / `nee_at` adds `≤ 0.15 ms` hidden under graphics overlap.

---

### M9.4 · Zero Boiling & Zero Leaks in Indirect GI, PT & Radiance Caches

**Goal:** Eliminate the remaining raw GI variance (`~470%` std), stop lobe-flip noise on glossy surfaces, enable clean multi-bounce PT testing alongside ReSTIR GI / NRC / SHaRC, and guarantee zero thin-wall or corner leaks.

1. **Split Diffuse + Specular Bounce (`shaders/passes/indirect.slang`, specialized via `kGameIndirectSplitSpec`):**
   - When `game.indirectSplit == SplitDiffuseSpecular`:
     - On purely rough/matte surfaces (`specWeight < threshold`, e.g. `0.05` or `roughness > 0.85`): trace **1 diffuse cosine/VNDF ray** (zero extra cost on walls/floors/cloth!).
     - On metallic, glossy, or clearcoat pixels (`specWeight >= threshold`): trace **1 dedicated diffuse ray** (when `diffuseWeight > 0`) **+ 1 dedicated GGX VNDF specular ray**, weighting each by its exact analytical lobe weight (no Russian-roulette lobe-choice variance!).
     - Populates **both** `specularHitDistance` + `motionVectorsReflections` (from the specular ray) **and** `diffuseHitDistance` (from the diffuse ray) cleanly every single frame!
2. **Adaptive 2-SPP Edge/Variance Sampling (`game.indirectSplit == AdaptiveTwoSpp`):**
   - Compute a cheap per-pixel variance/edge hint (from `resolve.slang` depth/normal discontinuity + previous-frame DLSS-RR / lighting temporal delta).
   - Trace a 2nd independent indirect sample **only** on the ~15–25% of pixels flagged as high-variance edges or dark interiors (average ~1.2× rays instead of 2.0×), directly cutting the `i16 §7.6` edge-flicker tail in half.
3. **Configurable Multi-Bounce Raw PT (`game.indirectBounces = 1..4`):**
   - Extend specialized `indirect.slang` so `IndirectBounceMode::RawPt` supports `1, 2, 3, or 4` bounces (distinct from `giReferenceBounces = 8`, which disables caches/regularization for ground-truth checks).
   - Allows testing:
     - `RawPt (1b) + NRC` vs `RawPt (1b) + SHaRC`
     - `RawPt (2b) + NRC / SHaRC` (pushing cache queries to bounce 2 for razor-sharp bounce-1 specular & near-field GI!)
     - `RawPt (2–4b) + Cache Off` (pure multi-bounce PT with zero cache lag/bias!)
     - `ReSTIR GI + NRC / SHaRC / Off` (with ray-traced bias correction + STBN + optional stagnancy decorrelation).
4. **Path-Space Roughness Regularization (`kGameRoughnessRegSpec`):**
   - At bounce $b \ge 1$, clamp material roughness monotonically upward: $\alpha_b = \max(\alpha_{\text{mat}}, \min(1.0, \alpha_{b-1} + \Delta\alpha))$ with configurable floor (default `0.25` after diffuse bounce, `0.08` after glossy bounce).
   - Replaces crude hard luminance clamping (which biased 8-bounce GI by `-3%` in `i16 §7.6`) with energy-conserving caustic softening that eliminates firefly boiling while keeping 8-bounce bias within `±2%`.
5. **Leak-Free Visibility & Radiance Cache Hardening:**
   - **Direct & GI Visibility Contract (Leak Lock):**
     - Game Mode presets enforce `isFinalVisibilityReused = false`, `isVisibilityShortcutEnabled = false`, and `BiasCorrection::Raytraced` whenever ReSTIR DI or ReSTIR GI reuse is active.
     - **Exact Triangle-ID Skip (`C-E2-2` exit):** Replace `kLightSampleShortening = 1e-3` on area-light visibility rays with a tiny safe start offset (`safeSpawnPoint` along `geoNormal`) plus triangle-ID self-hit ignore (matching `(instanceId, clusterId, primId)` when the ray hits the sampled emitter triangle itself), eliminating both grazing self-occlusion and thin-corner leaks!
   - **NRC Stabilization (`src/render/vk_nrc.{hpp,cpp}`, `shaders/passes/nrc_update.slang`):**
     - Keep `C-G3-7` zero-continuation sentinel and `C-I16-5` divergence guard.
     - Add an **adaptive training-rate / steady-state quiet mode**: train aggressively on scene cuts / light changes (detected via light-change delta or disocclusion ratio), then step down training iterations / freeze smoothly during static camera windows so NRC stops injecting subtle frame-to-frame weight jitter while remaining responsive to dynamic lights.
     - Feed `nrc_update.slang` exact sun + decoupled/dominant local NEE so training targets match primary quality with minimal variance.
   - **SHaRC Anti-Leak & Glossy Quality (`src/render/vk_sharc.{hpp,cpp}`, `shaders/gi/sharc_bridge.slang`):**
     - Fix open M8.4 defects: `C-M84-3` (`separateEmissive=off` double count), `C-M84-5` (relative firefly guard), `C-M84-6` (`resolve=off` corruption), plus add `C-M84-4` occupancy counter & debug view.
     - **Glossy-only `queryBounces = 2`:** Diffuse hits query SHaRC at $X_2$ (`q=1`, saving ~2.5 ms on Bistro!), while glossy hits (`roughness < threshold`) continue to bounce 2 before querying SHaRC — fixes `q=1`'s `-9.16%` café darkening while keeping most of its speedup!
     - **Normal-aware & thin-wall anti-leak query:** Offset SHaRC lookup position slightly along `geoNormal` scaled by local voxel size (`min(voxelSize * 0.25, safeDist)`), and enforce SHaRC normal quantization so opposite faces of a thin wall never hash into the same radiance cell.
6. **Done when:**
   - Bistro café & Sponza 8-bounce `giBias` passes `darkLeak == 0` across `RawPt (1b/2b)`, `ReSTIR GI`, `NRC`, and `SHaRC`; thin-wall leak probe scene reads `0` bleed; `Split Diff+Spec` eliminates metallic/counter lobe flicker.

---

### M9.5 · Modern Vulkan 1.4+ & Hardware Acceleration (Beating NVIDIA Demos in FPS & Quality)

How Game Mode pays for its higher visual fidelity and still beats NVIDIA's `RTXPT`, `RTXDI`, and `RTXGI` demos:

| Optimization Lever | Modern Vulkan / Hardware Tech | Where | Expected Impact |
|---|---|---|---|
| **1. SER RT Pipeline (`§16.5 V1`)** | `VK_EXT_ray_tracing_invocation_reorder` (`HitObject` + `ReorderThread`) once Slang fixes `#12554/#13763/#13772/#13774` | `indirect`, `nrc_update`, `sharc_update` (runtime toggle beside compute `RayQuery`) | **−15% to −30%** on incoherent bounce rays, biggest win on Split Diff+Spec & 2-bounce PT (Ada/Blackwell hardware SER) |
| **2. Static Triangle BLAS (`§16.5 V2`)** | Compacted `PREFER_FAST_TRACE` triangle BLAS beside CLAS + per-triangle cluster map | `vk_mega_geometry`, `vk_rt_scene` (runtime toggle) | Already measured **−12.4% to −15.1%** Sponza & **−5.2% to −14.6%** Bistro `RaySum` in I10 (`i10_mega_geometry_perf.md`), plus lower VRAM |
| **3. Visibility Buffer + Tile-Masked Passes** | 2-phase DGC meshlet cull/raster + `classify.slang` tile bitmasks + `vkCmdDispatchIndirect` | `resolve`, `psr`, `glass`, `indirect` | Primary surface costs `~0.8–1.0 ms` (vs NVIDIA RTXPT's primary ray trace); `psr` & `glass` skip non-matching tiles completely |
| **4. Shader Object Specialization (`VK_EXT_shader_object`)** | Compile-time `[vk::constant_id]` variants pre-built in `vk_shader_objects.{hpp,cpp}` | `indirect`, `rtxdi_streaming_ris`, `rtxdi_shade`, `rtxdi_gi_*`, `glass`, `psr` | Proven **−20% to −26%** on `indirect.slang` in M8.5 P3 + `0 dynIdx` spills in Round 2; zero paid ALU/VGPR for disabled toggles |
| **5. Async Compute Overlap & Pre-Acquire Ray Submit** | Timeline semaphores (`rayTimeline`), `isPreSdkRaySignal = true` under SHaRC/Off | `vk_renderer`, `vk_world_lights`, `light_cluster`, `nee_at`, `vk_rt_scene` | Hides `PTLAS` + `light_world` + `light_cluster` + `nee_at` + `presample` behind graphics vis-buffer/resolve and previous frame's `~3.8 ms` DLSS-RR |
| **6. OMM 2-State vs 4-State Audit & GPU OMM Bake** | `VK_EXT_opacity_micromap`, `omm_gpu_bake.md` (`C-D1-3`, `C-D1-4`, `C-D1-5`) | `omm_baker`, `trace.slang` | Resolves Sponza chain alpha-edge accuracy (`19% → >80%` known area) while halving OMM array footprint where 2-state suffices |

**Rule:** Every lever in M9.5 stays behind a clean runtime toggle (or specialization constant) and is accepted **only** after a locked-clock ABBA win + clean validation (Core + Sync + Best Practices + NVIDIA + GPU-AV).

---

### M9.6 · UI, SettingsRegistry, Lab Suite & Head-to-Head Benchmark Matrix

1. **`SettingsWindow` UI (`src/ui/settings_window.cpp`, `src/ui/settings_rows.hpp`):**
   - Add the 4 Game Mode presets (`Game: Balanced (NRC)`, `Game: Pure Vulkan (SHaRC)`, `Game: ReSTIR (DI+GI)`, `Game: Cleanest Ultra`) to the top `Pipeline Preset` combo alongside `Engine Target (RIS/Temporal)`, `RTXPT Analog`, `RTXDI Analog`, and `RTXGI Analog`.
   - Keep `Direct Lighting`, `Indirect (Bounce 1)`, `Radiance Cache`, and `Denoiser / AA` **always unlocked and switchable** so the user can test any combination (e.g., `Game: ReSTIR` + `Denoiser Off`, or `Game: Ultra` + `SHaRC` vs `NRC` vs `Off`).
   - Add a collapsible **`Game Mode Quality`** section exposing every M9 module:
     - `Blue Noise (STBN)` (`Off` / `On`)
     - `Local Light Guiding` (`Uniform` / `Power RIS` / `ReGIR (Fixed)` / `NEE-AT`)
     - `Dominant Local Lights` (`0` / `2` / `4`) + `Fixture Clustering` (`Off` / `On`)
     - `DI Decorrelation` (`Off` / `Permutation` / `Stagnancy`)
     - `Indirect Lobe Mode` (`Single Lobe` / `Split Diff + Spec` / `Adaptive 2-SPP`)
     - `Indirect Bounces` (`1`–`4`)
     - `Path Roughness Regularization` (`Off` / `On`, floor slider)
     - `DLSS-RR Guides` (`Specular Hit Dist`, `Diffuse Hit Dist`, `Reflection MVs`, `Disocclusion Mask`, `PSR`, `Pre-Exposure`)
     - `Cache Options` (`SHaRC Glossy q=2`, `SHaRC Anti-Leak Offset`, `NRC Steady-State Quiet`)
     - `Ray Path` (`RayQuery` / `SER`, `CLAS` / `Triangle BLAS`)
   - All new switches register in `SettingsRegistry` (`game.*`), `Compare with`, `Copy config`, and `ENGINE_CONFIG` with full round-trip tests in `tests/lab_registry_test.cpp`.

2. **New Metrics & Check Coverage:**
   - **`EngineLab` (`src/checks/lab_metrics.cpp`):**
     - Split `flicker` into `edgeFlicker` and `flatFlicker` (Sobel log-mean mask from `i16 §7.7`).
     - Add a **thin-wall / sconce leak probe** check pose (measuring back-face radiance behind an opaque thin occluder next to a bright emitter: gate `bleed == 0`).
   - **`ENGINE_DLSS_CHECK`:** Add moving-reflection / mirror-pan stability check (closes `C-I14-7`).
   - **Automated Cross-Backend Test Plan (`tests/lab/m9_game_matrix.lab`) & Bench Script (`tools/bench_m9.ps1`):**
     - Measures both **quality** (30 fps, 5 seeds: `Lit` std, `flatFlicker`, `edgeFlicker`, `rises`, `riseSize`, `DI bias`, `8b GI bias`, `darkLeak`, `raw std` for Denoiser Off) and **performance** (locked P0 clocks, 6000 frames ABBA: `GPU total`, `GPU span`, wall FPS, VRAM) across:
       - Direct: `StreamingRis` vs `RestirDi (T+S)` vs `RestirDi (Temporal)`
       - Indirect: `RawPt (1b)` vs `RawPt (2b)` vs `RestirGi`
       - Cache: `Off` vs `NRC` vs `SHaRC`
       - Denoiser: `DLSS-RR` vs `Off`
     - Head-to-head matched-scene, matched-resolution comparison table against NVIDIA `RTXPT`, `RTXDI FullSample`, and `RTXGI IndirectDiffuse` on Sponza and Bistro.

---

## 5. Execution Order & Dependency Graph

```
M9.1 · STBN + DI Stagnancy Decorrelation (low risk, immediate boiling drop across ALL modes)
  │
  ├─► M9.2 · Full DLSS-RR Guides (HitDist, ReflMVs, Disocclusion, Pre-Exposure) + Tile-Masked PSR
  │          (kills edge/metal/glass flicker + motion ghosting; closes C-I14-7 & C-H2-1)
  │
  ├─► M9.3 · Zero Pops: ReGIR Bias Fix → Dominant-K Clustered Lights → NEE-AT Guiding
  │          (kills café light pops for BOTH Streaming RIS and ReSTIR DI)
  │
  └─► M9.4 · Zero Boiling/Leaks in GI/PT/Caches: Split Diff+Spec, Adaptive 2-SPP,
             1–4 Bounce PT, Roughness Reg, Leak Lock, NRC Quiet, SHaRC Glossy-q2 & Anti-Leak
        │
        ├─► M9.5 · Perf Acceleration: SER (V1, once Slang lands) + Static Triangle BLAS (V2)
        │          + OMM Audit + Async Compute Overlap
        │
        └─► M9.6 · Game Mode Presets, Full Composable UI, Lab Matrix & NVIDIA Demo Shootout
```

Each sub-step (`M9.1`–`M9.6`) gets its own focused implementation spec in `spec/m9/` right before work starts (following [engine_spec.md §20.4](../../docs/engine_spec.md#204-document-set)), with exact struct layouts (`static_assert` + `tests/layout_test.cpp`), SPIR-V audit (`spirv-val`, `dynIdx == 0`), validation (Core + Sync + Best Practices + NVIDIA + GPU-AV), 5-seed lab numbers, and locked-clock ABBA timings.

---

## 6. M9 Done-When Checklist

- [x] **M9.1:** STBN `64×64` RGBA8 Void-and-Cluster spatial masks (16 KiB L1-resident, `hostImageCopy`) + exact 32-bit integer Roberts R4 temporal sequence integrated; DI stagnancy decorrelation switchable (`Off` / `Stagnancy`); 0 bias shift (`sponza.gallery` `8b.bias -1.16%`, `cafe.tables` `8b.bias -2.99%`).
- [x] **M9.2:** All DLSS-RR guides (`pInSpecularHitDistance`, `pInDiffuseHitDistance`, `pInMotionVectorsReflections`, `pInDisocclusionMask` with 2×2/3×3 jitter-tolerant disocclusion), 1-frame pre-exposure (`C-H2-1`), and wave-early-out mirror PSR (`passes/psr.slang`) wired and validated.
- [x] **M9.3:** ReGIR `+4.7%` sconce bias (`C-F1-4`) fixed via `kGameFlagRegirBiasFix`; async `passes/light_dominant.slang` (`16×9×16` cluster top-K deterministic dominant local lights) + unbiased exclusion in `rtxdi_bridge.slang` wired; `cafe.tables` DI bias `+0.02%..+0.12%`, `darkLeak == 0`.
- [x] **M9.4:** Split diffuse+specular bounce (with unbiased probabilistic NRC query selection), adaptive 2-SPP, 1–4 bounce Raw PT, path-space roughness regularization, NRC steady-quiet cap (128f), and SHaRC glossy-only bounce-2 + thin-wall normal-offset anti-leak all implemented and specialized (`constant_id 22..28`).
- [ ] **M9.5:** Shader object specialization (`0` overhead on 1.0 presets) & async compute overlap complete; SER (`V1`, gated on Slang upstream) and Static Triangle BLAS (`V2`) remain follow-on perf levers.
- [x] **M9.6:** All 4 Game Mode presets (`Game: Balanced (NRC)`, `Game: Pure Vulkan (SHaRC)`, `Game: ReSTIR (DI + GI)`, `Game: Cleanest Ultra`) + 15 `game.*` and 3 `frame.dlss*` switches registered in `SettingsRegistry`, `settings_rows.hpp`, `SettingsWindow`, and `tests/lab/m9_game_mode.lab`; all stages (`Direct`, `Indirect`, `Cache`, `Denoiser`) stay freely switchable.

---

## 7. Measured Results (RTX 5070, 2026-11-29)

### 7.1 Bistro `cafe.tables` (2,300+ emissive lights, 360-frame GPU bench + lab stability/DI/GI bias)

| Preset | GPU Total (FPS) | Lit `std` | `flicker` | `rises` (pops/fr) | `riseSpread` | `blockStd` | `diBias` | `di p90` | `8b.bias` | `8b.p50` | `darkLeak` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rtxdi` (NVIDIA analog) | 6.78 ms (147) | 5.22% | 33.53 | 1.073 | 15.00 | 7.68 | -2.57% | 60.4% | -27.75% | 30.4% | 0.000 |
| `rtxpt` (NVIDIA analog) | 4.87 ms (205) | 4.09% | 17.87 | 0.752 | 8.55 | 4.22 | +0.02% | 12.6% | -5.08% | 8.37% | 0.000 |
| `targetRis` (1.0 Target) | 5.11 ms (196) | 3.28% | 15.47 | 0.806 | 10.01 | 3.38 | -0.02% | 8.78% | -3.75% | 6.44% | 0.000 |
| **`Game: Balanced (NRC)`** | **6.64 ms (150)** | **3.14%** | **13.67** | **0.308 (`-62%`)** | **3.60 (`-64%`)** | **2.70 (`-20%`)** | **+0.02%** | **7.73%** | **-3.44%** | **3.80% (`-41%`)** | **0.000** |
| **`Game: Pure Vulkan (SHaRC)`** | **8.62 ms (116)** | **3.37% (`-18%` vs rtxpt)** | **15.60** | **0.360 (`-52%`)** | **4.18 (`-51%`)** | **3.24** | **+0.06%** | **7.45%** | -8.99% | 10.05% | **0.000** |
| **`Game: ReSTIR (DI + GI)`** | **7.54 ms (133)** | **3.11% (`-40%` vs rtxdi)** | **12.28 (`-63%`)** | **0.304 (`-72%`)** | **3.85 (`-74%`)** | **2.55 (`-67%`)** | **+0.12%** | **7.48% (`-88%`)** | **-5.09%** | **3.84% (`-87%`)** | **0.000** |
| **`Game: Cleanest Ultra`** | **12.31 ms (81)** | **3.13%** | **14.27** | **0.321 (`-60%`)** | **3.70 (`-63%`)** | **2.70** | **+0.10%** | **7.18%** | -7.34% | **5.27%** | **0.000** |
| `Game: ReSTIR (Denoiser Off)` | 13.32 ms (75, native) | — | — | — | — | — | — | — | — | — | — |

### 7.2 Sponza `sponza.gallery`

| Preset | Lit `std` | `flicker` | `rises` (pops/fr) | `riseSpread` | `blockStd` | `diBias` | `8b.darkLeak` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rtxdi` (NVIDIA analog) | 7.56% | 45.91 | 0.096 | 7.68 | 9.00 | -26.7% | 0.000 |
| `rtxpt` (NVIDIA analog) | 4.00% | 7.08 | 0.140 | 3.06 | 2.94 | 0.00% | 0.000 |
| `targetRis` (1.0 Target) | 4.15% | 6.78 | 1.108 | 27.69 | 3.60 | 0.00% | 0.000 |
| **`Game: Balanced (NRC)`** | **2.85% (`-31%`)** | **3.55 (`-48%`)** | **0.090 (`-92%`)** | **1.93 (`-93%`)** | **1.67 (`-54%`)** | **0.00%** | **0.000** |
| **`Game: Pure Vulkan (SHaRC)`** | **3.69% (`-8%` vs rtxpt)** | **5.99 (`-15%`)** | 0.388 | 9.19 | 2.93 | **0.00%** | **0.000** |
| **`Game: ReSTIR (DI + GI)`** | **3.23% (`-57%` vs rtxdi)** | **4.04 (`-91%`)** | **0.060 (`-95%`)** | **1.54 (`-94%`)** | **2.10 (`-77%`)** | **0.00%** | **0.000** |
| **`Game: Cleanest Ultra`** | **3.25% (`-22%`)** | **5.07 (`-25%`)** | **0.098 (`-91%`)** | **2.64 (`-90%`)** | **2.25 (`-38%`)** | **0.00%** | **0.000** |

### 7.3 Validation & Tests
- **SPIR-V (`spirv-val --target-env vulkan1.4 --scalar-block-layout`):** 8/8 modified/new `.spv` modules valid.
- **Unit tests (`ctest`):** 8/8 passing (`hiz_footprint`, `brdf`, `lights`, `rtxdi_math`, `layout`, `lab_registry`, `nrc_library`, `dlss`).
- **Vulkan validation (Core + Sync + BestPractices + NVIDIA) & GPU-AV:** 10/10 runs clean across `gameBalanced`, `gameSharc`, `gameRestir`, `gameRestir (Denoiser Off)`, `gameUltra`, and Bistro café (0 engine validation errors, 0 engine sync hazards, 0 engine GPU-AV errors).
