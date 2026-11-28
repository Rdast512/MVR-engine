# Feature: lighting terms: one method per ray-traced lighting term

**Date:** 2026-11-28 · **Status:** planned · **Milestone:** after M8.5 (stable settings) and before 1.0. It builds on the M8.3 composable toggles ([m8_3_pipeline_toggles.md](../../m8/m8_3_pipeline_toggles.md)).
**Request (user, 2026-11-28):** "if we were to split the ray tracing by gi, shadows and etc by method used to ray trace these parts. how would the options work?" … "write the spec in features planned for these kind of settings".
**Touches:**
- `src/render/pipeline_modes.hpp`: the term enums and the `LightingPipeline` struct.
- `src/render/settings_registry.cpp`: keys, presets and `pipelinePresetConfig`.
- `src/render/vk_rtxdi.{hpp,cpp}`: sun ownership, visibility.
- `src/render/vk_renderer.cpp`: stage gating, history resets, GPU timer scopes.
- `shaders/passes/indirect.slang`, `shaders/lighting/path_shading.slang`: the specular lobe and ownership flags.
- `src/ui/settings_window.cpp`: one row per term.
- `src/checks/lab/*`: plan keys, ownership check.

**Reference:**
- RTXDI FullSample (`reference/RTXDI/Samples/FullSample/Shaders/SharedShaderInclude/SharedShaderInclude/DirectLightingMode.h`, `ShaderParameters.h:67`) has `DirectLightingMode {None, Brdf, ReStir}` and `IndirectLightingMode {None, Brdf, ReStirGI, ReStirPT}`.
- RTXPT (`reference/RTXPT-main/Rtxpt/AdvancedSampleUI.cpp:391-430`) has a `Use NEE` switch, a sampling technique (`Uniform / Power+ / NEE-AT`), and `Use ReSTIR DI / GI` checkboxes that grey out when they conflict with DLSS-RR.
- Neither sample splits the sun from local lights, specular from diffuse, or shadows from the light that casts them. That split is new here. The grey-out pattern and the "one technique per term" combo are taken from them.

---

## 0. Why

Today one switch often decides several things at once:

| Switch | What it decides together |
|---|---|
| `DirectMode` | the sun, every local light, and their shadow rays |
| hidden `di.exactInfinite` / `gi.exactInfinite` | whether the sun is in the reservoirs or traced exactly; not visible in the pipeline UI |
| `IndirectBounceMode` | diffuse and specular indirect: one BRDF-sampled ray serves both lobes (`indirect.slang:19-22`) |
| `di.initialVisibility`, `finalVisibilityReuse` | the shadow policy, buried in the DI settings |

The M8.5 stability search keeps hitting this. For example, café boiling comes from local-light DI, while Sponza's comes from sun-lit indirect, but the levers are shared. Splitting the image into **terms**, each with **one method**, lets each term be tuned, timed, checked for bias and turned off on its own.

## 1. Terms and methods

A **term** is one additive part of `noisyColor`, the DLSS-RR color input that `combine.slang` sums. A **method** is the technique that traces and shades it. Each term has exactly one method at a time.

| # | Term | Methods | Parameters shown for the active method | Today |
|---|---|---|---|---|
| T1 | **Sun** (direct sun + its shadow) | `Off` · `Exact` (one shadow ray per lit vertex) · `InReservoir` (RTXDI infinite-light sampling) | Exact: sun cone angle (0 = hard; new `Sun::angularDiameterDegrees`). InReservoir: `di.infiniteSamples` | `di.exactInfinite` |
| T2 | **Local lights** (punctual + emissive triangles) | `Off` · `StreamingRis` · `RestirDi` · `Reference` | candidates (`di.localSamples`, `di.brdfSamples`), sampling (`di.sampling`), RestirDi resampling (Temporal / Spatial / T+S) with its history, radius and permutation | `DirectMode` + `DirectResamplingMode` |
| T3 | **Local-light shadows** | `FinalRay` (a fresh visibility ray on the chosen sample) · `InitialAndFinal` (also at candidate selection) · `FinalReused` (reuse the previous frame's visibility where valid) | none | `di.initialVisibility`, `finalVisibilityReuse` |
| T4 | **Indirect diffuse**, bounce 1 | `Off` · `RawPt` · `RestirGi` | RestirGi: the `gi.*` reuse settings | `IndirectBounceMode` |
| T5 | **Indirect specular** (reflections) | `SharedRay` (today: one BRDF ray, lobe chosen by the BRDF) · `SeparateRay` (its own GGX ray; cache lookup above a roughness cutoff) · `Off` | SeparateRay: roughness cutoff, mirror-only below it | new |
| T6 | **Multi-bounce tail** | `Off` · `Nrc` · `Sharc` | the cache's own settings | `RadianceCacheMode` |
| T7 | **Glass / transmission** | `Off` · `Layers` (raster layers + composite) · `LayersShadowed` (also shadow transmittance through glass) | `glass.maxLayers`, reflection / diffuse share / emission | `GlassSettings` |
| T8 | **Emission seen directly** | always on | none | the emissive guide in `combine.slang` |

T8 is not a choice. It is listed so the ownership table in §2 covers every light path.

Not exposed: the **tracer** (RayQuery vs. the RT pipeline + SER). It is an implementation detail of each method, and SER is shelved (memory: NVIDIA only, SER shelved).

## 2. Ownership: each light path is counted exactly once

The split is safe only if every light contribution, at every path vertex, has exactly one owner. Getting this wrong double-counts light (too bright) or drops it (a dark leak), and the DI and GI bias checks are what catch it.

**Rule E (existing, kept): the one emission rule** (`path_shading.slang:263-276`, `spec/m7/e2_emissive_triangles.md`). A light triangle's emission reaches every vertex through light sampling only, so a ray that hits it adds no emission. Emitters that are not lights (unlit, or zero-power triangles NEE cannot sample) add their emission on hit. This rule does not change with the split.

**Rule S (sun): one owner per vertex.**

| T1 method | Sun at the primary vertex | Sun at indirect vertices (X2…) |
|---|---|---|
| `Off` | nobody (the sun contributes nothing) | nobody; `secondaryDirectLight` skips infinite lights |
| `Exact` | T1's shadow ray | the path's own exact sun ray (`arePathInfiniteLightsExact = true`) |
| `InReservoir` | T2's reservoirs (RTXDI infinite sampling) | the path's RIS light sample, which includes infinite lights |

A sky miss adds the environment only. The sun disk is never added on a miss, whatever the method, because the sun is a delta light reached only by sampling.

**Rule L (local lights).** T2 owns local lights at the primary vertex, whatever its method. Indirect vertices own their own local-light sample (`gi.pathLocalLightSamples`). With T2 `Off`, local lights are dark at the primary vertex but still light indirect vertices. That is the intended "no direct local light" debug view, and the UI labels it so.

**Rule P (specular vs. diffuse).**
- `SharedRay`: one ray per pixel, the lobe picked by the BRDF sample (today).
- `SeparateRay`:
  - T4 traces the diffuse lobe only (cosine sampling), weighted by the diffuse BRDF.
  - T5 traces a GGX VNDF sample, weighted by the specular BRDF.
  - Their sum equals the full BRDF in expectation, so there is no MIS between the two rays.
  - Above the roughness cutoff, T5 reads the radiance cache (T6) at its first hit instead of shading it. This follows SHaRC's existing `isSpecularLobe` / roughness gate in `sharcCanQueryVoxel`.
- T5 `Off` drops the specular indirect lobe. This is a debug view only: DLSS-RR's specular albedo guide still describes it, so the result is biased dark, and the UI says so.

**Rule G (glass).** Light through glass belongs to the term that traced it. `LayersShadowed` multiplies T1, T2 and T4's shading through glass by the transmittance, which is today's `isShadowTransmittanceEnabled`. `Off` makes glass invisible (debug only, as today).

### 2.1 Combinations

Combinations that are not allowed are greyed out in the UI (RTXPT's `UI_SCOPED_DISABLE` pattern) and rejected by the registry with a log line:

| Combination | Why |
|---|---|
| T3 anything while T2 is `Off` | no local-light samples to shadow |
| T6 `Nrc` / `Sharc` while T4 is `Off` and T5 is not `SeparateRay` | no indirect ray feeds the cache |
| T5 `SeparateRay` while T4 is `RestirGi` | ReSTIR GI reservoirs hold one sample of the full BRDF. Splitting lobes needs a lobe-aware reuse that RTXDI does not have. Revisit after measuring |
| T1 `InReservoir` while T2 is `Off` or `StreamingRis` | `InReservoir` means the ReSTIR DI reservoirs; Streaming RIS keeps no reservoirs, so its sun is `Exact` |
| T2 `Reference` | forces T1 `Exact` and T3 `FinalRay` (the reference mode's fixed bundle) |

## 3. Data model

```cpp
// pipeline_modes.hpp: one method per lighting term (spec/features/planned/lighting_terms.md §1)
enum class SunMethod : uint8_t { Off, Exact, InReservoir, Count };
enum class LocalLightMethod : uint8_t { Off, StreamingRis, RestirDi, Reference, Count };
enum class LocalShadowMethod : uint8_t { FinalRay, InitialAndFinal, FinalReused, Count };
enum class SpecularMethod : uint8_t { SharedRay, SeparateRay, Off, Count };
enum class GlassMethod : uint8_t { Off, Layers, LayersShadowed, Count };

struct LightingPipeline
{
    SunMethod sun = SunMethod::Exact;
    LocalLightMethod localLights = LocalLightMethod::RestirDi;
    DirectResamplingMode localResampling = DirectResamplingMode::TemporalAndSpatial;
    LocalShadowMethod localShadows = LocalShadowMethod::FinalRay;
    IndirectBounceMode diffuse = IndirectBounceMode::RawPt;
    SpecularMethod specular = SpecularMethod::SharedRay;
    RadianceCacheMode tail = RadianceCacheMode::Nrc;
    GlassMethod glass = GlassMethod::Layers;

    bool operator==(const LightingPipeline&) const = default;
};
```

- **Migration:**
  - `DirectMode` becomes `LocalLightMethod`. `Off`, `StreamingRis` and `RestirDi` keep their meaning; `Reference` moves up from `DirectResamplingMode` (§2.1).
  - `di.exactInfinite` / `gi.exactInfinite` become `SunMethod`: exact = `Exact`, else `InReservoir`.
  - `di.initialVisibility` and `finalVisibilityReuse` become `LocalShadowMethod`.
  - `IndirectBounceMode` and `RadianceCacheMode` are reused unchanged.
  - The old registry keys stay as aliases until the lab plans and checks are moved, then go (YAGNI).
- **Defaults:** the startup values equal today's `kDefault*`, so landing the split changes no image. Moving the default to the M8.5 winner needs the user's sign-off, as before.
- **Presets** (`PipelinePreset`): each fills a whole `LightingPipeline` plus its method parameters. Editing any term switches to `Custom`, as today. The NVIDIA analogs (`RtxptAnalog`, `RtxdiAnalog`, `RtxgiAnalog`) stay as separate buttons, unchanged in behavior (memory: NVIDIA tech defaults):
  - `RtxdiAnalog` maps to `{InReservoir, RestirDi, FinalRay, RestirGi, SharedRay, Off, Layers}`; L0 confirms that FullSample samples its sun in the reservoirs;
  - `RtxptAnalog` and `RtxgiAnalog` map to `Exact` with their uniform sampling.
- **Registry and lab keys:** one per term:
  - `light.sun=exact|reservoir|off`;
  - `light.local=off|ris|restir|reference`;
  - `light.localShadows=final|initial|reused`;
  - `light.diffuse=off|raw|restirgi`;
  - `light.specular=shared|separate|off`;
  - `light.tail=off|nrc|sharc`;
  - `light.glass=off|layers|shadowed`.

  The method parameters keep their `di.*` / `gi.*` / `glass.*` keys.

## 4. Runtime behavior

- **Switching** happens at a frame boundary, like every M8.3 stage. A term set to `Off` skips its passes and retires its optional buffers after `MAX_FRAMES_IN_FLIGHT` frames.
- **History:** a method change resets only the histories that term feeds:

  | Term changed | Resets |
  |---|---|
  | T1, T2, T3 | DI reservoirs (`isDiHistoryReset`) and DLSS-RR history |
  | T4, T5, T6 | indirect history (`isIndirectHistoryReset`), the caches as today, and DLSS-RR history |
  | T7 | DLSS-RR history only |

- **Ray budget:** the UI shows rays per pixel for the active set. For example: T1 `Exact` = 1, T2 shadow = 1 (+1 with `InitialAndFinal`), T4 = 1, T5 `SeparateRay` = +1, plus the path's own sun and local samples at X2.
- **GPU timers:** one `GpuTimerScope` per term (sun, local lights, local shadows, diffuse, specular, tail, glass), replacing the per-pass scopes where a term spans several passes. The bench keys follow the term names, so M8.5-style A/B runs attribute cost per term.

## 5. UI

- **Settings window:** a "Lighting" table with one row per term: the term name, its method combo, and, indented below, only the active method's parameters.
- **Greyed rows:** an invalid combination greys the dependent row with a one-line reason (§2.1).
- **Ray count:** a footer line shows rays per pixel and the per-term GPU ms from the timers.
- **Presets:** the preset combo stays at the top, with Engine Target and the NVIDIA analogs.

## 6. Checks

1. **Ownership (energy) check, new:**
   - Scenes: on the guide scenes (`guide.lamp`, `guide.emissive`, `guide.terminator`) and `sponza.courtyard`.
   - Comparison: render `Lit` for each allowed combination of T1, T2 and T5 methods at `Reference` quality, and compare it against the existing multi-bounce ground truth (`ENGINE_GI_CHECK` paths).
   - Pass condition: every combination must match within the GI check limits. A double-count reads as a positive bias and a dropped path as a negative one.
   - Where: a lab kind (`ownership`), so it runs per plan.
2. **Existing gates per term change:**
   - the DI convergence check (`ENGINE_GUIDE_CAPTURE`) for T1, T2, T3;
   - the GI check (2 seeds) for T4, T5, T6;
   - the glass throughput checks for T7;
   - stability, light change and screen edge on the café and Sponza;
   - validation with sync and best practices, plus GPU-AV on `SeparateRay`, since it adds a BDA ray path.
3. **No image change on landing:** with today's defaults, the guide capture and stability lines must be byte-identical before and after L1.

## 7. Implementation steps

| Step | Content | Done when |
|---|---|---|
| L0 | Reference re-read: RTXDI FullSample's direct and indirect mode switching and the RTXPT NEE / ReSTIR gating code paths, noting their history resets | notes added here |
| L1 | `LightingPipeline` + registry keys + aliases; no shader change; `SunMethod` and `LocalShadowMethod` replace the hidden switches | §6.3 byte-identical; lab plans run with the new keys |
| L2 | UI table, greyed combinations, ray-count footer, per-term GPU timer scopes | M8.2-style UI audit passes; timer sum equals the old total within noise |
| L3 | T1 `Exact` soft sun (`angularDiameterDegrees`, cone sampling on every exact sun ray) | DI convergence and GI checks pass at 0°; café and Sponza stability no worse |
| L4 | T5 `SeparateRay` in `indirect.slang` (specialization constant), roughness cutoff → cache read | ownership check passes; GI check passes; cost measured on the 5070 and the 2060 Super |
| L5 | ownership lab kind; remove the old key aliases | all lab plans and checks moved |

## 8. Open questions

- **Q1:** is `SeparateRay` worth its extra ray? Measure café and Sponza specular boiling and GPU ms against `SharedRay` before L4 merges. If it loses, drop the method (YAGNI) and keep T5 as `SharedRay` / `Off`.
- **Q2:** does `InReservoir` beat `Exact` for the sun anywhere? Every M8.5 finalist uses the exact sun, but no run has compared the two directly; that A/B is the first lab plan once L1 lands. If `InReservoir` never wins, it stays only for the `RtxdiAnalog` preset.
- **Q3:** `FinalReused` shadows trade a ray for lag on moving lights. The light-change kind measures that lag; keep the method only if it settles within the light-change limits.
- **Q4:** with DLSS-RR, per-term noise levels are not separable in the denoised output. Per-term stability needs the term's own debug view (direct / indirect radiance) in the lab, as the I16 metrics do.
