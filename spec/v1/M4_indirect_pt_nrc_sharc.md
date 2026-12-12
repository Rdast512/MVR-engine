# M4 — Indirect 1-Bounce PT, NRC & SHaRC

**Parent:** [README.md](./README.md) · **Normative:** [engine_spec.md §11.3–§11.7](../../docs/engine_spec.md) · **References:** `ThirdParty/_deps/src/nrc/`, `ThirdParty/_deps/src/sharc/`, `ThirdParty/_deps/src/rtxdi/`, `reference/RTXPT-main/`, `reference/RTXGI/`, `reference/RTXDI/`

## 1. Goal

Complete the full multi-bounce real-time path-tracing lighting stack with **composable runtime toggles** over one shared base:
- **Indirect (Bounce 1):** `Raw 1-Bounce PT` (default) | `ReSTIR GI` | `Off`
- **Multi-Bounce Radiance Cache:** `NRC` (default) | `SHaRC` | `Off`
- **One-click comparison presets:** **RTXPT Analog**, **RTXDI Analog**, **RTXGI Analog**

### Prerequisites
- M3 complete (BRDF + VNDF sampling, `light_world`, RTXDI direct lighting, DLSS-RR + Accumulation ground-truth mode, auto exposure + tonemap).

---

## 2. Logical Sub-Steps

### M4.1 — Full-Resolution Raw Uncorrelated 1-Bounce Path Tracing
- **Files:** `src/lighting/vk_indirect_pt.{hpp,cpp}` (new), `shaders/passes/pathtrace.slang`, `shaders/raytracing/payload.slang`, `src/render/debug_view.hpp`
- **Work:**
  1. Implement `pathtrace.slang` (compute shader object with `RayQuery`, full DLSS render resolution — **never** half-res):
     - Unpacks primary surface `X₁` from `surface` (`RGBA32_UINT`) + `diffuseAlbedo` / `normalRoughness`. Early-outs on sky pixels.
     - Draws 1 probabilistic diffuse-or-specular direction via `sampleBrdf` (GGX VNDF + cosine hemisphere, `brdf.slang`) using spatiotemporal blue-noise / PCG RNG keyed by `(pixel, frameIndex)`.
     - Traces bounce-1 ray via `traceClosest` from `offsetRayOrigin(pos, geoNormal)` (`RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE`, opaque fast-path via instance flags).
     - On miss: evaluates sky/environment radiance.
     - On hit `X₂`: decodes material via shared `decodeHit` + `sampleMaterial(..., SampleLevel)` (ray-cone / roughness-scaled mip), adds hit emissive (with MIS/single-counting when M6 emissive lights land), evaluates **1-ray NEE direct lighting** at `X₂` (sampling `worldLights` via `Power_RIS` / `ReGIR` in M6, uniform/power RIS in M4) with `traceVisibility`, plus **radiance cache query** (NRC / SHaRC / 0 when Cache = Off).
     - Writes `indirectRadiance` (`RGBA16F`) and full-render-res `specHitDistance` (`R16F`, fed to DLSS-RR when specular lobe was sampled).
  2. Support `Accumulation` multi-bounce ground-truth mode (when `Denoiser = Accumulation` and `Cache = Off`, allow configurable `maxBounces = 1..8` in ImGui so we can compare NRC and SHaRC directly against unbiased multi-bounce path tracing!).
  3. Unlock `DebugView::RtIndirect` in [debug_view.hpp](../../src/render/debug_view.hpp).
- **Exit check:** Sponza shows full 1-bounce color bleeding and glossy reflections under DLSS-RR; multi-bounce Accumulation produces clean ground-truth reference images.

### M4.2 — NRC 0.16 Integration (`VK_NVX_binary_import`)
- **Files:** `ThirdParty/CMakeLists.txt` (wire `ThirdParty/_deps/src/nrc`), `src/gi/vk_nrc.{hpp,cpp}` (new), `shaders/gi/nrc.slang`, `shaders/passes/nrc_update.slang` (new), `shaders/passes/nrc_pack.slang`, `shaders/passes/nrc_resolve.slang` (new)
- **Work:**
  1. Gate NRC initialization on `capabilities.hasBinaryImport` (`VK_NVX_binary_import`, verified `true` on user's RTX 5070).
  2. Integrate vendored RTXGI **NRC 0.16** Vulkan SDK (`src/gi/vk_nrc.{hpp,cpp}`):
     - Allocate NRC query/training buffers (`DeviceOnly`), bind NRC constant block into `GpuFrameRoot::nrcConstants`.
     - **Graphics queue order & heap isolation (R3):** Run all NRC passes on the **graphics queue** in frame order (`NRC` requires the queue passed to `EndFrame`); isolate SDK `QueryAndTrain` inside its own command buffer and rebind engine resource + sampler heaps immediately afterward!
  3. **Pass sequence (when `Cache == NRC`):**
     - `nrc_update.slang`: sparse screen-space training paths (e.g. 1/16 or 1/32 tile stride, multi-bounce with Russian roulette + NEE at each vertex) writing training records.
     - `pathtrace.slang`: writes bounce-1 query records at hit `X₂` (and optionally primary query for `NrcCache` debug view).
     - Host NRC SDK `QueryAndTrain`: trains tiny online MLP and infers radiance on Tensor Cores.
     - `nrc_resolve.slang`: adds inferred multi-bounce radiance multiplied by throughput into `indirectRadiance`.
  4. **Pause-not-destroy toggle behavior:** When switched away from `NRC` (to `SHaRC` or `Off`), skip all NRC passes and SDK calls (0.00 ms) without tearing down CUDA/NRC context; reset weights on scene change or manual reset button.
  5. Unlock `DebugView::NrcCache` and OR `DebugViewFeature::Nrc` into `Renderer::availableDebugFeatures()` when active.
- **Exit check:** `DebugView::NrcCache` converges within ~10–20 frames on Sponza; bounce-1 + NRC matches unbiased multi-bounce Accumulation brightness in indirect shadowed alcoves; toggling `NRC` off drops NRC GPU time to 0.00 ms.

### M4.3 — SHaRC Integration (Pure Vulkan 1.4 Compute + 64-Bit BDA Atomics)
- **Files:** `ThirdParty/CMakeLists.txt` (wire `ThirdParty/_deps/src/sharc` headers), `src/gi/vk_sharc.{hpp,cpp}` (new), `shaders/gi/sharc.slang`, `shaders/passes/sharc_update.slang` (new), `shaders/passes/sharc_resolve.slang`
- **Work:**
  1. Integrate vendored `ThirdParty/_deps/src/sharc` (`SharcCommon.h` via thin Slang bridge `shaders/gi/sharc.slang`) using Vulkan 1.2 core `shaderBufferInt64Atomics` (already enabled in `vk_device.cpp`) over BDA (`sharcHashBuffer`, `sharcAccumBuffer`, `sharcResolvedBuffer` in `GpuFrameRoot`).
  2. **Pass sequence (when `Cache == SHaRC`):**
     - `sharc_update.slang`: sparse update rays (`3–4` bounces, NEE + previous-frame SHaRC tail) accumulating radiance into spatial hash grid cells with 64-bit atomics.
     - `sharc_resolve.slang`: resolves accumulated samples with temporal decay and evicts stale cells.
     - `pathtrace.slang`: queries resolved SHaRC inline at hit `X₂` (zero extra resolve pass!).
  3. **Lazy alloc / retire:** Allocate SHaRC `DeviceOnly` buffers lazily when `Cache == SHaRC` is selected, and retire them cleanly (via M7 deferred destruction once available, or after idle) when disabled; 0.00 ms when off.
  4. Unlock `DebugView::SharcCache` (with `debugParam` cascade/level inspector) and OR `DebugViewFeature::Sharc` into `Renderer::availableDebugFeatures()` when active.
- **Exit check:** One-click switching `NRC` ↔ `SHaRC` ↔ `Off` at runtime works cleanly with 0 validation errors, instant history reset, and visibly matching multi-bounce GI between NRC and SHaRC.

### M4.4 — Optional ReSTIR GI Toggle, `combine` Pass & Composable Presets
- **Files:** `src/lighting/vk_restir_gi.{hpp,cpp}` (new), `shaders/passes/rtxdi_gi_temporal.slang` (new), `shaders/passes/rtxdi_gi_shade.slang` (new), `shaders/passes/combine.slang` (new), `src/ui/engine_ui.cpp`
- **Work:**
  1. Wire RTXDI **ReSTIR GI** (`rtxdi_gi_temporal` + `rtxdi_gi_shade`) behind `Indirect == ReSTIR GI` (Off by default in 1.0, 0.00 ms when off).
  2. **`combine.slang`:** Combines active lighting stages (`Direct`, `Indirect`, `Emissive`) with zero sampling of disabled stages (so any combination — direct-only, indirect-only, unlit/emissive-only, or full PT — works cleanly):
     - Material AO (`diffuseAlbedo.a`) modulates **only** the primary radiance-cache query term (never direct lighting, per [engine_spec.md §11.6](../../docs/engine_spec.md#116-combine)).
     - When `Denoiser == DLSS-RR` or `Off`: outputs combined modulated `noisyColor` (`RGBA16F`).
     - When `Denoiser == NRD`: outputs exposure-normalized demodulated `diffuseRadianceHitDist` (`((directDiff + indirectDiff) / diffuseFactor) * exposure`, packed with hit distance) and `specularRadianceHitDist` (`((directSpec + indirectSpec) / specularFactor) * exposure`, packed with hit distance) for NRD `ReBLUR`/`ReLAX`, with `/ exposure` and `+ emissive` applied in `nrd_remodulate.slang`.
  3. Add ImGui **Render & Lighting Toggles** panel exposing every §11.7 runtime toggle (Direct, Indirect, Radiance Cache `NRC`/`SHaRC`/`Off`, Denoiser `DLSS-RR`/`NRD ReBLUR`/`NRD ReLAX`/`Off No AA`/`Off Accumulation`, OMM, Material Binning, Emissive Lights, Light Presampling, Async Compute, Occlusion Culling, `IndirectCount`/`DGC`, Auto Exposure/Tonemap) plus one-click **Lighting Presets** (every preset keeps **Radiance Cache** independently toggleable between `NRC`, `SHaRC`, and `Off`):
     - **Our Default (`Streaming RIS`):** `Streaming RIS` *(or `ReSTIR DI Temporal`, History 4–8, Spatial OFF)* + `Raw 1-Bounce PT` + `NRC` *(default, toggleable to `SHaRC` / `Off`)* + `DLSS-RR` — uncorrelated inputs prevent DLSS-RR boiling (covers both **RTXGI Analog** w/ `NRC` and **RTXPT Analog** w/ `SHaRC`).
     - **RTXDI (`DI + GI`):** `ReSTIR DI (Temporal+Spatial, Pairwise)` + `ReSTIR GI (Temporal+Spatial)` + `NRC` \| `SHaRC` \| `Off` + `DLSS-RR` *(with NVIDIA decorrelation + boiling filter)* or `NRD ReLAX`.
     - **Solis-Like (`ReSTIR DI + NRD ReLAX`):** `ReSTIR DI (Temporal+Spatial, History 20, Spatial 1 / R=32, Pairwise, visibilityShortcut=false, reuseFinalVisibility=false, materialSimilarity=true, discountNaive=true)` + `Raw 1-Bounce PT` *(or `Off`)* + `NRC` \| `SHaRC` \| `Off` + `NRD ReLAX` with 1/3-res RTXDI gradient confidence and exposure-normalized demodulation.
     - Every preset and toggle switches cleanly at a frame boundary with history reset (DLSS-RR / NRD reset + reservoir/cache clear) and costs **0.00 ms** when disabled.
- **Exit check:** All 3 primary presets (**Our Default**, **RTXDI DI+GI**, **Solis-Like**) across all 3 cache modes (`NRC` / `SHaRC` / `Off`) switch cleanly at runtime with zero validation errors, zero DLSS-RR boiling on Our Default, and zero NRD accumulation darkening on Solis-Like.

---

## 3. Synchronization & Tracy Plan

| Pass | Queue | `sync2` Edge | Tracy GPU Zone |
|---|---|---|---|
| `nrc_update` OR `sharc_update` → `sharc_resolve` | Graphics | `COMPUTE_WRITE` → `COMPUTE_READ` (cache ready for bounce 1) | `GPU_NrcUpdate` / `GPU_SharcUpdate`, `GPU_SharcResolve` |
| `pathtrace` (bounce 1) | Graphics | waits on `rtTimelineSemaphore` + guides + cache → writes `indirectRadiance`, `specHitDistance` (+ NRC queries) | `GPU_IndirectPT` |
| `nrc_query_and_train` + `nrc_resolve` | Graphics (SDK cmdbuf) | `COMPUTE_WRITE` → NRC SDK → `COMPUTE_WRITE` (`indirectRadiance`) | `GPU_NrcInferTrain`, `GPU_NrcResolve` |
| `rtxdi_gi_*` (when toggled on) | Graphics | `COMPUTE_WRITE` → `COMPUTE_WRITE` (`indirectRadiance`) | `GPU_RestirGI` |
| `combine` | Graphics | `COMPUTE_WRITE` → `DLSS-RR` read (`noisyColor`) | `GPU_Combine` |

Tracy plots: `GI/NrcActive`, `GI/SharcOccupiedCells`, `GI/ActivePreset`.

---

## 4. Known External Workarounds (Verified on NRC `0.16.0.0` `7de30e4` & Driver `621.40`)

- **Command-buffer isolation for NRC + DLSS-RR (`recordIsolated`):** Mixing engine descriptor-heap commands with NRC `BeginFrame` / `QueryAndTrain` (`VK_NVX_binary_import`) or DLSS-RR in one primary command buffer triggers `ErrorDeviceLost` on uncapped 1080p/1440p runs. Record each SDK call (`NRC BeginFrame`, `NRC QueryAndTrain`, `DLSS-RR evaluate`) in its own primary command buffer inside the frame's submit and rebind engine heaps before/after (eliminates device loss without needing a per-frame host wait; keep an optional `ENGINE_NRC_HOST_WAIT=1` fallback for diagnostics).
- **Direct-light leak on `hasExitedScene` training paths:** Under `includeDirectLighting = false`, NRC `0.16.0.0` still trains `v[last]` on its own direct radiance on `NrcUpdateOnMiss` (+10% total scene brightness bias). Before `NrcUpdateOnMiss` (both sky misses and BRDF absorption), append one zero-radiance sentinel vertex at `NrcEncodedPosition(0, 0, 0)` (in the 1% outer bounds margin) via `NrcUpdateOnHit`.
- **Vulkan object leaks on `Destroy` / `Shutdown` / `Configure`:** NRC 0.16 leaks internal `VkCuModuleNVX`, `VkCuFunctionNVX`, fences, descriptor sets/layouts, and buffers at `vkDestroyDevice` (`VUID-vkDestroyDevice-device-05137`), leaking more on every `Configure`. Pass `enableGPUMemoryAllocation = false` so the engine owns/frees NRC's main buffers via VMA, and grow-only configure (never reconfigure on shrink or per UI slider drag).
- **Vulkan loss readback & reset limits:** Always pass `nullptr` for `QueryAndTrain`'s loss pointer (status 4 `cudaMemcpyAsync` unsupported on Vulkan); note `Configure(requestReset = true)` leaves learned weights intact in 0.16 and NRC training is non-deterministic run-to-run (compare NRC views numerically, not bit-for-bit).

---

## 5. Verification & Exit Criteria

- **Validation:** 0 errors, 0 warnings across every toggle combination and preset switch (`NRC` ↔ `SHaRC` ↔ `Off`, `Raw 1-Bounce` ↔ `ReSTIR GI` ↔ `Off`, `DLSS-RR` ↔ `Accumulation`).
- **Energy & accuracy:** Side-by-side capture of `NRC` vs `SHaRC` vs 8-bounce `Accumulation` on Sponza confirms accurate indirect illumination and zero fireflies/NaNs.
- **Performance:** Release GPU timings (validation OFF) recorded for every lighting/GI pass and preset on RTX 5070.
