# M0 — Preparations: Isolated Testing Module, PBR Asset Suite & Validation Profiles

**Parent:** [README.md](./README.md) · **Normative:** [engine_spec.md §14, §16](../../docs/engine_spec.md) · **Test Assets:** `gltf/2.0/` (Khronos glTF 2.0 Sample Assets), `models/Sponza/`, Bistro (M8)

## 1. Goal

Build a **clean, strictly isolated verification & validation foundation** *before* M1 lands so every milestone (`M1`–`M8`) is automatically verified for:
1. **PBR correctness** across the curated `gltf/2.0/` material & geometry test suite (and convergence against multi-bounce Accumulation ground truth from M3+).
2. **Temporal stability** (detecting DLSS-RR boiling/clumping, confetti, fireflies, and NRD accumulation lag / ghosting from M3+).
3. **Vulkan validation cleanliness** under two dedicated, automated layer profiles (**Full CPU-centric validation** excluding ARM/IMG, and **GPU-AV only**), with clean logging rules (**Debug: console + file**, **Release: file only**, **all severities except `info`**).

**Strict architectural boundary:** All test harnesses, pose scripts, image capture, metrics, and benchmark runners live in a **separate `engine_checks` shared library** (`src/checks/`, opt-in via `-DENGINE_BUILD_CHECKS=ON`) — **never** inside `engine_core` or `engine_render`.

---

## 2. Logical Sub-Steps

### M0.1 — Dual-Sink Debug Logging, File-Only Release Logging & Severity Filtering
- **Files:** `src/static_headers/logger.{hpp,cpp}`, `src/core/vk_device.cpp`, `src/main.cpp`, `CMakeLists.txt`
- **Work:**
  1. **Unified logging policy:**
     - **Debug (`CMAKE_BUILD_TYPE=Debug`):** Log simultaneously to **both console (`stdout_color_sink_mt`) AND `logs/engine.log`** (`basic_file_sink_mt`, rotating previous run to `logs/engine.prev.log`, unbuffered/flush-on-line so crashes lose nothing). Do not hijack stdout away from the terminal in Debug; use `spdlog` multi-sink + `VK_EXT_debug_utils` callback routing into the logger so both engine logs and Vulkan validation messages appear in the console and in `logs/engine.log` at the same time.
     - **Release (`CMAKE_BUILD_TYPE=Release` / `RelWithDebInfo`):** Log to **file only** (`logs/engine.log`, keeping `logs/engine.prev.log`, redirecting `stdout`/`stderr` + OS std handles via `redirectStdStreamsToLogFile()` so Vulkan layers and third-party libraries also write only to the file with zero console output).
  2. **Vulkan debug messenger severity (`src/core/vk_device.cpp`):**
     - Enable **all severities excluding `info`**:
       - `messageSeverity`: `eError | eWarning` (drop `eVerbose` and `eInfo`).
       - `messageType`: `eGeneral | eValidation | ePerformance`.
     - Route `Device::debugCallback` through `logError` (for `eError`) and `logInfo`/`logWarn` (wait: add `logWarn` / `logWarnAt` to `logger.hpp` for `eWarning` and `ePerformance`!) so every Vulkan validation message is timestamped, severity-tagged, and captured in both console + file (Debug) or file only (Release).
     - Support runtime enable via `ENGINE_VALIDATION=1` (or external `VK_INSTANCE_LAYERS` / vkconfig) so `Device` attaches the debug messenger whenever validation layers are active.
- **Exit check:** Running Debug prints colored logs + Vulkan validation messages to console *and* writes identical lines to `logs/engine.log`; running Release writes only to `logs/engine.log` with clean severity tags (`error`, `warn`, `perf` — zero `info` spam).

### M0.2 — Dedicated Vulkan Validation Profiles (CPU-Centric & GPU-AV Only)
- **Files:** `tools/validation/vk_layer_settings_cpu.txt` (new), `tools/validation/vk_layer_settings_gpuav.txt` (new), `tools/run_validation.ps1` (new)
- **Verified against:** `C:/VulkanSDK/1.4.363.1/Bin/VkLayer_khronos_validation.json`
- **Work:**
  1. **Profile A — CPU-Centric Validation (`tools/validation/vk_layer_settings_cpu.txt`):**
     All CPU-side validation enabled, excluding ARM and IMG vendor checks, with GPU-AV off and all severities except `info`:
     ```ini
     khronos_validation.validate_core = true
     khronos_validation.check_image_layout = true
     khronos_validation.check_command_buffer = true
     khronos_validation.check_object_in_use = true
     khronos_validation.check_query = true
     khronos_validation.check_shaders = true
     khronos_validation.stateless_param = true
     khronos_validation.object_lifetime = true
     khronos_validation.thread_safety = true
     khronos_validation.unique_handles = true
     khronos_validation.legacy_detection = true
     khronos_validation.legacy_detection_mode = ONLY_SUPPORTED
     khronos_validation.validate_sync = true
     khronos_validation.syncval_full_validation = true
     khronos_validation.syncval_record_time_validation = true
     khronos_validation.syncval_shader_accesses_heuristic = true
     khronos_validation.syncval_load_op_after_store_op_validation = true
     khronos_validation.syncval_message_extra_properties = true
     khronos_validation.validate_best_practices = true
     khronos_validation.validate_best_practices_nvidia = true
     khronos_validation.validate_best_practices_amd = true
     khronos_validation.validate_best_practices_arm = false
     khronos_validation.validate_best_practices_img = false
     khronos_validation.gpuav_enable = false
     khronos_validation.report_flags = error,warn,perf
     khronos_validation.debug_action = VK_DBG_LAYER_ACTION_CALLBACK
     ```
  2. **Profile B — GPU-AV Only (`tools/validation/vk_layer_settings_gpuav.txt`):**
     Pure GPU-Assisted Validation with every CPU-side check disabled, all severities except `info`:
     ```ini
     khronos_validation.validate_core = false
     khronos_validation.stateless_param = false
     khronos_validation.object_lifetime = false
     khronos_validation.thread_safety = false
     khronos_validation.validate_sync = false
     khronos_validation.validate_best_practices = false
     khronos_validation.validate_best_practices_nvidia = false
     khronos_validation.validate_best_practices_amd = false
     khronos_validation.validate_best_practices_arm = false
     khronos_validation.validate_best_practices_img = false
     khronos_validation.gpuav_enable = true
     khronos_validation.gpuav_shader_instrumentation = true
     khronos_validation.gpuav_descriptor_checks = true
     khronos_validation.gpuav_post_process_descriptor_indexing = true
     khronos_validation.gpuav_buffer_address_oob = true
     khronos_validation.gpuav_mesh_shading = true
     khronos_validation.gpuav_validate_trace_ray = true
     khronos_validation.gpuav_vertex_attribute_fetch_oob = true
     khronos_validation.gpuav_shader_sanitizer = true
     khronos_validation.gpuav_shared_memory_data_race = true
     khronos_validation.gpuav_buffers_validation = true
     khronos_validation.gpuav_indirect_draws_buffers = true
     khronos_validation.gpuav_indirect_dispatches_buffers = true
     khronos_validation.gpuav_indirect_trace_rays_buffers = true
     khronos_validation.gpuav_buffer_copies = true
     khronos_validation.gpuav_copy_memory_indirect = true
     khronos_validation.gpuav_index_buffers = true
     khronos_validation.gpuav_acceleration_structures_builds = true
     khronos_validation.gpuav_ray_tracing_buffers_consistency = true
     khronos_validation.report_flags = error,warn,perf
     khronos_validation.debug_action = VK_DBG_LAYER_ACTION_CALLBACK
     ```
     *Note:* `tools/run_validation.ps1 -Mode gpuav` automatically sets `ENGINE_DGC=0` so GPU-AV avoids the SDK `1.4.363.1` VVL crash on `INDIRECT_BINDABLE` shader objects (`C-E1-3`).
  3. **Profile C — Clean Performance Run (`-Mode clean`):**
     Forces `VK_LOADER_LAYERS_DISABLE=~all~` and `VK_KHRONOS_VALIDATION_GPUAV_ENABLE=false`, and asserts `logs/engine.log` contains zero validation output (fails loudly if Vulkan Configurator is overriding layers!).
  4. **Validation Log Gate (`tools/run_validation.ps1`):**
     - Launches `engine.exe` with `VK_LAYER_SETTINGS_PATH` pointing to the chosen profile (works identically whether triggered via CLI or imported into Vulkan Configurator).
     - Parses `logs/engine.log` for any `VUID-*`, `SYNC-HAZARD-*`, `BestPractices-*`, `UNASSIGNED-*`, or `Validation Error/Warning` line.
     - Matches only an explicit, commented allowlist of known unfixable external messages (`BestPractices-NVIDIA-CreateImage-Depth32Format` for reverse-Z, NGX `C-H1-2`, NRC `C-G3-3`, `VK_EXT_opacity_micromap` `C-T-2`), and exits non-zero on **any** unexpected message.
- **Exit check:** `tools/run_validation.ps1 -Mode cpu` and `-Mode gpuav` both run against Sponza on the current `pbr` branch and exit `0` with 0 unexpected validation messages.

### M0.3 — Isolated `engine_checks` Shared Library (`src/checks/`)
- **Files:** `CMakeLists.txt` (`option(ENGINE_BUILD_CHECKS "..." OFF)`), `src/checks/CMakeLists.txt` (new), `src/checks/check_harness.{hpp,cpp}` (new), `src/checks/check_readback.{hpp,cpp}` (new), `src/checks/check_suite_pbr.cpp` (new), `src/core/vk_engine.{hpp,cpp}` (single opaque hook)
- **Strict isolation rules:**
  1. `engine_checks` is a **separate `SHARED` library** (`src/checks/CMakeLists.txt`), built **only** when `-DENGINE_BUILD_CHECKS=ON`, reusing `engine_pch` (`REUSE_FROM engine_pch`).
  2. Dependency direction is strictly one-way: `engine_checks` → `engine_core` / `engine_scene` / `engine_render` (read-only observers + existing runtime toggles/settings). **`engine_core` and `engine_render` NEVER include any header from `src/checks/` and NEVER link `engine_checks`.**
  3. `engine_runtime` (`Engine`) includes only `src/checks/check_harness.hpp` under `#if ENGINE_BUILD_CHECKS` and invokes 3 thin lifecycle hooks:
     - `afterInit(EngineCheckContext&)` — parses `ENGINE_CHECK=<runner>` (returns immediately / zero overhead when unset).
     - `beforeFrame()` — applies deterministic camera pose, debug view, lighting preset, or model load/unload step for the current test case.
     - `afterFrame()` — captures linear HDR or swapchain readback (`DeviceOnly` → `HOST_CACHED` buffer, `stb_image_write.h` PNG / float stats), accumulates metrics, and requests clean exit when the suite finishes.
  4. **Deterministic test execution:** Supports fixed resolution (`ENGINE_WINDOW_SIZE=1280x720` or `2560x1440`), fixed frame seed, fixed camera pose, and automatic exit with pass/fail summary + exit code (`0` pass, `1` fail) so any suite runs unattended from CLI.

### M0.4 — Curated `gltf/2.0/` PBR Test Suite (`PbrSuiteCheck`)
- **Files:** `src/checks/pbr_asset_cases.hpp` (new), `src/checks/check_suite_pbr.cpp` (new)
- **Scope:** Curated manifest of real assets verified in `gltf/2.0/`, grouped by what each asset validates so every PBR feature has a dedicated, minimal test case (never bloating into 100 redundant models):

| Group | Assets in `gltf/2.0/` | What It Verifies |
|---|---|---|
| **Core Metallic-Roughness & BRDF** | `MetalRoughSpheres`, `MetalRoughSpheresNoTextures`, `DamagedHelmet` | 2D metallic × roughness grid, GGX energy conservation, Fresnel grazing response, textured vs factor-only parity |
| **Normals, Tangents & Winding** | `NormalTangentTest`, `NormalTangentMirrorTest`, `NegativeScaleTest`, `TwoSidedPlane` | MikkTSpace TBN, mirrored UV handedness, negative-determinant winding flip, double-sided normal flip |
| **UVs, Transforms & Encoding** | `MultiUVTest`, `TextureTransformTest`, `TextureTransformMultiTest`, `TextureEncodingTest`, `TextureSettingsTest`, `VertexColorTest` | UV0/UV1 routing, precomputed 2×3 `GpuUvMatrix`, sRGB vs linear decode, sampler wrap/filter modes, vertex colors |
| **Alpha & OMM** | `AlphaBlendModeTest` | `OPAQUE`, `MASK` cutoffs (`0.25/0.5/0.75`), `BLEND` 1.0 `0.5` cutout, raster vs OMM ray silhouette parity (M5) |
| **PBR-Next KHR Extensions** | `UnlitTest`, `EmissiveStrengthTest`, `SpecGlossVsMetalRough`, `SpecularTest`, `ClearCoatTest`, `ClearcoatSphere`, `SheenChair`, `SheenCloth`, `IridescenceDielectricSpheres`, `IridescenceMetallicSpheres` | All sparse `GpuMaterialExtension` fields + `KHR_materials_pbrSpecularGlossiness` parity + HDR emissive triangle lights (M6) |
| **Lights & Instancing** | `LightsPunctualLamp`, `SimpleInstancing` | `KHR_lights_punctual` attenuation/spot/point shading + `EXT_mesh_gpu_instancing` *(note: `DirectionalLight` has inverted sphere winding per `C-F2-3`, excluded from shadow-acne checks)* |
| **Transmission (1.0 Fallback / Future)** | `TransmissionTest`, `AttenuationTest` | Verifies clean 1.0 fallback without NaNs/crashes; ready for §15 path-traced transmission |
| **Full Scenes** | `models/Sponza`, Bistro (M8) | Multi-bounce GI, OMM foliage, emissive cafés, culling, VRAM budget, temporal stability & FPS |

- **M0 baseline run:** Immediately loads every asset in the manifest, verifies 0 loader/upload/validation errors, checks non-black/finite output, and saves labeled reference PNGs (`build/checks/<suite>/<case>_<view>.png`).

### M0.5 — Progressive Milestone Check Plug-Ins (Unlocked M1 → M8, Built Only When Needed)
Keep M0 lean (YAGNI — do not write stub runners for unbuilt passes!). Define only the clean `ICheckRunner` interface in `src/checks/check_harness.hpp` now, and plug each focused runner into `engine_checks` inside its own milestone:

| Milestone | Runner Added to `engine_checks` | Metrics & Gates |
|---|---|---|
| **M0** | `AssetSuiteCheck` | Loads all curated `gltf/2.0/` PBR assets + Sponza; 0 load/upload errors; CPU-validation & GPU-AV-only sweeps clean |
| **M1** | `CullMotionCheck` | Occlusion on vs off pixel parity; `IndirectCount` vs `DGC` bit-parity; unjittered motion vectors `< 0.1 px` error on static/pan/entity-move; `BaseColor` / `WorldNormals` / `MetallicRoughness` / `Emissive` / `Depth` / `HiZPyramid` captures across `gltf/2.0/` |
| **M2 / M5** | `RtParityCheck` | Compares raster `visBuffer` cluster/triangle IDs against PTLAS primary ray hits (`RtClusters`) across opaque + OMM alpha-tested assets (bounded 1-micro-triangle `alpha-edge` tolerance on cutouts) |
| **M3 / M4 / M6** | `PbrConvergenceCheck` | Compares live presets (**Our Default**, **RTXDI DI+GI**, **Solis-Like**) × (`NRC` / `SHaRC` / `Off`) against static 8-bounce `Accumulation` ground truth: `|mean bias|`, 16×16 tile `p90`, 0 NaNs/Infs, emissive MIS single-count check |
| **M3 / M4 / M6** | `TemporalStabilityCheck` *(Boiling & Ghosting Detector)* | Over ≥ 300 static & panning frames on Sponza & Bistro: (1) per-pixel temporal `std / mean` (confetti/noise), (2) **8×8 & 16×16 tile-mean temporal variance** (directly catches DLSS-RR/ReSTIR **boiling / swimming patches**), (3) **light/shadow step-response curve** (frames to reach 95% of target after light toggle/move — directly catches **NRD accumulation lag / ghosting**) |
| **M8** | `BenchRunner` | Release build (`windows-clang-release`), validation OFF, P0 clocks, ≥ 300 frames rolling avg per pass + VRAM budget + overflow counts across all presets & A/B toggles |

---

## 3. Verification & Exit Criteria (M0 Complete)

- [ ] **Logging:** Debug logs simultaneously to color console + `logs/engine.log`; Release logs to `logs/engine.log` only; Vulkan debug messenger reports `error`, `warn`, `perf` (excludes `info`).
- [ ] **Validation profiles:** `tools/run_validation.ps1 -Mode cpu` (all CPU checks ON, ARM/IMG OFF, GPU-AV OFF) and `-Mode gpuav` (GPU-AV ONLY, all CPU checks OFF, `ENGINE_DGC=0`) both exit `0` with 0 unexpected messages on Sponza and `gltf/2.0/` PBR suite.
- [ ] **Clean isolation:** `ENGINE_BUILD_CHECKS=OFF` builds with zero `src/checks/` code compiled or linked; `engine_core` and `engine_render` have zero dependency on `engine_checks`.
- [ ] **PBR baseline:** `ENGINE_CHECK=pbr_suite` loads and renders the curated `gltf/2.0/` PBR asset suite cleanly, producing deterministic PNGs and a pass/fail summary report.
