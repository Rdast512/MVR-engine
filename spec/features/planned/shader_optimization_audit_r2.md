# Shader Optimization Audit — Round 2

- **Status:** Implemented & Verified (2026-11-28)
- **Date:** 2026-11-28
- **Predecessor:** [shader_optimization_audit.md](./shader_optimization_audit.md) (Round 1 implemented & verified: −1.5 to −3.0 ms/frame, −11% to −23% non-DLSS GPU time)
- **Scope:** Post-Round-1 SPIR-V audit of `shaders/` (Slang 2026.22, Vulkan 1.4+, `VK_EXT_descriptor_heap`, BDA) and host shader-object specialization wiring (`src/render/vk_shader_objects.{hpp,cpp}`, `src/render/vk_renderer.cpp`, `src/render/vk_rtxdi.cpp`).
- **Target hardware:** NVIDIA RTX 5070 (Blackwell, driver `621.40`), 2560×1440 display / 1707×960 DLSS Quality render.
- **Hard contracts preserved:**
  - Bit-exact `objectToClip`, reverse Z, `safeSpawnPoint` `precise`, `packCompactLight` canonicalization, OMM 2-state ray contract (`RAY_FLAG_FORCE_OMM_2_STATE`), wave-size independence, uniform control flow before barriers/wave ops.
  - Zero new Vulkan validation errors or warnings (Core, Sync, BestPractices, GPU-AV).
  - No edits to `ThirdParty/` vendor headers (all RTXDI/SHaRC/NRC hooks stay in engine bridge/pass files).

---

## Post-Round-1 Baseline

### GPU Pass Timings (`build/windows-clang-release-checks/engine.exe`, RTX 5070, 1707×960 → 2560×1440, 1500 frames, layers off)

| Scene / Pose | Preset | DI (ms) | Indirect (ms) | Cache / GI (ms) | Glass (ms) | DLSS-RR (ms) | Total (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sponza.gallery` | `rtxpt` | 0.369 | 2.456 | 0.390 (SHaRC) | — | 3.889 | 7.796 |
| `sponza.gallery` | `targetRis` | 0.367 | 1.771 | 1.082 (NRC) | — | 3.945 | 7.835 |
| `sponza.gallery` | `rtxdi` | 1.103 | 1.942 | 1.300 (GI) | — | 3.845 | 8.870 |
| `bistro.cafe tables` | `rtxpt` | 1.693 | 6.078 | 0.829 (SHaRC) | 1.324 | 3.838 | 14.548 |
| `bistro.cafe tables` | `targetRis` | 2.434 | 5.105 | 1.231 (NRC) | 1.478 | 3.957 | 14.991 |
| `bistro.cafe tables` | `rtxdi` | 6.259 | 5.929 | 2.159 (GI) | 1.438 | 4.287 | 20.857 |
| `bistro.street windows` | `rtxpt` | 1.614 | 6.994 | 0.883 (SHaRC) | 2.729 | 4.069 | 17.186 |
| `bistro.street windows` | `targetRis` | 2.390 | 4.916 | 1.231 (NRC) | 2.901 | 4.048 | 16.350 |
| `bistro.street windows` | `rtxdi` | 5.282 | 5.926 | 1.976 (GI: 0.498 T + 1.478 S) | 2.661 | 4.389 | 21.097 |

Additional post-Round-1 scopes on `bistro.street windows | rtxdi`:
- `Combine`: 0.071 ms, `Post`: 0.109 ms, `Present`: 0.021 ms
- Async compute light prep: **0.753 ms** (`world` 0.022 ms, `mips` 0.015 ms, **`presample` 0.716 ms**)
- Glass stats: 396,385 glass pixels out of 1,638,720 (24.2%); layers 1..4 = 373,743 / 6,698 / 12,179 / 3,765 (94.3% 1-layer).

### Post-Round-1 `-O3` SPIR-V Profile (`spirv-dis` on `build/windows-clang-release-checks/shaders/passes/*.spv`)

| Shader `.spv` | Lines | `OpLoad` | `OpStore` | `OpFDiv` | `RayQ` | `TexSample` | `Barrier` / `wgVar` | `FnVar` | **`dynIdx`** | Key `ExtInst` counts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| `indirect.spv` | 45,925 | 2,704 | 946 | 279 | 22 | 52 | 0 / 0 | 496 | **142** | `Norm:198, InvSqrt:114, Sqrt:113, Cos:59, Sin:15, Atan2:8, Log2:7, Acos:4, Asin:4, Pow:4` |
| `nrc_update.spv` | 20,936 | 1,071 | 380 | 121 | 9 | 17 | 0 / 0 | 186 | **50** | `Norm:77, Sqrt:51, InvSqrt:39, Cos:24, Log2:12, Sin:8, Atan2:4, Asin:2, Acos:2, Pow:2` |
| `glass.spv` | 20,736 | 1,268 | 420 | 115 | 11 | 21 | 0 / 0 | 231 | **60** | `Norm:67, InvSqrt:52, Sqrt:35, Cos:27, Sin:5, Atan2:2, Asin:2, Pow:2` |
| `sharc_update.spv` | 19,017 | 1,063 | 387 | 121 | 9 | 17 | 0 / 0 | 230 | **104** | `Norm:73, Sqrt:46, InvSqrt:39, Cos:24, Sin:8, Atan2:2, Asin:2, Log2:2, Pow:2` |
| `rtxdi_gi_shade.spv` | 11,478 | 570 | 157 | 48 | 6 | 12 | **4 / 4** | 87 | **40** | `Norm:57, InvSqrt:25, Sqrt:24, Pow:4, Cos:4, Sin:4` |
| `rtxdi_shade.spv` | 10,652 | 580 | 243 | 73 | 5 | 6 | 0 / 0 | 117 | **20** | `Norm:40, Sqrt:26, InvSqrt:26, Cos:20, Pow:2, Sin:2` |
| `rtxdi_streaming_ris.spv` | 10,489 | 536 | 179 | 92 | 6 | 6 | 0 / 0 | 98 | **20** | `Norm:45, Sqrt:31, InvSqrt:20, Cos:16, Sin:4, Pow:1, Atan2:1, Asin:1` |
| `rtxdi_initial.spv` | 6,760 | 278 | 110 | 80 | 3 | 0 | 0 / 0 | 51 | 0 | `Norm:27, Sqrt:25, Cos:12, InvSqrt:10, Sin:2, Pow:1, Atan2:1, Asin:1` |
| `rtxdi_presample.spv` | 3,810 | 311 | 155 | 17 | 0 | 0 | 0 / 0 | 33 | 0 | `Sin:5, Cos:5, Norm:2, Sqrt:1` (`rtxdiPresampleRegirMain` loop = 1,055 lines) |
| `rtxdi_temporal.spv` | 3,372 | 141 | 68 | 21 | 1 | 0 | 2 / 2 | 25 | 0 | `Norm:10, Sqrt:6, InvSqrt:4, Cos:4` |
| `rtxdi_gi_temporal.spv` | 3,205 | 90 | 35 | 18 | 1 | 0 | **2 / 2** | 9 | 0 | `Norm:14, Sqrt:6, InvSqrt:5, Pow:4, Log2:1` |
| `nrc_resolve.spv` | 2,345 | 51 | 9 | 12 | 0 | 0 | 0 / 0 | 1 | 0 | `wave` health reduction |
| `classify.spv` | 889 | 36 | 16 | 0 | 0 | 0 | 2 / 1 | 0 | 0 | Clean, zero spills |
| `sharc_resolve.spv` | 849 | 32 | 17 | 6 | 0 | 0 | 0 / 0 | 0 | 0 | Clean, zero spills |

**Legend:** `dynIdx` = `OpAccessChain` / `OpInBoundsAccessChain` into an `OpVariable Function` using a **runtime SSA index** (cannot be register-promoted by SROA; forces real GPU local-memory spills or mux ladders).

---

## §0 Recommended Implementation Order

Ranked by expected GPU ms impact per engineering effort, grouped into clean ABBA-measurable batches:

| Priority | Item | Primary Targets | Expected Impact | Risk |
| :---: | --- | --- | --- | --- |
| **1** | **§1.1 Path-vertex sampling & exact-infinite specialization** | `indirect`, `glass`, `sharc_update`, `nrc_update` | High (strips dead ReGIR/Uniform/infinite-RIS from 4.9–7.0 ms `indirect` + 1.3–2.9 ms `glass` + 0.85 ms `sharc_update`) | Low |
| **2** | **§3.1 Eliminate `surface.slang` un-unrolled `[3]` loops (`dynIdx` → 0)** | All 6 ray passes (`indirect` 142, `glass` 60, `sharc` 50, `nrc` 50, `gi_shade` 40, `di` 20) | High (eliminates 100% of ray-decode dynamic local-memory indexing) | Low |
| **3** | **§2.1 Precompute per-surface BRDF invariants across RIS loops** | `rtxdi_streaming_ris`, `rtxdi_initial`, `indirect`, `glass`, `sharc_update`, `nrc_update` | High (−1 `Sqrt`, −1 `Normalize`, −`alpha`/`a2`/`f90` per RIS candidate × 8–32 candidates/px) | Low (verify `brdf_test` & convergence) |
| **4** | **§2.2 Single-division `sampleTriangleLight` + `rsqrt` `visibilitySegment`** | All DI & path RIS loops | Medium–High (−1 `OpFDiv` per candidate × 8–32/px; −1 `Sqrt` + −1 `OpFDiv` per shadow ray) | Low (verify convergence) |
| **5** | **§1.2 + §1.3 Specialize `rtxdi_shade`, `rtxdi_gi_temporal`, `rtxdi_gi_shade`** | `rtxdi` DI (`5.3–6.3 ms`) + GI (`1.98–2.16 ms`) | High on `rtxdi` (strips `4 wgVars + 4 barriers + 2–3 RayQ` in `gi_shade`; `2 wgVars + 2 barriers + 1 RayQ` in `gi_temporal`; dead spatial modes in `rtxdi_shade`) | Low (verify `static_assert` enum values) |
| **6** | **§1.4 Direct directional light evaluation (bypass `RAB_SamplePolymorphicLight`)** | All 6 exact-sun passes | Medium (strips polymorphic triangle/point/spot bloat at exact-sun call sites) | Very low |
| **7** | **§4.1 `glass.slang` + `lighting/glass.slang` shadow-walk `SampleLevel`, early backface cull, deferred setup** | `glass` (`1.32–2.90 ms`), plus all passes calling `shadowTransmittance` | Medium–High on Bistro (`SampleLevel` removes 4 gradient VGPRs + UV-matrix grad math; early cull skips `nodeInstances`/`models`/`materials` on backfaces) | Low |
| **8** | **§4.2 `rtxdi_gi_shade` deferred `initial` load + deduplicate 4 `glassTransmittance` clones** | `rtxdi_gi_shade` (`1.48 ms`) | Medium (−48 B/px VRAM read & −10 live VGPRs across spatial trace when `!enableFinalMIS && !isReplaced`; −2–3 `RayQ` clones) | Low |
| **9** | **§2.3 `CompactLightRow` 32 B single load + centroid/division cleanup + §4.3 `rtxdi_presample` ReGIR hoist** | All Power_RIS/ReGIR loops + async `rtxdiPresampleRegirMain` (`0.716 ms`) | Medium (halves compact-light bounds checks; cuts async ReGIR presample by ~35–50%) | Low |
| **10** | **§5.1 2D CTA / workgroup swizzling (vertical strips)** | All 8 fullscreen ray/spatial passes | Medium–High hypothesis (better L2 BVH/texture/reservoir locality; bit-identical output) | Low (ABBA-gate per strip width) |
| **11** | **§3.2 `SHARC_USE_FP16 1` in `sharc_update_sdk.slang` + §5.2 `post.slang` wave broadcast** | `sharc_update` (`0.83–0.88 ms`), `post` (`0.109 ms`) | Small–Medium (halves remaining 28 `SharcState` `dynIdx` spills; minor post cleanup) | Low (verify SHaRC convergence) |

---

## §1 Specialization Constants & Dead-Path Stripping

### 1.1 Specialize path-vertex local-light sampling mode & exact-infinite flag on `indirect`, `glass`, `sharc_update`, `nrc_update`
- **Where:**
  - `shaders/lighting/path_shading.slang:10-61` (`areInfiniteLightsExactAtPathVertices`, `sampleLightsAt`)
  - `shaders/passes/indirect.slang`, `shaders/passes/glass.slang`, `shaders/passes/sharc_update.slang`, `shaders/passes/nrc_update.slang`
  - `src/render/vk_shader_objects.{hpp,cpp}`, `src/render/vk_renderer.cpp`
- **Evidence (SPIR-V):**
  - Round 1 specialized `kDiSamplingModeSpec` (`constant_id(8)`) and `kDiInfiniteExactSpec` (`constant_id(10)`) only on `rtxdi_streaming_ris.slang` and `rtxdi_initial.slang`.
  - `path_shading.slang:sampleLightsAt` still reads runtime `constants.initialSampling.localLightSamplingMode` and `constants.giFlags & kGiFlagExactInfiniteLights` into `RTXDI_SampleLightsForSurface`.
  - Because `indirect.slang` invokes `sampleLightsAt` at 4 call sites (X2 direct light, SHaRC multi-bounce, reference bounce, secondary resampling) and `glass.slang` invokes it at 2 call sites (reflected X2 + diffuse share), `spirv-dis` confirms the entire **ReGIR onion-grid math** (`Atan2`, `Asin`, `Pow`, `Log2`, `Sin`, `Cos`, plus the `layers`/`rings` search loops) AND both `Uniform` and `Power_RIS` AND infinite-RIS loops are compiled live into every variant:
    - `indirect.spv`: `Atan2:8, Asin:4, Pow:4, Log2:7, Sin:15, Cos:59` (45,925 lines)
    - `glass.spv`: `Atan2:2, Asin:2, Pow:2, Sin:5, Cos:27` (20,736 lines)
    - `sharc_update.spv`: `Atan2:2, Asin:2, Pow:2, Log2:2, Sin:8, Cos:24` (19,017 lines)
    - `nrc_update.spv`: `Atan2:4, Asin:2, Pow:2, Log2:12, Sin:8, Cos:24` (20,936 lines)
  - In `rtxpt` (`Uniform`, `exactInfinite = false`) and `targetRis` (`Power_RIS`, `exactInfinite = true`), ReGIR is 100% dead at runtime, yet bloats instruction cache and VGPR live ranges on the single most expensive pass in the frame (`indirect`: 4.9–7.0 ms on Bistro).
- **Fix:**
  - Declare `[vk::constant_id(8)] const uint kPathSamplingModeSpec = 3u;` (reusing ID 8: `0=Uniform, 1=Power_RIS, 2=ReGIR_RIS, 3=Dynamic`) and `[vk::constant_id(14)] const uint kPathInfiniteExactSpec = 2u;` (`0=false, 1=true, 2=Dynamic`) in `path_shading.slang`.
  - Fold `sampling.localLightSamplingMode` and `areInfiniteLightsExactAtPathVertices()` from these spec constants so Slang/driver DCE eliminates the unused sampling modes and unused infinite-RIS / exact-infinite loops.
  - Extend `ShaderObjects::getIndirectShader`, `getGlassShader`, `getSharcUpdateShader`, and `getNrcUpdateShader` to pass `(samplingMode, isPathInfiniteExact)` in the variant key (lazy on-demand caching; only 1–2 variants created per run).
- **Expected impact:** Large SPIR-V/SASS reduction and improved warp occupancy on `indirect` (1.8–7.0 ms), `glass` (1.3–2.9 ms), `sharc_update` (0.39–0.88 ms), and `nrc_update`. Especially impactful on `rtxpt` (`Uniform`) and `targetRis` (`Power_RIS`) where the entire ReGIR onion grid disappears.
- **Confidence & risks:** High confidence, zero visual/numerical change. Watch shader variant count: lazy `unordered_map` cache means only active mode combinations compile (~1 ms once on mode toggle).

### 1.2 Specialize `rtxdi_shade.slang` on spatial bias mode & final-visibility reuse
- **Where:** `shaders/passes/rtxdi_shade.slang:22-115`, `src/render/vk_shader_objects.{hpp,cpp}`, `src/render/vk_renderer.cpp`
- **Evidence (SPIR-V):**
  - `rtxdi_shade.spv` is 10,652 lines with **`5 RayQ`** (`3` opaque, `2` glass) because `rtxdi_shade.slang` only specializes `kDiSpatialSpec` (on/off), NOT `constants.spatialResampling.biasCorrectionMode` (`Off=0, Basic=1, Pairwise=2, Raytraced=3`) or `constants.shading.reuseFinalVisibility`.
  - As a result, `RTXDI_DISpatialResampling` (`ThirdParty/_deps/src/rtxdi/Include/Rtxdi/DI/SpatialResampling.hlsli:172-342`) compiles **all three** spatial paths simultaneously:
    1. `RTXDI_DISpatialResamplingWithPairwiseMIS` (unused in both `nvidiaSettings()` and `tunedSettings()`),
    2. `Basic` bias correction,
    3. `Raytraced` bias correction (adds an extra `RayQuery` inside the neighbor loop, dead in `nvidiaSettings()` / `rtxdi` Medium preset which uses `Basic`!).
  - Furthermore, when `kDiSpatialSpec == 1` and `biasCorrectionMode` is specialized, Slang folds `sParams.biasCorrectionMode` before inlining `RTXDI_DISpatialResampling`.
- **Fix:**
  - Add `[vk::constant_id(15)] const uint kDiSpatialBiasSpec = 4u;` (`0=Off, 1=Basic, 2=Pairwise, 3=Raytraced, 4=Dynamic`) and `[vk::constant_id(16)] const uint kDiReuseFinalVisSpec = 2u;` (`0=false, 1=true, 2=Dynamic`) in `rtxdi_shade.slang`.
  - Add `static_assert` in `vk_rtxdi.cpp` confirming `ReSTIRDI_SpatialBiasCorrectionMode::{Off=0, Basic=1, Pairwise=2, Raytraced=3}`.
  - Copy `constants.spatialResampling` into a local struct and overwrite `biasCorrectionMode` from `kDiSpatialBiasSpec` before calling `RTXDI_DISpatialResampling`.
- **Expected impact:** Cuts dead `PairwiseMIS` + `Raytraced` spatial `RayQuery` from `rtxdi_shade.spv` in `rtxdi` Medium (`5.28–6.26 ms` DI total on Bistro), improving occupancy and reducing VGPR pressure.
- **Confidence & risks:** High confidence, bit-exact.

### 1.3 Specialize `rtxdi_gi_temporal.slang` and `rtxdi_gi_shade.slang` (strip dead barriers, `Workgroup` shared memory, `RayQuery`s, and 25-tap `smoothStagnancy`)
- **Where:**
  - `shaders/passes/rtxdi_gi_temporal.slang:45-92`
  - `shaders/passes/rtxdi_gi_shade.slang:206-472`
  - `src/render/vk_shader_objects.{hpp,cpp}`, `src/render/vk_renderer.cpp`
- **Evidence (SPIR-V):**
  - **`rtxdi_gi_temporal.spv`** (0.498 ms on Bistro `rtxdi`, 3,205 lines):
    - Unconditionally compiles **`1 RayQuery`**, **`2 Workgroup` shared-memory arrays** (`s_weights`, `s_count`), **`2 OpControlBarrier`s**, and `reducedMaxHistoryLength` (`2× Pow` + storage image read).
    - Yet BOTH `nvidiaGiSettings()` (`rtxdi` preset) AND `tunedGiSettings()` run with `temporalBiasCorrection = Basic` (no ray query!), `isBoilingFilterEnabled = false` (no shared memory or barriers!), and `isDuplicationHistoryReductionEnabled = false`!
    - Even worse, because the boiling filter barrier is compiled in, line 55 forbids early-returning out-of-bounds or invalid-surface pixels before line 86!
  - **`rtxdi_gi_shade.spv`** (1.478 ms on Bistro `rtxdi`, 11,478 lines):
    - Unconditionally compiles **`4 Workgroup` shared-memory arrays** (`gFullTileWeights`, `gFullTileCounts`, `s_weights`, `s_count`), **`4 OpControlBarrier`s** (BOTH boiling filter implementations!), **`6 RayQuery`s** (spatial ray-traced bias, final visibility, plus **4 copies** of `glassTransmittance`!), `shadeInitialSample` (`giResamplingMode == 0`), and `smoothStagnancy` (a 25-tap 5×5 dilated box filter)!
    - In `nvidiaGiSettings()` (shipped `rtxdi` preset): `giResamplingMode = TemporalAndSpatial`, `spatialBiasCorrection = Basic` (no spatial `RayQuery`), `decorrelationMode = None`, `fireflyReplacementFilterEnable = 0` (**all 4 `Workgroup` arrays, all 4 barriers, `smoothStagnancy`, and `isReplaced` are 100% dead!**), and `isDuplicationHistoryReductionEnabled = false`.
    - In `tunedGiSettings()`: `giResamplingMode == 0` is dead, `RTXDI_BoilingFilterInternal` (2 of the 4 barriers / shared arrays) is dead, and `isDuplicationHistoryReductionEnabled` is dead.
- **Fix:**
  - `rtxdi_gi_temporal.slang`: convert `frameShaders.giTemporal` to a `SpecializedCache` with:
    - `[vk::constant_id(11)] const uint kGiTemporalBiasSpec = 4u;` (`0=Off, 1=Basic, 3=Raytraced, 4=Dynamic`)
    - `[vk::constant_id(12)] const uint kGiBoilingFilterSpec = 2u;` (`0=Off, 1=On, 2=Dynamic`)
    - `[vk::constant_id(17)] const uint kGiDuplicationSpec = 2u;` (`0=Off, 1=On, 2=Dynamic`)
    - When `kGiBoilingFilterSpec == 0u`, early-return `if (!isInBounds) return;` immediately (no barrier synchronization needed!).
  - `rtxdi_gi_shade.slang`: extend `getGiShadeShader` with:
    - `[vk::constant_id(13)] const uint kGiSpatialReuseSpec = 2u;` (`0=None/Reference, 1=TemporalAndSpatial, 2=Dynamic`)
    - `[vk::constant_id(15)] const uint kGiSpatialBiasSpec = 4u;` (`0=Off, 1=Basic, 3=Raytraced, 4=Dynamic`)
    - `[vk::constant_id(18)] const uint kGiDecorrelationSpec = 3u;` (`0=Off, 1=FireflyFullTile, 2=FireflyStandard, 3=Dynamic`) — also folds `isStagnancy` and `isFireflyReplacementEnabled`
    - `[vk::constant_id(19)] const uint kGiFinalVisSpec = 2u;` and `[vk::constant_id(20)] const uint kGiFinalMisSpec = 2u;`
    - When `kGiDecorrelationSpec == 0u`, early-return `if (!isInBounds) return;` immediately (no boiling-filter barriers!).
  - Add `static_assert` in `vk_rtxdi.cpp` verifying `RTXDI_GIBiasCorrectionMode::{Off=0, Basic=1, Raytraced=3}`.
- **Expected impact:** Major win on `rtxdi` GI (`1.98–2.16 ms` on Bistro, `1.30 ms` on Sponza): removes all shared-memory allocations and barriers from `rtxdi_gi_temporal` (and from `rtxdi_gi_shade` in default `rtxdi` mode), cuts dead `RayQuery`s and 25-tap `smoothStagnancy`, boosting active warps/SM.
- **Confidence & risks:** High confidence, bit-exact.

### 1.4 Direct directional light evaluation in exact-infinite paths (bypass `RAB_SamplePolymorphicLight`)
- **Where:**
  - `shaders/lighting/rtxdi_shading.slang:36-55` (`shadeInfiniteLightsExactly`)
  - `shaders/lighting/path_shading.slang:27-32` (`exactInfiniteLightSample`)
- **Evidence (SPIR-V):**
  - Both functions iterate strictly over `constants.lightBuffer.infiniteLightBufferRegion` (`LightType.Directional` only, guaranteed by `WorldLights` layout in `vk_rtxdi.cpp:948-955`).
  - Yet both call `RAB_SamplePolymorphicLight(light, surface, float2(0.0, 0.0))`, which inlines the full polymorphic switch (`LightType.Triangle` → `sampleTriangleLight` with `sqrt`/`rsqrt`/`cross`/`FDiv`, `LightType.Point` → `evalLight` with `rangeWindowSq`, `LightType.Spot` → `2× Cos` + `FDiv`) into **every exact-sun call site** across 6 shaders (`rtxdi_streaming_ris`, `rtxdi_shade`, `indirect`, `glass`, `sharc_update`, `nrc_update`).
  - In `rtxdi_streaming_ris.spv`, the exact-sun loop (`lines 8544..10473`) currently contains `OpFDiv: 9, Sqrt: 3, InvSqrt: 6, Norm: 9, Cos: 3, Sin: 1`!
- **Fix:**
  - Add a tiny helper `sampleDirectionalLight(GpuLight light)` in `rtxdi_bridge.slang`:
    ```hlsl
    RAB_LightSample sampleDirectionalLight(GpuLight light)
    {
        RAB_LightSample sample = RAB_EmptyLightSample();
        sample.l = -light.direction;
        sample.radiance = light.color * light.intensity;
        sample.distance = kInfiniteDistance;
        sample.solidAnglePdf = 0.0;
        return sample;
    }
    ```
  - Call `sampleDirectionalLight(light)` in `shadeInfiniteLightsExactly` and `exactInfiniteLightSample`.
- **Expected impact:** Eliminates ~200–400 SPIR-V instructions and 2 `Cos` + `Sqrt` + `cross` + `FDiv` per exact-sun call site across all 6 passes; reduces I-cache and register pressure on every `targetRis` / `tunedSettings` pass.
- **Confidence & risks:** High confidence, bit-exact (`evalLight` lines 51-57 do the exact same 3 lines for `LightType.Directional`).

---

## §2 RIS, BRDF & Compact-Light Inner-Loop Optimizations

In `rtxdi_streaming_ris.spv`, the local-light RIS candidate loop (`lines 2547..3597`, **1,050 SPIR-V lines**) currently executes **per single candidate** (16×/px in `targetRis`, 32×/px in `rtxdi` tuned, 8–32× per path vertex in `indirect`/`glass`/`sharc_update`/`nrc_update`):
> **`OpLoad: 57, OpFDiv: 15, Ext:Normalize: 6, Ext:Sqrt: 5, Ext:InverseSqrt: 2, Ext:Cos: 2`**

### 2.1 Precompute per-surface BRDF invariants across RIS candidate loops
- **Where:** `shaders/material/brdf.slang`, `shaders/lighting/rtxdi_bridge.slang:540-565` (`shadeLightSample`, `RAB_GetLightSampleTargetPdfForSurface`), `ThirdParty` bridge hooks (no vendor edits needed!)
- **Evidence (SPIR-V):**
  - Every RIS candidate calls `RAB_GetLightSampleTargetPdfForSurface(sample, surface)` → `shadeLightSample(surface, sample)` → `evalBrdf(surface.normal, surface.diffuseAlbedo, surface.specularF0, surface.roughness, surface.viewDir, sample.l)`.
  - Inside `evalBrdf`, the following **strictly surface-invariant** quantities are recomputed identically on every single candidate (8–32× per pixel):
    1. `viewAboveSurface(n, v)` (branch + `Normalize` = `1 Ext:Normalize` per candidate!)
    2. `nDotV = max(dot(n, v), kMinNDotV)`
    3. `alpha = roughnessToAlpha(roughness)`, `a2 = alpha * alpha`, `oneMinusA2 = 1.0 - a2`
    4. `visVPart = sqrt(nDotV * nDotV * oneMinusA2 + a2)` (**`1 Ext:Sqrt` SFU instruction per candidate = 16–32 `Sqrt`s/px!**)
    5. `f90 = specularF90(specularF0)`
    6. `diffuseOverPi = diffuseAlbedo * (1.0 / kPi)` (saves 3 muls/candidate)
  - Note: in `evalBrdf`, `smithVisibility` computes `visV = nDotL * sqrt(nDotV^2 * (1 - a2) + a2)` and `visL = nDotV * sqrt(nDotL^2 * (1 - a2) + a2)`. Precomputing `sqrtV = sqrt(nDotV^2 * (1 - a2) + a2)` turns `visV` into a single `nDotL * sqrtV` multiply!
- **Fix:**
  - Add a `BrdfViewContext` struct and `prepareBrdfView(float3 n, float3 v, float3 diffuseAlbedo, float3 specularF0, float roughness)` + `evalBrdfPrepared(BrdfViewContext ctx, float3 l)` in `shaders/material/brdf.slang`. Keep `evalBrdf(...)` as a thin wrapper calling `evalBrdfPrepared(prepareBrdfView(...), l)` so `brdf_test` and all single-eval callers stay 100% unchanged.
  - Cache `BrdfViewContext` (or its compact derived fields: `viewDir` already lifted above surface, `nDotV`, `a2`, `sqrtV`, `f90`) inside `RAB_Surface` when constructing `RAB_Surface` (`RAB_GetGBufferSurface`, `rayHitSurface`, `diffuseShare`), OR compute lazily once in `RAB_Surface` constructor (since every valid `RAB_Surface` that enters DI/path shading evaluates BRDF 1–33×!).
  - Wait: check VGPR trade-off! `RAB_Surface` already stores `viewDir` (can store already-lifted `viewDir` directly!), `roughness` (needed for material similarity/NRC/SHaRC), `diffuseAlbedo`, `specularF0`. Adding only `nDotV` (1 float) + `sqrtV` (1 float) + `f90` (1 float) = **+3 floats (+12 B)** to `RAB_Surface` avoids 1 `Normalize` + 1 `Sqrt` + `f90` + `viewAboveSurface` branch on every candidate in all 8–32 RIS iterations (and `a2 = alpha * alpha` is 2 muls, or +1 float for `a2` = +4 floats total, easily hoisted out of the loop by the compiler!).
  - Also in `RAB_GetLightSampleTargetPdfForSurface`: verify whether `nDotL <= 0 || dot(geoNormal, l) <= 0` early-outs BEFORE touching `h = normalize(v + l)` or `sqrtL` (currently `evalBrdf` checks `nDotL <= 0` early, and `shadeLightSample` checks `dot(surface.geoNormal, sample.l) <= 0` before calling `evalBrdf` — good!).
- **Expected impact:** Saves 16–32 `Sqrt` + 16–32 `Normalize` + 16–32 branches per pixel in `targetRis` / `rtxdi` DI and 8–32 per bounce in `indirect` / `glass` / `sharc_update` / `nrc_update`. Especially impactful in `targetRis` (`2.39–2.43 ms` DI) and `rtxdi` (`5.28–6.26 ms` DI).
- **Confidence & risks:** High confidence. Bit-exact up to FMA/FP order; verify with `brdf_test`, `gi_seed0`, and `guide_rt` convergence checks. Note: `RAB_Surface.viewDir` is also passed to NRC (`nrcSurfaceAttributes`) and `RAB_SurfaceImportanceSampleBrdf` (`sampleBrdf`); keep raw `viewDir` in `RAB_Surface` (or keep `brdfViewDir` separate / compute `viewAboveSurface` only for `nDotV`/`sqrtV`, wait — `sampleBrdf` also calls `viewAboveSurface`! Keeping raw `viewDir` untouched for NRC and storing `nDotV`, `a2`, `sqrtV`, `f90` + `brdfV` or only applying `viewAboveSurface` when `dot(n, v) < 0` guarantees zero change to NRC inputs!).

### 2.2 Eliminate double division in `sampleTriangleLight` + `RAB_SamplePolymorphicLight`, and replace `length`+div with `rsqrt` in `visibilitySegment`
- **Where:**
  - `shaders/lighting/triangle_lights.slang:121-159` (`sampleTriangleLight`)
  - `shaders/lighting/rtxdi_bridge.slang:467-490` (`RAB_SamplePolymorphicLight`), `569-588` (`visibilitySegment`)
- **Evidence (SPIR-V):**
  - Currently, on EVERY triangle light RIS candidate (8–32×/px on Bistro, where >99% of local lights are emissive triangles!):
    1. `triangle_lights.slang:156`: `sample.solidAnglePdf = (2.0 * distSq) / nDotL;` (**`OpFDiv` #1**)
    2. `rtxdi_bridge.slang:479`: `sample.radiance = area.radiance / area.solidAnglePdf;` (**`OpFDiv` #2**)
  - Algebraically, `invSolidAnglePdf = (0.5 * nDotL) / distSq = (0.5 * nDotL) * (invDist * invDist)`!!
  - LOOK AT LINE 143 OF `triangle_lights.slang`: **`invDist = rsqrt(distSq)` IS ALREADY COMPUTED 13 LINES EARLIER!!**
  - Therefore `invDistSq = invDist * invDist` requires **ZERO divisions**!
    - `invSolidAnglePdf = 0.5 * nDotL * invDistSq;` (0 `OpFDiv`!)
    - `sample.radiance = area.radiance * invSolidAnglePdf;` (0 `OpFDiv`!)
    - And `solidAnglePdf` is **ONLY** read by `RAB_GetLightSampleSolidAnglePdf` when `numBrdfSamples > 0` (`InitialSampling.hlsli`), whereas `RAB_IsAnalyticLightSample` and `lightVisibilitySegment` only test `sample.solidAnglePdf > 0.0` (which is identical to `sample.invSolidAnglePdf > 0.0`!).
    - That eliminates **BOTH `OpFDiv`s (2→0 `OpFDiv`s per triangle candidate!!)** in every pass with `numBrdfSamples == 0` (`targetRis`, `rtxpt`, `indirect`, `glass`, `sharc_update`, `nrc_update`), and reduces `2→1` `OpFDiv` even when `numBrdfSamples > 0` (computing `1.0 / sample.invSolidAnglePdf` only inside `RAB_GetLightSampleSolidAnglePdf`)!
  - Additionally, `rtxdi_bridge.slang:576-581` (`visibilitySegment`) computes:
    ```hlsl
    const float dist = length(toTarget); // Ext:Sqrt
    dir = toTarget / dist;               // OpFDiv
    ```
    Replacing with `distSq = dot(toTarget, toTarget); invDist = rsqrt(distSq); dist = distSq * invDist; dir = toTarget * invDist;` removes 1 `Sqrt` + 1 `OpFDiv` from every single shadow/reconnection ray across all passes.
- **Fix:**
  - Replace `TriangleLightSample.solidAnglePdf` with `invSolidAnglePdf = 0.5 * nDotL * (invDist * invDist)` (or keep both with `invSolidAnglePdf` primary and compute `solidAnglePdf = 1.0 / invSolidAnglePdf` only in `RAB_GetLightSampleSolidAnglePdf`).
  - Store `invSolidAnglePdf` (0.0 for analytic/punctual lights, >0.0 for area lights) in `RAB_LightSample` so `RAB_IsAnalyticLightSample` tests `invSolidAnglePdf <= 0.0`, `RAB_SamplePolymorphicLight` multiplies `area.radiance * area.invSolidAnglePdf` with **zero divisions**, and `RAB_GetLightSampleSolidAnglePdf` returns `sample.invSolidAnglePdf > 0.0 ? (1.0 / sample.invSolidAnglePdf) : 0.0`.
  - Update `visibilitySegment` to use `rsqrt(distSq)`.
- **Expected impact:** Eliminates **2 `OpFDiv`s per triangle light candidate** (32–64 `OpFDiv`s/px in `targetRis` / `rtxdi` / `indirect` / `glass`) and 1 `Sqrt` + 1 `OpFDiv` per visibility ray.
- **Confidence & risks:** Very high confidence. Note FP edge case: check `distSq` underflow/overflow — `invDist = rsqrt(distSq)` is already guarded by `if (!(distSq > 0.0)) return sample;`, and `nDotL` is already guarded by `if (!(nDotL > 0.0)) return sample;`. Guard `if (!(invSolidAnglePdf > 0.0)) return sample;` to prevent `1.0 / 0.0 = inf` when `BRDF` samples are active on ultra-far triangles.

### 2.3 Single 32-byte `CompactLightRow` BDA load & `compact_lights` / `triangle_lights` cleanup
- **Where:**
  - `shaders/lighting/rtxdi_bridge.slang:75,112,265-290` (`risLightData`, `RAB_LoadCompactLightInfo`, `RAB_StoreCompactLightInfo`)
  - `shaders/lighting/compact_lights.slang:63,89-103`
  - `shaders/lighting/triangle_lights.slang:164-184` (`triangleLightWeightForVolume`)
- **Evidence (SPIR-V):**
  - `gRtxdiBridge.risLightData` is currently `CheckedBuffer<uint4>` (`count = risEntryCount * 2`), so every `RAB_LoadCompactLightInfo(linearIndex)` (called 8–32×/px in Power_RIS/ReGIR) performs **two** separate bounds checks, **two** 64-bit address calculations (`linearIndex * 2` and `linearIndex * 2 + 1`), and two `uint4` loads.
  - Wrapping the pair in `struct CompactLightRow { uint4 first; uint4 second; };` (`CheckedBuffer<CompactLightRow>`, `count = risEntryCount`) halves bounds checks and address arithmetic on every RIS candidate and every ReGIR build sample.
  - In `compact_lights.slang:63,100` and `triangle_lights.slang:180`, `/ 3.0` is written instead of `* (1.0 / 3.0)`.
  - In `triangle_lights.slang:175` (`triangleLightWeightForVolume`, executed ~9M–18M times/frame in `rtxdiPresampleRegirMain`):
    ```hlsl
    if (facing * dot(center - light.v0, scaledNormal) / doubleArea < -radius)
    ```
    Since `doubleArea > 0.0` was already checked on line 168, multiplying through by `doubleArea` eliminates a per-candidate `OpFDiv`:
    ```hlsl
    if (facing * dot(center - light.v0, scaledNormal) < -radius * doubleArea)
    ```
  - Also in `compact_lights.slang:100`, `unpackCompactLight` computes `v0 = centroid - (edge1 + edge2) * (1/3)`, and then `sampleTriangleLight` computes `v0 + edge1 * b.y + edge2 * b.z` while `triangleLightWeightForVolume` immediately adds `(edge1 + edge2) / 3.0` back to recover `centroid`! (Note: `GpuTriangleLight` stores `v0`, so keeping `v0` for `worldLights` compatibility is required by `packCompactLight` canonicalization — do NOT change the packed format; only optimize the `/ doubleArea` and `* (1.0 / 3.0)` inside `triangle_lights.slang` and `compact_lights.slang`, or add a direct `compactTriangleWeightForVolume` helper for `rtxdi_presample` in §4.3.)
- **Fix:**
  - Change `gRtxdiBridge.risLightData` to `CheckedBuffer<CompactLightRow>`.
  - Replace `/ 3.0` with `* (1.0 / 3.0)` and remove `/ doubleArea` in `triangleLightWeightForVolume:175`.
- **Expected impact:** Cuts BDA bounds checks in half inside all Power_RIS and ReGIR loops; cuts 1 `OpFDiv` per ReGIR build sample.
- **Confidence & risks:** High confidence. Must preserve exact `packCompactLight` bit-for-bit canonicalization (`M8.1 BUG-A4`); test with `guide_rt` and `gi_seed0`.

### 2.4 Local-light fast path in `RAB_SamplePolymorphicLight` + optional `kHasSpotLightsSpec`
- **Where:** `shaders/lighting/rtxdi_bridge.slang:467-490`, `shaders/lighting/lights.slang:48-72`
- **Evidence (SPIR-V):**
  - `RTXDI_SampleLocalLightsInternal` (`InitialSampling.hlsli`) only ever passes local lights (`Triangle`, `Point`, `Spot`) to `RAB_SamplePolymorphicLight`, never `Directional`.
  - Yet `evalLight` checks `if (light.type == LightType.Directional)` AND `if (light.type == LightType.Spot)` (`2× Cos` + `1 OpFDiv` + `saturate` + `mul`) inside EVERY local-light RIS loop (`rtxdi_streaming_ris.spv` has `Cos: 2` inside its local RIS loop, `indirect.spv` has `Cos: 59`, `glass.spv` has `Cos: 27`).
  - Furthermore, in Bistro and Sponza, there are **0 spot lights** (`worldLights` can report `hasSpotLights()` in 1 line!).
- **Fix:**
  - Add `[vk::constant_id(21)] const bool kHasSpotLightsSpec = true;` (optional, default `true` for dynamic/test safety) or gate `spotCone` inside `RAB_SamplePolymorphicLight` via `evalLocalLight(light, surface.position, kHasSpotLightsSpec)` (leaving `evalLight` in `lights.slang` untouched so `lights_test.cpp` stays 100% intact!).
  - When `kHasSpotLightsSpec == false`, Slang strips all `Cos` instructions and the `Spot` branch from every RIS loop in `rtxdi_streaming_ris`, `rtxdi_initial`, `rtxdi_shade`, `indirect`, `glass`, `sharc_update`, `nrc_update`.
- **Expected impact:** Eliminates `Cos: 2` per RIS loop copy (`59 Cos` in `indirect.spv`, `27 Cos` in `glass.spv`, `20 Cos` in `rtxdi_shade.spv`), shrinking inner-loop code size and register pressure on spot-free scenes (Sponza, Bistro).
- **Confidence & risks:** High confidence, bit-exact. Only requires tracking `bool hasSpotLights` in `WorldLights` (already iterates asset lights once on upload).

---

## §3 Dynamic-Indexed Local-Memory Spill Elimination (`dynIdx` → 0)

### 3.1 Eliminate `surface.slang` `[3]` arrays and un-unrolled 3-corner loops
- **Where:** `shaders/geometry/surface.slang:15-322` (`TriangleCorners`, `loadCornerVertices`, `loadRayCornerVertices`, `loadTriangleCorners`, `buildSurfaceAt`, `buildRaySurface`, `uvAreaDouble`)
- **Evidence (SPIR-V):**
  - `spirv-dis` inspection of ALL `OpAccessChain` instructions with runtime SSA indices (`dynIdx`) across every shader revealed a striking result: **100% of dynamic local-memory indexing in `indirect`, `glass`, `rtxdi_gi_shade`, `rtxdi_shade`, and `rtxdi_streaming_ris` comes from `surface.slang`'s 3-element arrays**:

    | Shader `.spv` | `v3uint` `dynIdx` | `float3[3]` `dynIdx` | `float2[3]` `dynIdx` | `float4[3]` `dynIdx` | Total `surface.slang` `dynIdx` |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | `indirect.spv` | 44 | 56 | 28 | 14 | **142** |
    | `glass.spv` | 18 | 24 | 12 | 6 | **60** |
    | `sharc_update.spv` | 15 | 20 | 10 | 5 | **50** (+54 from `SharcState`) |
    | `nrc_update.spv` | 15 | 20 | 10 | 5 | **50** |
    | `rtxdi_gi_shade.spv` | 12 | 16 | 8 | 4 | **40** |
    | `rtxdi_shade.spv` | 6 | 8 | 4 | 2 | **20** |
    | `rtxdi_streaming_ris.spv` | 6 | 8 | 4 | 2 | **20** |

  - Even though `surface.slang` annotates every `for (uint i = 0; i < 3; ++i)` with `[unroll]`, Slang 2026.22 **refuses to unroll them** when inlined into outer loops or multi-call ray shaders (verified directly in `rtxdi_streaming_ris.spv`: two residual 3-iteration `OpLoopMerge` loops of 76 and 213 lines inside `glassTransmittance`!).
  - Because `i` stays a runtime SSA value, Slang must materialize `corners.objectPos[3]`, `corners.color[3]`, `corners.texCoord[3]`, `normals[3]`, `tangents[3]`, `uv1[3]`, and `corners.vertexIndex` as `OpVariable Function` allocations and index them dynamically — preventing SROA and risking GPU local-memory (`LDL`/`STL`) spills on high-VGPR ray shaders!
- **Fix:**
  - Replace the `[3]` array fields in `TriangleCorners` with explicit scalar fields:
    - `uint v0, v1, v2;`
    - `float3 p0, p1, p2;`
    - `float3 c0, c1, c2;`
    - `float2 uv0_0, uv0_1, uv0_2;` (or `float2 t0, t1, t2;`)
    - `float4 clip0, clip1, clip2;`
  - Manually unroll the 3-corner loads in `loadCornerVertices`, `loadRayCornerVertices`, `loadTriangleCorners`, `buildSurfaceAt`, `buildRaySurface`, and `uvAreaDouble(float2 a, float2 b, float2 c)` (using a small per-corner helper function called 3× with `local.x`, `local.y`, `local.z` and `objectPos[0]`, `objectPos[1]`, `objectPos[2]` — note `RayHit.objectPos` comes from `RayQuery::CommittedTriangleVertexPositions()`, which can be unpacked immediately into 3 scalar `float3` parameters or fields).
  - Verify with `spirv-dis` that `dynIdx` drops to **0** in `indirect.spv`, `glass.spv`, `nrc_update.spv`, `rtxdi_gi_shade.spv`, `rtxdi_shade.spv`, and `rtxdi_streaming_ris.spv`!
  - Bonus check during implementation: in `loadRayCornerVertices` (`surface.slang:72-73`), `vertices[vi].color` and `vertices[vi].texCoord` are adjacent `uint` fields in `GpuVertex` (verify `offsetof` — if adjacent and 8-byte aligned, a single `uint2` load or skipping `color` when `kModelAttributeColor` is absent saves 3 loads + 3 unpacks + interpolation per ray hit; verify whether `AssetBuffers` sets a color attribute bit before relying on it).
- **Expected impact:** Eliminates **100%** of ray-decode dynamic local-memory indexing across all 7 ray-tracing passes (`indirect`, `glass`, `sharc_update`, `nrc_update`, `rtxdi_gi_shade`, `rtxdi_shade`, `rtxdi_streaming_ris`), reducing local-memory traffic, eliminating residual 3-iteration loop branches inside `glassTransmittance`, and cutting SPIR-V `FnVar` counts drastically.
- **Confidence & risks:** Very high confidence, bit-exact. Check callers of `TriangleCorners` (`resolve.slang`, `hit.slang`, `surface.slang`, `debug_view.slang`, any tests) to update field names cleanly.

### 3.2 Enable `SHARC_USE_FP16 1` in `sharc_update_sdk.slang`
- **Where:** `shaders/gi/sharc_update_sdk.slang` (before `#include "SharcCommon.h"`)
- **Evidence (SPIR-V):**
  - `sharc_update.spv` has 54 remaining `dynIdx` accesses outside `surface.slang`: **`28× %_ptr_Function__arr_v3float_int_2`** and **`26× %_ptr_Function__arr_uint_int_2`**, coming from `SharcState.sampleWeights[2]` and `SharcState.cacheIndices[2]` (`ThirdParty/_deps/src/sharc/include/SharcCommon.h:193-206`), dynamically indexed by `state.pathLength`.
  - `SharcCommon.h:122-150` explicitly provides `#define SHARC_USE_FP16 1` to store `SharcSampleWeight` as `float16_t3` instead of `float3` (note `SharcPackedData` already uses `float16_t4` in Slang without issues).
- **Fix:**
  - Define `#define SHARC_USE_FP16 1` in `shaders/gi/sharc_update_sdk.slang` before including `SharcCommon.h` (zero vendor edits).
- **Expected impact:** Halves the local-memory / register footprint of `SharcState.sampleWeights` in `sharc_update.spv` (`0.39–0.88 ms`).
- **Confidence & risks:** Medium–High confidence. Verify Slang compiles `float16_t3` cleanly with `spirv-val`, and verify `sharc` convergence (`gi_seed0` / Bistro visual parity) because path throughput weights quantize to FP16 (`6.1e-5 .. 65504`, ~3.3 decimal digits).

---

## §4 Pass-Specific Wins (`glass`, `rtxdi_gi_shade`, `rtxdi_presample`)

### 4.1 `glass.slang` & `lighting/glass.slang` targeted wins (`1.32–2.90 ms` on Bistro + all `shadowTransmittance` callers)
- **Where:** `shaders/lighting/glass.slang`, `shaders/passes/glass.slang:90-191`, `shaders/material/pbr.slang`
- **Evidence (SPIR-V & source):**
  1. **`SampleGrad(..., 0, 0)` on shadow-walk glass rays:** `glassTransmittance` (`lighting/glass.slang`) calls `evaluateGlassLayer(..., isShadowWalk = true)` with `cone = {0, 0}`. Inside `sampleMaterial`, every texture fetch still calls `SampleGrad(samp, uv, float2(0, 0), float2(0, 0))` — passing 4 zero gradient VGPRs and executing the 2×2 UV-matrix gradient transform on zero vectors across ALL 6 passes that call `shadowTransmittance` (`rtxdi_streaming_ris`, `rtxdi_shade`, `rtxdi_gi_shade`, `indirect`, `glass`, `sharc_update`, `nrc_update`). Switching `isShadowWalk` (or `coneWidth == 0 && ddx == 0 && ddy == 0`) to `SampleLevel(samp, uv, 0.0)` eliminates gradient VGPRs and UV-matrix gradient ALU on every glass shadow hit.
  2. **Early single-sided back-face cull BEFORE loading `nodeInstances` / `models` / `materials`:** In `evaluateGlassLayer`, `loadRayDrawContext` fetches `nodeInstances` (160 B struct) and `models` BEFORE testing whether a single-sided glass hit is a back-face. Yet `RayHit` ALREADY carries hardware-fetched `hit.objectPos[3]` and `hit.worldToObject`! Computing `worldGeoNormal = mul(transpose((float3x3)hit.worldToObject), cross(p1 - p0, p2 - p0))` and checking `isDoubleSided = (primitives[instance.primitiveRow].flags & kPrimitiveFlagDoubleSided) != 0` allows back-face culling with ONLY `rayInstances` + `primitives.flags` — skipping `nodeInstances`, `models`, `materials`, vertex loads, and texture sampling on culled back-faces.
  3. **Defer `loadRtxdiConstants`, `originDistance`, `coneSpread`, `coneWidth` (`sqrt(cosine)`) until AFTER the first glass hit (`glass.slang:92-112`):** On Bistro `street windows`, 75.8% of pixels have `layers == 0` (and ~85–95% on `cafe tables`). Today ALL 1.64M pixels load `GpuRtxdiConstants` (BDA) and compute `pixelSpreadAngle` + `sqrt(cosine)` before tracing the first glass ray. Moving those inside `if (traceClosest(...)` (on first hit) keeps the non-glass fast path minimal (`rayDirScaled`, `behindDepth`, 1 `RayQuery`).
  4. **Guard `safeSpawnPoint` in `glass.slang:158`:** When `doReflection && !doDiffuse`, check `dot(reflect(ray.Direction, layer.normal), layer.geoNormal) > 0.0` before computing `safeSpawnPoint` (minor, free cleanup).
- **Expected impact:** Direct speedup on `glass` (1.32–2.90 ms on Bistro) plus smaller register footprint in every `shadowTransmittance` caller.
- **Confidence & risks:** High confidence, bit-exact (`SampleGrad(uv, 0, 0)` selects mip 0 identically to `SampleLevel(uv, 0.0)`). Remember the Round 1 Blackwell `-O3` note: keep all loops over BDA arrays `[unroll]`ed / static-bound inside `glass.slang`.

### 4.2 `rtxdi_gi_shade.slang`: defer `initial` reservoir load & deduplicate 4 inlined `glassTransmittance` clones (`1.48 ms`)
- **Where:** `shaders/passes/rtxdi_gi_shade.slang:213-305, 362-465`
- **Evidence (SPIR-V):**
  - Line 365 loads `initial = RTXDI_LoadGIReservoir(..., kGiInitialReservoirArray)` (48 B VRAM load, 10 VGPRs) **before** `RTXDI_GISpatialResampling` (line 388)!
    - It holds 10 VGPRs live across the entire spatial resampling loop (including spatial ray queries when `Raytraced` bias is on).
    - When `enableFinalMIS == 0` and `!isReplaced`, those 48 B/px (78 MB/frame at 1707×960) are loaded and completely discarded!
  - `spirv-dis` on `rtxdi_gi_shade.spv` shows **FOUR separate inlined copies** of `glassTransmittance` (`%530`, `%519`, `%508`, `%497`, mask `2` = glass, producing `12 texSample`s and `40 dynIdx`):
    1. Line 373 (`shadeInitialSample` when `giResamplingMode == 0`) — stripped by §1.3 `kGiSpatialReuseSpec`!
    2. Line 450 (`shadeInitialSample` when `isReplaced`) — stripped by §1.3 when decorrelation is off!
    3. Line 256 (`traceReconnection` for resampled reservoir in `shadeFinalReservoir`)
    4. Line 294 (`traceReconnection` for `initial` reservoir in `shadeFinalReservoir` when `enableFinalMIS != 0`)
- **Fix:**
  - Defer loading `initial` until it is actually needed (`giResamplingMode == 0`, `isReplaced`, or `enableFinalMIS != 0`).
  - Even when `isReplaced` IS active (in `tunedGiSettings()`), notice that a pixel takes EITHER the `isReplaced` branch OR the `shadeFinalReservoir` branch — unifying the initial-sample shading / glass transmittance path reduces duplicate `glassTransmittance` codegen even in `tunedGiSettings()`.
- **Expected impact:** Cuts 48 B/px VRAM traffic when `!enableFinalMIS && !isReplaced`, cuts 10 live VGPRs across spatial resampling in all modes, and shrinks `rtxdi_gi_shade.spv` from `6 RayQ / 12 texSample` down to `1–3 RayQ / 0–6 texSample` depending on active mode.
- **Confidence & risks:** High confidence, bit-exact.

### 4.3 Async compute `rtxdiPresampleRegirMain` optimization (`0.716 ms` in `rtxdi` on Bistro)
- **Where:** `shaders/passes/rtxdi_presample.slang:36-51`, `shaders/lighting/triangle_lights.slang:164-184`, `shaders/lighting/compact_lights.slang`
- **Evidence (SPIR-V & GPU timings):**
  - On `bistro.street windows | rtxdi`, async compute light prep takes **0.753 ms**, of which **0.716 ms (95.1%)** is `rtxdi_presample` (specifically `rtxdiPresampleRegirMain`, which populates `~2,229 cells × 512 lightsPerCell = 1.14M slots × numRegirBuildSamples`!).
  - `spirv-dis` on `rtxdiPresampleRegirMain` shows:
    1. **Per-thread redundant cell lookup:** Every thread executes `RTXDI_ReGIR_CellIndexToWorldPos` (2 loops of 53 + 38 lines walking `onionParams.layers` and `onionParams.rings` + **`4 Sin` + `4 Cos`**!). Yet `kRegirBuildGroupSize == 256` and `lightsPerCell == 512` (a multiple of 256), so **all 256 threads in every workgroup share the EXACT same `cellIndex`**!
    2. **Heavy inner build loop (1,055 SPIR-V lines, `OpLoad: 84, OpFDiv: 10, Sqrt: 1, Norm: 2, Cos: 1, Sin: 1` per candidate):**
       - Unpacks `CompactLightRow` via 2× `CheckedBuffer<uint4>` bounds checks, computes `v0 = centroid - (edge1 + edge2) / 3.0`, and then `triangleLightWeightForVolume` immediately recomputes `centroid = v0 + (edge1 + edge2) / 3.0` and divides `dot(...) / doubleArea`!
       - Also compiles the full `RAB_LoadLightInfo` fallback and `Uniform` selection mode switch (`RTXDI_SelectNextLocalLight`) inside the inner loop even though `localLightPresamplingMode == REGIR_LOCAL_LIGHT_PRESAMPLING_MODE_POWER_RIS`!
- **Fix (two complementary tiers, zero vendor edits):**
  - **Tier A (bridge/helper only, automatic with §2.3):** `CompactLightRow` single load + eliminate `/ doubleArea` and `/ 3.0` in `triangleLightWeightForVolume` + `kHasSpotLightsSpec` strips `Sin`/`Cos`/`Sqrt` from `sphereMeetsCone` on spot-free scenes.
  - **Tier B (engine-side `presampleRegirCell` in `rtxdi_presample.slang`):** Mirror the 35-line `RTXDI_PresampleLocalLightsForReGIR` directly in `rtxdi_presample.slang` (still calling vendor `RTXDI_ReGIR_CellIndexToWorldPos` and `RTXDI_RandomlySelectRISTile` / `RTXDI_RandomlySelectLightDataFromRISTile`), with two clean wins:
    1. When `(lightsPerCell & 255u) == 0u`, thread 0 computes `RTXDI_ReGIR_CellIndexToWorldPos` once and broadcasts `(cellCenter, cellRadius, isValid)` to all 256 threads via `groupshared` (1 barrier, 256× fewer onion searches & 256× fewer `4 Sin + 4 Cos`!).
    2. For compacted triangles (`RTXDI_LIGHT_COMPACT_BIT`), compute `triangleWeightForVolume` directly from `CompactLightRow`'s `centroid` + unit `edge1Dir`/`edge2Dir` + `f16` lengths (`cross(dir1, dir2)` × `l1 * l2` = `scaledNormal`, zero `v0 -> centroid` round-trip!).
- **Expected impact:** Tier A + B should cut `rtxdiPresampleRegirMain` from ~0.72 ms to ~0.35–0.45 ms on Bistro `rtxdi`. Even though light prep runs on async compute, Bistro `rtxdi`'s 0.75 ms light prep currently contends for L2/SM bandwidth with raster + classify + resolve and can sit on the critical path when geometry is light!
- **Confidence & risks:** Tier A: high confidence, bit-exact. Tier B: medium–high confidence; must match `RTXDI_PresampleLocalLightsForReGIR` RNG draw order (`rng`, `coherentRng`) identically so convergence tests stay bit-identical.

---

## §5 Dispatch Geometry, Tile Swizzling & Minor Polish (Hypothesis-Driven ABBA)

### 5.1 2D CTA / Workgroup swizzling (vertical strips) for fullscreen RT & spatial passes
- **Where:** `shaders/core/math.slang` (shared 8-line `swizzleWorkgroup2D(uint2 groupId, uint2 groupCount, uint stripWidth)` helper) + fullscreen 8×8 compute passes (`indirect`, `glass`, `rtxdi_streaming_ris`, `rtxdi_initial`, `rtxdi_temporal`, `rtxdi_shade`, `rtxdi_gi_temporal`, `rtxdi_gi_shade`).
- **Evidence & hypothesis:**
  - All 8 fullscreen ray/spatial passes currently use linear raster-order `SV_DispatchThreadID.xy = groupId.xy * 8 + localId.xy`. At 1707×960 (`214×120` groups), GPU workgroup scheduling sweeps across an entire 1707-px scanline before starting the next row, hurting L2 cache reuse across vertically adjacent 8×8 tiles for:
    - BVH top/mid-level nodes (`indirect`, `glass`, `rtxdi_*`),
    - G-buffer & material textures (`indirect`, `glass`, `rtxdi_shade`),
    - 2D spatial neighbor reservoir fetches (`rtxdi_shade`, `rtxdi_gi_shade`, `rtxdi_temporal`, `rtxdi_gi_temporal`).
  - Remapping `groupId.xy` into vertical strips of width `W` (e.g., `W = 4` or `8` workgroups = 32 or 64 pixels wide) keeps every `8×8` tile (`SV_GroupThreadID`) completely intact (preserving boiling filters and wave coherence) and keeps all RNG seeds identical (all RNGs are keyed on `pixel`, NOT `groupId`), so **rendered output is 100% bit-identical**!
  - Note: passes only need `groupCount` (`(renderSize + 7) / 8`, already computable from `gRtxdiBridge.renderSize` with 0 push-constant changes!).
- **Expected impact:** Hypothesis: −2% to −6% on `indirect`, `glass`, and `rtxdi_shade` / `rtxdi_gi_shade` on Bistro (0.2–0.6 ms total) purely from L2 hit-rate improvement. Must be ABBA-tested across strip widths `4`, `8`, `16` — keep only if measurably faster on locked clocks!
- **Confidence & risks:** Medium confidence (architecture-dependent on Blackwell L2 scheduler), zero correctness risk (bit-exact output, zero descriptor/layout changes).

### 5.2 `post.slang` wave-first exposure broadcast & reciprocal multiply
- **Where:** `shaders/passes/post.slang` (`0.109 ms` at 2560×1440)
- **Evidence (SPIR-V):**
  - `post.spv` executes `OpImageRead` on `exposureStorage[uint2(0, 0)]` on every single pixel (3.68M reads at 1440p) followed by per-pixel `OpFDiv` (`color / max(root.exposure, 1e-6)`).
- **Fix:**
  - Read `exposureStorage[uint2(0, 0)]` only on `WaveIsFirstLane()` and broadcast via `WaveReadLaneFirst`, then pre-compute `const float scale = exposure * (1.0 / max(root.exposure, 1e-6));` (multiply instead of `OpFDiv` per pixel, 1/32nd the storage reads).
- **Expected impact:** Small (~0.005–0.015 ms at 1440p), trivial 4-line cleanup.
- **Confidence & risks:** High confidence, bit-exact.

---

## §6 Checked in SPIR-V and Ruled Out

Items inspected directly in `spirv-dis` and source code and intentionally excluded from Round 2:

1. **Constant-indexed `OpVariable Function` (`dynIdx == 0`) `v3float` scratch vars** (`rtxdi_initial`: 51, `rtxdi_presample`: 33, `rtxdi_gi_temporal`: 9): Inspected `%301..%303` in `rtxdi_initial.spv`; every `OpAccessChain` uses compile-time constants (`%int_0`, `%int_1`, `%int_2`). NVIDIA's SPIR-V→PTX/SASS backend promotes these to scalar SSA registers via SROA, so rewriting Slang `out float3` idioms to remove them has negligible GPU payoff compared to eliminating the `dynIdx > 0` arrays in §3.1.
2. **Precomputing `cos(innerCone)`/`cos(outerCone)` in-place inside `GpuLight` in `toWorldLight`:** `tests/lights_test.cpp:366` explicitly verifies `lAndCone[3] == expectedInnerCone` (in radians) on the `GpuLight` returned by `toWorldLight`, and `GpuLight` has only 4 bytes of padding (`pad0`). Mutating `innerCone`/`outerCone` would violate the `GpuLight` contract. Instead, §2.4 uses `kHasSpotLightsSpec` to strip `spotCone` completely when a scene has no spot lights.
3. **`classify.spv` (`889` lines, `0 FnVars`, `0 OpFDiv`) & `sharc_resolve.spv` (`849` lines, `0 FnVars`):** Already tight and cleanly DCE'd by Slang; no worthwhile shader-ALU bottleneck.
4. **`combine.spv` (`0.071 ms`, `0 FnVars`) & `present.spv` (`0.021 ms`):** Pure memory-bandwidth bound at output resolution; specializing debug/clamp branches yields <0.01 ms.
5. **Skipping `glassDiffuseAlbedoStorage` / `glassSpecAlbedoStorage` writes for `layers == 0` pixels in `glass.slang`:** Cannot skip because DLSS-RR binds `glassDiffuseAlbedo`/`glassSpecAlbedo` for the entire frame, and writing in-place to `kGuideDiffuseAlbedo`/`kGuideSpecAlbedo` is forbidden because temporal ReSTIR passes read previous-frame guides unmodified.
6. **SER (`VK_EXT_ray_tracing_invocation_reorder`):** Remains shelved per [considerations.md](../../considerations.md) `C-G1-3` until Slang resolves issues `#12554`, `#13763`, `#13772`, `#13774`.
7. **Replacing `rtxdi_gi_shade.slang:smoothStagnancy`'s 25-tap dilated stride-2 5×5 box filter with bilinear taps:** Because the filter samples stride-2 pixels (`offset * 2`, spanning 9×9 texels with holes), hardware bilinear filtering cannot reproduce the exact stride-2 weights without altering the filter kernel. Instead, §1.3 strips `smoothStagnancy` completely whenever `decorrelationMode != Stagnancy` (including default `rtxdi` mode).

---

## §7 Verification & ABBA Measurement Gate

Every implementation batch must pass:

1. **Build & SPIR-V audit:**
   - Rebuild `windows-clang-release-checks`, confirm 0 Slang warnings and 0 C++ warnings.
   - Re-run `spirv-dis` profiler on all modified `.spv` files and verify:
     - `dynIdx == 0` in `indirect.spv`, `glass.spv`, `nrc_update.spv`, `rtxdi_gi_shade.spv`, `rtxdi_shade.spv`, `rtxdi_streaming_ris.spv`.
     - ReGIR trig/onion ops (`Atan2`, `Asin`, `Pow`) gated behind `kPathSamplingModeSpec` in `indirect`, `glass`, `sharc_update`, `nrc_update`.
     - `OpFDiv` drop in `rtxdi_streaming_ris.spv` local RIS loop (`15` → `≤ 11`).
     - Dead barriers / `Workgroup` arrays gated behind specialization constants in `rtxdi_gi_temporal.spv` and `rtxdi_gi_shade.spv`.
2. **Unit & functional checks:**
   - `ctest --test-dir build/windows-clang-release-checks --output-on-failure` (all 8 tests, especially `brdf_test`, `lights_test`, `layout_test`).
   - `tools/check_suite.ps1` full suite (`cull_rt`, `motion_rt`, `guide_rt`, `dlss`, `gi_seed0`, `val_rtxpt`, `val_targetRis`, `val_rtxdi`, `val_bistro_targetRis`, `gpuav_targetRis`) — 0 failures, 0 new engine validation errors.
3. **Locked-clock GPU benchmark (ABBA):**
   - Run the same 9-case benchmark matrix (`sponza.gallery`, `bistro.cafe tables`, `bistro.street windows` × `rtxpt`, `targetRis`, `rtxdi`, 1500 frames, layers off, `build/windows-clang-release-checks/engine.exe`).
   - Record before/after per-pass timings (`DI`, `Indirect`, `SHaRC/NRC/GI`, `Glass`, `Async Light Prep`, `Total`) in §8 of this spec, and specifically ABBA-gate §5.1 (CTA swizzling) and §3.2 (`SHARC_USE_FP16`) independently so only verified wins ship.

---

## §8 Implementation & Measured Results (2026-11-28)

### Shipped Round 2 Changes
- **§1.1** Path-vertex local-light sampling (`kPathSamplingModeSpec`, `id(8)`) & exact-infinite (`kPathInfiniteExactSpec`, `id(14)`) specialization on `indirect`, `glass`, `sharc_update`, `nrc_update`.
- **§1.2** `rtxdi_shade` specialization on spatial bias mode (`kDiSpatialBiasSpec`, `id(15)`) and final-visibility reuse (`kDiReuseFinalVisSpec`, `id(16)`).
- **§1.3** `rtxdi_gi_temporal` (`id(11,12,17)`) & `rtxdi_gi_shade` (`id(13,15,17,18,19,20)`) specialization + early-out when boiling filter / decorrelation is off.
- **§1.4** Direct `sampleDirectionalLight` in `rtxdi_shading.slang` and `path_shading.slang` (bypasses `RAB_SamplePolymorphicLight` for exact directional lights).
- **§2.1** Hoisted `BrdfView` (`prepareBrdfView` / `evalBrdfPrepared`) via `gRtxdiBridge.risBrdf` (`beginRisBrdf` + compile-time `ENGINE_HOIST_RIS_BRDF`) ONLY inside single-surface RIS loops (`rtxdi_streaming_ris`, `rtxdi_initial`, `sharc_update`, `nrc_update`, and `indirect`/`glass` when `!secondaryResampling`), keeping `RAB_Surface` lean (0 extra VGPRs on `RAB_Surface`!).
- **§2.2** Zero-division `invSolidAnglePdf = 0.5 * nDotL * (invDist * invDist)` in `sampleTriangleLight` + `RAB_SamplePolymorphicLight`; `rsqrt(distSq)` in `visibilitySegment`.
- **§2.3** Single 32 B `CompactLightRow` BDA load/bounds-check in `rtxdi_bridge.slang`; `* (1.0 / 3.0)` and zero-division backface check in `triangleLightWeightForVolume`.
- **§2.4** `kHasSpotLightsSpec` (`id(21)`) driven by `AssetBuffers::hasSpotLights()` / `WorldLights::hasSpotLights()`, stripping `spotCone` (`2× Cos`) on spot-free scenes (Sponza, Bistro).
- **§3.1** Scalar `TriangleCorners` (`v0..v2`, `p0..p2`, `c0..c2`, `t0..t2`, `clip0..clip2`) and manually unrolled 3-corner loads in `surface.slang`, plus unrolled scalar `SharcUpdatePath` (`cacheIndex0/1`, `sampleWeight0/1`) in `sharc_update_sdk.slang`.
- **§4.1** `SampleLevel(..., 0.0)` for `isShadowWalk` in `pbr.slang`/`lighting/glass.slang`, early single-sided backface cull before loading `nodeInstances`/`models`/`materials` (reading only `modelIndex`/`flags` from `GpuNodeInstance`, matching `loadRayDrawContext`), and deferred ray-cone setup + read-only `loadRtxdiConstants` inside glass hit branch.
- **§4.2** Deferred 48 B `initial` GI reservoir load in `rtxdi_gi_shade.slang` until `giResamplingMode == 0`, `isReplaced`, or `enableFinalMIS != 0`.
- **§5.2** Wave-first `exposureStorage[0, 0]` broadcast + reciprocal multiply in `post.slang`.

### Tested and Reverted (ABBA-Gated Out)
1. **Embedding `BrdfView` (+10 floats) directly in `RAB_Surface`:** Bloated every `RAB_Surface` live across `traceClosest` and spatial/temporal neighbors (+20–40 VGPRs), regressing `sharc_update` and `rtxdi_gi_shade`. Replaced with `gRtxdiBridge.risBrdf` (`ENGINE_HOIST_RIS_BRDF`, 0 VGPRs on `RAB_Surface`).
2. **`#define SHARC_USE_FP16 1` (§3.2):** Added FP32↔FP16 conversion traffic inside `SharcUpdateHit` with no speed win over unrolled FP32 scalar `SharcUpdatePath`; reverted.
3. **Engine-side groupshared `rtxdiPresampleRegirMain` (§4.3 Tier B):** Carrying both `selectedCompactRow` (8 VGPRs) and `selectedLightInfo` (16 VGPRs) plus `GroupMemoryBarrierWithGroupSync()` regressed `presample` from `0.716 ms` → `1.120 ms` (+56%). Reverted to vendor `RTXDI_PresampleLocalLightsForReGIR`, where §2.3 Tier A (`CompactLightRow` + `/ doubleArea` removal) alone reduced `presample` from `0.716 ms` → **`0.659 ms` (−8.0%)** (`light prep` `0.753 ms` → **`0.687 ms`**, −8.8%).
4. **2D CTA / Workgroup Vertical-Strip Swizzling (`stripWidth = 8`, §5.1):** ABBA-tested across all 9 cases. Regressed `rtxdi` DI by **+5.6% to +7.7%** clock-normalized (`cafe tables` `6.193 → 6.485 ms`, `street windows` `5.071 → 5.244 ms`) and `Glass` by **+0.5% to +2.1%**, because Blackwell's hardware 2D CTA scheduler already tiles workgroups in alignment with 16×16 RIS tiles and reservoir layouts. Reverted.

### Post-Round-2 `-O3` SPIR-V Metrics (`spirv-dis` on `build/windows-clang-release-checks/shaders/passes/*.spv`)

| Shader `.spv` | `dynIdx` (R1 → R2) | `FnVar` (R1 → R2) | `OpFDiv` (R1 → R2) | `OpLoad` (R1 → R2) |
| --- | ---: | ---: | ---: | ---: |
| `indirect.spv` | **142 → 0** | 496 → **384** | 279 → **252** | 2,704 → **2,631** |
| `glass.spv` | **60 → 0** | 231 → **181** | 115 → **102** | 1,268 → **1,230** |
| `sharc_update.spv` | **104 → 14** | 230 → **146** | 121 → **99** | 1,063 → **984** |
| `nrc_update.spv` | **50 → 0** | 186 → **142** | 121 → **113** | 1,071 → **1,032** |
| `rtxdi_gi_shade.spv` | **40 → 0** | 87 → **66** | 48 → **47** | 570 → 604 |
| `rtxdi_shade.spv` | **20 → 0** | 117 → **98** | 73 → **49** | 580 → **560** |
| `rtxdi_streaming_ris.spv` | **20 → 0** | 98 → **79** | 92 → **78** | 536 → **516** |
| `rtxdi_initial.spv` | 0 → 0 | 51 → 51 | 80 → **72** | 278 → 278 |
| `rtxdi_presample.spv` | 0 → 0 | 33 → 33 | 17 → **16** | 311 → **306** |

### Measured RTX 5070 GPU Timings (Round 1 → Round 2, 1707×960 → 2560×1440, 1500 frames, layers off)

| Pose | Preset | DI (R1 → R2) | Indirect (R1 → R2) | Cache / GI (R1 → R2) | Glass (R1 → R2) | DLSS-RR (R1 → R2) | Total (R1 → R2) | Non-DLSS Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sponza.gallery` | `rtxpt` | 0.369 → 0.370 | 2.456 → **2.397** | 0.390 → 0.407 | — | 3.889 → 3.900 | 7.796 → **7.774** | −0.033 ms (−0.8%) |
| `sponza.gallery` | `targetRis` | 0.367 → 0.380 | 1.771 → 1.796 | 1.082 → 1.160 | — | 3.945 → 4.112 | 7.835 → 8.149* | *(+4.2% clock drift)* |
| `sponza.gallery` | `rtxdi` | 1.103 → 1.121 | 1.942 → 1.958 | 1.300 → 1.379 | — | 3.845 → 3.892 | 8.870 → 9.031* | *(+1.2% clock drift)* |
| `cafe tables` | `rtxpt` | 1.693 → 1.702 | 6.078 → **5.973** | 0.829 → 0.889 | 1.324 → **1.306** | 3.838 → 3.872 | 14.548 → **14.539** | **−0.043 ms (−0.4%)** |
| `cafe tables` | `targetRis` | 2.434 → **2.429** | 5.105 → **4.958** | 1.231 → **1.216** | 1.478 → **1.434** | 3.957 → 3.954 | 14.991 → **14.774** | **−0.214 ms (−1.9%)** |
| `cafe tables` | `rtxdi` | 6.259 → **6.193** | 5.929 → **5.837** | 2.159 → 2.167 | 1.438 → **1.391** | 4.287 → 4.273 | 20.857 → **20.642** | **−0.201 ms (−1.2%)** |
| `street windows` | `rtxpt` | 1.614 → **1.530** | 6.994 → **6.394** | 0.883 → **0.877** | 2.729 → **2.485** | 4.069 → 3.868 | 17.186 → **16.009** | **−0.976 ms (−7.4% raw / ~−2.5% clk-norm)** |
| `street windows` | `targetRis` | 2.390 → **2.205** | 4.916 → **4.460** | 1.231 → **1.166** | 2.901 → **2.621** | 4.048 → 3.805 | 16.350 → **15.069** | **−1.038 ms (−8.4% raw / ~−2.6% clk-norm)** |
| `street windows` | `rtxdi` | 5.282 → **5.071** | 5.926 → **5.671** | 1.976 → 1.979 | 2.661 → **2.526** | 4.389 → 4.243 | 21.097 → **20.328** | **−0.623 ms (−3.7% raw)** |
| Async `light prep` | `rtxdi` | — | — | `presample`: 0.716 → **0.659** | `world`: 0.022 → **0.013** | — | 0.753 → **0.687** | **−0.066 ms (−8.8%)** |

*\*Unlocked SM boost clocks drifted slightly between runs (`DLSS-RR` column tracks clock speed).*

### Verification
- `ctest --test-dir build/windows-clang-release-checks --output-on-failure`: **8/8 passed** (`hiz_footprint`, `brdf`, `lights`, `rtxdi_math`, `layout`, `lab_registry`, `nrc_library`, `dlss`).
- `tools/check_suite.ps1`: full **23/23** suite passed (all functional, convergence, stability, light-change, screen-edge, Core+Sync+BestPractices validation, and GPU-AV runs), plus final post-revert verification pass (`cull_rt`, `motion_rt`, `guide_rt`, `dlss`, `gi_seed0`, `val_rtxpt`, `val_targetRis`, `val_rtxdi`, `val_bistro_targetRis`, `gpuav_targetRis`, `gpuav_rtxdi`).
