# Feature: Shader optimization audit

**Date:** 2026-11-28 · **Status:** implemented (phases 1–4 + §5.2/3/5/6); verified with unit tests, check suite, Vulkan validation, and RTX 5070 benchmarks · **Milestone:** M8.5 P3 follow-up
**Implements:** line-by-line audit of all active Slang modules and pass shaders (`shaders/`, ~8.9k lines) at `14c19a183`, cross-checked against compiled `-O3` SPIR-V (`build/cafe-release/shaders/passes/*.spv`), followed by implementation and verification on `windows-clang-release-checks`
**Related:** [m8_5_perf_and_nvidia_benchmark.md](../../m8/m8_5_perf_and_nvidia_benchmark.md) (M8.5 lighting budgets & P3 experiments), [code_cleanup_audit.md](./code_cleanup_audit.md) (DRY/YAGNI/comments), [shader_audit.md](../../../docs/shader_audit.md) (earlier M0/M1 audit), [considerations.md](../../considerations.md)

Every active library module (`core/`, `geometry/`, `material/`, `lighting/`, `gi/`, `raytracing/trace.slang`) and pass shader (`passes/*.slang`) was audited for register pressure, local-memory spills, ray-query live state, redundant BDA/texture loads, hot-loop ALU, specialization gaps, and wave/barrier efficiency. Every claim about codegen or dead-code elimination was verified against `spirv-dis` output from `build/cafe-release/shaders/passes/*.spv` (Slang `-O3`).

Performance findings are hypotheses until measured. Per `vulkan-dev` §6.1 and M8.5 §2, each item lands only on a locked-clock ABBA win (or clean validation + Nsight verification for below-noise hygiene) on a release build with all validation layers and vkconfig off, with all quality checks green (§7). No correctness or bit-exact contract (`objectToClip`, `safeSpawnPoint` `precise` bounds, `packCompactLight` canonicalization, OMM 2-state ray contract, reverse Z, wave-size independence) is relaxed.

---

## Baseline `-O3` SPIR-V snapshot

Disassembled from `build/cafe-release/shaders/passes/*.spv` (`spirv-dis`, SDK 1.4.363.1):

| Pass `.spv` | Lines | `FnVars` | `RayQuery` proceeds | `Pow` | `Exp2` | `Sin/Cos/Acos/Asin` | `Sqrt` | `InvSqrt` | `OpLoad` | `SampleGrad` | Top `OpVariable Function` types |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `indirect` | 44,540 | 603 | 22 | 46 | 4 | 82 | 182 | 39 | 2,830 | 39 | `v3float`:238, `float2[2]`:90, `mat3v4`:81, `float3[3]`:48, `RayQuery`:26 |
| `glass` | 21,131 | 297 | 11 | 14 | 0 | 34 | 71 | 18 | 1,397 | 20 | `v3float`:116, `float2[2]`:51, `mat3v4`:36, `float3[3]`:24, `RayQuery`:13 |
| `nrc_update` | 21,645 | 237 | 9 | 22 | 0 | 36 | 78 | 14 | 1,177 | 16 | `v3float`, `float2[2]`, `mat3v4`, `float3[3]` |
| `sharc_update` | 19,711 | 281 | 9 | 22 | 2 | 34 | 73 | 14 | 1,169 | 16 | `v3float`:92, `float2[2]`:39, `mat3v4`:27, `float3[2]`:25, `uint[2]`:23 |
| `rtxdi_gi_shade` | 11,988 | 119 | 6 | 25 | 0 | 8 | 67 | 25 | 582 | 12 | `float2[2]`:36, `v3float`:19, `float3[3]`:16, `mat3v4`:12, `RayQuery`:6 |
| `rtxdi_streaming_ris` | 10,583 | 114 | 6 | 16 | 0 | 21 | 43 | 4 | 542 | 6 | `v3float`:59, `float2[2]`:18, `float3[3]`:8, `RayQuery`:7, `mat3v4`:6 |
| `rtxdi_shade` | 10,420 | 127 | 5 | 12 | 0 | 20 | 39 | 4 | 557 | 6 | `v3float`:70, `float2[2]`:18, `float3[3]`:8, `mat3v4`:6, `RayQuery`:5 |
| `rtxdi_initial` | 6,802 | 51 | 3 | 12 | 0 | 15 | 30 | 0 | 278 | 0 | `v3float`:46, `RayQuery`:3 |
| `resolve` | 4,554 | 40 | 0 | 0 | 9 | 0 | 6 | 2 | 393 | 9 | `float3[3]`:8, `float2[2]`:6, `float4[3]`:6 (`resolveStandard`: 5 tex/5 `Exp2`, `resolveUnlit`: 4 tex/4 `Exp2`) |
| `meshlet_cull` | 3,905 | 23 | 0 | 0 | 5 | 0 | 0 | 0 | 241 | 5 | `v4float`:16, `uint[2]`:7 |
| `rtxdi_temporal` | 3,357 | 25 | 1 | 2 | 0 | 4 | 8 | 0 | 141 | 0 | `v3float`, `RayQuery` |
| `mesh_raster` | 3,089 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 246 | 0 | — |
| `nrc_resolve` | 2,410 | 1 | 0 | 2 | 0 | 0 | 1 | 1 | 51 | 0 | `v3float`:1 |
| `light_world` | 2,116 | 45 | 0 | 0 | 0 | 0 | 0 | 0 | 175 | 1 | — |
| `classify` | 889 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36 | 0 | none |

Key takeaways from the SPIR-V numbers:
- `rtxdi_streaming_ris` (`9,122` lines, `6` `SampleGrad`, `6` `RayQuery` proceeds), `rtxdi_shade` (`10,420` lines, `6` `SampleGrad`, `5` proceeds), and `rtxdi_gi_shade` (`10,524` lines, `12` `SampleGrad`, `6` proceeds) are pure G-buffer passes that pull in `decodeHit` + PBR texture sampling + `safeSpawnPoint` multiple times solely because `glassTransmittance` is inlined unconditionally at every call site.
- `Surface.uv[2]` / `uvDdx[2]` / `uvDdy[2]` indexed by runtime `set = min(uvSet, 1u)` prevents SSA promotion in Slang, generating `90` `Function float2[2]` arrays in `indirect`, `51` in `glass`, `39` in `sharc_update`, `36` in `rtxdi_gi_shade`, `18` each in `rtxdi_streaming_ris` and `rtxdi_shade`, and `6` in `resolve`.
- `HitOrigin` carries the 148 B `RayHit` (`objectPos[3]`, `objectToWorld`, `worldToObject`) across RIS loops, shadow rays, and secondary bounces, producing `81` `Function mat3v4float` allocations in `indirect`, `36` in `glass`, and `27` in `sharc_update`, while recomputing `safeSpawnPoint` 2–5× per vertex.

---

## 0. Recommended order

1. **§1.1 Glass shadow-transmittance specialization & single-helper fusion** — strips `decodeHit` + PBR sampling + 2–3× `RayQuery` loops out of `rtxdi_streaming_ris`, `rtxdi_shade`, `rtxdi_gi_shade`, `indirect`, `sharc_update`, and `nrc_update` when glass shadow transmittance is off (and halves redundant segment/origin work when on).
2. **§1.2 Precomputed `HitOrigin` (`float3` instead of 160 B `RayHit`)** — frees ~37 VGPRs across every ray query in `indirect`, `sharc_update`, `nrc_update`, and `glass`, and cuts 2–4 redundant `safeSpawnPoint` calls per hit.
3. **§1.3 Replace dynamically indexed `Surface` 2-element arrays (`uv[2]`, `uvDdx[2]`, `uvDdy[2]`) with scalar fields** — eliminates 250+ `OpVariable Function` arrays across all ray and resolve passes.
4. **§2.1–§2.4 Hot-loop math (`fresnelSchlick`, `sampleTriangleLight`, `sampleBrdf`, RIS surface invariant hoisting)** — direct ALU reduction across 8–32 candidates/px in Bistro DI, Indirect, SHaRC, and Glass.
5. **§1.4–§1.6 Specialization constants for DI passes, `indirect.slang` live-state & SHaRC fast-path pruning** — biggest remaining lever on `indirect` (5.5–8.6 ms) and DI (2.0–9.4 ms).
6. **§3 Material/decode traffic pruning** — skip unused `occlusionTex` on ray hits, `hitEmission` zero early-out, lazy `tangents`/`uv1` decode, `glassMain` G-buffer/ray cleanup, `rtxdi_gi_shade` 5× `evalBrdf` dedup, `resolveUnlitMain` texture trim.
7. **§4–§5 Culling, async compute (`light_world` / `light_pdf_mips`), workgroup shape / swizzling, and polish.**

---

## 1. Register pressure, local-memory spills, and specialization (High impact)

### 1.1 Unconditional inlining of `glassTransmittance` into non-glass & G-buffer passes

| | |
|---|---|
| **Where** | `lighting/glass.slang:107-152`, `lighting/path_shading.slang:108-145,206-211,223-233`, `lighting/rtxdi_shading.slang:5-28`, `passes/rtxdi_streaming_ris.slang:79-85`, `passes/rtxdi_shade.slang:89-99`, `passes/rtxdi_gi_shade.slang:158-242,277`, `passes/indirect.slang:88-97,335-338`, `passes/sharc_update.slang`, `passes/nrc_update.slang` |
| **Evidence** | Verified in `-O3` SPIR-V: `rtxdi_streaming_ris.spv` has `6` `SampleGrad` + `6` `RayQuery` proceeds (`9,122` lines), `rtxdi_shade.spv` has `6` `SampleGrad` + `5` proceeds (`10,420` lines), and `rtxdi_gi_shade.spv` has `12` `SampleGrad` + `6` proceeds (`10,524` lines). All of them come solely from `glassTransmittance` → `evaluateGlassLayer` → `decodeHit` + `sampleBaseColor` + `sampleShadingNormal` + `sampleExtensionTexture` + `safeSpawnPoint` inlined at every call site (2–3× per shader). Even on scenes without glass (Sponza) or with `glass.shadowTransmittance=off`, the driver compiles those live ray/decode blocks into the shader, inflating VGPRs and I-cache footprint. Furthermore, `rtxdi_streaming_ris:79,84`, `rtxdi_shade:89,98`, `rtxdi_shading:23,25`, and `path_shading:89,114` each compute `origin.spawn()` / `rasterRayOrigin(surface)` and `lightVisibilitySegment(...)` **twice** (once for opaque visibility, a second time for glass transmittance). |
| **Fix** | 1. Add a specialization constant `[vk::constant_id(7)] const bool kGlassShadowTransmittanceSpec = true;` (specialized `false` when `kGlassFlagShadowTransmittance == 0`; one extra lightweight variant pair per affected pass, or gated in `ShaderObjects` by scene/toggle).<br>2. Fuse opaque visibility + glass transmittance into one helper `traceLightTransmittance(root, spawn, lightSample)` that computes `spawn` and `lightVisibilitySegment` **once**, runs `traceVisibility`, and only calls `shadowTransmittance` when visible and `kGlassShadowTransmittanceSpec` is true (matching `lambertLight` at `path_shading.slang:223-232`).<br>3. In `rtxdi_gi_shade.slang:192-200`, fuse `isReconnectionVisible` and `reconnectionTransmittance` so `rasterRayOrigin` and `visibilitySegment` run once. |
| **Expected impact** | High on `rtxdi_streaming_ris`, `rtxdi_shade`, `rtxdi_gi_shade`, `indirect`, `sharc_update` (major VGPR/occupancy win on non-glass scenes and lower instruction count/ALU on Bistro). |
| **Confidence** | High (SPIR-V verified). |

### 1.2 `HitOrigin` holds 160 B `RayHit` live across ray queries and recomputes `safeSpawnPoint` up to 5× per vertex

| | |
|---|---|
| **Where** | `lighting/path_shading.slang:16-21,89,114,138-143,206-211,223,318,354-358`, `passes/indirect.slang:199-201,246,270,295-299`, `passes/sharc_update.slang:141-165`, `passes/nrc_update.slang:163-179`, `passes/glass.slang:42,53-56,73-76,149-162` |
| **Evidence** | `HitOrigin` stores `RayHit hit` (148 B: `objectPos[3]`, `objectToWorld`, `worldToObject`, ids) + `float3 geoNormal` (12 B) = **160 B (40 VGPRs)**, and `HitOrigin::spawn()` invokes the full 40-line `precise` `safeSpawnPoint(hit, geoNormal)` on every call. In `indirect`, `sharc_update`, `nrc_update`, `referencePathRadiance`, and `glass`, `HitOrigin` stays live across `sampleLightsAt` (8–32 RIS candidates), `RTXDI_DISpatialResampling`, opaque shadow rays, glass walks, exact sun loops, and `scatterBrdf` — invoking `safeSpawnPoint` **2 to 5 times** on the exact same hit while holding 37 dead VGPRs (`81` `Function mat3v4float` in `indirect.spv`, `36` in `glass.spv`, `27` in `sharc_update.spv`). Likewise `RasterOrigin` holds a full copy of `RAB_Surface` (~96 B) and calls `rasterRayOrigin` repeatedly in `nrc_update` and `sharc_update`. |
| **Fix** | Replace `HitOrigin` and `RasterOrigin` with a plain precomputed `float3 spawnOrigin` (or `struct RayOrigin { float3 pos; }`) computed **once** right after `decodeHit` (`safeSpawnPoint(hit, surface.geoNormal)`) or primary load (`rasterRayOrigin(primary)`), letting `RayHit` die immediately before RIS / shadow / bounce loops. In `glass.slang`, compute front-side `safeSpawnPoint(hit, layer.geoNormal)` once per layer when either reflection or diffuse share runs (far-side `advancePastGlass` still needs `hit` for `safeSpawnPoint(hit, ray.Direction)`, or compute both before reflection/diffuse and drop `hit` before `reflectedRadiance` and `diffuseShare`). |
| **Expected impact** | High across `indirect`, `sharc_update`, `nrc_update`, `glass`: ~34–37 fewer live VGPRs across every nested ray query + 2–4 fewer `safeSpawnPoint` evaluations per path vertex. |
| **Confidence** | High (SPIR-V verified; bit-exact because `safeSpawnPoint` inputs are identical). |

### 1.3 Dynamically indexed 2-element arrays in `Surface` force `OpVariable Function` local memory

| | |
|---|---|
| **Where** | `geometry/surface.slang:103-105,190-191,200-203,269-270,278-281`, `material/pbr.slang:69-85,169-177`, `passes/light_world.slang:89,97-110` |
| **Evidence** | `Surface` declares `float2 uv[2]`, `uvDdx[2]`, `uvDdy[2]`, and `textureGradients` / `sampleExtensionTexture` index them with runtime `const uint set = min(uvSet, 1u)`. Verified in `-O3` SPIR-V: Slang emits `OpVariable %_ptr_Function__arr_v2float_int_2 Function` **90× in `indirect.spv`, 51× in `glass.spv`, 39× in `sharc_update.spv`, 36× in `rtxdi_gi_shade.spv`, 18× in `rtxdi_streaming_ris.spv`, 18× in `rtxdi_shade.spv`, and 6× in `resolve.spv`**. Dynamic indexing on Function arrays can spill to local memory or block scalarization in the driver compiler. Similarly, `TriangleCorners` (`objectPos[3]`, `color[3]`, `texCoord[3]`, `clip[3]`) and local `normals[3]`/`tangents[3]`/`uv1[3]` create `48` `float3[3]` Function arrays in `indirect.spv` and `20` in `resolve.spv`. |
| **Fix** | Replace `uv[2]`, `uvDdx[2]`, `uvDdy[2]` on `Surface` with explicit `uv0`/`uv1`, `uv0Ddx`/`uv1Ddx`, `uv0Ddy`/`uv1Ddy` and select with `uvSet == 0 ? surface.uv0 : surface.uv1` (compile-time ternary `OpSelect`, zero array indexing). Check `spirv-dis` afterwards; if `float3[3]` in `loadRayCornerVertices`/`buildRaySurface` still emits `OpVariable Function` arrays despite `[unroll]`, replace the 3-element loop with explicit `v0/v1/v2` helpers or unrolled scalar locals. |
| **Expected impact** | Medium–High (eliminates 250+ `Function` array allocations across all ray and resolve passes; check Nsight local-memory spill bytes before/after). |
| **Confidence** | High (SPIR-V verified; bit-exact). |

### 1.4 `indirect.slang` live-state lifetime and SHaRC cache-hit fast path

| | |
|---|---|
| **Where** | `passes/indirect.slang:132-140,181-235,245-301,329-399` |
| **Evidence** | 1. **NRC context/state live across all ray queries (`:136-140`):** `nrc = nrcQueryContext(root, pixel)` and `nrcPath = NrcCreatePathState(...)` are initialized before `samplePrimaryBounce`, `traceClosest`, `shadeRayHit`, and `secondaryDirectLight`, holding `NrcContext` (`NrcConstants`) and `NrcPathState` in live registers across all bounce-1 and NEE ray queries even though `NrcUpdateOnHit` / `NrcUpdateOnMiss` are only called at `:359` / `:377`.<br>2. **SHaRC cache hit wastes RNG init, roughness clamp, and normal-map decode (`:194-235`):** On a SHaRC cache hit (`isSharcCacheHit == true`), lines `:195-209` already initialized `rng` and `coherentRng`, built `HitOrigin`, copied `shadedSecondary`, and `shadeRayHit` already loaded vertex `normals` + `tangents`, unpacked 6 octahedral vectors, fetched `normalTex`, computed TBN, and fetched `occlusionTex` — **none of which SHaRC uses** (SHaRC queries `position`, `geoNormal`, `diffuseAlbedo`, `specularF0`, `emissive`).<br>3. **`length(ray.Origin - gRtxdiBridge.cameraPos)` computed twice (`:194`, `:247` / `:315`).**<br>4. **`PrimaryBounce` stays live across the whole hit block** even though `ray.Direction` is unused in `RawPt` after `shadeRayHit` and `bounce.pdf` is unused in `RawPt` (and `bounce.weight` is unused in `RestirGi`). |
| **Fix** | 1. Defer `nrcQueryContext` and `NrcCreatePathState` until after `secondaryDirectLight` (verify `NrcCreatePathState` only populates struct fields with no buffer side effects before `NrcUpdateOnHit`, and keep the `kNrcFlagCacheView` early path intact).<br>2. In the SHaRC branch (`isSharcActive`), hoist `sharcCanQueryVoxel` using only `hit.t` and reconstructed world position (`hit.objectPos` + `hit.barycentrics` + `hit.objectToWorld`), or decode only geometry + baseColor/metalRough/emissive first (skipping `normalTex`, `tangents`, `normals`, `occlusionTex`, `rng`/`coherentRng` init, and `safeSpawnPoint` when `sharcQueryCachedRadiance` hits). Only compute normal map + `safeSpawnPoint` + RNG init on a SHaRC miss!<br>3. Cache `primaryDistance = length(ray.Origin - gRtxdiBridge.cameraPos)` once; don't hold dead `PrimaryBounce` fields across `secondaryDirectLight`. |
| **Expected impact** | High on `indirect` (5.54–8.60 ms Bistro, 2.49–4.03 ms Sponza): cuts normal-map texture fetches + tangent/normal loads on every SHaRC cache hit and shrinks VGPR pressure in both NRC and SHaRC variants. |
| **Confidence** | High. |

### 1.5 Missing specialization constants on DI, GI, SHaRC, and Glass passes

| | |
|---|---|
| **Where** | `passes/rtxdi_streaming_ris.slang`, `passes/rtxdi_initial.slang`, `passes/rtxdi_temporal.slang`, `passes/rtxdi_shade.slang`, `passes/sharc_update.slang`, `passes/rtxdi_gi_shade.slang`, `src/render/vk_shader_objects.cpp` |
| **Evidence** | Only `indirect.slang` is specialized (`vk_shader_objects.cpp:139-207`). In `rtxdi_streaming_ris.spv` (`9,122` lines) and `rtxdi_initial.spv` (`6,802` lines), `RTXDI_SampleLightsForSurface` compiles all three `localLightSamplingMode` branches (`UNIFORM`, `POWER_RIS`, `REGIR_RIS` including all onion-grid math) AND the entire BRDF candidate ray-tracing path (`numBrdfSamples > 0` → `sampleBrdf` + `traceClosest` + `hitLightIndex` + `lightPdfTexture`), even though `StreamingRis`, `targetRis`, `targetTemporal`, and `rtxpt` use `numBrdfSamples == 0` and never use ReGIR. Likewise, `rtxdi_shade` compiles `RTXDI_DISpatialResampling` (with ray-traced bias rays) even when spatial reuse is off (`targetTemporal`), and `rtxdi_temporal` compiles ray-traced temporal bias correction even when `Basic` is active. |
| **Fix** | Add compact specialization constants for session/preset-constant axes on the hottest passes:<br>- `rtxdi_streaming_ris` & `rtxdi_initial`: `localLightSamplingMode` (`Uniform` / `PowerRis` / `RegirRis`), `hasBrdfSamples` (`bool`), `isInfiniteExact` (`bool`), `hasGlassShadow` (`bool`).<br>- `rtxdi_shade`: `hasSpatialResampling` (`bool`), `isInfiniteExact` (`bool`), `hasGlassShadow` (`bool`).<br>- `rtxdi_temporal`: `biasCorrectionMode` (`Off` / `Basic` / `Raytraced`), `hasBoilingFilter` (`bool`).<br>- `sharc_update`: `hasGlassShadow` (`bool`), `localLightSamplingMode`.<br>Keep a small table of pre-created common variants (matching `indirectVariants`) or lazy-cache per spec tuple in `ShaderObjects` (vkCreateShadersEXT is fast and thread-safe). |
| **Expected impact** | High on `rtxdi_streaming_ris` (2.05 ms Bistro), `rtxdi_initial` (3.0–3.9 ms), `rtxdi_shade` (2.7–5.6 ms), and `sharc_update` (1.1–1.8 ms). |
| **Confidence** | High (directly extends M8.5 P3 exp 1). |

### 1.6 `SharcUpdatePath` array-copy wrapper overhead in `sharc_update_sdk.slang`

| | |
|---|---|
| **Where** | `gi/sharc_update_sdk.slang:47-141` |
| **Evidence** | `toVendorState` and `fromVendorState` copy `cacheIndices[SHARC_PROPAGATION_DEPTH]` and `sampleWeights[SHARC_PROPAGATION_DEPTH]` back and forth on every `sharcUpdateInit`, `sharcUpdateSetThroughput`, `sharcUpdateHit`, and `sharcUpdateMiss` call. Verified in `sharc_update.spv`: `%_ptr_Function__arr_v3float_int_2` appears **25×** and `%_ptr_Function__arr_uint_int_2` appears **23×**. Additionally, `sharcUpdateHit` (`:130-139`) performs a second `HashGridComputeSpatialHash` + `HashGridFind` bucket walk on overflow detection even when `sharc.counters == 0`. |
| **Fix** | Unroll the fixed `SHARC_PROPAGATION_DEPTH` (2) loops with `[unroll]` (or store `cacheIndex0/1`, `sampleWeight0/1` in `SharcUpdatePath` and convert directly without loop indexing), and gate the overflow re-probe on a `bool trackOverflow` flag (`sharc.counters != 0`). Verify in `spirv-dis` that the 48 `Function` array variables collapse. |
| **Expected impact** | Low–Medium on `sharc_update` (reduces VGPR/local-memory pressure in the bounce loop). |
| **Confidence** | Medium–High (SPIR-V verified). |

---

## 2. Hot-loop ALU and math (High impact)

### 2.1 `pow(x, 5.0)` in `fresnelSchlick` and `glass::schlick`

| | |
|---|---|
| **Where** | `material/brdf.slang:32`, `lighting/glass.slang:44,77-78` |
| **Evidence** | Verified in `-O3` SPIR-V: Slang emits `GLSL.std.450 Pow` (which compiles to `LG2` + `MUL` + `EX2` SFU instructions on NVIDIA) **46× in `indirect.spv`, 25× in `rtxdi_gi_shade.spv`, 22× in `sharc_update.spv`, 22× in `nrc_update.spv`, 16× in `rtxdi_streaming_ris.spv`, 14× in `glass.spv`, 12× in `rtxdi_shade.spv`, 12× in `rtxdi_initial.spv`**. In `glass.slang:77-78`, `schlick` is called twice with the same `mu` (even when `metallic == 0.0`, where `conductor` is multiplied by 0!). |
| **Fix** | Replace `pow(saturate(1.0 - vDotH), 5.0)` with 3 FP32 multiplies: `const float u = saturate(1.0 - vDotH); const float u2 = u * u; return f0 + (f90 - f0) * (u2 * u2 * u);`. In `glass.slang:76-80`, compute `grazing = u2 * u2 * u` once and skip the conductor term when `metallic <= 0.0`. |
| **Expected impact** | Medium–High across every lighting pass (executed 8–32× per pixel per RIS pass; replaces SFU `LG2`/`EX2` bottleneck with 3 FMA/FMULs). |
| **Confidence** | High (SPIR-V verified; mathematically identical and avoids `pow(0, 5)` edge cases). |

### 2.2 `sampleTriangleLight` algebra: eliminate `length(scaledNormal)` `sqrt` and 2 divisions per candidate

| | |
|---|---|
| **Where** | `lighting/triangle_lights.slang:111-137`, `lighting/rtxdi_bridge.slang:474-483` |
| **Evidence** | Executed for every emissive triangle candidate (5,990 triangle lights in Bistro × 8–32 candidates/px across DI, Indirect, SHaRC, Glass). Today `sampleTriangleLight` computes:<br>- `sample.distance = length(toLight);` (`sqrt`)<br>- `doubleArea = length(scaledNormal);` (`sqrt`)<br>- `sample.l = toLight / sample.distance;` (div)<br>- `signedCosine = facing * dot(sample.l, -scaledNormal) / doubleArea;` (div)<br>- `sample.solidAnglePdf = sample.distance * sample.distance / (cosine * 0.5 * doubleArea);` (div)<br>Algebraically, `doubleArea` **cancels completely**: `cosine * 0.5 * doubleArea == 0.5 * abs_or_signed(facing * dot(sample.l, -scaledNormal))`. |
| **Fix** | Compute `distSq = dot(toLight, toLight)`, `invDist = rsqrt(distSq)`, `sample.l = toLight * invDist`, `sample.distance = distSq * invDist`. Compute `signedNdotL = facing * dot(sample.l, -scaledNormal)` and `nDotL = isDoubleSided ? abs(signedNdotL) : signedNdotL`. Reject if `!(nDotL > 0.0)` (which also rejects `doubleArea == 0`). Then `sample.solidAnglePdf = (2.0 * distSq) / nDotL` (and `RAB_SamplePolymorphicLight` can multiply by `0.5 * nDotL / distSq` directly instead of dividing by `solidAnglePdf`, eliminating a second division!). |
| **Expected impact** | High on Bistro DI, Indirect, and SHaRC: eliminates **1 `sqrt`, 2 divisions, and 1 `rcp`** per triangle light candidate (8–32× per pixel). |
| **Confidence** | High (exact algebraic identity; verify against `ENGINE_GUIDE_CAPTURE` DI convergence). |

### 2.3 `sampleBrdf` recomputes `pdfBrdf` and `evalBrdf` from scratch

| | |
|---|---|
| **Where** | `material/brdf.slang:153-187` |
| **Evidence** | `sampleBrdf` computes `v = viewAboveSurface(n, viewDir)`, `specularProbability(cDiff, f0, nDotV)`, `alpha = ggxAlpha(roughness)`, and `h` (in the specular lobe), then calls `pdfBrdf(...)` (recomputing `viewAboveSurface`, `normalize(l + v)`, `nDotV`, `alpha`, `a2`, `ggxD`, `sqrt(a2 + (1-a2)*nDotV^2)`, and `specularProbability` with `pow` + 2× `luminance`), and then calls `evalBrdf(...)` (recomputing `viewAboveSurface`, `normalize(l + v)` a 3rd time, `nDotV`, `nDotH`, `vDotH`, `alpha`, `a2`, `ggxD` a 2nd time, `sqrt(...)` a 2nd time, and `fresnelSchlick`!). |
| **Fix** | Fuse the PDF and BRDF evaluation directly inside `sampleBrdf` reusing `v`, `nDotV`, `h` (from VNDF or `normalize(l + v)` for diffuse), `pSpec`, `a2`, `ggxD`, and `lambdaV = sqrt(a2 + (1.0 - a2) * nDotV * nDotV)`. Keep `pdfBrdf` and `evalBrdf` as standalone public functions for external callers. |
| **Expected impact** | Medium on `indirect`, `sharc_update`, `nrc_update`, and BRDF-candidate DI passes (saves ~25 ALU + 2 `sqrt` + 2 `rsqrt` + 1 `pow` per bounce sample). |
| **Confidence** | High (exact algebraic equivalence). |

### 2.4 Hoist per-surface BRDF invariants out of RIS candidate loops

| | |
|---|---|
| **Where** | `material/brdf.slang:64-82`, `lighting/rtxdi_bridge.slang:210-221,542-562` |
| **Evidence** | In `rtxdi_streaming_ris`, `rtxdi_initial`, `indirect`, `sharc_update`, and `nrc_update`, `RAB_GetLightSampleTargetPdfForSurface` → `shadeLightSample` → `evalBrdf` is called 8–32× per pixel for the **same** `RAB_Surface`. Every single candidate recomputes `viewAboveSurface(n, viewDir)` (branch + `normalize`), `nDotV`, `alpha = max(r*r, kMinAlpha)`, `a2 = alpha * alpha`, `oneMinusA2 = 1.0 - a2`, `ggxVTerm = sqrt(nDotV * nDotV * oneMinusA2 + a2)`, and `f90 = saturate(max(f0) * 50.0)`. |
| **Fix** | Precompute `a2`, `ggxVTerm`, `f90`, and `viewAboveSurface` (or clamp `viewDir` once in `RAB_GetGBufferSurface` / `rayHitSurface`) when constructing a `BrdfContext` or caching fields on `RAB_Surface`, and add an internal `evalBrdfFast` used by `shadeLightSample` and `shadeGiSample`. Measure VGPR tradeoff (adds 3 floats to `RAB_Surface` vs removing `sqrt` + `normalize` + `max` per candidate). |
| **Expected impact** | Medium on Bistro DI (`StreamingRis` / `ReSTIR DI initial`) and secondary NEE where 8–32 candidates share one surface. |
| **Confidence** | Medium–High (measure VGPR impact in Nsight so extra `RAB_Surface` fields don't hurt occupancy). |

### 2.5 `evalLight` `rsqrt` & precomputed spot-cone trig (`light_world` + `lights.slang`)

| | |
|---|---|
| **Where** | `lighting/lights.slang:23-66,78-88` |
| **Evidence** | 1. `evalLight` (`:56-59`) computes `s.distance = sqrt(d2); s.l = toLight / s.distance;` (1 `sqrt` + divide) and passes `s.distance` to `rangeWindow`, which squares it back to `d * d`.<br>2. `spotCone` (`:34-40`) executes `cos(outerCone)` and `cos(innerCone)` on every spot-light candidate evaluation (verified: `21` trig ops in `rtxdi_streaming_ris.spv`, `82` in `indirect.spv`, `34` in `sharc_update.spv`).<br>3. `sphereMeetsCone` (`:78-88`, called in ReGIR presampling for every cell × spot light) calls both `acos` and `asin`. |
| **Fix** | 1. In `evalLight`, use `invDist = rsqrt(d2)`, `s.l = toLight * invDist`, `s.distance = d2 * invDist`, and pass `d2` directly to `rangeWindowSq(d2, light.range)`.<br>2. In `light_world.slang`, precompute `cosOuter = cos(light.outerCone)` and `coneScale = 1.0 / max(kMinConeCosDelta, cos(light.innerCone) - cosOuter)` into `worldLights` (or keep `sinOuter` / `cosOuter` if `sphereMeetsCone` is also converted to a trig-free dot-product cone test: `d = dot(toCenter, axis); e2 = dot(toCenter, toCenter) - d * d; ...`). Check if any host/debug code reads raw radian angles from `worldLights` first. |
| **Expected impact** | Medium on spot-light-heavy scenes (Bistro has spot lights; eliminates 2 `cos` SFU ops per spot candidate and `acos`/`asin` in ReGIR). |
| **Confidence** | High. |

### 2.6 `sharcCanQueryVoxel` squared comparison (eliminate `sqrt` and division)

| | |
|---|---|
| **Where** | `gi/sharc_sdk.slang:75-93` |
| **Evidence** | Line `:91` computes `footprint = 2.0 * segmentLength * sqrt(0.5 * alpha2 / max(1.0 - alpha2, 1e-6))` and compares `footprint > voxelSize`. |
| **Fix** | Square both positive sides: `return 2.0 * segmentLength * segmentLength * alpha2 > voxelSize * voxelSize * max(1.0 - alpha2, 1e-6);`. Zero `sqrt`, zero division. |
| **Expected impact** | Low–Medium on SHaRC glossy paths (1 fewer `sqrt` + divide per bounce hit). |
| **Confidence** | High (exact algebraic equivalence). |

---

## 3. Redundant memory, texture, and hit-decode work (High / Medium impact)

### 3.1 Skip `occlusionTex` on ray hits and skip unused texture slots for unlit materials

| | |
|---|---|
| **Where** | `material/pbr.slang:145-150,183-275`, `lighting/path_shading.slang:288-296`, `passes/resolve.slang:80-88` |
| **Evidence** | 1. **Ray hits never use `material.ao`:** `shadeRayHit` (`path_shading.slang:288`) calls `sampleMaterial(...)`, which unconditionally fetches `occlusionTex` (`pbr.slang:241-242`). `rayHitSurface` (`rtxdi_bridge.slang:270-285`) discards `material.ao` completely! Every ray hit on any material with an AO texture wastes a `SampleGrad` texture fetch + UV transform + `exp2(0)`.<br>2. **`resolveUnlitMain` still fetches 4 textures (`resolve.spv` verified!):** `%resolveUnlitMain` has `4` `SampleGrad` + `4` `Exp2` calls (`1,704` lines vs `1,867` for `%resolveStandardMain`)! Only `emissiveTex` was DCE'd because `result.emissive = baseColor.rgb` overwrote it. `metalRoughTex`, `occlusionTex`, and `normalTex` are STILL sampled for unlit pixels (`resolveSurface` writes `dlssNormal`, `dlssRoughness`, `material.ao` to guides — for unlit materials `roughness` and `ao` are meaningless and `surface.normal` suffices, or check if DLSS-RR needs normal-mapped normals on unlit surfaces).<br>3. **`sampleEmissive` (`pbr.slang:145-150`):** does not early-out when `all(material.emissiveFactor == 0.0)` (skips texture fetch if an asset binds an emissive map with zero factor). |
| **Fix** | 1. Add a compile-time `bool isAoNeeded` parameter (or `sampleRayMaterial` overload) so `shadeRayHit` never fetches `occlusionTex`.<br>2. In `sampleMaterial(..., isUnlit)`: when `isUnlit` is true, skip `metalRoughTex`, `occlusionTex`, `emissiveTex` (and `normalTex` if DLSS-RR check passes with vertex normal on unlit surfaces — gate on `ENGINE_DLSS_CHECK` & `ENGINE_GUIDE_CAPTURE`), returning `roughness = 1.0`, `ao = 1.0`, `emissive = baseColor.rgb`.<br>3. In `sampleEmissive`, early-out on `all(material.emissiveFactor == 0.0)`. |
| **Expected impact** | Medium–High on ray passes (`indirect`, `sharc_update`, `nrc_update`, `glass`) for AO-textured assets (e.g. Bistro/Sponza) and on unlit tiles in `resolve`. |
| **Confidence** | High (SPIR-V verified). |

### 3.2 `hitEmission` walks 6 dependent BDA loads on non-emissive hits and re-loads `decoded.draw`

| | |
|---|---|
| **Where** | `lighting/path_shading.slang:266-276,295`, `lighting/triangle_lights.slang:52-72` |
| **Evidence** | 1. `hitEmission(root, hit, rawEmissive)` runs `loadTriangleLightTable` + `hitLightIndex` (which loads `rayInstanceLights[rayInstance]` and, on any emissive instance, walks `rayInstances → nodeInstances → models → primitives → meshlets → worldLights` = 6 dependent BDA loads) **even when `all(rawEmissive == 0.0)`** (99%+ of ray hits!), only to return `0` in both branches.<br>2. When `rawEmissive` IS nonzero, `hitLightIndex` re-loads `rayInstances[hit.rayInstance]`, `nodeInstances[...].modelIndex`, `models[modelIndex].meshlets`, and `primitives[...].firstMeshlet` — all four of which `decoded.draw` already loaded in `shadeRayHit` two lines above! |
| **Fix** | 1. Add `if (!any(emissive > 0.0)) return float3(0.0, 0.0, 0.0);` at the start of `hitEmission`.<br>2. Add a `hitLightIndexFromDraw(table, decoded.draw, hit)` helper that uses `decoded.draw.model.meshlets` and `decoded.draw.primitive.firstMeshlet` directly, removing 4 dependent BDA hops on emissive hits. |
| **Expected impact** | Medium on Bistro `indirect`, `sharc_update`, `nrc_update`, `glass` (saves 1–6 dependent BDA loads on every non-emissive ray hit). |
| **Confidence** | High (bit-exact). |

### 3.3 Lazy `tangents` and `uv1` loading + ray-cone math simplification in `surface.slang` / `pbr.slang`

| | |
|---|---|
| **Where** | `geometry/surface.slang:155-192,235-282`, `material/pbr.slang:69-85,183-225` |
| **Evidence** | 1. Both `buildSurfaceAt` (resolve) and `buildRaySurface` (every ray hit!) unconditionally load `tangents[0..2]` (3 BDA loads + 3× `octDecode` with `rsqrt` + interpolation + 3×3 matrix multiply + `normalize`) **even when `material.normalTex == kNoneIndex`**, and unconditionally load `uv1[0..2]` (3 BDA loads + 3× `unpackHalf2x16` + interpolation + `uvDensity` with `sqrt` + divide) **even when every texture slot on the material uses UV0** (the 99% case!).<br>2. In `sampleShadingNormal` (`pbr.slang:188-189`), `orthoTangent` and `orthoLengthSq` are computed **before** checking `material.normalTex != kNoneIndex`, and `:202` uses `orthoTangent / sqrt(orthoLengthSq)` instead of `orthoTangent * rsqrt(orthoLengthSq)`.<br>3. In `buildRaySurface` (`:252-256`), `dot(worldGeoNormal, worldGeoNormal)` is computed twice (`hasGeoNormal` + `normalize`); and `:272-277` computes `length(cross(...))` (`sqrt`), `sqrt(cosine)`, a divide (`coneWidth / sqrt(cosine)`), and 2× `uvDensity` (2 `sqrt`s + 2 divides) — **even when `coneWidth == 0.0`** (every `glassTransmittance` shadow walk!).<br>4. `textureGradients` (`pbr.slang:72`) calls `exp2(lodBias)` on **every texture slot** (verified: `5` `Exp2` in `%resolveStandardMain`, `4` in `%resolveUnlitMain`!) and checks the UV-transform flag twice (`transformUv` + gradient block). |
| **Fix** | 1. Pass a small `SurfaceDecodeFlags` bitmask (derived from the material before `buildSurface`/`buildRaySurface`: `needsTangents = normalTex != kNoneIndex`, `needsUv1 = anyActiveSlotUsesUv1`, `needsConeGradients = coneWidth > 0.0`) — or load `tangents` / `uv1` lazily inside `sampleShadingNormal` / `sampleSlot` on demand.<br>2. Move `orthoTangent` inside the `if (material.normalTex != kNoneIndex ...)` guard and use `rsqrt(orthoLengthSq)`.<br>3. In `buildRaySurface`, reuse `geoLenSq` with `rsqrt(geoLenSq)`, skip `worldArea`/`uvDensity` when `coneWidth <= 0.0`, and combine `const float invFootScale = coneWidth * rsqrt(cosine * worldArea);` so `foot0 = invFootScale * sqrt(uvArea0)` (1 `rsqrt` + 1 `sqrt` instead of 3 `sqrt`s + 3 divides!).<br>4. Store `lodScale = exp2(lodBias)` in `GpuCameraData` (or compute once before `sampleMaterial` and pass `lodScale` instead of `lodBias`, passing literal `1.0` on ray hits), and fuse the UV-transform flag test inside `textureGradients`. |
| **Expected impact** | Medium–High across `resolve`, `indirect`, `sharc_update`, `nrc_update`, and `glass`. |
| **Confidence** | High (SPIR-V verified for `Exp2`; verify `ENGINE_RT_CHECK` & `ENGINE_GUIDE_CAPTURE`). |

### 3.4 `glass.slang` and `lighting/glass.slang` redundant work

| | |
|---|---|
| **Where** | `passes/glass.slang:96-103,186-189`, `lighting/glass.slang:50-95,107-141`, `material/pbr.slang:163-180` |
| **Evidence** | 1. **Every pixel in `glassMain` (even 60–90% glass-free pixels!)** calls `primaryRay` (2× `mul(invViewProj, ...)`, 2 divides, 2 `length()`, `normalize`, `sqrt`) AND `RAB_GetGBufferSurface` (loads `kGuideSurface` AND `kGuideDiffuseAlbedo`, unpacks 2 oct normals + material, normalizes `-rayDirScaled`) **solely to compute `ray.TMax` from `behind.position`!**<br>2. **`evaluateGlassLayer` (`lighting/glass.slang:54-58`)** runs full `decodeHit` (loading vertices, normals, tangents, UV1, colors, ray-cone footprints) **before** checking if the hit is a back face of single-sided glass (`!isFrontFacing && !isDoubleSided`).<br>3. **Shadow walks (`isShadowWalk = true`)** pass `cone = {0, 0}` yet still compute `worldArea` + `uvDensity` in `buildRaySurface`, still compute `layer.reflectance` / `layer.diffuseWeight` / `conductor`, and `sampleExtensionTexture` (`pbr.slang:170-174`) calls `cos`/`sin`/`exp2` even when `rotation == 0` and `lodBias == 0`.<br>4. **`glassMain:186-189`** loops `waveCount` for all `kGlassMaxLayersLimit` (8) buckets even when `root.glassMaxLayers` is 4 or `WaveActiveMax(layers)` is 1. |
| **Fix** | 1. In `glassMain`, rebuild the primary ray from `camera.rayOrigin + pixel.x * camera.rayDx + pixel.y * camera.rayDy` and read ONLY `viewDepth = asfloat(uint4Tex2D(targets.current.sampled[kGuideSurface]).Load(int3(pixel, 0)).x)` — skipping `kGuideDiffuseAlbedo`, both `octDecode`s, `unpackSurfaceMaterial`, and both `invViewProj` multiplies on every screen pixel! (Check `primary.cone` parity with `primaryRay`.)<br>2. In `evaluateGlassLayer`, test single-sided back-facing directly from `hit.objectPos`, `hit.worldToObject`, and `primitive.flags & kPrimitiveFlagDoubleSided` before calling `decodeHit`.<br>3. Specialize/branch `isShadowWalk` to skip `reflectance`/`diffuseWeight`/`conductor` and pass `needsConeGradients = false` (`cone = 0`). In `sampleExtensionTexture`, fast-path `rotation == 0.0` (avoid `sin`/`cos`).<br>4. Bound the `layerPixels` counter loop by `min(root.glassMaxLayers, WaveActiveMax(layers))`. |
| **Expected impact** | Medium–High on `glass` (1.84–3.16 ms on Bistro) and shadow walks inside DI/Indirect. |
| **Confidence** | High. |

### 3.5 `rtxdi_gi_shade.slang`: 5–6× redundant `evalBrdf` on the same `(surface, reservoir.position)`

| | |
|---|---|
| **Where** | `passes/rtxdi_gi_shade.slang:145-154,190-220,348-356` |
| **Evidence** | For a single pixel in `rtxdiGiShadeMain`, `evalBrdf` + `normalize(reservoir.position - surface.position)` is evaluated up to **6 times** on the exact same `(surface, reservoir.position)` pair:<br>1. `:349` `RAB_GetGISampleTargetPdfForSurface` (boiling filter `fireflyWeight`)<br>2. `:190` `shadeGiSample` (final radiance)<br>3. `:203` `glossyMisWeight` → `shadeGiSample(roughened, ...)`<br>4. `:203` `glossyMisWeight` → `shadeGiSample(surface, ...)` (identical to #2 modulo `unit` radiance!)<br>5. `:212` `evalBrdf(..., cDiff=0, ...)` (`specBrdf` for `specularHitDistance`)<br>6. `:214` `evalBrdf(..., diffuseAlbedo, ...)` (`totalBrdf` for `specularHitDistance` — identical to #4!)<br>Confirmed in `rtxdi_gi_shade.spv`: `25` `Pow`, `67` `Sqrt`, `25` `InverseSqrt`. |
| **Fix** | 1. Evaluate `evalBrdfSplit(n, cDiff, f0, roughness, v, l, out diffuseTerm, out specularTerm)` once per `(surface, pos)` to obtain `totalBrdf = diffuseTerm + specularTerm` and `specBrdf = specularTerm` simultaneously.<br>2. Reuse the pre-boiling-filter `brdf * nDotL` (already needed for `fireflyWeight = luminance(brdf * nDotL * reservoir.radiance) * weightSum`) inside `shadeFinalReservoir` for final radiance, `glossyMisWeight`'s `trueBrdf`, AND `computeSpecularDistance`! That cuts 6 evaluations down to 1 (+ 1 roughened GGX term sharing `l`, `v`, `h`, `f`). |
| **Expected impact** | High on `rtxdi_gi_shade` when ReSTIR GI is active (`pipeline=rtxdi`: 0.66–1.43 ms, currently over 1.2 ms Sponza toggle budget). |
| **Confidence** | High (SPIR-V verified; mathematically identical). |

### 3.6 `rtxdi_shade.slang`: discards `selectedSample` returned by `RTXDI_DISpatialResampling`

| | |
|---|---|
| **Where** | `passes/rtxdi_shade.slang:55-75` |
| **Evidence** | When spatial resampling runs (`resamplingMode & 2 != 0`), `RTXDI_DISpatialResampling` populates `out selectedSample` (`:60-64`). Lines `:72-74` immediately discard `selectedSample` and unconditionally call `RAB_LoadLightInfo` + `RAB_SamplePolymorphicLight` again. |
| **Fix** | Verify in `Rtxdi/DI/SpatialResampling.hlsli` whether `selectedSample` is always valid whenever spatial resampling returns a valid reservoir (including when the center sample wins without being replaced); if so, only call `RAB_LoadLightInfo` + `RAB_SamplePolymorphicLight` on the non-spatial path (or when the center sample was kept unmodified). |
| **Expected impact** | Low–Medium on `rtxdi_shade` when spatial resampling is on (saves 1 BDA light load + `sampleTriangleLight` per pixel). |
| **Confidence** | Medium (verify `SpatialResampling.hlsli` contract before changing). |

---

## 4. Culling, raster, resolve, and async compute (Medium impact)

### 4.1 `meshlet_cull.slang` + `core/culling.slang`: dead VRAM loads on culled groups, 4× matrix multiplies, 8-corner matmul, and groupshared reject mask

| | |
|---|---|
| **Where** | `passes/meshlet_cull.slang:215-303,354-366`, `core/culling.slang:65-119` |
| **Evidence** | 1. **Dead VRAM loads when group is culled (`meshlet_cull.slang:239-268`, `:356-365`):** Even when `isGroupFrustumCulled` or `isGroupSubPixel` is true (in `cullMeshlets`), or `isGroupOccluded` is true (in `cullRejectedMeshlets`), all 32 lanes still enter `if (isPresent)` / `if (isRejected)` and load `model.meshlets[row]` (32 B) + `model.meshletBounds[row]` (32 B) = **2 KB/group of dead VRAM traffic**. In `cullMeshlets`, `isGroupSubPixel` also still runs `isConeBackfacing` + `worldToObject` (3×3 matrix inverse).<br>2. **4× `mul(viewProj, world)` per group (`cullMeshlets:223,232,250,266`):** `intersectFrustum` multiplies `viewProj * world` every time it is called (up to 4 full 4×4 matrix-matrix multiplies per lane instead of 1–2 hoisted before the group/meshlet tests).<br>3. **8 full `mul(worldViewProj, corner)` per box (`core/culling.slang:109-119`):** projects 8 corners via 8 full `float4x4 × float4` multiplies instead of incremental column additions (`c0 = mul(wvp, float4(bboxMin, 1))`, `dx/dy/dz = extent * col0/1/2` — which `intersectFrustumSphere` at `:122-136` already does!). Also `ClipBounds.clipMin/clipMax` are `float4` whose `.w` is never read (wasted min/max + 2 VGPRs).<br>4. **Groupshared `InterlockedOr` + 2 barriers for 32-bit `groupRejectMask` (`meshlet_cull.slang:287-303`):** 32 lanes atomically OR into `groupshared` with 2 `GroupMemoryBarrierWithGroupSync()`. |
| **Fix** | 1. Early-out when `isGroupFrustumCulled || isGroupSubPixel` (updating stats if `kCullStats` and writing `rejectMasks[groupId.x] = 0` in early phase) before loading `meshlets`/`meshletBounds`; in `cullRejectedMeshlets`, skip `meshletBounds[row]` load when `isGroupOccluded` (and early-return when `!isStats`). Note: when `kCullStats` is on, preserve exact cone-vs-subpixel stat counters if `ENGINE_CULL_CHECK` checks them.<br>2. Add `intersectFrustumWvp(float4x4 worldViewProj, float3 bboxMin, float3 bboxMax, out ClipBounds bounds)` with incremental column-step corner generation (`c0 + dx/dy/dz`) and `float3 clipMin/clipMax`; compute `cullWvp` and `occWvp` once per workgroup (and hoist `objectCamera = worldToObject(world, view.cameraPos)` once before the cone check).<br>3. Replace 32-way `InterlockedOr(groupRejectMask, ...)` with wave reduction: when `WaveGetLaneCount() >= kMeshletGroupMaxSize`, `WaveActiveBallot(isOccluded).x` takes 1 instruction, 0 shared memory, 0 barriers (else fall back to `WaveActiveBitOr` + 1 `InterlockedOr` per wave for wave-size independence). |
| **Expected impact** | Low–Medium on current Sponza/Bistro (cull+raster+Hi-Z is 0.13–0.48 ms total), higher on dense instance/geometry scenes. |
| **Confidence** | High (verify `ENGINE_CULL_CHECK` 16/16). |

### 4.2 `mesh_raster.slang`: opaque mesh shader loads unused `GpuVertex.color` & `texCoord`

| | |
|---|---|
| **Where** | `passes/mesh_raster.slang:115`, `geometry/mesh.slang:19-22` |
| **Evidence** | `meshMain` / `meshIndirectMain` (opaque bin) calls `loadVertex(draw, vertexIndex)` (20 B: `pos`, `color`, `texCoord`) and only uses `vertex.pos` (12 B). Check `mesh_raster.spv` whether Slang already trims `color`/`texCoord` in `meshMain` (`mesh_raster.spv` had `246` `OpLoad`s across all 4 entries). Also `clipCorners[vi] = clip` is written unconditionally even when `!isCulling && !isDoubleSided`. |
| **Fix** | Read `bdaPtr<GpuVertex>(draw.model.vertices)[vertexIndex].pos` directly in the opaque path (or pass `vertexIndex` to `V.create` so only `MeshAlphaVertexOut` loads `texCoord`). Guard `clipCorners[vi] = clip` under `if (isCulling || isDoubleSided)` (uniform). |
| **Expected impact** | Low (opaque raster is small; mostly cleanliness unless vertex-bound on high-poly scenes). |
| **Confidence** | Medium (confirm in `mesh_raster.spv` whether Slang already DCEs `.color`/`.texCoord` in `meshMain`). |

### 4.3 `resolve.slang`: sky ray basis & read-only `binIdsSampled`

| | |
|---|---|
| **Where** | `passes/resolve.slang:47-63,104-110` |
| **Evidence** | 1. `resolveBackground` (`:52-55`) computes `ndc` → `mul(camera.invViewProj, float4(ndc, 0, 1))` → divide by `.w` → subtract `cameraPos`, even though `camera.rayOrigin + pixel.x * camera.rayDx + pixel.y * camera.rayDy` already provides the exact world direction (projective motion `mul(viewProj, float4(dir, 0))` is scale-invariant).<br>2. `binPixel` (`:109`) reads `storageTex2D<uint, kImageFormatR8ui>(targets.binIdsStorage)[pixel]` (a storage image read) instead of the read-only sampled view `uintTex2D(targets.binIdsSampled).Load(int3(pixel, 0))` (already used by `debug_view.slang:253`). |
| **Fix** | 1. Use `const float3 direction = camera.rayOrigin + float(pixel.x) * camera.rayDx + float(pixel.y) * camera.rayDy;` in `resolveBackground` (check `ENGINE_MOTION_TEST` 13/13 for sky motion parity).<br>2. Read `targets.binIdsSampled` in `binPixel` (verify layout transition/access mask in `vk_renderer.cpp`: `binIds` must be in `eShaderReadOnlyOptimal` or `eGeneral` with `eShaderSampledRead`). |
| **Expected impact** | Low (classify + resolve is 0.30–0.59 ms; small bandwidth/ALU trim). |
| **Confidence** | High. |

### 4.4 `light_world.slang` and `light_pdf_mips.slang` (async compute light prep, 5,990 Bistro lights)

| | |
|---|---|
| **Where** | `passes/light_world.slang:51-157`, `passes/light_pdf_mips.slang:14-25` |
| **Evidence** | Runs on async compute every frame (part of Bistro's `0.336 ms` `RayStartWait` under NRC):<br>1. `triangleLight` (`:125-133`) loads `rayInstances`, `primitives`, `nodeInstances.modelIndex`, `models.meshlets`, then calls `loadDrawContext(root, visible, kNoneIndex)` which **re-loads** `nodeInstances`, `models`, `meshletPrimitives`, and `primitives`!<br>2. `triangleLight:151` computes `determinant((float3x3)world) < 0.0` per triangle light even though `(draw.nodeInstance.flags & kNodeFlagFlipWinding) != 0` already holds that bit!<br>3. `centroidFootprint` (`:54`) computes 3× `length(edges[i])` (`3` `sqrt`s) solely to find the shortest edge (`dot(e, e)` needs 0 `sqrt`s).<br>4. `triangleRadiance` (`:99-111`) calls `sampleEmissive` 4× in a loop, repeating `exp2(0)`, `subDdx`/`subDdy` UV-matrix transforms (identical for all 4 taps!), and `emissiveFactor` multiplies 4× instead of once after summing; and `loadCornerVertices` loads/unpacks unused `vertex.color` (and `texCoord` even when `emissiveTex == kNoneIndex`).<br>5. `light_pdf_mips.slang` reduces **1 mip level per dispatch** (7 dispatches + 7 compute barriers for a 128×128 PDF texture on Bistro!). |
| **Fix** | 1. In `triangleLight`, build triangle corners directly from the already-loaded `primitive`, `model`, `meshlet`, and `nodeInstance`, using `kNodeFlagFlipWinding` instead of `determinant(...)`, skipping `vertex.color` and skipping UVs when `emissiveTex == kNoneIndex`.<br>2. Compare squared edge lengths in `centroidFootprint`; hoist the 2×2 UV-matrix transform of `subDdx`/`subDdy` outside the 4-tap loop and multiply by `emissiveFactor * 0.25` once at the end.<br>3. Upgrade `light_pdf_mips.slang` to reduce 3–4 mip levels per dispatch in `groupshared` (same pattern as `hiz_build.slang`), cutting 7 dispatches + 7 barriers down to 2 dispatches + 1 barrier on Bistro. |
| **Expected impact** | Low–Medium on async compute light prep (directly reduces NRC `RayStartWait` on Bistro). |
| **Confidence** | High. |

### 4.5 `exposure.slang`: shared-memory atomic contention in `exposureHistogramMain`

| | |
|---|---|
| **Where** | `passes/exposure.slang:43-50` |
| **Evidence** | Every thread in a 16×16 workgroup (256 threads) executes up to 2 `InterlockedAdd`s into `groupshared uint localBins[256]`. On uniform regions (sky, walls, floor), all 32 lanes of a warp hit the exact same `lowerBin` and serialize 32-way on shared-memory atomics. |
| **Fix** | Add a uniform-bin wave fast path: `if (WaveActiveAllEqual(lowerBin))` → sum `kFixedPointScale - upperWeight` and `upperWeight` via `WaveActiveSum` and emit 1–2 atomics on `WaveIsFirstLane()`, falling back to per-lane atomics on mixed waves. |
| **Expected impact** | Low (post + exposure + present is ~0.12 ms total; quick, zero-risk cleanup). |
| **Confidence** | High (bit-exact). |

---

## 5. Low-impact / workgroup tuning & polish

| # | Where | Issue | Fix | Priority |
|---|---|---|---|---|
| 1 | `passes/indirect.slang`, `rtxdi_streaming_ris.slang`, `rtxdi_shade.slang`, `rtxdi_initial.slang`, `sharc_update.slang`, `glass.slang` | All ray passes use `8×8` row-major workgroups (2 warps/group, no tile swizzling). M8.5 N5 & N7 flag `16×8` (4 warps) and 8×8/Morton thread-group swizzling as untested levers for BVH + L1/L2 ray coherence. | Benchmark `16×8` vs `8×8` and Morton/2D-swizzled dispatch coordinates per M8.5 P3 exp 2–3 (keep only per-pass ABBA winners). | Medium (experiment) |
| 2 | `passes/nrc_resolve.slang:62,70-71` | In the `RawPt` path, `nrcPathRadiance(answer)` at `:70` re-calls `isNrcAnswerFinite(answer)` (18 `isnan`/`isinf` checks) right after `:69` already checked `isAnswerFinite`! | Compute `max(answer.radiance * answer.prefixThroughput, 0.0)` directly when `isQueried && isAnswerFinite`. | Low |
| 3 | `passes/hiz_build.slang:78-97` | Runs `level1` and `level2` groupshared reductions and barriers even on tail dispatches where `push.levelCount` is 1 or 2. | Wrap `level1` in `if (push.levelCount > 1)` and `level2` in `if (push.levelCount > 2)` (both uniform push-constant branches). | Low |
| 4 | `passes/present.slang:31` | Every display pixel (3.7M fragments at 1440p) walks `push.frameRoot → targets → presentSampled / linearSampler` (2 dependent BDA hops). | Pass `presentSampled` and `linearSampler` directly in `PresentPushData` (adds 8 B, total 24 B) to remove both BDA loads from `presentFrag`. | Low |
| 5 | `passes/rtxdi_gi_duplication.slang:54-63` | `[unroll]` on both loops of a 17×17 neighborhood emits 289 unrolled iterations (I-cache bloat). Off by default (`C-O11-1`). | Unroll only the inner loop (17 iterations) and leave the outer loop rolled. | Low |
| 6 | `geometry/triangle_cull.slang:52-54` | `countTriangles` issues `InterlockedAdd` for `trianglesBackface` and `trianglesSmall` even when their wave sums are 0 (stats-only path). | Guard each `InterlockedAdd` on `waveBackface > 0` / `waveSmall > 0`. | Low |

---

## 6. Checked in `-O3` SPIR-V and ruled out (no action)

Inspected directly in `build/cafe-release/shaders/passes/*.spv` so effort is not spent on no-ops:

- **Whole-struct BDA loads (`loadRtxdiConstants`, `loadCamera`, `loadDrawContext`, `loadTargets`, `loadMaterialExtension`, `rtxdiBridgeInit`):** At `-O3`, Slang scalarizes these into per-field loads and DCEs unused fields. For example, `classify.spv` has `0` `FnVars` and only `15` `ulong` + `13` `uint` loads (none of `worldMatrix`/`prevWorldMatrix`), and `nrc_resolve.spv` has `1` `FnVar` and `51` loads total (none of `ReGIR_Parameters` or unused `RtxdiBridgeState` fields). `C-F1-3`'s `RegirParametersView` already covers the one struct that is dynamically indexed (`ReGIR_Parameters`). Do **not** rewrite scalarized struct accessors to raw pointers unless a specific `OpLoad` of a large struct is confirmed in `spirv-dis`.
- **Earlier M0/M1 audit items already settled (`docs/shader_audit.md` §3):** P2 (lane-0 group cull in `cullMeshlets`), P3 (late-phase `ClipBounds` reuse), P7 (whole-struct loads in `mesh_raster`), P8 (relative Hi-Z depth nudge), and P9 (`hiz_build` `Gather`) were already measured and reverted/declined on the RTX 5070.
- **`core/binding.slang` `CheckedBuffer` bounds checks:** Intentional workaround (`C-F3-1`) for RTXDI/NRC robustness assumptions over BDA; keep.
- **`lighting/rtxdi_bridge.slang` `packCompactLight` canonicalization in `light_world.slang`:** Intentional (`M8.1 BUG-A4`) so `worldLights` matches `risLightData`; keep.
- **`resolve.spv` missing `NonUniform` decorations:** Still `0` in `resolve.spv` (tracked as `docs/shader_audit.md` C7 / engine spec Q5; Slang 2026.20 limitation, re-check on Slang upgrade). Note `indirect.spv` (`80`), `glass.spv` (`49`), `sharc_update.spv` (`34`) DO emit `NonUniform` decorations.

---

## 7. Measurement and verification gate

Every item above is implemented in isolated commits / experiments and accepted only on:

1. **SPIR-V & Nsight check:** re-run `spirv-dis` metrics (lines, `FnVars`, `RayQuery` proceeds, `Pow`/`Exp2`/`Sqrt`, `SampleGrad`) and capture Nsight Graphics GPU Trace (registers/thread, local-memory spill bytes, warp occupancy, SM/L1TEX/L2/RT throughput) before and after each §1–§3 change.
2. **Locked-clock ABBA timings (`M8.5 §2`):** `windows-clang-release-checks`, all validation layers and vkconfig off, `nvidia-smi -lgc`, `ENGINE_WINDOW_SIZE=2560x1440` (render `1707×960`, DLSS-RR Quality), `ENGINE_BENCH_FRAMES=2000` (screening) / `6000` (acceptance), across Sponza (`gallery`, `courtyard`) and Bistro (`cafe tables`, `cafe dining`, `street windows`) under `pipeline=rtxpt`, `pipeline=targetRis`, `pipeline=rtxdi`, and `pipeline=rtxgi`.
3. **Quality & validation gate:**
   - `ENGINE_CULL_CHECK=1` (`16/16`), `ENGINE_MOTION_TEST=1` (`13/13`), `ENGINE_DLSS_CHECK=1` (`11/11`);
   - `ENGINE_GUIDE_CAPTURE=1 ENGINE_RT_CHECK=1` (`3/3` DI convergence, `2/2` glass, `8,890/8,890` ray frames);
   - `ENGINE_GI_CHECK=1` (`14/14`);
   - `ENGINE_LAB` 8-bounce `giBias` (`darkLeak == 0`) for any indirect / SHaRC / NRC / NEE change;
   - Core + sync + Best Practices (NVIDIA) + GPU-AV (`ENGINE_GPUAV_RESOLVE_PER_BIN=1`) validation clean (zero new engine messages beyond the §1.3 external NGX/NRC set).

---

## 8. Implementation results

### 8.1 Scope landed vs deferred

- **Landed:** §1.1 (`kGlassShadowTransmittanceSpec` + single-segment visibility/transmittance fusion), §1.2 (`HitOrigin`/`RasterOrigin` replaced with precomputed `float3 spawnOrigin`), §1.3 (`Surface` scalar `uv0`/`uv1`/`uv0Ddx`/`uv1Ddx`/`uv0Ddy`/`uv1Ddy`), §1.4 (`indirect.slang` deferred NRC init, cached `primaryDistance`, SHaRC cache-hit fast path), §1.5 (lazy on-demand `ShaderObjects::SpecializedCache` for `rtxdi_streaming_ris`, `rtxdi_initial`, `rtxdi_temporal`, `rtxdi_shade`, `indirect`, `nrc_update`, `sharc_update`, `rtxdi_gi_shade`, `glass`), §1.6 (`sharc_update_sdk.slang` unrolled propagation copies + gated overflow probe), §2.1 (3-mul Schlick Fresnel), §2.2 (`sampleTriangleLight` algebra canceling `doubleArea`), §2.3 (fused `sampleBrdf`), §2.5 (`evalLight` `rsqrt` + `rangeWindowSq`, trig-free dot-product `sphereMeetsCone`), §2.6 (`sharcCanQueryVoxel` squared comparison), §3.1 (skip `occlusionTex` on ray hits, unlit texture skip, zero-emissive early-out), §3.2 (`hitEmission` early-out + `hitLightIndexForDraw`), §3.3 (lazy `tangents`/`uv1` + hoisted `lodScale` + fused ray-cone footprint), §3.4 (`glassMain` camera ray basis + `kGuideSurface.x` depth load, early single-sided back-face cull, shadow-walk pruning, wave-capped unrolled `layerPixels`), §3.5 (`rtxdi_gi_shade` single `evalBrdfSplit` reuse), §3.6 (`rtxdi_shade` `selectedSample` reuse), §4.1 (`meshlet_cull` + `culling.slang` WVP hoisting, incremental column-step corners, culled-group load skips, wave ballot reject mask), §4.2 (`mesh_raster` opaque `pos`-only load + guarded `clipCorners`), §4.3 (`resolve` sky ray basis + `binIdsSampled`), §4.4 (`light_world` dedup + `kNodeFlagFlipWinding` + squared edge lengths + hoisted UV gradients; `light_pdf_mips` 4-level groupshared reduction), §4.5 (`exposureHistogramMain` wave-uniform atomic coalescing), §5.2 (`nrc_resolve`), §5.3 (`hiz_build`), §5.5 (`rtxdi_gi_duplication`), §5.6 (`triangle_cull`).
- **Deferred (optional future experiments):** §2.4 (hoisting per-surface BRDF invariants onto `RAB_Surface` — needs Nsight VGPR check), §2.5 part 2 (precomputing spot-cone cos/sin in `worldLights` — kept radians so `lights_test` `toWorldLight` contract stays unchanged), §5.1 (`16×8` / Morton tile swizzle), §5.4 (`PresentPushData` direct indices).

### 8.2 `-O3` SPIR-V before vs after (`windows-clang-release-checks`)

| Pass `.spv` | `FnVars` | `float2[2]` | `mat3v4` | `Pow` | `Exp2` | `Sqrt` | `SampleGrad` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `indirect` | `603 → 496` | `90 → 0` | `81 → 48` | `46 → 4` | `4 → 4` | `182 → 113` | `39 → 52` | Unspecialized `.spv` includes SHaRC fast-path; specialized per variant + `NoGlass` at runtime |
| `glass` | `297 → 231` | `51 → 0` | `36 → 26` | `14 → 2` | `0 → 0` | `71 → 35` | `20 → 21` | Specialized on `(hasGlassShadow, isSecondaryResampling)` |
| `nrc_update` | `237 → 186` | `39 → 0` | `27 → 19` | `22 → 2` | `0 → 0` | `78 → 51` | `16 → 17` | Specialized on `hasGlassShadow` |
| `sharc_update` | `281 → 230` | `39 → 0` | `27 → 19` | `22 → 2` | `2 → 2` | `73 → 46` | `16 → 17` | Specialized on `hasGlassShadow` |
| `rtxdi_gi_shade` | `119 → 87` | `36 → 0` | `12 → 16` | `25 → 4` | `0 → 0` | `67 → 24` | `12 → 12` | `SampleGrad → 0` when `NoGlass`; 6× → 1× `evalBrdf` |
| `rtxdi_streaming_ris` | `114 → 98` | `18 → 0` | `6 → 8` | `16 → 1` | `0 → 0` | `43 → 31` | `6 → 6` | Specialized on `(samplingMode, hasBrdfSamples, isInfiniteExact, hasGlassShadow)` |
| `rtxdi_shade` | `127 → 118` | `18 → 0` | `6 → 8` | `12 → 2` | `0 → 0` | `39 → 26` | `6 → 6` | Specialized on `(isSpatialEnabled, isInfiniteExact, hasGlassShadow)` |
| `rtxdi_initial` | `51 → 51` | `0 → 0` | `0 → 0` | `12 → 1` | `0 → 0` | `30 → 25` | `0 → 0` | Specialized on `(samplingMode, hasBrdfSamples, isInfiniteExact)` |
| `resolve` | `40 → 30` | `6 → 0` | `0 → 0` | `0 → 0` | `9 → 2` | `6 → 1` | `9 → 6` | `resolveUnlitMain` strips unused textures; `resolveBackground` uses ray basis |
| `rtxdi_gi_duplication` | `0 → 0` | `0 → 0` | `0 → 0` | `0 → 0` | `0 → 0` | `0 → 0` | `0 → 0` | `1,945 → 462` lines (`-76%`) |

### 8.3 GPU benchmark before vs after (RTX 5070, driver 621.40, 2560×1440 / 1707×960 render, 1500 frames, layers off)

| Pose | Config | DI (ms) | Indirect (ms) | SHaRC / GI (ms) | Glass (ms) | GPU Total (ms) | Total Δ | Non-DLSS Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sponza.gallery` | `rtxpt` | `0.369` | `2.456` | SHaRC `0.390` | — | `7.796` | *(baseline cold-clocked)* | — |
| `sponza.gallery` | `targetRis` | `0.378 → 0.367` | `2.087 → 1.771` (`-15.1%`) | NRC `1.115 → 1.082` | — | `8.050 → 7.835` | `-0.215 ms` | `-6.9%` |
| `sponza.gallery` | `rtxdi` | `2.312 → 1.103` (`-52.3%`) | `1.982 → 1.942` | GI `1.594 → 1.300` (`-18.4%`) | — | `10.334 → 8.870` | `-1.464 ms` (`-14.2%`) | `-22.6%` |
| `cafe tables` | `rtxpt` | `1.962 → 1.693` (`-13.7%`) | `7.135 → 6.078` (`-14.8%`) | SHaRC `1.075 → 0.829` (`-22.9%`) | `1.801 → 1.324` (`-26.5%`) | `16.573 → 14.548` | `-2.025 ms` (`-12.2%`) | `-15.8%` |
| `cafe tables` | `targetRis` | `2.971 → 2.434` (`-18.1%`) | `6.027 → 5.105` (`-15.3%`) | NRC `1.206 → 1.231` | `2.035 → 1.478` (`-27.4%`) | `16.919 → 14.991` | `-1.928 ms` (`-11.4%`) | `-14.9%` |
| `cafe tables` | `rtxdi` | `7.898 → 6.259` (`-20.8%`) | `6.300 → 5.929` (`-5.9%`) | GI `2.528 → 2.159` (`-14.6%`) | `2.080 → 1.438` (`-30.9%`) | `23.900 → 20.857` | `-3.043 ms` (`-12.7%`) | `-15.2%` |
| `street windows` | `rtxpt` | `1.817 → 1.614` (`-11.2%`) | `7.708 → 6.994` (`-9.3%`) | SHaRC `1.094 → 0.883` (`-19.3%`) | `3.415 → 2.729` (`-20.1%`) | `18.720 → 17.186` | `-1.534 ms` (`-8.2%`) | `-11.6%` |
| `street windows` | `targetRis` | `2.796 → 2.390` (`-14.5%`) | `5.593 → 4.916` (`-12.1%`) | NRC `1.195 → 1.231` | `3.640 → 2.901` (`-20.3%`) | `17.825 → 16.350` | `-1.475 ms` (`-8.3%`) | `-12.0%` |
| `street windows` | `rtxdi` | `6.976 → 5.282` (`-24.3%`) | `6.008 → 5.926` | GI `2.292 → 1.976` (`-13.8%`) | `3.565 → 2.661` (`-25.4%`) | `23.885 → 21.097` | `-2.788 ms` (`-11.7%`) | `-14.8%` |

### 8.4 Verification status

- **Unit tests (`ctest`):** 8/8 passed (`hiz_footprint`, `brdf`, `lights`, `rtxdi_math`, `layout`, `lab_registry`, `nrc_library`, `dlss`).
- **Check suite (`tools/check_suite.ps1`):** `cull_rt`, `motion_rt`, `guide_rt`, `dlss`, `gi_seed0`, `val_rtxpt`, `val_targetRis`, `val_rtxdi`, `val_bistro_targetRis`, `gpuav_targetRis` all exited `0` with zero new engine validation, sync, Best Practices, or GPU-AV errors.
