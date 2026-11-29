# M9 Follow-Up (`M9F`) · Motion-Clean Mode, Compromise Modes & Round 3 Shader Optimizations

**Date:** 2026-11-29 · **Status:** planned (follow-up to [M9 Game Mode](./README.md))  
**Scope:** Builds on the shipped M9.1–M9.6 Game Mode foundation to close the remaining static & **in-motion** stability ceiling, add a **zero-disable Fully Clean Motion Mode**, add **low-impact Compromise Modes** for locked stability + high FPS, and execute **Round 3 Shader & Vulkan Optimizations** that accelerate every preset.  
**Links:** [M9 Game Mode](./README.md) · [Shader Audit R2](../features/planned/shader_optimization_audit_r2.md) · [I16 Denoiser-Friendly Noise](../fixesM1-6/i16_denoiser_friendly_noise.md) · [I10 Mega Geometry Perf](../fixesM1-6/i10_mega_geometry_perf.md) · [Engine Spec §16.5 / §16.8](../../docs/engine_spec.md)

---

## 0. Mandate & Two New Targets

M9 delivered major gains on Bistro `cafe.tables` (`rises -62%..-72%`, `8b.p50 -41%..-87%`, `darkLeak == 0`) and Sponza (`std -31%`, `flicker -48%..-91%`, `rises -91%..-95%`). However, M9's measured results ([M9 §7](./README.md#7-measured-results-rtx-5070-2026-11-29)) exposed a clear plateau:

- All 4 M9 presets plateaued at **`Lit std ≈ 3.11–3.14%`**, **`flicker ≈ 12.3–14.3`**, and **`rises ≈ 0.30/fr`** on Bistro `cafe.tables`.
- `Game: Cleanest Ultra` spent **`12.31 ms` (81 fps)** without beating `Game: Balanced (6.64 ms)` on `std` or `flicker`, and regressed `8b.bias` to `-7.34%`.
- Motion stability (panning, turning through doorways, moving reflections, cluster boundaries, glass in motion) was not yet hardened or gated by automated motion tracks.

This follow-up (`M9F`) targets **three parallel objectives** while keeping every lighting backend (`ReSTIR DI`, `Streaming RIS`, `ReSTIR GI`, `Raw PT 1–4b`, `NRC`, `SHaRC`, `DLSS-RR`, `Denoiser Off`) 100% switchable:

1. **Fully Clean Mode (Zero Disables, Real-Game Motion Stability):**
   - Achieve near-zero flicker, boiling, ghosting, and light pops **both when still and in motion** — matching or exceeding shipped AAA path-traced titles — **without disabling or downgrading any lighting features**.
2. **Compromise Modes (Minimal Visual Impact → Maximum Stability + Performance):**
   - Provide surgical, individually toggleable feature simplifications and curated presets (`Smooth Quality`, `High FPS`, `Competitive`) that intentionally cut the **highest-variance / lowest-perceptual-value** ray work to deliver **rock-solid, boil-free stability AND 170–300+ fps** with minimal perceptual loss.
3. **Round 3 Shader & Engine Optimizations:**
   - Eliminate concrete bottlenecks discovered in the M9 shader audit (inner-loop dominant-light lookup, serial top-K sort, fullscreen PSR scan, secondary hit decode bloat, VGPR pressure, 2D CTA swizzling, and Static Triangle BLAS `V2`), benefiting **every** mode including 1.0 and M9 presets.

---

## 1. Root-Cause Audit of M9's Remaining Gaps (Code-Verified)

Direct inspection of M9's shaders and measured §7 numbers pinpoints **six concrete causes** behind the `3.1% std` / `0.30 rises/fr` / `12.31 ms` plateau and motion instability:

| # | Location | Root Cause Found in Current M9 Code | Impact on Quality / Motion / Perf |
|---|---|---|---|
| **G1** | [light_dominant.slang](../../shaders/passes/light_dominant.slang#L52-L68), [dominant_lights.slang](../../shaders/core/dominant_lights.slang#L49-L65) | `selectBrightestLightsMain` picks 256 **individual triangles** out of 30,587 emissive triangles in Bistro. A single café lamp is 100–300 triangles, so top-4 individual triangles cover **< 4%** of a lamp's flux, leaving 96% in the noisy RIS tail. Worse, the grid is **camera-frustum-locked** (`16×9×16`), so panning/rotating shifts cluster boundaries every few frames (**motion light pops**) and breaks ReSTIR DI temporal MIS (`rtxdi_bridge.slang:631` tests `previousSurface` with the *current* camera). | Caps pop reduction at `0.30/fr` instead of `≤ 0.04/fr`; creates cluster-edge pops in motion. |
| **G2** | [indirect.slang](../../shaders/passes/indirect.slang#L151-L152), [indirect.slang](../../shaders/passes/indirect.slang#L470-L477), [indirect.slang](../../shaders/passes/indirect.slang#L642-L658) | **Two M9.4 bugs:** (1) `kMaxIndirectRadiance = 10.0` clamps **un-exposed** raw radiance instead of displayed luminance (`10.0 / exposure`), darkening bright café multi-bounce (`Game: Ultra` `-7.34%` `8b.bias`, `Game: ReSTIR` `-5.09%`). (2) `AdaptiveTwoSpp` traces 1 single-lobe ray and averages `0.5 * (splitDiffSpec + singleLobe)`, diluting split-lobe variance reduction instead of tracing a true 2nd independent split sample. (3) Secondary bounce NEE (`path_shading.slang:114-196`) uses white noise with **no dominant lights**, so indirect hits near café bulbs still pop. | Explains why `Ultra (12.31 ms)` had worse `flicker` (`14.27`) and `8b.bias` (`-7.34%`) than `Balanced (6.64 ms)`. |
| **G3** | [glass.slang](../../shaders/passes/glass.slang#L155-L195) | `glass.slang` was not upgraded in M9: uses white-noise PCG, no dominant lights on reflected `X2` or glass diffuse share, and never writes `pInMotionVectorsReflections`. In Bistro `cafe.tables` / `street.windows`, **24%+ of pixels are glass**. | Sustained shimmer/boiling on glass jars, windows, and café counters in both stillness and motion. |
| **G4** | [indirect.slang](../../shaders/passes/indirect.slang#L165-L190), [psr.slang](../../shaders/passes/psr.slang#L135-L165), [resolve.slang](../../shaders/passes/resolve.slang#L69-L110), [vk_renderer.cpp](../../src/render/vk_renderer.cpp#L428-L434) | **Motion-stability gaps:** (1) `indirect.slang` emits `pInMotionVectorsReflections` for **all** roughnesses (`< 0.85`) using raw 1-frame `hit.t` and ignoring moving reflected objects (`prevWorldMatrix`), feeding noisy reflection MVs into DLSS-RR on rough metals. (2) `psr.slang` only writes hit distance + reflection MVs, without full mirror guide replacement (`NormalRoughness`, `Albedos`, `Depth`, `Motion`). (3) `resolve.slang` disocclusion uses raw relative depth (`0.12`), flickering on grazing floors in motion. (4) `InPreExposure` changes every frame on camera turns without hysteresis/slew limiting, causing exposure pumping in DLSS-RR history. | Reflection smearing, grazing-edge disocclusion flicker, and dark-to-bright doorway pumping in motion. |
| **G5** | [rtxdi_bridge.slang](../../shaders/lighting/rtxdi_bridge.slang#L627-L637), [light_dominant.slang](../../shaders/passes/light_dominant.slang#L128-L158), [psr.slang](../../shaders/passes/psr.slang#L24-L68) | **M9 shader overhead:** (1) `RAB_GetLightSampleTargetPdfForSurface` calls `loadDominantLightsForWorldPos` (`mat4×vec4` + `log2` + BDA `uint4` load) **inside the 16–32 candidate RIS inner loop** for every single candidate! (2) `assignClusterDominantLightsMain` runs 64 threads per cluster while thread 0 serially sorts 256 candidates (63/64 lanes idle). (3) `psr.slang` dispatches fullscreen even when 0 mirror tiles exist. | Unnecessary `+0.6 to +1.2 ms` overhead on every M9 Game Mode preset. |
| **G6** | [sharc_update.slang](../../shaders/passes/sharc_update.slang), [indirect.slang](../../shaders/passes/indirect.slang#L242-L377) | `Game: Pure Vulkan (SHaRC)` pays `8.62 ms` and `-8.99%` `8b.bias` on Bistro café because `sharcCanQueryVoxel` misses close/glossy café hits (`q=2` continuation runs full `shadeRayHit` + `directLightAt`), while open M8.4 defects (`C-M84-3`, `C-M84-5`, `C-M84-6`) and un-stabilized SHaRC update NEE add variance. | Leaves Pure Vulkan SHaRC `~2 ms` slower and darker than NRC on dense interiors. |

---

## 2. Target 1 · Fully Clean Mode (Zero Disables, Real-Game Motion Stability)

**Goal:** Deliver a production-grade **"real game" clean image** in both stillness and camera/object motion — near-zero flicker, near-zero boiling, zero light pops, zero reflection smearing, zero leaks — **without disabling or downgrading any lighting feature**.

### M9F.1 · Emissive Fixture Clustering + World-Space Snapped Dominant Cascade
Replaces M9.3's individual-triangle frustum grid with a **motion-invariant, fixture-level** deterministic local-light system:

1. **Load-Time Emissive Fixture Clustering (`src/assets/asset_buffers.{hpp,cpp}`, `src/render/vk_world_lights.{hpp,cpp}`):**
   - At asset load, partition emissive mesh triangles (per primitive/material) into connected spatial fixtures (`normal cone ≤ 60°`, bounded radius `≤ 1.5 m`, or authored mesh island):
     - Each `GpuLightFixture` (64 B, `static_assert` in `tests/layout_test.cpp`) stores: `boundingSphere` (`xyz` + `radius`), `firstLightIndex`, `lightCount`, `totalFlux`, `cdfOffset` (prefix-sum area×luminance CDF over member triangles), and `flags` (punctual 1:1 vs triangle fixture).
     - Bistro's `30,587` emissive triangles collapse into **~150–300 physical fixtures** (lamps, sconces, neon signs, chandeliers). Punctual point/spot lights map 1:1 into fixtures automatically.
   - `light_world.slang` updates each fixture's world-space bounding sphere & flux per frame in `< 0.01 ms`.
2. **World-Space Camera-Snapped 3D Cascade (`shaders/core/dominant_lights.slang`, `shaders/passes/light_dominant.slang`):**
   - Replace the camera-rotated `16×9×16` frustum grid with a **world-space snapped cascade** (2 or 3 nested axis-aligned 3D grids, e.g. `16×8×16` fine cells at `1.5 m` + `16×8×16` coarse cells at `6.0 m`, snapped to `2×` cell-size world steps around `cameraPos` — `4,096` clusters × `16 B` = `64 KiB`, L2-resident):
     - **Zero rotation pops:** Rotating the camera never changes which cell a world point maps to!
     - **Zero translation boundary jitter:** Translating the camera shifts the cascade anchor only in quantized world steps; every cell's world bounds remain exact for all surfaces in both current and previous frames → **100% exact ReSTIR DI temporal & spatial MIS exclusion!**
   - **Deterministic Fixture Evaluation (`rtxdi_shading.slang`):**
     - Top-$K$ (`K = 0..4`) dominant **fixtures** per world cell are shaded deterministically every frame: draw **1 area×luminance-weighted triangle** inside the fixture via binary search over `cdfOffset` using **STBN** (`sampleStbn3`), then 1 STBN point on that triangle + 1 shadow ray.
     - Exclusion in `RAB_GetLightSampleTargetPdfForSurface` tests a single `uint16_t fixtureId` per light (packed into `CompactLightRow` / `worldLights`) against the hoisted `uint4 dominantFixtures` — **O(1), unbiased sum (`exact_sun + deterministic_topK_fixtures + ris_tail`)**, eliminating **85–95% of local lamp flux** from the noisy RIS lottery!
3. **Secondary-Bounce Dominant Fixtures (`shaders/lighting/path_shading.slang`):**
   - At bounce-1 indirect hits (`X2`) inside the world-space cascade, optionally evaluate the cell's top-2 dominant fixtures deterministically with STBN (with `kGameSecondaryDominantSpec` specialization) and exclude them from bounce-1 RIS — eliminates indirect light pops on ceilings/walls right next to café sconces!

### M9F.2 · NEE-AT Visibility-Guided Tail Sampling (Room-Aware Local Light Guiding)
Closes the remaining long-tail light lottery in dense occluded interiors (rooms with 10+ fixtures behind walls where ReGIR/Power_RIS still waste candidates on occluded outdoor lights):

- **Feedback Recording (`rtxdi_streaming_ris.slang`, `rtxdi_shade.slang`):** Each frame, unoccluded winning tail samples record `(fixtureId, unshadowedContrib)` into a compact screen-tile / world-cell visibility table (`16×16` screen tiles reprojected via motion vectors + EMA decay `0.85`, or per-world-cascade-cell 16-entry visible fixture cache — `4,096 × 64 B = 256 KiB`!).
- **Async Compute Table Build (`passes/light_nee_at.slang`):** Overlaps graphics vis-buffer/resolve on the compute queue (`≤ 0.12 ms`). Blends geometric flux weight (`20%` exploration floor, guaranteeing zero bias and instant response to newly opened doors/moving lights) with temporally smoothed visible irradiance (`80%`).
- **Switchable alongside Power_RIS & Fixed ReGIR:** `game.lightSampling = powerRis | regirFixed | neeAt` so all three can be A/B tested on identical poses and motion tracks.

### M9F.3 · Motion-Solid DLSS-RR Guides, True Mirror PSR & Pre-Exposure Stability
Closes every motion-stability defect identified in G3 & G4:

1. **Full Tile-Indirect Mirror PSR (`passes/classify.slang` + `passes/psr.slang`):**
   - `classify.slang` tracks a compact `psrTileList` (8×8 tiles containing at least one pixel with `roughness <= psrRoughnessThreshold && max(f0) > 0.04`). `psr.slang` dispatches via `vkCmdDispatchIndirect` (**0.00 ms** on mirror-free scenes).
   - For pure mirrors (`roughness ≤ 0.04`), replaces **all** mirror-relevant DLSS-RR guides (`NormalRoughness`, `DiffuseAlbedo`, `SpecAlbedo`, `Motion`, `Depth`) with the first non-mirror hit transformed through the mirror reflection matrix $M_{\text{refl}}$, plus exact virtual-image reflection MVs accounting for `node.prevWorldMatrix` of moving reflected geometry.
2. **Roughness-Gated & Hit-Distance-Stabilized Reflection MVs (`shaders/passes/indirect.slang`, `shaders/passes/glass.slang`):**
   - Only compute virtual-image reflection MVs for smooth-to-glossy surfaces (`roughness ≤ 0.35`), tracking the hit instance's `prevWorldMatrix` for moving reflected objects.
   - Smoothly blend reflection MVs toward primary surface MVs over `roughness ∈ [0.20, 0.35]` (for `roughness > 0.35`, write primary surface MV — prevents noisy high-roughness hit-distance jumps from destabilizing DLSS-RR!).
   - Reject/clamp extreme 1-frame specular `hit.t` outliers against scene/depth bounds before writing `pInSpecularHitDistance` and `pInMotionVectorsReflections`.
3. **Plane-Distance + Instance-ID Disocclusion Mask (`shaders/passes/resolve.slang`):**
   - Replace raw relative depth check (`relDepthDiff <= 0.12`) with **tangent-plane reprojection error** (`|dot(prevWorldPos - curWorldPos, curGeoNormal)| / max(viewDepth, 0.25) <= 0.025`) combined with normal alignment (`dot >= 0.75`) and **previous-frame draw/instance ID check** (packed into a cheap `R16_UINT` or `R32_UINT` ID target or verified via vis-buffer history).
   - Eliminates false disocclusion flickering on grazing floors/walls during motion while catching thin-silhouette disocclusions cleanly on frame 1!
4. **Hysteresis / Slew-Limited Pre-Exposure (`src/render/vk_renderer.cpp`):**
   - Apply a `±0.05 EV` dead-band and `0.5 EV/s` slew cap to `framePreExposure` fed into `combine.slang` and `InPreExposure`, while `post.slang` continues applying exact continuous `exposure / framePreExposure`.
   - Zero visual exposure lag AND zero DLSS-RR temporal history shock when panning from a dark interior into bright sunlight.
5. **Glass Pass Full Game-Mode Parity (`shaders/passes/glass.slang`):**
   - Wire `kGameStbnSpec` (STBN sampling for glass reflections & diffuse share) and `kGameDominantLightsSpec` (dominant fixtures on reflected `X2`).
   - Output `pInMotionVectorsReflections` for dominant glass reflections (`luminance(glassSpecAlbedo) >= luminance(throughput * specBehind)`), using reflected virtual-image motion.

### M9F.4 · Clean Indirect Integration, Fixed Adaptive 2-SPP & Motion-Aware Caches
Fixes G2 & G6 cleanly without disabling any indirect bounce or cache features:

1. **Exposure-Relative Soft-Knee Firefly Guard (`shaders/passes/indirect.slang`):**
   - Fix `kMaxIndirectRadiance` to operate in **displayed luminance space** (`threshold = maxDisplayedLum / max(exposure, 1e-4)`), and use an energy-preserving **soft-knee roll-off** above `threshold` (`L_out = T + (L - T) / (1 + (L - T) / T)` capped at `2*T`) rather than a hard `10.0` clip.
   - Recovers `Game: Ultra`'s `-7.34%` `8b.bias` loss back to within **`±2.0%`** while suppressing `1000×` caustic spikes!
2. **True Split-Lobe Adaptive 2-SPP + Motion Disocclusion Boost (`shaders/passes/indirect.slang`):**
   - Fix `AdaptiveTwoSpp` (`indirect.slang:642-658`): on flagged high-variance edge / newly-disoccluded pixels, trace a true **2nd independent split diffuse+specular sample** (or 2nd diffuse/specular sample matching the active lobe) and average properly with unbiased NRC/SHaRC weighting — cuts disocclusion & edge flicker in half instead of diluting split-lobe quality!
   - When the camera pans, **every newly disoccluded pixel (`disocclusionMask > 0.5`) automatically gets 2 SPP** for its first frame, making camera turns settle in 1–2 frames with zero trailing noise!
3. **Motion-Aware NRC Training Cadence (`src/render/vk_nrc.{hpp,cpp}`, `src/render/vk_renderer.cpp`):**
   - Replace binary `128f` freeze with a 3-state cadence:
     - **Cut / High Disocclusion (`> 15%` pixels disoccluded or light change):** `2` training iterations/frame (instant convergence).
     - **Smooth Camera Motion:** `1` training iteration/frame (zero weight-jitter boiling while tracking newly revealed rooms).
     - **Static Settled (`> 128` still frames):** `0` training iterations/frame (100% noise-free frozen cache weights).
4. **SHaRC Convergence & Quality Fixes (`src/render/vk_sharc.{hpp,cpp}`, `shaders/gi/sharc_bridge.slang`, `shaders/passes/sharc_update.slang`):**
   - Fix open M8.4 bugs (`C-M84-3` separateEmissive double-count, `C-M84-5` relative firefly guard, `C-M84-6` `resolve=off` guard, `C-M84-4` occupancy counter).
   - Feed `sharc_update.slang` dominant local fixtures + STBN so SHaRC cells converge `3×` faster on dense interiors (closing Bistro café's `-8.99%` darkening gap toward `±3.0%`).

---

## 3. Target 2 · Compromise Modes (Minimal Visual Loss → Perfect Stability + High FPS)

**Philosophy:** In real-time path tracing, ~80% of residual variance (boiling/fireflies) and ~50% of GPU ray cost come from a small handful of **high-variance, low-perceptual-value phenomena**: secondary GGX caustics, secondary normal-map micro-aliasing, broad-roughness specular rays (`r > 0.45`), tiny distant emissive triangles, multi-layer glass reflections, and noisy bounce-1 diffuse NEE where a converged radiance cache already knows the answer.

Every compromise lever below is **individually toggleable** (`game.*` in `SettingsRegistry` + ImGui `Game Mode Quality → Stability & Perf Compromises`), **compiled out via specialization constants when off (0 overhead on Full/1.0 modes)**, and bundled into three curated presets:

### 3.1 Surgical Compromise Levers (`GameCompromiseSettings` inside `GameModeSettings`)

| Lever | Config Key (`game.*`) | Mechanism | Perceptual Visual Impact | Stability / Boiling Win | Est. GPU Win (Bistro 1440p Q) |
|---|---|---|---|---|---|
| **C1 · Roughness Floor** | `game.pathRoughnessFloor` (`0.45–0.60`) | Monotonic roughness floor on bounce $\ge 1$ (already built; tuned higher in compromise tiers) | **Very Low** — primary reflections stay 100% sharp; secondary caustics soften | **High** — kills glossy-on-glossy firefly boiling | `-0.2 to -0.4 ms` |
| **C2 · Diffuse-Only Secondary NEE** | `game.secondaryDiffuseOnly` (`off\|on`) | At bounce $\ge 1$ (`X2`), shade NEE with pure Lambert diffuse (skip secondary GGX specular evaluation) | **Very Low** — secondary point-light specular glints are tiny & mostly noise | **Very High** — removes the #1 source of indirect firefly spikes | **`-0.4 to -0.8 ms`** (`indirect` ALU + VGPR) |
| **C3 · Distant Emissive Tail Cull / Fixture Proxy** | `game.emissiveTailMode` (`full\|fixtureProxy\|cullFaint`) | `fixtureProxy`: distant fixtures (`dist > 4× radius`) evaluate as a single sphere/quad proxy instead of triangle-soup sampling. `cullFaint`: drops sub-threshold distant emissives (`< 0.5%` cell flux) from RIS | **Low** — distant sub-pixel emissive triangles contribute `< 1%` total lighting; fixture brightness stays matched | **Very High** — slashes distant-light selection lottery & pops | **`-0.5 to -1.2 ms`** (DI + `presample` + indirect NEE) |
| **C4 · Roughness-Capped Specular Trace** | `game.maxSpecTraceRoughness` (`1.0` = full, `0.45` = compromise) | Above threshold (e.g. `0.45`), skip the separate Split-Lobe specular ray; integrate via single diffuse/cache ray + specular-weighted cache query | **Very Low** — broad `r > 0.45` GGX lobes are visually near-identical after DLSS-RR | **High** — removes broad-lobe glossy variance on walls/wood/plaster | **`-1.0 to -1.8 ms`** (cuts Split Diff+Spec ray count ~45–60%!) |
| **C5 · Early Cache Diffuse Termination** | `game.earlyCacheDiffuse` (`off\|on`) | On matte primary pixels (`roughness > 0.65`) where bounce-1 hits a valid SHaRC/NRC cell at `hit.t > minVoxelDist`, return cached radiance directly and **skip the secondary NEE shadow ray** | **Low** — slight softening of bounce-1 contact shadows on matte walls; primary DI shadows stay 100% razor-sharp | **Very High** — replaces noisy 1-spp bounce-1 NEE with smooth converged cache | **`-1.5 to -2.5 ms`** (`indirect` shadow rays cut ~50%!) |
| **C6 · Fast Secondary Hit Decode** | `game.fastSecondaryHit` (`off\|on`) | On bounce $\ge 1$ hits, use geometric/interpolated vertex normal (skip tangent buffer + normal-map fetch) and apply `+2.0` texture mip bias | **Virtually Invisible** — hemisphere integration at bounce 1 naturally blurs micro-normals & high-freq texels | **Medium–High** — eliminates sub-pixel normal-map sparkle on indirect bounces | **`-0.5 to -1.0 ms`** (major L1/L2 texture bandwidth & VGPR relief) |
| **C7 · Glass Fast Mode** | `game.glassMode` (`full\|fast\|minimal`) | `fast`: cap `glassMaxLayers = 2` (94.3% of Bistro glass is 1 layer!), evaluate reflected `X2` via cache/Lambert (no secondary RIS), keep shadow transmittance. `minimal`: `maxLayers = 1`, skip per-shadow-ray glass transmittance `RayQuery` | **Low** (`fast`) / **Moderate** (`minimal`: colored glass shadows become opaque) | **High** — kills glass reflection sparkle on Bistro café/street | **`-1.0 to -2.0 ms`** (`glass` drops from `1.5–2.9 ms` → `0.4–0.7 ms`!) |
| **C8 · Soft Pre-Denoiser Spike Guard** | `game.preDenoiserSoftClamp` (`0` = off, `4.0–6.0` = compromise) | Smooth soft-knee clamp in `combine.slang` against 3×3 spatial/reprojected-history median luminance (indirect only; emissive & primary direct untouched) | **Negligible** — only compresses rare `> 5×` single-pixel outliers | **Very High** — guarantees zero bright flashes or DLSS-RR blotch blooms | `0.00 ms` (fused in `combine.slang`) |
| **C9 · Checkerboard Indirect Resolution** | `game.indirectResolution` (`full\|checkerboard`) | Traces bounce-1 indirect on alternating checkerboard pixels (`(x ^ y ^ frame) & 1`), filling missing pixels with an edge-stopping bilateral depth/normal tap before `combine.slang` + DLSS-RR | **Low** on diffuse interiors (primary DI, albedo, normals, mirrors, glass & DLSS-RR stay full-res!) | **High** (halves ray load so extra budget can go to STBN + Dominant-4) | **`-1.8 to -3.0 ms`** (halves all bounce rays!) |
| **C10 · DLSS-RR Input Tier Pairing** | `frame.dlssQuality` (`Quality\|Balanced\|Performance`) | Pairs compromise presets with `Quality` (67%) or `Balanced` (58%) while keeping full guides, STBN & PSR | **Low** at 1440p/4K with DLSS-RR Transformer | **Better in motion** (higher FPS = smaller per-frame motion vectors!) | **`-25% to -40%`** across all fullscreen ray passes |

---

## 4. Curated Preset Matrix (New Presets Added to `PipelinePreset`)

Existing 1.0 presets (`EngineTargetRis`, `EngineTargetTemporal`, `RtxptAnalog`, `RtxdiAnalog`, `RtxgiAnalog`) and M9 presets (`GameBalancedNrc`, `GamePureVulkanSharc`, `GameRestir`, `GameCleanestUltra`) remain intact (with M9 presets automatically benefiting from the G1/G2/G5 fixes and Round 3 shader optimizations). M9F adds **4 new presets** covering Targets 1 & 2, while keeping **`Direct`**, **`Indirect`**, **`Radiance Cache`**, **`Denoiser`**, and all **`Game Mode Quality`** controls 100% unlocked:

| New Preset (`pipeline=*`) | Category | Lighting Backends (Switchable) | Quality & Compromise Bundle | Bistro `cafe.tables` Target (RTX 5070, 1440p) | Sponza `gallery` Target |
|---|---|---|---|---|---|
| **`Game: Clean Motion (Full)`** (`gameClean`) | **Target 1 (Zero Disables)** | `StreamingRis` (or `RestirDi`) + `RawPt` (1–2b, True Split + Disocclusion 2-SPP) + `NRC` (motion-aware) + `DLSS-RR Quality` | **0 features disabled:** Fixture Dominant-4 (world-snapped) + Secondary Dominant-2 + NEE-AT tail + STBN + Full Tile-Indirect Mirror PSR + Roughness-gated ReflMVs + Plane-dist Disocclusion + Slew-limited Pre-Exposure + Glass STBN/ReflMVs + Exposure-relative Soft Firefly Guard | **`Lit std ≤ 1.5%`**, **`flicker ≤ 4.0`**, **`rises ≤ 0.05/fr`**, **0 motion pops**, `darkLeak == 0` · **`~8–10 ms` (100–125 fps)** | **`Lit std ≤ 0.8%`**, **`flicker ≤ 2.0`**, **`~4.5–5.5 ms` (180+ fps)** |
| **`Game: Smooth Quality`** (`gameSmooth`) | **Target 2 · Compromise Tier 1 (Imperceptible Loss)** | `StreamingRis` + `RawPt` (1b) + `NRC` + `DLSS-RR Quality` | Full-res DI & GI + Fixture Dominant-4 + STBN + Full Guides + **C1** (`floor 0.45`) + **C2** (diffuse secondary NEE) + **C4** (`maxSpecRough 0.45`) + **C6** (fast secondary hit) + **C7** (`glass fast`) + **C8** (`softClamp 5.0`) | **`Lit std ≤ 1.3%`**, **`flicker ≤ 3.5`**, **`rises ≤ 0.03/fr`**, `darkLeak == 0` · **`~4.8–5.8 ms` (170–205 fps)** | **`Lit std ≤ 0.7%`**, **`flicker ≤ 1.8`**, **`~3.5–4.2 ms` (240+ fps)** |
| **`Game: High FPS`** (`gamePerformance`) | **Target 2 · Compromise Tier 2 (Stability + Speed)** | `StreamingRis` + `RawPt` (1b, Early Cache) + `NRC` or `SHaRC` + `DLSS-RR Quality` (or `Balanced`) | Fixture Dominant-2 + STBN + Full Guides + **C1–C8** (including **C3** `fixtureProxy`, **C5** `earlyCacheDiffuse`, **C7** `glass minimal`) + optional **C9** (`checkerboard` indirect) | **`Lit std ≤ 1.4%`**, **`flicker ≤ 3.8`**, **`rises ≤ 0.03/fr`**, `darkLeak == 0` · **`~3.5–4.5 ms` (220–280 fps)** | **`Lit std ≤ 0.7%`**, **`~2.5–3.2 ms` (310+ fps)** |
| **`Game: Competitive (Pure Vulkan)`** (`gameCompetitive`) | **Target 2 · Compromise Tier 3 (Ultra-Low Latency, Zero CUDA)** | `StreamingRis` + `RawPt` (Checkerboard + Early Cache) + `SHaRC` (Pure Vulkan, max async overlap) + `DLSS-RR Balanced` | Pure Vulkan (zero NRC CUDA isolation/sync stalls) + Fixture Dominant-2 + STBN + **C1–C9** (`cullFaint`, `earlyCacheDiffuse`, `checkerboard`, `glass minimal`) | **Rock-solid frame pacing**, **`Lit std ≤ 1.6%`**, **`rises ≤ 0.03/fr`** · **`~2.8–3.6 ms` (275–350+ fps)** | **`~2.0–2.6 ms` (380+ fps)** |

> **Testing with `Denoiser Off`:** Every preset above remains freely switchable to `Denoiser → Off` (live `No AA` or `Accumulation`), `Direct → ReSTIR DI`, `Indirect → ReSTIR GI / Raw PT 1–4b`, and `Cache → NRC / SHaRC / Off` so you can directly inspect raw noise, fireflies, and bias of any compromise lever in isolation.

---

## 5. Round 3 Shader & Engine Optimizations (`M9F.5` — Accelerates ALL Modes)

Every optimization below is grounded in direct SPIR-V / shader inspection and preserves bit-exact contracts (`objectToClip`, reverse Z, `safeSpawnPoint` `precise`, `RAY_FLAG_FORCE_OMM_2_STATE`, wave-size independence, zero `ThirdParty/` edits):

| ID | Target Files | Exact Bottleneck & Fix | Expected Impact |
|---|---|---|---|
| **SO-1** | [rtxdi_bridge.slang](../../shaders/lighting/rtxdi_bridge.slang#L627-L637), [rtxdi_streaming_ris.slang](../../shaders/passes/rtxdi_streaming_ris.slang), [rtxdi_initial.slang](../../shaders/passes/rtxdi_initial.slang), [rtxdi_shade.slang](../../shaders/passes/rtxdi_shade.slang) | **Hoist dominant-fixture lookup out of the RIS inner loop:** Currently `RAB_GetLightSampleTargetPdfForSurface` runs `loadDominantLightsForWorldPos` (`mat4×vec4` + `log2` + BDA `uint4` load) on **every single RIS candidate** (16–32×/pixel!). Hoist `gRtxdiBridge.surfaceDominantFixtures` once inside `beginRisBrdf(surface)` (or per surface in `rtxdi_temporal`/`rtxdi_shade`) and check `sample.fixtureId` in registers. | **`-0.3 to -0.6 ms`** on every Dominant-Lights DI pass (removes 15–31 redundant `mat4` + `log2` + memory loads/px). |
| **SO-2** | [light_dominant.slang](../../shaders/passes/light_dominant.slang#L128-L158) | **Wave-parallel top-K reduction + fixture-level scan:** Replace thread-0's serial 256-candidate insertion sort (`63/64` threads idle) with parallel per-lane top-4 tracking + `WaveActiveMax` / shared-memory 2-warp merge, operating over ~150–300 fixtures instead of 30,587 triangles. | Async dominant-grid build drops to **`< 0.03 ms`** even with 4,096 world-cascade clusters. |
| **SO-3** | [classify.slang](../../shaders/passes/classify.slang), [psr.slang](../../shaders/passes/psr.slang), [vk_renderer.cpp](../../src/render/vk_renderer.cpp#L1521-L1532) | **Tile-indirect Mirror PSR (`vkCmdDispatchIndirect`):** `classify.slang` emits a `psrTileList` counter + indirect dispatch args alongside material bins. `psr.slang` dispatches **only** over mirror tiles instead of scanning all `1707×960` pixels. | **`0.00 ms`** on mirror-free scenes; `5–10×` faster on scenes with localized mirrors. |
| **SO-4** | [rtxdi_shading.slang](../../shaders/lighting/rtxdi_shading.slang#L62-L96), [rtxdi_streaming_ris.slang](../../shaders/passes/rtxdi_streaming_ris.slang), [rtxdi_shade.slang](../../shaders/passes/rtxdi_shade.slang) | **Dominant-light fast path:** (1) Pre-cull dominant fixtures whose bounding sphere lies completely behind the surface's `geoNormal` plane before sampling/BRDF evaluation. (2) Reuse hoisted `beginRisBrdf(surface)` (`evalBrdfPrepared`) inside `shadeDominantLightsDeterministically`. (3) Specialize `kGlassShadowTransmittanceSpec` cleanly so glass-free scenes never compile glass `RayQuery` inside the dominant loop. | **`-0.2 to -0.5 ms`** on Dominant-4 passes; lowers VGPR count. |
| **SO-5** | [path_shading.slang](../../shaders/lighting/path_shading.slang#L264-L286), [hit.slang](../../shaders/geometry/hit.slang), [indirect.slang](../../shaders/passes/indirect.slang) | **Fast Secondary Hit Decode (`kGameFastSecondarySpec`):** Compile-time specialization for bounce $\ge 1$ hits that skips tangent fetch, normal-map decode, and TBN orthogonalization, biases texture mip `+2.0`, and optionally strips GGX specular NEE (`kGameSecondaryDiffuseOnlySpec`). | **`-0.8 to -1.5 ms`** on `indirect` (major L1/L2 texture cache & VGPR relief in `Smooth` / `High FPS` / `Competitive`). |
| **SO-6** | [indirect.slang](../../shaders/passes/indirect.slang#L192-L485), [combine.slang](../../shaders/passes/combine.slang) | **Register-pressure & `combine` specialization:** (1) Shrink `BounceTraceResult` by excluding full 112 B `RAB_Surface` from live state when `!isNrcPathCompiled && !isRestirGi` (e.g. Pure Vulkan SHaRC RawPt keeps only `radiance` + `hitT`!). (2) Specialize `combine.slang` on `(isDirectEnabled, isIndirectEnabled, preDenoiserSoftClamp, isAccumulating)` to strip unused branches and texture fetches. | **`-0.3 to -0.6 ms`** on SHaRC / RawPt `indirect` via higher warp occupancy; cleaner `combine`. |
| **SO-7** | All fullscreen ray/spatial passes (`indirect`, `rtxdi_streaming_ris`, `rtxdi_shade`, `rtxdi_gi_shade`, `glass`) | **2D CTA Workgroup Swizzling (vertical strips of 8–16 tiles):** Remaps `SV_DispatchThreadID` in 2D vertical strips (`swizzleTile2D`, `src/render/vk_renderer.cpp` / `core.math`) so adjacent wavegroups traverse overlapping BVH nodes and texture tiles in L2. Bit-identical output; ABBA-gated per pass. | **`-3% to -8%`** on `indirect` & `rtxdi_shade` on memory/BVH-bound Bistro poses (zero visual change). |
| **SO-8** | `src/render/vk_mega_geometry.{hpp,cpp}`, `src/render/vk_rt_scene.{hpp,cpp}` (`§16.5 V2` & `V1`) | **Static Triangle BLAS runtime toggle (`V2`):** Build compacted `PREFER_FAST_TRACE` Triangle BLAS beside Mega Geometry CLAS for static meshes (proven **`-12.4% to -15.1%`** Sponza & **`-5.2% to -14.6%`** Bistro `RaySum` in [i10_mega_geometry_perf.md](../fixesM1-6/i10_mega_geometry_perf.md)). Keep **SER (`V1`)** hook ready behind toggle once upstream Slang `HitObject` fixes land. | **`-0.8 to -1.5 ms`** across **every** ray-tracing pass on static scenes! |

---

## 6. Motion-Stability Verification Suite (`M9F.7`)

Static stability (`30 fps` still camera) is necessary but insufficient for real games. M9F extends `EngineLab` (`src/checks/lab_metrics.cpp`, `tests/lab/m9f_motion_and_modes.lab`) with **quantitative motion metrics**:

| New Metric / Check | What It Measures | Gate (`Clean Motion` / `Smooth` / `High FPS`) |
|---|---|---|
| **`motionFlicker` (reprojected)** | Temporal frame-to-frame luminance delta along ground-truth surface motion vectors on 3 scripted camera tracks: **Bistro café pan**, **Bistro doorway dark→bright turn**, and **Sponza colonnade dolly** | **≤ 4.5%** (`Clean Motion`), **≤ 4.0%** (`Smooth`) |
| **`disocclusionSettle`** | Number of frames for newly disoccluded edge bands to converge within `2%` of steady-state luminance during continuous pan | **≤ 2 frames** (with Disocclusion 2-SPP + Plane-Distance mask) |
| **`clusterPopEvents`** | Count of frame-to-frame `> 25%` local irradiance discontinuities along motion trajectories caused by dominant-light grid transitions | **0 events** (verified by world-space snapped cascade) |
| **`reflectionMotionError`** | Moving-reflection ghosting/smearing error on Bistro metal counters, mirrors, and glass windows (`ENGINE_DLSS_CHECK` moving-reflection track, closing `C-I14-7`) | Clean sharp virtual-image tracking; `≤ 2%` residual smear |
| **`exposurePumpStd`** | Low-frequency luminance oscillation during dark→bright doorway pan with auto-exposure + `InPreExposure` active | **0 visible pumping** (`≤ 0.5%` residual oscillation) |
| **`edgeFlicker` / `flatFlicker`** | Split static flicker metric (`i16 §7.7` Sobel log-mean mask) | `flatFlicker ≤ 1.8%`, `edgeFlicker ≤ 4.5%` on Bistro `cafe.tables` |
| **Perceptual Quality Delta (`Compromise` vs `Clean Motion`)** | 8-bounce converged `SSIM` / `FLIP` / `bias` delta of `Smooth Quality`, `High FPS`, and `Competitive` against `Clean Motion (Full)` and 8-bounce reference | `Smooth`: `bias` within `±3%`, `darkLeak == 0`; `High FPS`: `bias` within `±5%`, `darkLeak == 0` |

---

## 7. Phased Implementation Plan & Dependency Graph

```
Phase A · Core Bug Fixes & Round 3 Quick Wins (immediate perf + bias recovery for all M9 modes)
  ├── SO-1: Hoist dominant lights out of RIS inner loop (rtxdi_bridge.slang)
  ├── G2:   Fix exposure-relative soft-knee kMaxIndirectRadiance + true Split Adaptive 2-SPP
  ├── SO-3: Tile-indirect Mirror PSR (classify.slang + psr.slang)
  └── SO-4: Dominant-light backface pre-cull + hoisted BRDF + glass-shadow specialization

Phase B · Zero Light Pops in Stillness & Motion (M9F.1 + M9F.2 + SO-2)
  ├── Load-time Emissive Fixture Clustering (GpuLightFixture + CDF)
  ├── World-Space Camera-Snapped 3D Dominant Cascade + wave-parallel top-K (SO-2)
  ├── Secondary-bounce Dominant-2 Fixtures (path_shading.slang)
  └── NEE-AT Visibility-Guided Tail Sampling (passes/light_nee_at.slang)

Phase C · Motion-Clean Guide Suite & Glass/Cache Parity (M9F.3 + M9F.4)
  ├── Full Mirror PSR guide replacement (Normal/Albedo/Depth/Motion)
  ├── Roughness-gated, hit-distance-stabilized Reflection MVs (+ moving instance prevWorldMatrix)
  ├── Plane-distance + Instance-ID Disocclusion Mask (resolve.slang)
  ├── Dead-banded / slew-limited InPreExposure (vk_renderer.cpp)
  ├── Glass STBN + Dominant Fixtures + Reflection MVs (glass.slang)
  └── Motion-aware NRC cadence (2 / 1 / 0 iters) + SHaRC M8.4 bug fixes & fixture update NEE

Phase D · Compromise Modes & Deep Shader Optimizations (Target 2 + SO-5..SO-8)
  ├── Compromise levers C1–C9 (fastSecondaryHit, secondaryDiffuseOnly, maxSpecTraceRoughness,
  │   earlyCacheDiffuse, emissiveTailMode, glassMode, preDenoiserSoftClamp, checkerboard indirect)
  ├── SO-5/SO-6/SO-7: Fast secondary decode, SHaRC/RawPt VGPR trim, 2D CTA swizzling (ABBA-gated)
  ├── SO-8: Static Triangle BLAS runtime toggle (V2)
  └── 4 new presets (gameClean, gameSmooth, gamePerformance, gameCompetitive) in ImGui + SettingsRegistry

Phase E · Motion Lab, Validation & NVIDIA Demo Shootout (M9F.7)
  ├── Automated motion tracks (pan, doorway turn, dolly, moving reflection) + split flat/edge flicker
  ├── Full validation sweep (Core + Sync + BestPractices + NVIDIA + GPU-AV + spirv-val + ctest)
  └── Locked-clock ABBA perf + quality tables comparing all presets vs NVIDIA RTXPT / RTXDI / RTXGI
```

---

## 8. Done-When Checklist

- [ ] **Phase A:** `SO-1`, `SO-3`, `SO-4`, exposure-relative soft-knee indirect clamp, and true Split Adaptive 2-SPP landed; `Game: Cleanest Ultra` `8b.bias` recovers from `-7.34%` to within `±2.5%` and beats `Balanced` on `std`/`flicker`.
- [ ] **Phase B:** Emissive fixture clustering + world-space snapped dominant cascade + NEE-AT tail landed; Bistro `cafe.tables` `rises ≤ 0.05/fr`, `clusterPopEvents == 0` under pan/rotate, `diBias` within `±1.0%`, `darkLeak == 0`.
- [ ] **Phase C:** Full mirror PSR, roughness-gated Reflection MVs, plane-distance disocclusion, slew-limited pre-exposure, glass parity, motion-aware NRC, and SHaRC fixes landed; motion lab passes `motionFlicker ≤ 4.5%` and `disocclusionSettle ≤ 2 frames`.
- [ ] **Phase D:** Compromise levers `C1–C9`, `SO-5..SO-8` (including `V2` Triangle BLAS toggle), and presets `Game: Clean Motion (Full)`, `Game: Smooth Quality`, `Game: High FPS`, and `Game: Competitive (Pure Vulkan)` wired into ImGui, `SettingsRegistry`, and `tests/lab_registry_test.cpp` with zero overhead on 1.0 presets.
- [ ] **Phase E:** `spirv-val` clean, `ctest` 100% passing, Vulkan Validation (Core+Sync+BestPractices+NVIDIA) & GPU-AV 0 engine errors, and locked-clock ABBA results recorded in §9 below.

---

## 10. Code Audit Addendum (2026-11-29, post-fix review)

§9 stays reserved for the Phase E ABBA results. This section records a code review of the M9 commit (`a336c1f34`) plus the uncommitted fix set on top of it. Nothing below is measured: perf items are hypotheses to ABBA-gate (bench mode, ±5% noise, ABBA order); correctness items are code-verified unless marked *plausible*.

### 10.1 First-Review Findings: Status

| ID | Finding | Status |
|---|---|---|
| A1 | Dominant-light exclusion read a stale `lastLoadedLightIndex` in `SpatialResampling.hlsli:301-304` (Basic/Raytraced bias loop) | **Fixed:** `RAB_LightInfo` now carries `lightIndex` |
| A2 | Sky reflection MVs projected the reflected direction instead of `-viewDir` (`indirect.slang`, `psr.slang`) | **Fixed** |
| A3 | DI stagnancy not written on unlit pixels; NaN could persist in the 3×3 EMA | **Fixed:** every in-bounds pixel writes; `isfinite` guard; `isDiStagnancyHistoryValid` gates the first frame |
| A4 | Dominant cluster spheres built from the jittered ray basis | **Fixed:** unjittered `invView` + `proj` corners |
| A5 | NRC firefly clamp scaled the other split lobe by the selected lobe's ratio | **Fixed:** clamps only the added NRC term in X2 space |
| A6 | ReGIR "bias fix" disabled BRDF candidates | **Replaced** by cell-aware source PDF (see N1–N3) |
| A7 | SHaRC anti-leak offset on query only | **Fixed:** `sharc_update.slang` applies the same offset (spec id 28) |
| A8 | Candidate prefilter by global flux only | **Improved:** top-2 per stride by camera-proximity score (see N5) |
| A9 | 1.0 presets overwritten by `applyPipelinePreset` | **Fixed:** `isGameModePreset` gates guides and SHaRC fields; test added |
| A10 | Adaptive 2-SPP extra pass overwrote lobe guides | **Retracted:** the extra pass `continue`s before the guide block |
| A11 | Single Lobe + reflection MVs: MV is 0 on frames whose sample picks diffuse, so it toggles per frame on glossy pixels | **Open** (subsumed by M9F.3 §2 roughness gating; also write the primary MV as the fallback) |
| A12 | PSR: hit roughness test reads `mat.roughnessFactor` only; PSR runs after glass and overwrites the glass-refined specular hit distance | **Open** |
| A13 | Blue noise: 4× void-and-cluster at startup is O(N²) per mask (~80M scans), comment claims < 8 ms; `idx >> 6u` hardcodes log2(64); unused `frameSync` | **Open:** embed the 16 KiB table or bake offline |
| A14 | Stale comments: "64x4096 atlas" ([types.slang](../../shaders/types.slang), [types.hpp](../../src/core/types.hpp), [rtxdi_bridge.slang](../../shaders/lighting/rtxdi_bridge.slang)), "64x64x64" (UI, registry, `vk_renderer.hpp`, `game_mode.hpp`), disocclusion "R8_UNORM" (format is R16F) | **Open** |
| A15 | No M9 entries in [considerations.md](../considerations.md) (ReGIR estimate, frustum-grid motion, anti-leak constants, unimplemented fixture clustering) | **Open** |

### 10.2 New Findings in the Fix Set

| ID | Location | Finding | Impact | Fix |
|---|---|---|---|---|
| **N1** | [rtxdi_presample.slang](../../shaders/passes/rtxdi_presample.slang) `atomicAddFloat` | Per-cell `weightSum` totals use a CAS float add. `lightsPerCell` is 512 (RTXDI default) and the build group is 256, so each cell takes 16 wave-level adds from 2 workgroups in undefined order. Float addition is not associative, so `regirCellWeightSums` differ by ULPs run to run, and the BRDF source PDF with them. | Breaks the byte-repeatable contract of the stability / light-change / screen-edge checks and the settings lab whenever `game.regirBiasFix` is on. | Deterministic reduction: each 256-slot group tree-reduces in groupshared and writes one partial per (cell, group); the reader sums the `lightsPerCell / 256` partials in fixed order. No atomics, no `fillBuffer` or clear barrier (every partial is rewritten each frame). |
| **N2** | [vk_rtxdi.cpp](../../src/render/vk_rtxdi.cpp) `recordLightPreparation`, `rtxdi_presample.slang` | The cell-sum work (fill, barrier, one extra `risBuffer` load, `RAB_LoadLightInfo`, `RAB_GetLightTargetPdfForVolume` per slot, CAS) runs whenever `IsReGIREnabled()`, including 1.0 / `rtxdi` analog configs that never read the sums. | Violates M9 §0.4 "zero overhead for 1.0 modes"; skews the `rtxdi` analog comparison. | Host writes `regirCellWeightSums = 0` and skips the fill unless `GameFlag::RegirBiasFix`; the shader already branches on `!= 0`. |
| **N3** | [rtxdi_bridge.slang](../../shaders/lighting/rtxdi_bridge.slang) `RAB_EvaluateLocalLightSourcePdf` | `p̂(l, cell) / mean(slot weightSum)` is a consistent estimate of ReGIR's light-strategy PDF, but the light candidates use their own slot's `1 / W`. The two MIS weights for the same sample still don't sum exactly to 1, so bias is reduced, not removed. The comments say "unbiased". Also *latent*: non-compact (spot) slots never set `activeRegirCell`, so when every ReGIR candidate of a surface is a spot light, the BRDF PDF uses the unjittered cell instead of the drawn one (Sponza and Bistro have no spots). | Wording, plus a measurement duty. | Say "consistent estimate"; gate on `diBias` / `dimBias` ±1% and `EmissiveStrengthTest` p90 across 5 seeds (M9.3 gate). For spots, capture the cell in `RAB_LoadLightInfo` when called from ReGIR selection, or record the cell index RTXDI picks. |
| **N4** | [debug_view.slang:362](../../shaders/passes/debug_view.slang#L362) | The SHaRC cached-radiance debug view queries at the raw position, while `indirect` and `sharc_update` offset by the anti-leak term. | With anti-leak on, the debug view shows cells the renderer never reads. | Apply the same offset under the same option. |
| **N5** | [light_dominant.slang:60-69](../../shaders/passes/light_dominant.slang#L60-L69) | The Stage-1 proximity score uses a step function (`frustumScale` 1.0 / 0.5 / 0.25 / 0.15 at abs(NDC) 1.35 / 2.25 and `w > -4`). A light crossing a threshold changes its score by 2×, which can swap it in or out of the 512 candidates. | More motion pops on top of G1. | Smooth falloff, e.g. `saturate` on NDC distance, until the M9F.1 world-space cascade replaces it. |
| **N6** | [indirect.slang](../../shaders/passes/indirect.slang) (`0.05`), [sharc_update.slang](../../shaders/passes/sharc_update.slang) (`kSharcAntiLeakMaxOffset`), `0.25` voxel fraction in both | The anti-leak offset must match between query and update (A7), but its constants are duplicated in two files. | Future drift silently reintroduces the query/update hash mismatch. | One shared constant (and helper) in `gi/sharc_bridge.slang`. |
| **N7** | [vk_dominant_lights.cpp](../../src/render/vk_dominant_lights.cpp), `psr` dispatch in [vk_renderer.cpp](../../src/render/vk_renderer.cpp) | No Tracy CPU/GPU zone and no `GpuTimerScope` for `DominantLightSelect`, `DominantLightAssign` or `Psr`. | Their cost is invisible in the bench (`light prep` hides the async pair) and Phase A has no baseline. | Add zones plus a timer scope for each before the Phase A ABBA. |

### 10.3 Zero-Quality-Loss Optimizations (Round 3 additions)

"Exact" means bit-identical output (same operations on the same values, or an order change whose result cannot differ). Each item is ABBA-gated on the 9-case matrix of [audit R2 §7](../features/planned/shader_optimization_audit_r2.md#7-verification--abba-measurement-gate). Items already listed in §5 are only refined here.

| ID | Target | Change | Why output is unchanged | Expected win |
|---|---|---|---|---|
| **SO-9** | `RAB_GetLightSampleTargetPdfForSurface` ([rtxdi_bridge.slang](../../shaders/lighting/rtxdi_bridge.slang)) | Run the cheap rejections first (`RAB_IsSurfaceValid`, `isLit`, `nDotL <= 0`, `geoNormal · l <= 0`), then the dominant-set lookup. | Every path returns 0 either way; only the order of independent zero-returns changes. | Skips the `mat4×vec4` + `log2` + 16 B BDA load for every back-facing / below-`geoNormal` candidate. |
| **SO-10** (refines SO-1) | bridge + `rtxdi_initial` / `rtxdi_streaming_ris` / `rtxdi_shade` / `rtxdi_temporal` | Per-surface dominant-set cache in `gRtxdiBridge` (`cachedDomPos`, `cachedDomLights`), filled in `beginRisBrdf` and refilled on a position mismatch (spatial / temporal neighbors). `shadeDominantLightsDeterministically` reuses it. | The cluster is a pure function of `(position, viewProj)`; a cache hit returns the same `uint4`. | One lookup per surface instead of one per candidate (16–32/px) plus one in the deterministic shade. |
| **SO-11** | `computeDisocclusion` ([resolve.slang](../../shaders/passes/resolve.slang)) | Test the tap nearest `prevPos` (`int2(round(prevPos))`, clamped) first, then the rest. | The function returns 0 on any match and 1 if none match, so tap order cannot change the result. | Flat interiors already exit on the first tap (a coplanar neighbor passes the 0.12 depth / 0.70 normal test), so the gain is at edges and silhouettes, where the current order can load up to 9 × 16 B before the matching center tap. Small; bundle with other `resolve` changes. |
| **SO-12** | ReGIR cell sums | The N1 deterministic partial-sum reduction. | Fixes N1 and removes CAS spin loops, the `fillBuffer` and its barrier. | Async `presample` back toward its pre-fix ~0.66 ms. |
| **SO-13** | ReGIR cell sums | The N2 host-side gate. | Nothing reads the sums with the flag off. | All ReGIR configs without the flag. |
| **SO-14** | `RAB_LoadCompactLightInfo` | The `activeRegirCell` capture (flag test plus a `GpuRtxdiConstants.regir` BDA load) also runs in path-vertex NEE (`indirect`, `nrc_update`, `sharc_update`) and in `rtxdi_presample`, where `numBrdfSamples == 0` and nothing reads the cell. Gate it on a bridge bool that only the BRDF-sampling passes set in `beginRisBrdf`. | The captured value is never consumed in those passes. | Small per-candidate saving in the most expensive pass (`indirect`). |
| **SO-15** | `traceAndShadeBounce` SHaRC branch ([indirect.slang](../../shaders/passes/indirect.slang)) | On a cache miss, `shadeRayHit` runs a second time with full normals, reloading `loadRayDrawContext`, `loadMaterial` and the corner vertices. Pass the first call's `DrawContext` / material row into the second decode (a `shadeRayHitForDraw` overload, like `decodeHitForDraw`). | Same inputs, same functions; only redundant loads go away. | Cache-miss pixels under SHaRC (`Game: Pure Vulkan`, 8.62 ms on `cafe.tables`). |
| **SO-16** (refines SO-2) | `light_dominant.slang` | (1) Stage 1 also writes a packed copy of the 512 candidate rows (only the fields `localLightVolumeWeight` reads), so each of the 2,304 Stage-2 groups does coalesced loads instead of 512 gathered 64 B `GpuLight` rows (~75 MB of L2 traffic per frame). (2) Wave-parallel top-K with the same `(weight desc, index asc)` order replaces thread 0's insertion sort, whose `[4]` arrays are dynamically indexed `Function` variables in `light_dominant.spv` (local memory). (3) Stage 1 keeps its exact `i mod 256` partitions but reduces each partition with a wave instead of a serial loop on one SM. | Same candidate set, same scores, same total order: identical `uint4` per cluster. | Async-queue time; frees overlap for PTLAS and presample. |

**Checked and ruled out:**
- **Large `GpuCameraData` / `GpuFrameRoot` copies in `gRtxdiBridge`:** `rtxdi_shade.spv` has no `Private` variables. Slang turns the bridge into SSA, so after specialization the driver drops the unused member loads. No action.
- **Reordering glass shadow-walk layers:** the `glassMaxLayers` cap and the `kGlassMinThroughput` early exit make the result depend on layer order. Not exact; excluded.
