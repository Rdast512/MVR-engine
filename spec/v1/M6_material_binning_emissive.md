# M6 — Material Binning & Emissive-Triangle Lights

**Parent:** [README.md](./README.md) · **Normative:** [engine_spec.md §9.1, §10.2, §11.2, §11.3](../../docs/engine_spec.md) · **References:** `reference/RTXPT-main/`, `reference/RTXDI/`, `reference/vk_device_generated_cmds-master/`

## 1. Goal

Eliminate shader divergence in visibility-buffer material resolve via **8×8 tile classification + per-bin dispatch**, and turn **every emissive surface in the scene** (Bistro neon signs, street lamps, shop interiors) into properly importance-sampled **emissive-triangle lights** with async-compute light presampling.

### Prerequisites
- M1 (`visBuffer`, `vis_resolve.slang`), M3 (`light_world.slang`, RTXDI direct), and M4 (`pathtrace.slang` bounce-1 NEE) complete.

---

## 2. Logical Sub-Steps

### M6.1 — 8×8 Tile Classification & Binned Resolve (`DispatchIndirect` / `DGC` Switch)
- **Files:** `src/render/vk_material_bins.{hpp,cpp}` (new), `src/render/vk_shader_objects.{hpp,cpp}`, `shaders/passes/vis_classify.slang` (new), `shaders/passes/vis_resolve_bin.slang` (new)
- **Work:**
  1. Define material shader bins matching `GpuMaterial` / `GpuMaterialExtension` cost tiers:
     - `Bin 0 — Background`: sky pixels (`depth == 0.0`) — clears guides + writes sky/motion without fetching geometry or materials.
     - `Bin 1 — Standard`: core metallic-roughness `GpuMaterial` (`extensionIndex == kNoneIndex`, not unlit) — zero branch/load on `pbrExtensions`.
     - `Bin 2 — Unlit`: `GpuMaterialFlag::Unlit` — writes `emissive` directly, skips normal/roughness/BRDF packing.
     - `Bin 3 — PbrExtended`: `extensionIndex != kNoneIndex` (UV transforms, clearcoat, sheen, specular, anisotropy, iridescence, specular-glossiness) — loads sparse `GpuMaterialExtension` fields via `materialExtensionPtr`.
  2. **`vis_classify.slang`** (1 workgroup = 1 8×8 tile):
     - Reads `depth` and `visBuffer` for the 8×8 tile, determines each pixel's `binId`, writes per-pixel `binId` (`R8_UINT`), computes tile-level bitmask of present bins via `WaveActiveBitOr` + `groupshared`, and appends the packed tile coord `(tileX, tileY)` to each present bin's tile list (wave/workgroup atomic, capacity-clamped with overflow counter).
     - Builds per-bin dispatch arguments (`DispatchIndirect` args or DGC compute execution-set sequences).
  3. **`vis_resolve_bin.slang`** (specialized per bin via Slang generics / link-time constant `kResolveBin`, zero preprocessor soup):
     - Dispatched per non-empty bin using the same runtime switch (`IndirectCount` → `vkCmdDispatchIndirect` vs `DGC` → `VK_EXT_device_generated_commands` compute execution set).
     - Early-outs on pixels where `binId != kResolveBin` (the overlap guard) so every pixel is shaded exactly once with uniform control flow across the tile.
- **Exit check:** Bit-identical guide output vs monolithic `vis_resolve.slang`; release Tracy timing confirms faster resolve on scenes mixing standard + extended PBR + sky tiles in both `DispatchIndirect` and `DGC` modes.

### M6.2 — Emissive-Triangle Light Extraction (`light_world.slang`) & MIS
- **Files:** `src/core/assets_loader.cpp`, `src/core/vk_asset_buffers.{hpp,cpp}`, `shaders/passes/light_world.slang`, `shaders/passes/rtxdi_direct.slang`, `shaders/passes/pathtrace.slang`
- **Work:**
  1. At model load, identify primitives whose material has non-zero emissive (`any(emissiveFactor > 0)` or `emissiveTex != kNoneIndex`) and store a compact `DeviceOnly` `EmissivePrimitive` / `EmissiveTriangle` index range on `GpuModel` (only emissive triangles, not whole meshes!).
  2. Extend **`light_world.slang`** (on async compute) to expand each active entity's emissive triangles into `GpuWorldLight` entries (`v0`, `edge1`, `edge2`, `flux`, `radiance`, `emissiveTex`/`uv`, `doubleSided`) alongside punctual lights (`KHR_lights_punctual`), computing world-space area and radiant flux per frame.
  3. **Single-counting / MIS:**
     - Primary vis-buffer emissive surfaces write `emissive` guide directly (added once in `combine`).
     - Bounce-1 BRDF hits (`pathtrace.slang`) on emissive triangles apply **MIS weight** against the NEE light-sampling PDF (or exclude direct emissive double-count when NEE already sampled emissives at `X₁`), eliminating bright emissive bias vs 8-bounce Accumulation ground truth!
- **Exit check:** Bistro neon signs, café string lights, and glowing shop windows cast accurate colored soft area shadows and indirect bounce lighting with zero double-counting vs Accumulation reference.

### M6.3 — Async Light Presampling (`Power_RIS`, `ReGIR_RIS`, `Uniform`)
- **Files:** `src/lighting/vk_light_presample.{hpp,cpp}` (new), `shaders/passes/light_pdf_mips.slang` (new), `shaders/passes/rtxdi_presample.slang` (new), `src/ui/engine_ui.cpp`
- **Work:**
  1. Build the local light PDF mip hierarchy (`light_pdf_mips.slang`) and RTXDI presampling passes (`rtxdi_presample.slang`) on **async compute** right after `light_world.slang` (still overlapping graphics stages 1–9 before the single `rtTimelineSemaphore` signal!).
  2. Wire runtime ImGui selector for light presampling:
     - **`Power_RIS`** (flux-weighted RTXDI light tiles — fast general default).
     - **`ReGIR_RIS`** (world-space spatial grid of presampled local lights — huge win for Bistro with thousands of local street/café lights!).
     - **`Uniform`** (baseline comparison).
  3. Feed the active presampled light structure into **both** M3 direct lighting (`rtxdi_direct.slang`) **and** M4 bounce-1 X₂ NEE (`pathtrace.slang`) + cache update passes (`nrc_update` / `sharc_update`).
- **Exit check:** Bistro with hundreds/thousands of emissive triangles + punctual lights renders cleanly with low variance under both `Power_RIS` and `ReGIR_RIS`, and async compute keeps light prep hidden behind graphics culling/raster/resolve.

---

## 3. Synchronization & Tracy Plan

| Pass | Queue | `sync2` / Timeline Edge | Tracy GPU Zone |
|---|---|---|---|
| `light_world` → `light_pdf_mips` → `rtxdi_presample` | Async Compute | `COMPUTE_WRITE → COMPUTE_READ` chain → single `rtTimelineSemaphore` signal (shared with PTLAS) | `GPU_LightWorld`, `GPU_LightPdfMips`, `GPU_LightPresample` |
| `vis_classify` | Graphics | `COMPUTE_WRITE` → `DRAW_INDIRECT` / `COMMAND_PREPROCESS_EXT` + `COMPUTE_READ` | `GPU_VisClassify` |
| `vis_resolve_bin[*]` | Graphics | `COMPUTE_WRITE` → stage 10 lighting read | `GPU_VisResolveBinned` |

Tracy plots: `Resolve/Bin0Tiles`, `Resolve/Bin1Tiles`, `Resolve/Bin2Tiles`, `Resolve/Bin3Tiles`, `Lights/PunctualCount`, `Lights/EmissiveTriangleCount`.

---

## 4. Known External Workarounds (Verified)

- **Vulkan SDK `1.4.363.1` GPU-AV crash on `INDIRECT_BINDABLE` shader objects:** VVL 1.4.363.1 cannot instrument `VkIndirectExecutionSetEXT` shader objects and segfaults frame 0 under GPU-AV. Run GPU-AV passes with the `DispatchIndirect` toggle (DGC off); core, `synchronization2`, and NVIDIA best practices run clean on both paths.
- **Slang `2026.22.1` + RTXDI 3.2 `ReGIR_Parameters` by-value spill (verified in `InitialSampling.hlsli` / `ReGIRSampling.hlsli`):** Passing the 1.3 KB `ReGIR_Parameters` struct by value from BDA causes Slang to copy 52-ring arrays into thread-local memory (`OpVariable Function`). Wrap in a lightweight `RegirParametersView` holding the BDA pointer and `#define ReGIR_Parameters RegirParametersView` before including RTXDI headers.
- **Zero local-light guard on `Power_RIS` presampling:** Skip `rtxdi_presample` dispatch when `localLightCount == 0` and early-out in the shader when `lightPdf == kNoneIndex` (prevents `tex2D(kNoneIndex)` on sun-only scenes).
- **Area-light visibility ray self-intersection:** Shorten emissive-triangle visibility ray `TMax` by `1e-3` relative (`kLightSampleShortening`) so visibility rays do not self-hit the sampled light triangle at its endpoint (keep full `TMax` for punctual lights).

---

## 5. Verification & Exit Criteria

- **Validation:** 0 errors, 0 warnings across `DispatchIndirect` ↔ `DGC`, `Power_RIS` ↔ `ReGIR_RIS` ↔ `Uniform`, and emissive light scenes.
- **Ground truth:** Emissive-lit Bistro interior/exterior matches unbiased multi-bounce Accumulation reference (confirming correct MIS / no double counting).
- **Performance:** Compare binned resolve (`DispatchIndirect` vs `DGC`) against monolithic `vis_resolve`, and `ReGIR_RIS` vs `Power_RIS` on Bistro on RTX 5070 (release build, validation OFF).
