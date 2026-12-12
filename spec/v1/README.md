# Version 1.0 PBR Implementation Specifications

**Normative parent:** [docs/engine_spec.md](../../docs/engine_spec.md) · **Target:** NVIDIA RTX 5070 (Blackwell, 12 GB, ReBAR required), Vulkan 1.4+ (`vk::raii`, C++23), Slang SPIR-V 1.6+ · **Branch:** `pbr`

This folder splits the Version 1.0 roadmap ([engine_spec.md §16.2](../../docs/engine_spec.md#162-version-10-milestones)) into 9 ordered, independently verifiable milestone specifications (**M0** verification preparations + **M1–M8** rendering milestones). Each milestone breaks down into small sub-steps (`M*.1`, `M*.2`, ...) that compile, pass validation, and produce visible/measurable output before moving on.

---

## 1. Milestone Sequence & Dependency Graph

```mermaid
flowchart LR
    Base["Current pbr Base<br/>(Vulkan 1.4, ReBAR PBR,<br/>ShaderObj, DebugViews)"]
    M0["M0: Isolated Checks DLL,<br/>PBR Asset Suite & Validation"]
    M1["M1: GPU Culling,<br/>Reverse-Z Hi-Z & VisBuffer"]
    M2["M2: Mega Geometry RT<br/>(CLAS + BLAS + PTLAS)"]
    M3["M3: Direct Lighting (RTXDI),<br/>DLSS-RR/NRD & Post"]
    M4["M4: Indirect 1-Bounce PT,<br/>NRC & SHaRC"]
    M5["M5: Alpha Testing & OMM"]
    M6["M6: Material Binning &<br/>Emissive Lights"]
    M7["M7: Compressed Pipeline &<br/>Async Loading"]
    M8["M8: 1.0 Acceptance<br/>(Bistro, Ground Truth, Perf)"]

    Base --> M0
    M0 --> M1
    M1 --> M2
    M2 --> M3
    M3 --> M4
    M2 --> M5
    M4 --> M5
    M3 --> M6
    M4 --> M6
    M5 --> M7
    M6 --> M7
    M7 --> M8
```

| Milestone | Spec | Core Deliverable | Unlocks `DebugViewFeature` |
|---|---|---|---|
| **M0** | [M0_testing_and_validation.md](./M0_testing_and_validation.md) | Dual-sink Debug / file-only Release logging, CPU-centric (no ARM/IMG) + GPU-AV-only validation profiles (`error,warn,perf`), isolated `engine_checks` DLL (`src/checks/`), curated `gltf/2.0/` PBR suite & stability/boiling harness | — |
| **M1** | [M1_culling_visbuffer.md](./M1_culling_visbuffer.md) | Spatial 64V/126T meshlets + groups, reverse-Z Hi-Z, 2-phase GPU culling, `R32_UINT` vis buffer, `IndirectCount`/`DGC` switch, compute resolve + §9.2 guides | `Culling`, `Material` |
| **M2** | [M2_mega_geometry_rt.md](./M2_mega_geometry_rt.md) | Static CLAS per meshlet + cluster BLAS per primitive, async compute queue + timeline sync, GPU-written `GpuRayInstance` + in-place PTLAS, `decodeHit` + position fetch | `RayTracing` (geometry views) |
| **M3** | [M3_direct_lighting_dlss_post.md](./M3_direct_lighting_dlss_post.md) | glTF Appendix B GGX/VNDF BRDF, async `light_world`, RTXDI (Streaming RIS / ReSTIR DI / Off), Halton jitter, NGX DLSS-RR + NRD (`ReBLUR`/`ReLAX`) + `Off`/`Accumulation` toggles, auto exposure + tonemap | `RayTracing` (direct), `Dlss` |
| **M4** | [M4_indirect_pt_nrc_sharc.md](./M4_indirect_pt_nrc_sharc.md) | Full-res raw uncorrelated 1-bounce PT, NRC 0.16 (`VK_NVX_binary_import`), SHaRC compute BDA cache, optional ReSTIR GI toggle, `combine`, RTXPT/RTXDI/RTXGI presets | `Sharc`, `Nrc` |
| **M5** | [M5_alpha_omm.md](./M5_alpha_omm.md) | NVIDIA OMM SDK CPU bake, OMM CLAS subranges, `FORCE_OPACITY_MICROMAP_2_STATE`, `AlphaTested` raster bin (zero any-hit shaders) | — |
| **M6** | [M6_material_binning_emissive.md](./M6_material_binning_emissive.md) | 8×8 tile classification + binned resolve (`DispatchIndirect` / `DGC`), emissive-triangle lights, `Power_RIS` / `ReGIR_RIS` light presampling | — |
| **M7** | [M7_compressed_streaming_async.md](./M7_compressed_streaming_async.md) | Timeline deferred destruction (zero load/unload `waitIdle`), automatic KTX2 BC7/BC5 + GDeflate cache, ReBAR upload ring + `vkCmdDecompressMemoryEXT`, Taskflow worker loading | — |
| **M8** | [M8_acceptance_bistro_perf.md](./M8_acceptance_bistro_perf.md) | Full Bistro on 12 GB RTX 5070, accumulation ground-truth verification, release Tracy/Nsight profiling beating NVIDIA RTXPT/RTXDI/RTXGI at 2560×1440 DLSS-RR Quality (60+ fps) | — |

---

## 2. Verified Baseline Already on Branch `pbr`

Do not re-implement or duplicate any of these — build directly on them:

- **Device & Extensions** ([vk_device.cpp](../../src/core/vk_device.cpp), [vk_device.hpp](../../src/core/vk_device.hpp)): Vulkan 1.4.363+, `vk::raii`, ReBAR required & logged (`11.66 GiB` on RTX 5070), `64V / 126T` cluster limit check against both mesh shader and CLAS limits, `VK_EXT_shader_object`, `VK_EXT_descriptor_heap`, `VK_EXT_mesh_shader`, `VK_EXT_device_generated_commands`, `VK_NV_cluster_acceleration_structure`, `VK_NV_partitioned_acceleration_structure`, `VK_EXT_opacity_micromap`, `VK_KHR_ray_query`, `VK_KHR_ray_tracing_position_fetch`, `VK_EXT_memory_decompression`, `VK_KHR_present_wait2`, `VK_EXT_present_timing`, `VK_NVX_binary_import`, `VK_NV_compute_occupancy_priority`, `VK_NV_cooperative_vector`, `VK_KHR_maintenance11`, distinct graphics (`0`), transfer (`1`), and async compute (`2`) queues with priorities `1.0` / `0.5`.
- **Memory & Upload Primitives** ([vk_utils.hpp](../../src/util/vk_utils.hpp), [vk_asset_buffers.hpp](../../src/core/vk_asset_buffers.hpp)): `BufferMemoryMode::DeviceOnly` (bulk geometry) vs `BufferMemoryMode::Rebar` (direct WC writes for `Materials`, `PbrExt`, `Lights`), move-only mapped `StagingBuffer`, non-blocking `recordStagedCopies`, `CounterReadback` (`DeviceOnly` → `HOST_CACHED` system RAM).
- **PBR Material Data** ([pbr.hpp](../../src/core/pbr.hpp), [pbr.cpp](../../src/core/pbr.cpp), [material_store.hpp](../../src/core/material_store.hpp)): 128 B `GpuMaterial` + sparse 752 B `GpuMaterialExtension` (16 B-aligned, precomputed 2×3 `GpuUvMatrix`, all 12 glTF 2.0 KHR extensions parsed in [assets_loader.cpp](../../src/core/assets_loader.cpp)), `packMaterialBatch` + `writeMaterialBatchDirect`, mirrored in [types.slang](../../shaders/types.slang) and [pbr.slang](../../shaders/material/pbr.slang).
- **Debug Views** ([debug_view.hpp](../../src/render/debug_view.hpp), [debug.slang](../../shaders/core/debug.slang)): 16 B `GpuDebugView` inside `GpuFrameRoot` (120 B), declarative `kDebugViews` table with reserved entries for Culling, Material, RT, GI, and DLSS-RR, runtime `availableDebugFeatures()` gating, `ENGINE_DEBUG_VIEW` env override.
- **Vendored SDKs & Local References:**
  - `ThirdParty/_deps/src/`: `meshoptimizer`, `KTXSoftware`, `taskflow`, `tracy`, `mimalloc`, `rtxdi`, `nrc`, `sharc`, `omm`, `dlss`, `nrd`, `bcdec`.
  - `reference/`: `vk_lod_clusters`, `RTXMG-main`, `vk_partitioned_tlas-main`, `RTXPT-main`, `RTXDI`, `RTXGI`, `vk_denoise_dlssrr`, `vk_memory_decompression`, `vk_device_generated_cmds-master`, `vk_minimal_latest`, `vk_timeline_semaphore`, `vk_compute_mipmaps`, plus `D:\Solis` (RTXDI `RAB_*` bridge + NRD ReLAX demodulation/confidence reference) and [reference/spec/nvidia_culling.md](../../reference/spec/nvidia_culling.md).

---

## 3. Cross-Cutting Rules (Every Milestone)

1. **Zero legacy bindings or pipelines:** Buffers via BDA (`vk::DeviceAddress`); images/samplers via `VK_EXT_descriptor_heap` (`tex2D` / `samplerOf` / storage heap handles). Raster and compute use `VK_EXT_shader_object` only; third-party exceptions are ImGui's descriptor pool, NGX DLSS-RR's isolated command buffer, and NRC's SDK command buffer (always rebind engine resource + sampler heaps after).
2. **Struct ABI discipline:** Every C++ ↔ Slang struct uses `-fvk-use-scalar-layout`, column-major matrices, explicit padding, C++ `static_assert(sizeof)` + key `offsetof`, and SPIR-V `OpMemberDecorate Offset` verification via `spirv-dis`.
3. **Memory placement:**
   - `DeviceOnly`: bulk geometry, CLAS/BLAS/PTLAS/OMM, GPU-written lists/counters, render targets.
   - `Rebar` (write-combined, CPU write-only): `Materials`, `PbrExt`, `Lights`, `ModelTable`, per-frame `GpuFrameRoot` / `Camera` / deltas, future GDeflate upload ring.
   - `HOST_CACHED` system RAM: `CounterReadback` and any CPU-read stats/timers (never read ReBAR VRAM from CPU).
4. **GPU list safety:** Every GPU append uses wave-ballot compaction (`WaveActiveCountBits` → 1 atomic/wave), checks `index < capacity`, clamps on overflow, and increments an overflow counter displayed in ImGui.
5. **Every engine feature is runtime-toggleable (0 ms when off):** Culling (`Occlusion`, `Freeze`), Dispatch (`IndirectCount` / `DGC`), Resolve (`Binned` / `Monolithic`), `Async Compute`, `OMM`, `Direct` (`Off` / `Streaming RIS` / `ReSTIR DI`), `Emissive Lights`, `Light Presampling`, `Indirect` (`Off` / `Raw 1-Bounce PT` / `ReSTIR GI`), `Radiance Cache` (`Off` / `NRC` / `SHaRC`), `Denoiser` (`DLSS-RR` / `NRD ReBLUR` / `NRD ReLAX` / `Off No AA` / `Off Accumulation`), `Auto Exposure`, `Tonemap`, and `GPU GDeflate` all switch cleanly at frame boundaries with history reset and zero wasted dispatches or allocations when disabled.
6. **Tracy mandatory from first commit:** `ZoneScopedN` per CPU pass/system/job, calibrated `TracyVkNamedZone` per GPU pass (both graphics and async compute contexts), `TracyPlot` for counts/overflows/memory budget, `TracyAllocN`/`TracyFreeN` only for dynamically resized resources.
7. **Validation & profiling bar:**
   - Debug verification: **0 errors, 0 warnings** under core + `synchronization2` + NVIDIA best practices (+ GPU-AV whenever BDA or bindless indexing changes).
   - Performance measurements: **only** on `windows-clang-release` with vkconfig and all validation layers **off**, GPU at P0 clocks, rolling averages over ≥ 200 frames.
8. **Code style:** Follow `cpp-guidelines` (`PascalCase` types, `camelCase` methods/members, no trailing `_` or `m_`, `kPascalCase` constants, `vk::raii`, `clang-format -i`) and `main-guidelines` (KISS/DRY/YAGNI, short lowercase "why" comments).
9. **Verified external workarounds (pinned environment):** Driver `621.40` (RTX 5070), Slang `2026.22.1`, Vulkan SDK `1.4.363.1`, RTXDI `3.2` (`b67f61c`), NRC `0.16.0.0` (`7de30e4`). Each milestone (`M2`–`M6`) lists the verified driver/SDK/compiler workarounds required for its passes so they are built in from day one and re-checked on upgrades.

---

## 4. `GpuFrameRoot` Planned Growth Schedule

`GpuFrameRoot` stays the single BDA root passed in push data. Fields are appended in 8-byte aligned blocks (explicit padding, `static_assert` updated per milestone):

| Milestone | Added Fields to `GpuFrameRoot` |
|---|---|
| Baseline (`pbr`) | `camera`, `instances`, `models`, `primitives`, `materials`, `pbrExtensions`, `lights`, `tlas`, `nodeInstances`, `drawRecords`, counts, `GpuDebugView` (120 B) |
| **M1** | `targets` (`GpuTargets` BDA — render-target/guide heap indices + render/display extents), `cullView` (prev/curr matrices, Hi-Z info, freeze flag), `visibleMeshlets`, `cullCounters`, `frameIndex`, `historyValid` |
| **M2** | `tlas` (live PTLAS handle/address), `rayInstances`, `clasTable` (per-model cluster BLAS/CLAS metadata) |
| **M3** | `worldLights`, `worldLightCount`, `rtxdiConstants`, `exposureBuffer`, `jitter` (curr/prev Halton), `lodBias` |
| **M4** | `nrcConstants`, `sharcHashBuffer`, `sharcAccumBuffer`, `sharcResolvedBuffer`, `lightingFlags` (composable toggle bitmask) |
| **M5** | (uses per-primitive/per-material alpha fields already in `GpuMaterial` + CLAS OMM subranges — no root bloat) |
| **M6** | `emissiveTriangles`, `emissiveTriangleCount`, `tileBins`, `lightPdfMips` |
| **M7** | (decompression & async upload are transfer/compute-only; no hot-frame root fields) |
