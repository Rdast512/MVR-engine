# M5 — Alpha Testing & Opacity Micromaps (OMM)

**Parent:** [README.md](./README.md) · **Normative:** [engine_spec.md §7.1, §8.2, §10.3, §12.3](../../docs/engine_spec.md) · **References:** `ThirdParty/_deps/src/omm/`, `reference/RTXMG-main/`, `reference/RTXPT-main/`

## 1. Goal

Add full alpha-tested foliage/cutout support (leaves, fences, banners in Sponza & Bistro) in **both** raster visibility and Mega Geometry ray tracing with **zero any-hit shaders** via `VK_EXT_opacity_micromap` + `FORCE_OPACITY_MICROMAP_2_STATE`.

### Prerequisites
- M1 (`vis_raster` bins, `IndirectCount` / `DGC` submission) and M2 (static CLAS + cluster BLAS + PTLAS) complete.
- Device extension `VK_EXT_opacity_micromap` (`micromap = true`) already enabled in [vk_device.cpp](../../src/core/vk_device.cpp).

---

## 2. Logical Sub-Steps

### M5.1 — NVIDIA OMM SDK CPU Baker & `VkMicromapEXT` Upload
- **Files:** `ThirdParty/CMakeLists.txt` (wire `ThirdParty/_deps/src/omm`), `src/rt/vk_omm.{hpp,cpp}` (new), `src/core/assets_loader.cpp`
- **Work:**
  1. At asset load (after M1.1 final cluster triangle order is frozen!), identify primitives whose `GpuMaterial` has `AlphaMask` or `AlphaBlend` (1.0 treats `AlphaBlend` as alpha-tested at cutoff `0.5`, per [engine_spec.md §12.3](../../docs/engine_spec.md#123-transparency)).
  2. Bake 4-state opacity micromaps per alpha primitive using the **NVIDIA OMM SDK** CPU baker (`ommBake`), sampling the **exact same alpha source** the shader reads:
     - `baseColorTex` alpha channel × `baseColorFactor.a` (respecting `KHR_texture_transform` `GpuUvMatrix` from `GpuMaterialExtension` and `baseColorUv`!).
     - Respect `alphaCutoff` (`0.5f` for `AlphaBlend` in 1.0).
     - Respect queried hardware `maxOpacity4StateSubdivisionLevel` (cap subdivision cleanly for memory/quality balance, e.g., level 4–5 for Bistro foliage).
  3. Upload baked OMM data + descriptor array into `DeviceOnly` buffers and build `vk::raii::MicromapEXT` (`vkCmdBuildMicromapsEXT`) on async compute (or load command buffer), attaching the `MicromapEXT` + OMM index buffer to `ModelAllocation` so model unload frees them cleanly.
- **Exit check:** Sponza hanging foliage/chains and Bistro leaves bake and build `VkMicromapEXT` cleanly; log OMM triangle counts, subdivision histogram, and VRAM size; 0 validation errors.

### M5.2 — Per-Cluster OMM Subranges on CLAS & Hardware 2-State Traversal
- **Files:** `src/rt/vk_mega_geometry.{hpp,cpp}`, `src/rt/vk_ptlas.cpp`, `shaders/raytracing/trace.slang`
- **Work:**
  1. Build alpha-tested primitives' CLASes in a separate `vkCmdBuildClusterAccelerationStructureIndirectNV` batch with `VK_CLUSTER_ACCELERATION_STRUCTURE_CLUSTER_ALLOW_OMM_BIT_NV` and per-cluster `opacityMicromapArray` + `opacityMicromapIndexBuffer` subranges matching the final cluster triangle order.
  2. Keep opaque primitives built **without** `ALLOW_OMM_BIT_NV`, and emit `VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR` on opaque instances in `ptlas_build_ops.slang` (leaving alpha-tested instances without `FORCE_OPAQUE`).
  3. Set **`RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE`** on every `RayQuery` (`traceClosest`, `traceVisibility`, `nrc_update`, `sharc_update`) — hardware resolves unknown micro-triangles directly to opaque/transparent with **zero any-hit shaders anywhere**.
- **Exit check:** Foliage shadows and indirect bounce rays pass cleanly through leaf cutouts in `RtDirect`, `RtIndirect`, and `RtClusters` with zero solid quad shadows and zero any-hit shader overhead.

### M5.3 — `AlphaTested` Raster Bin (Switchable `IndirectCount` & `DGC`)
- **Files:** `src/render/vk_culling.{hpp,cpp}`, `src/render/vk_dgc.{hpp,cpp}`, `src/render/vk_shader_objects.{hpp,cpp}`, `src/render/vk_renderer.cpp`, `shaders/passes/vis_raster_alpha.slang` (new)
- **Work:**
  1. Partition `visibleMeshlets` in M1 culling into two bins (`Bin::Opaque = 0`, `Bin::AlphaTested = 1`) based on `GpuMaterialFlag::AlphaModeMask != AlphaOpaque` (stored on `GpuMeshletBounds::flags` so culling needs zero extra indirections!).
  2. Create linked `vis_raster_alpha.slang` mesh + fragment shader object:
     - Mesh stage passes `uv0` (and `uv1` if needed) + `visPayload` + `materialId`.
     - Fragment stage evaluates the exact same `baseColorFactor.a * sampleBaseColorAlpha(...) < cutoff` test (with `GpuUvMatrix` transform) and executes `discard` (using enabled `shaderDemoteToHelperInvocation`).
  3. Dispatch both bins per phase through both `IndirectCount` (`vkCmdDrawMeshTasksIndirectCountEXT`) and `DGC` (`VK_EXT_device_generated_commands`, separate state command buffer per bin, batched `EXPLICIT_PREPROCESS`).
  4. Verify `DebugView::Meshlets` / `RtClusters` silhouette parity on alpha-tested leaves.
- **Exit check:** Sponza & Bistro foliage silhouettes match between primary vis-buffer raster and OMM ray tracing in both `IndirectCount` and `DGC` modes; 0 validation errors.

---

## 3. Synchronization & Tracy Plan

| Pass | Queue | `sync2` Edge | Tracy GPU Zone |
|---|---|---|---|
| `omm_build` (at load) | Async Compute / Load | `MICROMAP_BUILD_WRITE` → `AS_BUILD_READ` (before alpha CLAS build) | `GPU_OmmBuild` |
| `vis_raster_alpha_phase{1,2}` | Graphics | inside Phase 1 & Phase 2 dynamic rendering alongside `vis_raster_opaque` | `GPU_VisRasterAlphaPhase{1,2}` |

Tracy plots: `RT/OmmCount`, `RT/OmmBytes`, `Cull/VisibleAlphaClusters`.

---

## 4. Known External Workarounds & Notes (Verified)

- **Keep `VK_EXT_opacity_micromap` (not `KHR`) + `requireOmm2StateRayFlag()` (`slang#13438`):** Live-verified on `slangc 2026.22.1` + `spirv-val`: Slang emits `RAY_FLAG_FORCE_OMM_2_STATE` without `OpCapability RayTracingOpacityMicromapEXT` and cannot emit `OpacityMicromapIdKHR` required by `VK_KHR_opacity_micromap`. Keep the `spirv_asm` capability declaration from M2 and accept the `WARNING-legacy-extension-new` notice until Slang fixes `#13438`.
- **2-state vs 4-state OMM bake under `FORCE_OMM_2_STATE`:** Under a pure 2-state ray contract (no any-hit shader), 4-state `OC1_4_State` doubles micromap storage vs 2-state `OC1_2_State` for identical trace output; expose bake format (`2-State` vs `4-State`) and max subdivision (`5` vs `6`) + memory budget (`maxArrayDataSize`, e.g. 100 MiB) in the OMM bake config and verify on Bistro.

---

## 5. Verification & Exit Criteria

- **Validation:** 0 errors, 0 warnings with core + `synchronization2` + NVIDIA best practices (startup, unload, `IndirectCount` ↔ `DGC`).
- **Visual:** Foliage cutouts in Sponza and Bistro show crisp silhouettes, accurate leaf-perforated sun shadows, and no black/solid alpha quads in direct or indirect bounce lighting.
- **Performance:** Measure OMM shadow/bounce ray overhead vs opaque-only scene on RTX 5070 (release build, validation OFF) and verify hardware OMM keeps ray cost minimal.
