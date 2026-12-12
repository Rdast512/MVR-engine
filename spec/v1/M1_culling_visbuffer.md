# M1 — GPU Culling, Reverse-Z Hi-Z & Visibility Buffer

**Parent:** [README.md](./README.md) · **Normative:** [engine_spec.md §6–§9](../../docs/engine_spec.md) · **References:** [reference/spec/nvidia_culling.md](../../reference/spec/nvidia_culling.md), `reference/vk_lod_clusters/`

## 1. Goal

Replace the CPU per-frame draw loop (`DeviceGeneratedCommands::updateSequences` + forward `mesh_fragment`) with a **zero-CPU-per-object**, two-phase GPU-culled visibility-buffer pipeline producing all §9.2 primary surface and DLSS-RR guide targets.

### Prerequisites
- Current `pbr` branch (`GpuMaterial` 128 B, sparse `GpuMaterialExtension` 752 B, `VK_EXT_shader_object`, `VK_EXT_descriptor_heap`, `VK_EXT_device_generated_commands`, `DebugView` registry, `CounterReadback`).

---

## 2. Logical Sub-Steps

### M1.1 — Spatial 64V/126T Clusters, Cluster Groups & Quantized Streams
- **Files:** `src/core/geometry_store.{hpp,cpp}`, `src/core/assets_loader.cpp`, `src/core/vk_asset_buffers.{hpp,cpp}`, `src/core/types.hpp`, `shaders/types.slang`
- **Work:**
  1. Switch meshlet builder in `GeometryStore::buildMeshletsForRange` from standard `meshopt_buildMeshlets` to **`meshopt_buildMeshletsSpatial`** (`max_vertices = 64`, `max_triangles = 126`, `cone_weight = 0.0f` for RT + post-1.0 cluster LOD compatibility).
  2. Partition each primitive's meshlets via **`meshopt_partitionClusters`** (target `24`, max `32` clusters/group; groups never span primitives) and reorder meshlets contiguously by group.
  3. Run **`meshopt_optimizeMeshletLevel`** (level 1) + **`meshopt_optimizeVertexFetchRemap`** so vertex/triangle order is finalized before M2 CLAS and M5 OMM baking.
  4. Generate missing normals (flat face normals) and missing tangents (`meshopt_generateTangents`) during glTF load; ensure `NormalBuffer` / `TangentBuffer` are always valid.
  5. Quantize shading streams in `AssetBuffers` (`DeviceOnly`):
     - `Positions`: `float3` (12 B, direct CLAS input for M2).
     - `Normals`: octahedral `snorm16x2` (4 B) or `uint32_t` packed oct16; `Tangents`: oct16 + 1-bit handedness (4 B) — keep positions separate from shading streams (SoA) so culling/raster never fetch normals/tangents/UVs!
     - `Uv0` / `Uv1`: `half2` (`meshopt_quantizeHalf`, 4 B) when representable within tolerance, `float2` fallback flag per model (`GpuModelAttribute`) when UVs exceed half precision.
  6. Add parallel `DeviceOnly` buffers to `AssetBuffers`:
     - `MeshletBounds` (`GpuMeshletBounds`, 32 B: `float3 aabbMin`, `uint32_t primitiveLocalIndex`, `float3 aabbMax`, `uint32_t flags`).
     - `MeshletGroups` (`GpuMeshletGroup`, 32 B: `float3 aabbMin`, `uint32_t firstMeshlet`, `float3 aabbMax`, `uint32_t meshletCount` ≤ 32).
     - Expose their BDA pointers in `GpuModel`.
- **Exit check:** Sponza loads cleanly; `static_assert`s + SPIR-V offsets match; current forward mesh raster still renders identically with quantized streams.

### M1.2 — Reverse-Z `D32_SFLOAT` Depth & 3-Mip-per-Dispatch Hi-Z Pyramid
- **Files:** `src/scene/vk_camera.{hpp,cpp}`, `src/render/vk_renderer.{hpp,cpp}`, `src/render/vk_shader_objects.{hpp,cpp}`, `src/render/vk_hiz.{hpp,cpp}` (new), `shaders/passes/hiz_build.slang` (new)
- **Work:**
  1. Switch depth format in `Renderer::findDepthFormat()` to **`vk::Format::eD32Sfloat`** (usage: `eDepthStencilAttachment | eSampled`), reverse-Z projection in `Camera::updateProjection()` (`near -> 1.0`, `far -> 0.0`, finite far plane), clear `0.0f`, `vk::CompareOp::eGreater`.
  2. Add compute shader-object helper in `ShaderObjects` (`createComputeShader` with `eDescriptorHeap`, zero pipelines).
  3. Implement `HiZPyramid` (`src/render/vk_hiz.{hpp,cpp}`):
     - Power-of-two `R32_SFLOAT` mip chain (`width = prevPow2(renderW)`, `height = prevPow2(renderH)`, up to 1×1, max 13 mips).
     - Separate per-mip `eStorageImage` descriptor-heap slots + one full-chain `eSampledImage` slot + one `VK_SAMPLER_REDUCTION_MODE_MIN` linear-clamp sampler (using already-enabled `samplerFilterMinmax`).
     - Port NVIDIA's 3-mip-per-dispatch `nvhiz-update.comp.glsl` ([nvidia_culling.md §5](../../reference/spec/nvidia_culling.md#5-hi-z-pyramid-generation-nvhiz-updatecompglsl)) into `shaders/passes/hiz_build.slang` (groupshared 2×2 `min` reductions, odd-dimension edge clamping on mip 0).
     - Add `hiz_debug.slang` (or compute/fullscreen debug overlay) to unlock `DebugView::HiZPyramid` (respecting `debugParam(root)` mip selector and `debugScale(root)`).
- **Exit check:** Reverse-Z renders Sponza with zero Z-fighting; `DebugView::HiZPyramid` shows crisp min-reduced depth across all mip levels (`0..maxMip`) with 0 sync2 validation warnings.

### M1.3 — GPU Scene Update & Two-Phase GPU Culling
- **Files:** `src/render/vk_culling.{hpp,cpp}` (new), `src/core/vk_frame_data.{hpp,cpp}`, `shaders/core/culling.slang` (new), `shaders/passes/scene_update.slang` (new), `shaders/passes/cull_instances.slang`, `shaders/passes/cull_groups.slang`, `shaders/passes/cull_clusters.slang`
- **Work:**
  1. **GPU scene update (`scene_update.slang`):** CPU uploads only O(changed) entity transform deltas to ReBAR; GPU computes `GpuNodeInstance` (`worldMatrix`, `prevWorldMatrix`, `boundingSphere`, `FlipWinding` flag) for active entities, eliminating the CPU per-node loop in `FrameData::writeNodeInstances`.
  2. **Shared culling library (`shaders/core/culling.slang`):** Port [nvidia_culling.md §3](../../reference/spec/nvidia_culling.md#3-core-culling-tests-port-to-slang):
     - `intersectFrustumSphere` (pass 1 tests **both** `prevViewProj` and `currViewProj`).
     - `intersectFrustumAabb` (8-corner clip-space outcodes — **reverse-Z near-plane fix: `orBits & (32u | 64u)`**, NOT bit 16!).
     - `intersectSubPixel` (lossless screen-rect pixel-center check using `subPixelPrecisionBits`).
     - `intersectHiZ` (single `SampleLevel` with `MIN` reduction sampler + Niagara mip refinement + small depth bias; near-crossing boxes return visible).
     - `intersectNormalCone` (cluster backface cone test).
  3. **Two-phase culling passes** (all `DeviceOnly` lists + `CounterReadback` stats/overflows):
     - **Phase 1:**
       - `cull_instances` (1 thread/nodeInstance): frustum + prev-Hi-Z (with `prevWorldMatrix`, `prevViewProj`). Passing instances append to `phase1Groups`; Hi-Z rejected instances append to `phase2InstanceCandidates`.
       - `cull_groups` (1 workgroup of 32 threads per cluster group): tests group AABB against frustum + prev-Hi-Z; surviving groups test their ≤32 clusters (1 thread/cluster) for frustum, normal cone, sub-pixel, and prev-Hi-Z. Passing clusters wave-ballot append `GpuVisibleMeshlet { uint32_t nodeInstanceIndex; uint32_t meshletRow; }` (8 B) to `visibleMeshlets[bin]`; Hi-Z rejected clusters set their bit in a per-group `uint32_t rejectMask` (`phase2GroupRejects`).
     - **Phase 2** (after Phase 1 raster + Hi-Z build):
       - Re-test `phase2InstanceCandidates` and `phase2GroupRejects` with **current** transforms/viewProj against the **fresh** Hi-Z pyramid. Append newly visible clusters into `visibleMeshlets[bin]` starting at `phase1Count` so **nothing is drawn twice**.
  4. **History invalidation & debug tools:**
     - Automatically skip Phase 1 Hi-Z occlusion for 1 frame on resize, camera cut, projection change, or scene load/unload (display invalidation reason in ImGui).
     - Add **"Freeze culling"** ImGui checkbox: freezes `cullView` matrices **and** skips Hi-Z rebuilds simultaneously so the camera can fly around the frozen frustum/occlusion result.
     - Read back `CounterReadback` (culled instances/groups/clusters, phase 1 vs phase 2 visible counts, list overflows) 1–2 frames late after the slot fence; plot in Tracy and show in ImGui.
- **Exit check:** `DebugViewFeature::Culling` enabled; Freeze Culling visually proves frustum + Hi-Z + normal-cone culling with zero false positives (zero missing triangles when unfreezing/moving camera); 0 overflow, 0 validation errors.

### M1.4 — `R32_UINT` Visibility Buffer Raster & Switchable `IndirectCount` / `DGC`
- **Files:** `src/render/vk_dgc.{hpp,cpp}`, `src/render/vk_shader_objects.{hpp,cpp}`, `src/render/vk_renderer.{hpp,cpp}`, `shaders/passes/vis_raster.slang` (new), `shaders/passes/cull_build_draws.slang` (new)
- **Work:**
  1. Create render-resolution `R32_UINT` visibility target (`visBuffer`, usage: `eColorAttachment | eStorage | eSampled`). No clear needed — reverse-Z `depth == 0.0` marks empty pixels (`loadOp = eDontCare`, `storeOp = eStore`).
  2. **`cull_build_draws.slang`** (1-workgroup compute pass after each culling phase): writes GPU draw arguments directly from the phase's visible meshlet count:
     - `IndirectCount` mode: writes `VkDrawMeshTasksIndirectCommandEXT` + draw count buffer for `vkCmdDrawMeshTasksIndirectCountEXT` (chunked by `maxMeshWorkGroupCount[0]`).
     - `DGC` mode: writes `MeshDgcSequence` (`MeshPushData` + `VkDrawMeshTasksIndirectCommandEXT`) + `sequenceCountAddress` for `vkCmdPreprocessGeneratedCommandsEXT` + `vkCmdExecuteGeneratedCommandsEXT` (respecting the NVIDIA 616.92 95-sequence chunk / 4 KiB alignment workaround until verified fixed on newer driver).
     - Runtime ImGui toggle switches between `IndirectCount` and `DGC` at frame boundary (replaces startup-only `ENGINE_DGC`).
  3. **`vis_raster.slang`** (mesh + fragment shader object, linked with `eLinkStage | eDescriptorHeap | eNoTaskShader`):
     - Mesh stage: 1 workgroup (32 threads) per `GpuVisibleMeshlet`. Loads up to 64 positions into `groupshared`, emits clip positions, performs per-triangle homogeneous backface cull (`determinant <= 0`, skipping flip for `DoubleSided` by flipping winding so single back-face cull mode handles all meshes) + small-primitive cull via `SV_CullPrimitive`. Emits per-primitive `uint visPayload = (visibleRow << 7) | triIdx` (7 bits covers `0..125`).
     - Fragment stage: writes `visPayload` to `R32_UINT` color attachment 0. Zero texture fetches, zero shading, zero MSAA.
  4. Keep `RasterVariant::GeometryDebug` working over the GPU-culled visible list so `Meshlets` / `Triangles` / `Primitives` / `NodeInstances` debug views reflect live GPU culling (and freeze-culling!).
- **Exit check:** Both `IndirectCount` and `DGC` produce bit-identical `visBuffer` and `depth` images; zero CPU per-object loops remain in `Renderer::recordCommandBuffer`.

### M1.5 — Compute Visibility Resolve, Full `sampleMaterial` & §9.2 Guide Targets
- **Files:** `src/render/vk_gbuffer.{hpp,cpp}` (new), `shaders/material/pbr.slang`, `shaders/geometry/barycentrics.slang` (new), `shaders/passes/vis_resolve.slang` (new)
- **Work:**
  1. Allocate ping-ponged (2 sets for temporal history) render-resolution guide images per [engine_spec.md §9.2](../../docs/engine_spec.md#92-guide-targets-render-resolution):
     - `normalRoughness` (`RGBA16F`), `diffuseAlbedo` (`RGBA16F`), `specAlbedo` (`RGBA16F`), `emissive` (`R11G11B10F`), `motion` (`RGBA16F`), `surface` (`RGBA32_UINT`).
     - Pack all heap indices + render/display extents into `GpuTargets` referenced by `GpuFrameRoot::targets`.
  2. **`shaders/geometry/barycentrics.slang`:** Shared helper decoding `(nodeInstanceIndex, meshletRow, triIdx)` → fetching the 3 vertices → computing perspective-correct barycentrics and exact analytic screen-space derivatives `ddx`/`ddy` at `(x, y)`, `(x+1, y)`, `(x, y+1)` for `SampleGrad`.
  3. **Full `sampleMaterial` in `shaders/material/pbr.slang`:**
     - Shared by both visibility resolve (M1.5) and ray hits (M2–M4).
     - Evaluates core `GpuMaterial` (base color, metallic-roughness, specular-glossiness conversion, normal map with MikkTSpace TBN + `normalScale`, occlusion, emissive, unlit) and sparse `GpuMaterialExtension` (`KHR_texture_transform` via `GpuUvMatrix`, Clearcoat, Sheen, Specular, IOR, Iridescence, Anisotropy, Transmission/Volume/Dispersion parameters) using explicit `SampleGrad` (and `SampleLevel` overload for ray hits).
     - Computes `c_diff`, `f0`, `envBrdfApprox(f0, NdotV, roughness)` (`specAlbedo`), and unjittered screen-space motion vectors (`prevClip - currClip`, view-depth delta in `motion.z`).
  4. **`vis_resolve.slang`** (8×8 compute shader object, later replaced/extended by binned resolve in M6):
     - Reads `depth` (early-out if `0.0`, writing background sentinel) and `visBuffer`.
     - Writes all §9.2 guide images.
     - Temporarily blits/composites `diffuseAlbedo + emissive` (or active `Material` debug view: `BaseColor`, `WorldNormals`, `MetallicRoughness`, `Emissive`, `Depth`) to the swapchain until M3 lighting lands.
  5. Flip `isImplemented = true` on `BaseColor`, `WorldNormals`, `MetallicRoughness`, `Emissive`, `Depth`, `HiZPyramid` in [debug_view.hpp](../../src/render/debug_view.hpp) and OR `DebugViewFeature::Culling | DebugViewFeature::Material` into `Renderer::availableDebugFeatures()`.
- **Exit check:** All 5 `Material` debug views + `HiZPyramid` render crisply on Sponza & Khronos glTF PBR test models (normal maps, UV transforms, specular-glossiness, double-sided faces, mirrored transforms all verified).

---

## 3. Synchronization & Tracy Plan

| Pass | Queue | `sync2` Barrier (in → out) | Tracy GPU Zone |
|---|---|---|---|
| `scene_update` | Graphics | `HOST_WRITE` → `COMPUTE_SHADER_READ/WRITE` | `GPU_SceneUpdate` |
| `cull_phase1` + `build_draws_1` | Graphics | `COMPUTE_WRITE` → `DRAW_INDIRECT` / `COMMAND_PREPROCESS_EXT` + `MESH_SHADER_READ` | `GPU_CullPhase1` |
| `vis_raster_phase1` | Graphics | `COLOR/DEPTH_WRITE` → `COMPUTE_READ` (depth) | `GPU_VisRasterPhase1` |
| `hiz_build_1` | Graphics | `COMPUTE_WRITE` → `COMPUTE_READ` (sampled Hi-Z) | `GPU_HiZPhase1` |
| `cull_phase2` + `build_draws_2` | Graphics | `COMPUTE_WRITE` → `DRAW_INDIRECT` / `COMMAND_PREPROCESS_EXT` + `MESH_SHADER_READ` | `GPU_CullPhase2` |
| `vis_raster_phase2` | Graphics | `COLOR/DEPTH_WRITE` → `COMPUTE_READ` (vis + depth) | `GPU_VisRasterPhase2` |
| `hiz_build_2` | Graphics | `COMPUTE_WRITE` → next frame `COMPUTE_READ` | `GPU_HiZPhase2` |
| `vis_resolve` | Graphics | `COMPUTE_WRITE` → downstream lighting / swapchain blit | `GPU_VisResolve` |

Tracy plots: `Cull/Phase1Visible`, `Cull/Phase2Visible`, `Cull/CulledGroups`, `Cull/CulledClusters`, `Cull/OverflowCount`.

---

## 4. Verification & Exit Criteria

- **Validation:** 0 errors, 0 warnings across startup, camera fly-through, Freeze Culling toggle, `IndirectCount` ↔ `DGC` toggle, swapchain resize, model load/unload (core + `synchronization2` + NVIDIA best practices + GPU-AV in `IndirectCount` mode).
- **Correctness:** Toggle occlusion culling off vs on — rendered pixels match identically on static camera; Freeze Culling shows expected frustum + occluded holes when moving outside the frozen frustum.
- **Performance:** Record baseline release GPU timings (validation OFF) for every M1 pass on RTX 5070 in Sponza and Bistro (if loaded) and compare `IndirectCount` vs `DGC`.
