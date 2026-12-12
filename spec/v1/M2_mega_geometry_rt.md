# M2 — Mega Geometry RT Bring-Up (Static CLAS + Cluster BLAS + Async PTLAS)

**Parent:** [README.md](./README.md) · **Normative:** [engine_spec.md §10, §13](../../docs/engine_spec.md) · **References:** `reference/vk_lod_clusters/`, `reference/RTXMG-main/`, `reference/vk_partitioned_tlas-main/`, `reference/vk_timeline_semaphore/`, `spec/VkExtensionsSpecs/VK_NV_cluster_acceleration_structure.md`, `spec/VkExtensionsSpecs/VK_NV_partitioned_acceleration_structure.md`

## 1. Goal

Build the unified **RTX Mega Geometry** ray-tracing scene directly from M1's `64V / 126T` meshlets (`VK_NV_cluster_acceleration_structure` + `VK_NV_partitioned_acceleration_structure`) with per-frame PTLAS updates overlapping graphics on the **async compute queue**, and prove exact triangle-level parity between raster visibility buffer hits and ray hits.

### Prerequisites
- M1 complete (`64V/126T` spatial meshlets finalized post-optimize, `GpuNodeInstance`, `visBuffer`, `barycentrics.slang` + `sampleMaterial`).
- Device extensions already enabled in [vk_device.cpp](../../src/core/vk_device.cpp): `VK_NV_cluster_acceleration_structure`, `VK_NV_partitioned_acceleration_structure`, `VK_KHR_ray_query`, `VK_KHR_ray_tracing_position_fetch`, `VK_KHR_acceleration_structure`, `VK_NV_compute_occupancy_priority`, `timelineSemaphore`.

---

## 2. Logical Sub-Steps

### M2.1 — Static CLAS per Meshlet & Cluster BLAS per Primitive
- **Files:** `src/rt/vk_mega_geometry.{hpp,cpp}` (new `engine_rt` or `engine_render` module), `src/core/vk_asset_buffers.{hpp,cpp}`, `src/core/types.hpp`, `shaders/types.slang`
- **Work:**
  1. Query build sizes via `vkGetClusterAccelerationStructureBuildSizesNV` for:
     - `VK_CLUSTER_ACCELERATION_STRUCTURE_TYPE_TRIANGLE_CLUSTER_NV` (1 CLAS per meshlet, `maxVertices = 64`, `maxTriangles = 126`, position format `R32G32B32_SFLOAT`, index type `UINT8` directly reading `MeshletTriangles` + `MeshletVertices`!).
     - `VK_CLUSTER_ACCELERATION_STRUCTURE_TYPE_CLUSTERS_BOTTOM_LEVEL_NV` (1 cluster BLAS per primitive referencing its contiguous range of meshlet CLAS addresses).
  2. **Two-step compact build (`MOVE_OBJECTS`):**
     - Build CLASes into transient `DeviceOnly` build buffer using `VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV` + scratch buffer.
     - Read back exact compacted byte sum (or GPU prefix sum in M7/ST1), allocate tight `DeviceOnly` permanent CLAS pool (`VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | eShaderDeviceAddress`), and execute `VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_MOVE_OBJECTS_NV` to eliminate the 3–5× worst-case size overestimate.
     - Build 1 cluster BLAS per primitive (`CLUSTERS_BOTTOM_LEVEL_NV`) into tight `DeviceOnly` BLAS storage, storing each primitive's `blasDeviceAddress` and per-cluster `clusterId = modelRelativeMeshletIndex`!
  3. **Separate Opaque vs AlphaTested batches:** Build opaque clusters without `VK_CLUSTER_ACCELERATION_STRUCTURE_CLUSTER_ALLOW_OMM_BIT_NV` so only alpha-tested primitives (wired in M5) pay OMM overhead.
  4. Attach CLAS/BLAS allocations to `ModelAllocation` so model unload frees them cleanly alongside geometry slices.
- **Exit check:** Sponza builds all 5,184 CLASes + 103 cluster BLASes cleanly with `MOVE_OBJECTS` compaction; log worst-case vs compacted VRAM bytes in `Device`/`MegaGeometry`; 0 validation errors.

### M2.2 — Async Compute Queue & Timeline Semaphore Infrastructure
- **Files:** `src/core/vk_frame_sync.{hpp,cpp}`, `src/render/vk_renderer.{hpp,cpp}`
- **Work:**
  1. Add async compute command pool (`device.computeIndex`, `Queue family 2`) and `MAX_FRAMES_IN_FLIGHT` primary command buffers to `FrameSync`.
  2. Add a calibrated `VkTracyContext` for the async compute queue (alongside graphics queue context).
  3. Create a Vulkan 1.4 **timeline semaphore** (`rtTimelineSemaphore`) coordinating async compute ↔ graphics:
     - Graphics signals `frameValue` after ray consumers finish reading the previous frame's PTLAS.
     - Async compute waits on `frameValue - MAX_FRAMES_IN_FLIGHT` (or previous slot), runs PTLAS update (and M3/M6 light prep), then signals `rtReadyValue`.
     - Graphics waits on `rtReadyValue` at `VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT` right before stage 10 (Direct Lighting / RT debug pass), overlapping stages 1–9 (culling + vis raster + Hi-Z + resolve) with async compute!
  4. Add ImGui runtime toggle **"Async compute for RT/lights"** (default `ON`; `OFF` runs the exact same passes serially on the graphics queue for A/B profiling per `vulkan-dev §7.2`).
  5. When `capabilities.hasComputeOccupancyPriority` is true, apply appropriate occupancy priority to async compute submits so async AS builds do not starve graphics rasterization.
- **Exit check:** Timeline sync runs cleanly with both Async ON and Async OFF (0 `SYNC-HAZARD-*` warnings); Tracy timeline shows async compute overlapping graphics stages 1–9.

### M2.3 — GPU-Written `GpuRayInstance` & In-Place PTLAS (`VK_NV_partitioned_acceleration_structure`)
- **Files:** `src/rt/vk_ptlas.{hpp,cpp}` (new), `shaders/passes/ptlas_build_ops.slang` (new), `shaders/types.slang`
- **Work:**
  1. Partition scene entities into spatial partitions (e.g., static world partitions + dynamic partition, bounded by `capabilities.partitionedAccelerationStructure.maxPartitionCount`).
  2. **`ptlas_build_ops.slang`** (compute shader object on async compute):
     - Reads dirty/changed `GpuNodeInstance` rows and primitive `blasDeviceAddress`es from `GpuFrameRoot`.
     - Emits `VkPartitionedAccelerationStructureWriteInstanceDataNV` ops (`instanceCustomIndex = nodeInstanceIndex`, `instanceFlags = FORCE_OPAQUE` for opaque primitives, 3×4 row-major transform from `worldMatrix`, `accelerationStructure = blasDeviceAddress`) + indirect op count.
     - **Zero-work fast path:** When no entities moved/loaded since last frame, emits `0` ops so PTLAS update is a no-op!
  3. Execute `vkCmdBuildPartitionedAccelerationStructuresNV` on async compute (full build on first frame / scene topology change; in-place partition update on entity transform deltas).
  4. Publish the live PTLAS device address into `GpuFrameRoot::tlas` (and `GpuRayInstance` metadata table into `GpuFrameRoot::rayInstances`).
- **Exit check:** Static camera emits 0 PTLAS ops; moving an entity updates only its partition in-place on async compute with 0 validation/sync errors.

### M2.4 — Unified `decodeHit`, Position Fetch & RT Geometry Debug Pass
- **Files:** `shaders/raytracing/trace.slang`, `shaders/raytracing/hit.slang`, `shaders/passes/rt_debug.slang` (new), `src/render/vk_renderer.cpp`, `src/render/debug_view.hpp`
- **Work:**
  1. **`shaders/raytracing/trace.slang`:** Thin `RayQuery` helpers:
     - `traceClosest(tlas, rayOrigin, rayDir, tMin, tMax, rayFlags)` returning committed hit (`instanceCustomIndex`, `clusterId = CommittedClusterIDNV`, `primitiveIndex`, `barycentrics`, `hitT`, `frontFace`, plus `CommittedTriangleVertexPositionsKHR` via `VK_KHR_ray_tracing_position_fetch`).
     - `traceVisibility(tlas, rayOrigin, rayDir, tMin, tMax, rayFlags)` using `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER`.
  2. **`shaders/raytracing/hit.slang`:** Implement `decodeHit(...)` mapping `(nodeInstanceIndex, clusterId, triIdx, barycentrics)` into the exact same vertex-attribute interpolation and `sampleMaterial(..., SampleLevel)` path used by `vis_resolve.slang`, using hardware-fetched positions (`VK_KHR_ray_tracing_position_fetch`) for offset ray origins (`offsetRayOrigin(pos, geoNormal)`).
  3. **`shaders/passes/rt_debug.slang`** (compute shader object): Shoots primary rays through the PTLAS when `DebugView::RtClusters` or `DebugView::RtHitDistance` is selected, colorizing via `debugIdColor(clusterId)` / `debugHeatmap(hitT * debugScale(root))` from [debug.slang](../../shaders/core/debug.slang).
  4. Flip `isImplemented = true` on `RtClusters` and `RtHitDistance` in [debug_view.hpp](../../src/render/debug_view.hpp) and enable `DebugViewFeature::RayTracing` in `Renderer::availableDebugFeatures()` once PTLAS is valid.
- **Exit check:** Flipping between `DebugView::Meshlets` (raster vis buffer) and `DebugView::RtClusters` (PTLAS primary rays) shows **identical cluster IDs, colors, and silhouettes** on Sponza including mirrored/instanced nodes.

---

## 3. Synchronization & Tracy Plan

| Pass | Queue | `sync2` / Timeline Edge | Tracy GPU Zone |
|---|---|---|---|
| `clas_blas_build` | Async Compute (at load) | `AS_BUILD_WRITE` → `AS_READ` (timeline signal before commit) | `GPU_ClasBlasBuild` |
| `ptlas_build_ops` | Async Compute | `COMPUTE_WRITE` → `AS_BUILD_READ` | `GPU_PtlasOps` |
| `ptlas_update` | Async Compute | `AS_BUILD_WRITE` → timeline signal → graphics `COMPUTE_SHADER_READ` | `GPU_PtlasUpdate` |
| `rt_debug` (when active) | Graphics | waits on `rtTimelineSemaphore` → writes swapchain/HDR debug target | `GPU_RtDebug` |

Tracy plots: `RT/ClasCount`, `RT/ClasCompactedMiB`, `RT/BlasCount`, `RT/PtlasUpdatedOps`.

---

## 4. Known External Workarounds (Verified)

- **Driver `eBuildClustersBottomLevel` scratch overrun (`621.01`, retest canary on `621.40`):** `vkCmdBuildClusterAccelerationStructureIndirectNV` wrote 144 B (`36` dwords of `0xFFFFFFFF`) past `buildScratchSize`. Pad transient cluster-BLAS scratch by `alignUpSize(std::max<vk::DeviceSize>(64 * 1024, blasScratchBytes / 16), scratchAlignment)` (freed after load; 0 persistent VRAM).
- **Slang `2026.22.1` OMM 2-state ray-flag capability (`slang#13438`, live-verified with `spirv-val`):** `slangc` emits `RAY_FLAG_FORCE_OMM_2_STATE` (`0x400`) without `OpCapability RayTracingOpacityMicromapEXT` and cannot emit `OpacityMicromapIdKHR` (which is why we stay on `VK_EXT_opacity_micromap`). Declare `SPV_EXT_opacity_micromap` + `OpCapability RayTracingOpacityMicromapEXT` via `spirv_asm` in `requireOmm2StateRayFlag()` inside `shaders/raytracing/trace.slang` and call it from every ray helper.
- **SER shelved to post-1.0 V1 (`slang#12554/#13763/#13772/#13774` + driver `621.01` post-reorder wave-op/GPU-AV faults):** Keep all 1.0 ray tracing on compute `RayQuery`.

---

## 5. Verification & Exit Criteria

- **Validation:** 0 errors, 0 warnings with core + `synchronization2` + NVIDIA best practices (both Async Compute ON and OFF, startup, entity move, unload).
- **Parity:** `DebugView::Meshlets` vs `DebugView::RtClusters` pixel-for-pixel silhouette & cluster-ID match (aside from sub-pixel tie breaks).
- **Memory:** Log CLAS compaction ratio (expect ~3–5× reduction vs worst-case build size) and verify `ModelAllocation` unload cleanly frees CLAS/BLAS memory with zero VMA leaks.
