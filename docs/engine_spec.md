# Engine End-Goal Specification

**Updated:** 2026-12-10 · **Status:** target architecture, normative for new work · **Branch:** `pbr`
**Related docs:** [vulkan_extensions_reference.md](./vulkan_extensions_reference.md), [meshlet_culling_options.md](./meshlet_culling_options.md), [pbr_lighting_materials.html](./pbr_lighting_materials.html), [settings.md](./settings.md), [VkExtensionsSpecs](../spec/VkExtensionsSpecs/README.md), [V1 Implementation Specs](../spec/v1/README.md)

The engine is a **GPU-driven, bindless, hybrid visibility-buffer + real-time path tracing renderer** built on **Vulkan 1.4+** (`vk::raii`, C++23) and **Slang**, targeting **NVIDIA RTX (ReBAR required)** with **RTX 5070 (Blackwell, 12 GB)** as the reference GPU. Its purpose is maximum performance and visual fidelity using current GPU hardware features and modern data-driven architecture, without legacy fallbacks.

---

## 1. Scope

### 1.1 Goals

1. **Beat NVIDIA's reference demos (RTXPT, RTXDI, RTXGI) in FPS** while hitting **60+ fps with full ray-traced lighting** (no raster lighting, no baked lighting) at **2560×1440 (DLSS-RR Quality)** on the RTX 5070, using modern Vulkan 1.4+ and data-driven GPU code.
2. **One unified engine covering RTXPT, RTXDI, and RTXGI via runtime toggles.** Every major rendering subsystem — Direct lighting (`Off` / Streaming RIS / ReSTIR DI), Indirect bounce 1 (`Off` / raw uncorrelated 1-bounce PT / ReSTIR GI), multi-bounce radiance cache (`Off` / NRC / SHaRC), Denoiser (`DLSS-RR` / `NRD` ReBLUR or ReLAX / `Off` No AA or Accumulation), OMM, material binning, emissive lights, async compute, occlusion culling, and draw/dispatch mode (`IndirectCount` / `DGC`) — is independently switchable at runtime on the same visibility-buffer + Mega Geometry base with 0 ms cost when off (§11.7).
3. **Zero CPU per-object work per frame.** The CPU writes O(1) frame constants and O(changed) scene deltas. Culling, draw generation, acceleration-structure builds, and material binning run on the GPU.
4. **Measured, data-driven optimization.** Every rendering stage is profiled with GPU timestamps and Tracy zones on release builds with all validation layers off.
5. **Latest NVIDIA/Vulkan 1.4+ hardware paths only:** mesh shaders, shader objects, descriptor heaps, BDA, switchable DGC / `IndirectCount`, RTX Mega Geometry (CLAS + PTLAS), OMM, SER (once Slang supports EXT `HitObject`), cooperative vectors (optional neural materials), DLSS Ray Reconstruction, and GPU memory decompression.
6. **Compressed streaming uploads.** Bulk geometry and KTX2 BC7/BC5 textures cross PCIe GDeflate-compressed into a ReBAR upload ring and decompress on the GPU via `VK_EXT_memory_decompression` (§6.4, §7.2).
7. **CPU and GPU parallelism:**
   - The CPU never waits for the GPU inside a frame (beyond the frame slot's fence), and the GPU never idles waiting for the CPU.
   - Independent GPU work overlaps across queues: RT structure updates and light prep on async compute while graphics culls, rasterizes, and resolves.
   - Long CPU jobs (asset loading, clustering, OMM bake, KTX2/GDeflate encoding, cache I/O) run on worker threads while the GPU renders (§13.1).

**Version 1.0 target:** the full Bistro scene loaded and lit by the complete toggle-composable lighting stack (§11), beating NVIDIA's `RTXPT`, `RTXDI FullSample`, and `RTXGI IndirectDiffuse` demos in FPS at matched settings. The **1.0 default lighting stack**:
- **Denoiser + Upscaler:** **DLSS-RR** (default), with runtime toggles to **NRD** (`ReBLUR` / `ReLAX` + optional RTXDI confidence) and **`Off`** (`No AA` / `Accumulation`);
- **Direct Lighting:** **RTXDI** — **Streaming RIS** or **ReSTIR DI Temporal-only** (`Max History = 4–8`, `Basic` bias correction, Spatial OFF), with full ReSTIR DI modes and `Off` selectable at runtime (§11.2);
- **Indirect Lighting (Bounce 1):** **raw uncorrelated 1-bounce PT** (1 probabilistic diffuse-or-specular ray/pixel at full render resolution, OMM enabled, SER when Slang supports EXT `HitObject`, `Power_RIS` or `ReGIR` NEE at bounce hit; ReSTIR GI and `Off` kept as runtime toggles, §11.3, §11.5);
- **Multi-Bounce Tail:** **NRC** (default) with runtime toggle to **SHaRC** and `Off` (§11.4).

**Post-1.0 targets:**
- **Nanite-like cluster LOD** built and traversed in raster and ray tracing over the same CLAS data model (§16.3, L1–L3);
- **Multithreaded CPU frame work and parallel recording** via a unified job system (§16.4, T1–T4);
- **SER RT pipeline toggle** alongside compute ray queries once Slang's EXT `HitObject` support is complete (§16.5, V1);
- **GPU-driven animation** (rigid nodes, skinning, morph targets, procedural foliage) with per-frame Mega Geometry cluster templates (§16.6, AN1–AN4);
- **Geometry and texture mip streaming** per cluster-LOD group with GPU-only CLAS allocation and hit-based ray streaming (§16.7, ST1–ST4);
- **Game-like hybrid RT mode & Cleanest Image Quality toggle** (PSR, reflection MVs, full DLSS-RR guide fidelity, §16.8, HQ1–HQ3).

1.0 stays static and resident: one CLAS path, every asset resident in VRAM, no deformation. Post-1.0 builds directly on that CLAS + visibility-buffer foundation without replacing it.

### 1.2 Non-goals

| Out of scope | Note |
|---|---|
| Audio, gameplay, physics, scripting, networking | rendering only |
| Input beyond free-fly camera (keyboard + mouse) and ImGui | no controller or other devices |
| Editor / asset authoring | ImGui debug UI only |
| AMD, Intel, mobile, non-RTX, non-ReBAR GPUs | NVIDIA RTX 30+ with ReBAR enabled only (reference: RTX 5070 Blackwell). NVIDIA-only extensions/SDKs (Mega Geometry, OMM, SER, NRC, DLSS-RR) are the target stack, not optional fallbacks |
| Raster lighting fallbacks (shadow maps, SSAO, SSR, light probes, lightmaps) | rays only |
| MSAA, TAA, homegrown custom denoisers (SVGF, etc.) | DLSS-RR and NVIDIA NRD own reconstruction/denoising |
| [streaming_server_spec.md](./streaming_server_spec.md) | separate project; must not add work to the render path |
| Geometry and texture streaming in 1.0 | 1.0 scenes fit in VRAM; streaming is post-1.0 (§16.7) |
| Animation in 1.0 | 1.0 renders glTF files in base pose; animation is post-1.0 (§7.3, §16.6) |

### 1.3 Principles

| # | Principle | Consequence |
|---|---|---|
| P1 | **Composable toggles over one shared base, no legacy fallbacks** | Runtime toggles switch modern pipeline components (Direct, Indirect, Radiance Cache, Denoiser, DGC vs IndirectCount) on one visibility-buffer + Mega Geometry base (§11.7) |
| P2 | **GPU owns the scene per frame** | Persistent GPU scene + delta uploads; zero CPU per-object loops per frame |
| P3 | **Two access mechanisms** | Buffers via BDA (`vk::DeviceAddress`); images and samplers via `VK_EXT_descriptor_heap` indices |
| P4 | **One root pointer** | Every pass reaches all scene data from `GpuFrameRoot`; push data carries the root address plus pass-local values |
| P5 | **Measure before and after** | Every optimization is verified with GPU timers and Tracy on release builds with validation off |
| P6 | **Vendor SDKs over homegrown code** | RTXDI, RTXGI (NRC & SHaRC), DLSS-RR, NRD (`ReBLUR`/`ReLAX`), NVIDIA OMM SDK, meshoptimizer. The engine writes only the glue |

---

## 2. Target Hardware & Feature Matrix

### 2.1 Target GPU

| Role | GPU | Memory | Output | DLSS-RR Mode (render res) | Goal |
|---|---|---|---|---|---|
| **Reference** | **NVIDIA RTX 5070 (Blackwell)** | 12 GB GDDR7, **ReBAR required** | 2560×1440 | Quality (≈1707×960) | 60+ fps, max performance at target visual fidelity; beat NVIDIA RTXPT/RTXDI/RTXGI demos |
| **Minimum** | **NVIDIA RTX 30+ (Ampere+)** | ≥ 8 GB, **ReBAR enabled** | 1920×1080+ | Quality | ReBAR (`DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` full VRAM heap) is required; Turing (RTX 20) lacks ReBAR and is excluded |

Performance is driven by data-oriented GPU code and measured per stage via GPU timers + Tracy (on release builds with validation layers disabled) rather than fixed upfront millisecond quotas.

### 2.2 Hardware & Extension Matrix

| Feature / Extension | Hardware Support (RTX 30+ / 5070) | Engine Use |
|---|---|---|
| Vulkan 1.4 core (`sync2`, dynamic rendering, BDA, `hostImageCopy`, `maintenance5/6`, scalar layout, `timelineSemaphore`, `samplerFilterMinmax`, `shaderBufferInt64Atomics`, `shaderFloat16`, `storageBuffer16BitAccess`, `hostQueryReset`, `subgroupSizeControl`, `computeFullSubgroups`, `shaderSubgroupRotate`, `shaderSubgroupExtendedTypes`) | Ampere / Ada / Blackwell | Baseline everywhere (async compute sync, Hi-Z min-reduction, SHaRC 64-bit atomics, quantized `half2`/`snorm16` streams, wave-32 culling/compaction) |
| `VK_EXT_mesh_shader`, `VK_EXT_shader_object`, `VK_EXT_extended_dynamic_state3`, `VK_EXT_dynamic_rendering_unused_attachments`, `VK_KHR_depth_clamp_zero_one` | Ampere / Ada / Blackwell | Fully dynamic shader-object raster and compute (no graphics/compute `VkPipeline`s) |
| `VK_EXT_descriptor_heap` | Ampere / Ada / Blackwell (driver ≥ 610) | **Required:** one resource heap + one sampler heap |
| `VK_KHR_device_address_commands`, `VK_KHR_copy_memory_indirect`, `VK_KHR_shader_untyped_pointers` | Ampere / Ada / Blackwell | BDA indirect commands, indirect copies, typed/untyped BDA access |
| `VK_KHR_shader_maximal_reconvergence`, `VK_KHR_shader_subgroup_uniform_control_flow` | Ampere / Ada / Blackwell | Well-defined subgroup reconvergence in wave-ballot compaction and material binning |
| `VK_EXT_shader_image_atomic_int64` | Ampere / Ada / Blackwell | 64-bit `{depth, payload}` `imageAtomicMax` for compute software raster (§8.3, §15) |
| `VK_EXT_image_view_min_lod` | Ampere / Ada / Blackwell | Post-1.0 ST4 texture mip streaming (per-view resident mip clamp) |
| `VK_EXT_device_generated_commands` | Ampere / Ada / Blackwell | **Switchable option** for raster buckets and binned resolve (§8.2, §9.2) |
| `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, `VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_tracing_maintenance1`, `VK_KHR_ray_tracing_position_fetch` | Ampere / Ada / Blackwell | **Required:** ray queries + position fetch in 1.0; RT pipeline + SER post-1.0 (§10, §11.1, §16.5) |
| `VK_NV_cluster_acceleration_structure`, `VK_NV_partitioned_acceleration_structure` | Ampere / Ada / Blackwell (hardware cluster intersection on Blackwell) | **Required:** unified RT geometry (static CLAS in 1.0; cluster LOD, streaming & animated templates post-1.0, §10) |
| `VK_EXT_opacity_micromap` | Ampere / Ada / Blackwell (hardware OMM from Ada+) | **Required:** alpha-tested rays with zero any-hit shaders (§10.3) |
| `VK_EXT_ray_tracing_invocation_reorder` (SER) | Ampere / Ada / Blackwell (hardware SER from Ada+) | Shaded-ray passes once Slang fixes EXT `HitObject` (§11.1, §16.5) |
| `VK_EXT_memory_decompression` (GDeflate 1.0) | Ampere / Ada / Blackwell | Compressed geometry & KTX2 texture streaming via ReBAR upload ring (§6.4, §7.2) |
| `VK_NV_compute_occupancy_priority` *(driver-gated)* | Ampere / Ada / Blackwell | Lets async compute share SMs without starving graphics |
| `VK_NVX_binary_import` *(driver-gated)* | Ampere / Ada / Blackwell | Required by NRC 0.16 CUDA kernels |
| `VK_NV_cooperative_vector` *(driver-gated)* | Ampere / Ada / Blackwell (FP8/FP4 on Blackwell) | Optional neural materials / NTC (§15) |
| `VK_KHR_maintenance7/8/9/10` + `VK_KHR_maintenance11` *(driver-gated)* | Ampere / Ada / Blackwell | Latest Vulkan maintenance capabilities |
| DLSS Ray Reconstruction (NGX `DLSSD`) | Ampere / Ada / Blackwell | Primary denoiser + upscaler (§12.1) |
| `VK_EXT_memory_budget`, `VK_EXT_memory_priority`, `VK_EXT_pageable_device_local_memory`, `VK_KHR_present_id2`, `VK_KHR_present_wait2`, `VK_EXT_present_timing` | Ampere / Ada / Blackwell | Memory budgets, residency priority, low-jitter frame pacing |

---

## 3. Platform and API Layer

| Area | Rule |
|---|---|
| API | Vulkan 1.4.363+ (`vk::raii`, C++23), pinned in CMake |
| Pipelines | `VK_EXT_shader_object` with all state dynamic for raster and compute. `VkPipeline` + SBT only for SER ray-tracing passes (§16.5 V1), since shader objects have no RT stages |
| Binding | `VK_EXT_descriptor_heap`: one resource heap, one sampler heap, bound once per command buffer. Legacy descriptor sets are forbidden in engine code; third-party exceptions are ImGui's pool and NGX/DLSS-RR's isolated command buffer (which requires an empty descriptor set before eval, followed by rebinding engine heaps) |
| Buffers | BDA everywhere (`vk::DeviceAddress`); `VK_KHR_device_address_commands` where commands consume addresses |
| Sync | `synchronization2` with exact stage/access masks, timeline semaphores for cross-queue work, `MAX_FRAMES_IN_FLIGHT = 2` |
| Queues | Graphics (main, priority `1.0`), async compute (RT scene builds, light prep, `vkCmdDecompressMemoryEXT`, priority `0.5`), transfer (plain DMA copies, priority `0.5`). `vkCmdDecompressMemoryEXT` runs on compute or graphics, never on a transfer-only queue |
| Memory (ReBAR-only) | VMA; `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` (ReBAR) enforced at device creation (`vk_device.cpp`). Per-frame rings and small CPU-authored GPU tables (`Materials`, `PbrExt`, `Lights`, `ModelTable`) live directly in persistently mapped ReBAR VRAM (`BufferMemoryMode::Rebar`, write-combined, CPU write-only). Bulk static/streamed geometry stays `BufferMemoryMode::DeviceOnly` (`DEVICE_LOCAL`) so GPU decompression / async DMA writes directly into VRAM without holding permanent host mappings over multi-GiB geometry. CPU readbacks (`CounterReadback`, timers, picking) **never** read ReBAR VRAM — they copy into `HOST_VISIBLE \| HOST_CACHED` system memory |
| Uploads | Small CPU tables (`Materials`, `PbrExt`, `Lights`): direct ReBAR `std::memcpy` (`writeGpuBufferDirect`), zero staging, zero submit when capacity fits. Bulk uncompressed geometry today: staged `recordCopyBuffer` (`recordStagedCopies`). Future streaming/cache hits: GDeflate pages written to a ReBAR upload ring (`eShaderDeviceAddress`), decompressed on async compute via `vkCmdDecompressMemoryEXT` into `DeviceOnly` buffers (and scratch → image copy for textures). First-load source images use Vulkan 1.4 `hostImageCopy` (`vkCopyMemoryToImage`) |
| Presentation | `FIFO_LATEST_READY` when available; `VK_KHR_present_id2`, `VK_KHR_present_wait2`, and `VK_EXT_present_timing` for pacing |
| Validation | Configured via vkconfig (core + sync + best practices NVIDIA preset + periodic GPU-AV); zero errors and zero warnings |
| Limits | Queried at startup into `HardwareCapabilities`. Fixed NVIDIA recommendation (`64` vertices / `126` triangles per meshlet/CLAS) is asserted against `maxMeshOutputVertices`, `maxMeshOutputPrimitives`, and CLAS limits at init; GPU list capacities are checked in shaders with overflow counters in ImGui |

Device extension inventory: [vulkan_extensions_reference.md](./vulkan_extensions_reference.md).

---

## 4. Shader Architecture

| # | Rule |
|---|---|
| S1 | **Slang only**, SPIR-V 1.6+, compiled at build time with `-depfile` |
| S2 | **Modular Slang** library code (`shaders/core/`, `shaders/geometry/`, `shaders/material/`, `shaders/lighting/`, `shaders/gi/`). Entry points live in `shaders/passes/`. Vendor HLSL (RTXDI, NRC, SHaRC) is `#include`d only from thin bridge/pass files |
| S3 | **Typed BDA pointers** (`bdaPtr<T>(address)`). Read small structs once into locals; for large/sparse structs (e.g. `GpuMaterialExtension`), read only the needed fields through the pointer (`materialExtensionPtr`) |
| S4 | **Bindless heap handles** (`tex2D(i)`, `samplerOf(i)` → `DescriptorHandle<T>`); `kNoneIndex` (`0xffffffff`) never becomes a handle |
| S5 | **Scalar layout** (`-fvk-use-scalar-layout`), column-major. Every C++ ↔ Slang struct has C++ `static_assert`s on `sizeof` and key `offsetof`, verified against SPIR-V `OpDecorate`/`OpMemberDecorate` |
| S6 | **Non-uniform heap indices** route through one helper so `NonUniform` decoration can be audited on every Slang upgrade |
| S7 | **Push data** stays within `maxPushDataSize`: `frameRoot` address + pass-local fields. Per-frame render target heap indices live in a `GpuTargets` block reached from `GpuFrameRoot` |
| S8 | **Intrinsics:** `RayQuery`, `HitObject` + `ReorderThread` (SER, post-1.0 V1), `CoopVec` (optional neural materials), wave ops (culling, compaction, binning), `SV_CullPrimitive`, `SV_Barycentrics` (debug) |
| S9 | **Specialization** via Slang generics and link-time constants, not preprocessor permutations (except vendor-mandated SDK defines) |
| S10 | **Explicit gradients outside fragment shaders:** `SampleGrad` with analytic barycentric derivatives in compute resolve, ray-cone gradients / `SampleLevel` in ray passes, and `lodBias = log2(render / display)` when upscaling |
| S11 | **Bounds & overflow safety:** every GPU append checks `index < capacity`, clamps, and increments an overflow counter displayed in ImGui |

---

## 5. End-State Frame Overview

```
CPU (per frame, O(1) + deltas)
  camera, GpuFrameRoot, changed transforms/lights → persistently mapped ReBAR per-frame slot

GRAPHICS QUEUE                                          ASYNC COMPUTE QUEUE
 1 scene update   deltas → GpuNodeInstance, prev        │
 2 phase 1 cull   instances → groups → clusters         │ 6' light_world + light PDF / presample
                  (frustum, cone, prev Hi-Z)            │    changed-instance ops → PTLAS update
 3 phase 1 raster [IndirectCount | DGC]: vis + depth    │    (post-1.0 L2: RT LOD + cluster BLAS builds first)
 4 Hi-Z build     (min-reduction, reverse-Z)            │
 5 phase 2 cull   candidates + reject masks vs Hi-Z     │
 6 phase 2 raster [IndirectCount | DGC]: newly visible  │
 7 Hi-Z build     (next frame's phase 1)                │
 8 classify       vis buffer → 8×8 material bins        │
 9 resolve+shade  [DispatchIndirect | DGC] → guides     │
   ─────── wait: TLAS + lights ready (timeline) ────────┘
10 Direct         [Off | Streaming RIS | ReSTIR DI]     → directRadiance
11 Indirect + Cache (skipped if Indirect = Off):
   - Cache update: NRC update paths OR SHaRC update + resolve (skipped if Cache = Off)
   - Bounce 1: raw uncorrelated 1-bounce PT (1 ray/px, full render res, OMM, NEE at X₂) + cache query
   - NRC QueryAndTrain + resolve (when Cache = NRC)
12 ReSTIR GI      [Off (default) | On]                  → indirectRadiance
13 combine        direct + indirect + emissive          → noisyColor (DLSS-RR/Off) or demod diff/spec (NRD)
14 Denoiser       [DLSS-RR | NRD (ReBLUR/ReLAX) | Off]  → display-res HDR
15 post           auto exposure → tonemap → swapchain + ImGui
```

Stages 1–13 run at full DLSS render resolution; 14–15 run at display resolution. Post-1.0 adds GPU deformation ahead of stage 1 + per-frame CLAS template instantiation on async compute (§16.6) and LOD streaming request/upload/patch tasks (§16.7).

---

## 6. Scene and Resource Model

### 6.1 Persistent GPU Scene

| Table | Memory Mode | Owner | Update |
|---|---|---|---|
| Bulk geometry slices (`Vertices`, `Meshlets`, `MeshletVertices`, `MeshletTriangles`, `Normals`, `Tangents`, `Uv1`, `Indices`, `Primitives`, `Nodes`, + future `MeshletBounds`/`MeshletGroups`/`MeshletPrimitives`) | `DeviceOnly` (`DEVICE_LOCAL`) | `AssetBuffers` | Model-sliced; staged upload today, GPU `vkCmdDecompressMemoryEXT` streaming later; compacted GPU-to-GPU on unload |
| `GpuMaterial[]` (`Materials`, 128 B/row) | `Rebar` (`DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT`, mapped) | `AssetBuffers` + `MaterialStore` | Shared deduplicated table with free-list reuse; direct ReBAR writes (`writeGpuBufferDirect`), zero staging |
| `GpuMaterialExtension[]` (`PbrExt`, 752 B/row, sparse) | `Rebar` (mapped) | `AssetBuffers` + `MaterialStore` | Sparse table allocated only when `hasGpuExtension()` is true; indexed by `GpuMaterial::extensionIndex` (`kNoneIndex` when absent) |
| `GpuLight[]` (`Lights`, 64 B/row) | `Rebar` (mapped) | `AssetBuffers` + `LightStore` | Direct ReBAR write on entity add/remove; transformed to world space on GPU (`light_world`) |
| `GpuModel[]` (`ModelTable`, 80 B/row) | ReBAR / host-visible mapped | `AssetBuffers` | Per-model BDA slice table rewritten on load/unload |
| `GpuFrameRoot`, `GpuObjectUB`, `GpuNodeInstance`, `GpuDrawRecord`, `Camera` | ReBAR / host-visible mapped (per frame slot) | `FrameData`, `Camera` | Rewritten per frame slot after slot fence; GPU scene-update pass replaces CPU entity loop |
| `CounterReadback` (cull/overflow/stats counters) | `DeviceOnly` counters + `HOST_CACHED` readback | `vk_utils` | GPU resets & writes `DeviceOnly`; copied to `HOST_CACHED` system RAM and read after slot fence |
| CLAS, cluster BLAS, PTLAS, OMM arrays | `DeviceOnly` | Mega Geometry / RT modules (planned) | Built at load (CLAS/OMM/BLAS), updated per frame in place on async compute (PTLAS) |

Rules: values inside model-sliced buffers are **model-relative** so unload compaction is a plain byte copy; material rows are **absolute** and never shift; BDA addresses are re-read after growth/compaction and never cached across load/unload.

### 6.2 Per-Frame Data

`GpuFrameRoot` (currently 104 B in [types.hpp](../src/core/types.hpp)) is the single root pointer in push data and grows as milestones land to carry `tlas`, `rayInstances`, `targets` (`GpuTargets`), `worldLights`, `frameIndex`, `exposure`, SDK constant addresses (RTXDI, NRC, SHaRC), and GPU list addresses.

### 6.3 Geometry Stream Targets

| Stream | Target Layout |
|---|---|
| Position | `float3` (direct CLAS build input) |
| Normal / Tangent | Octahedral `snorm16` normal + packed tangent; missing tangents generated via `meshopt_generateTangents`, missing normals via flat normals |
| UV | `half2` (`meshopt_quantizeHalf`) where precision allows, `float2` when required |
| Vertex order | Meshlet vertex-fetch optimized (`meshopt_optimizeVertexFetchRemap`) |
| Meshlet desc | `GpuMeshletDesc` (32 B): offsets, counts, sphere + normal cone (`cone_weight = 0` for cluster LOD compatibility) |
| Meshlet bounds | Object-space AABB (`GpuMeshletBounds`, 32 B) parallel to `GpuMeshletDesc` |

### 6.4 Textures

- **KTX2 BC7** (color and linear data) and **BC5** (normal maps), automatically encoded/cached in the background (sharing the encoder with `tools/gltf_ktx2`).
- First-load uncompressed source images upload directly via Vulkan 1.4 `hostImageCopy` (`vkCopyMemoryToImage`, already implemented in [texture_manager.cpp](../src/core/texture_manager.cpp)).
- Cache hits / streamed textures cross PCIe GDeflate-compressed into the ReBAR upload ring, decompress via `vkCmdDecompressMemoryEXT`, and copy into optimal images.
- Core glTF 2.0 material maps are LDR (BC7/BC5); BC6H is only needed if HDR environment maps are added.
- All mips stay resident in 1.0; mip streaming is post-1.0 (§16.7 ST4).

---

## 7. Geometry Pipeline

All mesh processing uses **meshoptimizer**; OMM baking uses the **NVIDIA OMM SDK**.

### 7.1 Per Primitive at Load

1. Index filtering (`meshopt_filterIndexBuffer`), vertex welding, and generating missing normals/tangents.
2. **Cluster build (64 vertices / 126 triangles — NVIDIA recommendation, asserted against device limits at init):**
   - `meshopt_buildMeshletsSpatial` (RT-friendly spatial clusters, level 0 of the future cluster LOD config).
   - Per-primitive `meshopt_partitionClusters` (target 24, max 32 per group) into contiguous `GpuMeshletGroup`s with union AABBs. Groups never span primitives.
   - `meshopt_optimizeMeshletLevel` (level 1).
   - Post-1.0 (§16.3): extend upward into a monotonic cluster LOD DAG (`clusterlod.h`) without changing level-0 clusters.
3. **OMM bake** for alpha-tested primitives: NVIDIA OMM SDK CPU baker over the final post-optimize cluster triangle order (4-state bake, forced 2-state at trace time, §10.5).

### 7.2 Disk Cache & GPU Decompression

Processed asset payloads (clusters, quantized streams, OMMs, KTX2 mips, and post-1.0 LOD DAGs) are cached per asset + processing version as GDeflate pages, written into the ReBAR upload ring, and decompressed on async compute via `vkCmdDecompressMemoryEXT` straight into `DeviceOnly` buffers.

### 7.3 Static Geometry in 1.0

1.0 loads glTF files in their base pose (no skinning/morphs). Rigid entity transforms update dynamically via `GpuNodeInstance` and in-place PTLAS updates. Animation returns post-1.0 on the GPU with Mega Geometry cluster templates (§16.6).

---

## 8. Primary Visibility (Raster)

### 8.1 Two-Phase GPU Culling

Structured as the leaf level of `vk_lod_clusters` so post-1.0 cluster LOD adds the DAG traversal above it without rewriting culling ([meshlet_culling_options.md](./meshlet_culling_options.md)):
- **Hierarchy:** node instance → cluster group (≤ 32 clusters, 1 workgroup per group) → cluster → triangle (`SV_CullPrimitive`).
- **Bounds:** object-space AABBs at instance, group, and cluster levels (8-corner clip-space outcode test); spheres only for cluster normal-cone test.
- **Tests:** frustum + lossless sub-pixel (`subPixelPrecisionBits`) + 1-fetch Hi-Z occlusion (min-reduction pyramid under reverse-Z) + per-cluster normal cone + per-triangle homogeneous backface and small-primitive culling.
- **Two-phase occlusion:** phase 1 tests against previous frame's Hi-Z with previous matrices; rejected instances go to a candidate list and rejected clusters set bits in a per-group `rejectMask`; phase 2 re-tests rejects with current matrices against the fresh Hi-Z pyramid. Nothing draws twice.
- **Freeze culling:** freezes cull matrices and stops Hi-Z rebuilds simultaneously for debugging.
- **Lists:** `GpuVisibleMeshlet { nodeInstanceIndex, meshletRow }` (8 B) appended with 1 wave-ballot atomic per wave and clamped against capacity with overflow counters.

### 8.2 Raster & Switchable DGC

- **Depth:** reverse-Z `D32_SFLOAT`, clear `0.0`, compare `GREATER`, finite far plane.
- **Hi-Z:** compute min-reduction pyramid (3 levels per dispatch using groupshared reductions).
- **Bins:** `Opaque` and `AlphaTested` (`discard` at cutoff). Double-sided triangles flip winding in the mesh shader so one cull mode serves everything.
- **Draw submission (switchable toggle):**
  - **`IndirectCount` path:** `vkCmdDrawMeshTasksIndirectCountEXT` reading GPU-written indirect commands and counts.
  - **`DGC` path:** `VK_EXT_device_generated_commands` with explicit batched preprocess (`EXPLICIT_PREPROCESS`) and one execute per `(phase, bin)`.
  - Runtime/config switch selects between them; default follows measured RTX 5070 performance.

### 8.3 Visibility Buffer

- **`R32_UINT` payload:** `(visibleRow << 7) | triangleIndex` (7 bits covers up to 126 triangles per cluster; 25 bits for visible cluster rows). Empty pixels are identified by reverse-Z depth `0.0` (no vis-buffer clear needed). Fits alongside 32-bit depth in a 64-bit `imageAtomicMax` for future compute software raster (§15).

---

## 9. Material Resolve and Shading

### 9.1 Tile Classification & Binned Resolve

- Compute `classify` reads the visibility buffer in 8×8 tiles, bins each tile per material shader class (`Background`, `Standard`, `Unlit`, and future PBR-next extension bins), and writes a per-pixel `binId` (`R8_UINT`).
- Resolve dispatches per non-empty bin via **switchable `vkCmdDispatchIndirect` or `VK_EXT_device_generated_commands` compute execution set** (matching the §8.2 toggle), with a per-pixel `binId` overlap guard so every pixel is written exactly once.
- Per pixel: fetch 3 triangle vertices via BDA → perspective-correct barycentrics and analytic screen derivatives (`SampleGrad` with `lodBias`) → unjittered motion vectors → shared `sampleMaterial` → write shading surface and DLSS-RR guides.

### 9.2 Guide Targets (Render Resolution)

Ping-ponged across two frame sets for temporal passes:

| Image | Format | Contents / Consumers |
|---|---|---|
| `depth` | `D32_SFLOAT` (reverse-Z) | Hardware depth → Hi-Z, resolve, DLSS-RR (`InUseHWDepth`) |
| `normalRoughness` | `RGBA16F` | World shading normal (`rgb`), perceptual roughness (`a`) → DLSS-RR |
| `diffuseAlbedo` | `RGBA16F` | Linear diffuse albedo `c_diff` (`rgb`), material AO (`a`) → RTXDI, combine, DLSS-RR (avoids 8-bit dark-end quantization) |
| `specAlbedo` | `RGBA16F` | Linear `envBrdfApprox(f0, NdotV, roughness)` → DLSS-RR |
| `emissive` | `R11G11B10F` | Linear HDR emissive (`emissiveStrength` pre-folded) → combine, cache update |
| `motion` | `RGBA16F` | Unjittered pixel motion (`xy`), view-depth delta (`z`) → DLSS-RR, ReSTIR temporal |
| `surface` | `RGBA32_UINT` | Packed primary surface (`viewDepth`, `packOct16(N)`, `packOct16(geoN)`, `f0`/roughness/lit flags) → RTXDI, bounce ray origins |
| `specHitDistance` | `R16F` (optional) | Full-render-resolution specular hit distance from bounce-1 rays (never half-res) → optional DLSS-RR input |

### 9.3 Material Model

- Normative PBR math: [pbr_lighting_materials.html](./pbr_lighting_materials.html) and glTF 2.0 Appendix B (GGX with height-correlated visibility and VNDF sampling).
- Core `GpuMaterial` (128 B, [pbr.hpp](../src/core/pbr.hpp)): metallic-roughness, `KHR_materials_unlit`, `KHR_materials_emissive_strength`, `KHR_materials_pbrSpecularGlossiness`, alpha `OPAQUE`/`MASK`/`BLEND`, `doubleSided`.
- Sparse `GpuMaterialExtension` (752 B, [pbr.hpp](../src/core/pbr.hpp)): precomputed `GpuUvMatrix` for `KHR_texture_transform` across all core and extension slots, plus all glTF 2.0 KHR PBR-next extensions (`Clearcoat`, `Sheen`, `Transmission`, `Volume`, `Ior`, `Specular`, `Iridescence`, `Anisotropy`, `Dispersion`, `DiffuseTransmission`). Shaders read only needed extension fields through `materialExtensionPtr` when `extensionIndex != kNoneIndex`.

---

## 10. Ray-Tracing Scene (RTX Mega Geometry)

### 10.1 Unified Cluster Representation (Static CLAS Required)

- **Clusters (64V / 126T) are the single geometry unit** shared by raster, visibility resolve, and ray tracing.
- Static geometry builds **one CLAS per meshlet** (`VK_NV_cluster_acceleration_structure`) and **one cluster BLAS per primitive** at load — intentionally keeping one CLAS pipeline from 1.0 onward so post-1.0 cluster LOD (§16.3), streaming (§16.7), and animated cluster templates (§16.6) extend the same representation rather than maintaining a second triangle-BLAS architecture.
- Vis-buffer pixels and ray hits decode to the exact same `(nodeInstance, cluster, triangle)` tuple and share one `decodeHit` + `sampleMaterial`.
- Secondary hit positions use `VK_KHR_ray_tracing_position_fetch` to avoid dependent BDA chains at incoherent hits.
- CLAS builds run into transient scratch and move to exact post-build sizes (`MOVE_OBJECTS`) to eliminate 3–5× host size over-estimates. Opaque and OMM clusters build in separate calls so only alpha-tested clusters carry `ALLOW_CLUSTER_OPACITY_MICROMAPS`.

### 10.2 Per-Frame PTLAS (Async Compute)

- **Partitioned TLAS (`VK_NV_partitioned_acceleration_structure`)** updated in place on async compute (`Queue family 2`) from GPU-written ops (`GpuNodeInstance` → `GpuRayInstance` + PTLAS ops), waiting on the previous frame's ray timeline semaphore and signaling graphics before stage 10.
- Still frames write zero instance ops; moving entities update only their partition (or reassign cells across a spatial Z-order grid).
- Light world-space transforms and presampling (`light_world` → `light_pdf_mips` → `rtxdi_presample`) overlap PTLAS update on async compute before the same timeline signal.

### 10.3 Alpha-Tested Rays (OMM)

- Alpha-tested primitives carry per-primitive baked OMMs (`VK_EXT_opacity_micromap`) with per-cluster OMM index subranges attached to CLAS.
- Non-alpha instances set `FORCE_OPAQUE`; every ray sets `RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE`. Zero any-hit shaders anywhere.

---

## 11. Lighting

### 11.1 Ray Execution Model

- **1.0 baseline:** Compute shaders with `RayQuery` (`traceVisibility` for shadow rays, `traceClosest` for shaded bounce/cache rays) until Slang's `VK_EXT_ray_tracing_invocation_reorder` (`HitObject`) SPIR-V support is complete.
- **Post-1.0 V1 (§16.5):** Switchable RT pipeline + SER (`HitObject::TraceRay` → `ReorderThread(hit, materialBin)` → minimal closest-hit returning ids/barycentrics → shade in raygen, sharing `decodeHit`/`sampleMaterial`/`brdf` with compute). Minimal SBT (1 raygen, 1 miss, 1 closest-hit; no any-hit).

### 11.2 Direct Lighting: RTXDI

- Sources: punctual lights (`KHR_lights_punctual`) + **emissive triangles** (`light_world` emits one light per emitting triangle per frame; BRDF hits on emissives account for MIS/single counting).
- Presampling: `Power_RIS`, `ReGIR_RIS`, and `Uniform` selectable at runtime.
- **1.0 default:** **Streaming RIS** or **ReSTIR DI Temporal-only** (`Max History = 4–8`, `Basic` bias correction, Spatial OFF) for low-correlation DLSS-RR input; full `Temporal + Spatial`, `Reference`, and `Off` (0 ms) remain runtime toggles.

### 11.3 Indirect Lighting (Bounce 1): Raw 1-Bounce PT

- **1.0 default:** **raw uncorrelated 1-bounce PT** at **full render resolution** (1 probabilistic diffuse-or-specular GGX VNDF ray per pixel, OMM 2-state, `Power_RIS` or `ReGIR` NEE + visibility ray at bounce hit X₂, plus radiance cache query). Writes directly to `indirectRadiance` with zero GI reservoir traffic when ReSTIR GI is `Off`.
- Runtime toggles: `Off` (0 ms), `Raw 1-Bounce PT` (default), `ReSTIR GI` (§11.5).

### 11.4 Multi-Bounce Radiance Cache: Both NRC and SHaRC

Both caches are integrated as runtime toggles (plus `Off` for 1-bounce only) on the graphics queue in frame order:

| | NRC (default) | SHaRC (runtime toggle) |
|---|---|---|
| Method | Online-trained tiny MLP on tensor cores (RTXGI NRC SDK via `VK_NVX_binary_import`) | Spatially hashed world-space radiance cache (pure Vulkan 1.4 compute + 64-bit buffer atomics over BDA) |
| Pass flow | Sparse `nrc_update` + bounce-1 query → SDK `QueryAndTrain` → `nrc_resolve` | Sparse `sharc_update` → `sharc_resolve` → inline query in bounce-1 pass |
| Toggle behavior | Paused (not destroyed) when inactive; 0 ms when off | Buffers allocated lazily when active, retired cleanly when off; 0 ms when off |

### 11.5 ReSTIR GI (Optional Runtime Toggle)

- Built via RTXDI ReSTIR GI (`rtxdi_gi_temporal`, `rtxdi_gi_shade`) for RTXDI-analog comparisons; **Off by default** in 1.0 so DLSS-RR receives temporally uncorrelated bounce-1 samples at lower GPU cost.

### 11.6 Combine

- `noisyColor = directRadiance + indirectRadiance + emissive` (`RGBA16F`). Disabled stages contribute zero without sampling. Material AO applies only to the primary radiance-cache query term, never to direct lighting.

### 11.7 Composable Runtime Toggles, Presets & Denoiser Pairing Rules

Every major engine subsystem is runtime-toggleable at a frame boundary with automatic history reset and **0.00 ms** cost when disabled:

| Axis | Runtime Options | 1.0 Default |
|---|---|---|
| **Occlusion Culling** | `On` \| `Off` (+ `Freeze Culling` debug toggle) | `On` |
| **Draw / Resolve Dispatch** | `IndirectCount` \| `DGC` | Faster measured default on RTX 5070 |
| **Material Resolve** | `Binned (8×8 tiles)` \| `Monolithic` | `Binned` |
| **Async Compute (RT + Lights)** | `On` \| `Off` (serial on graphics queue) | `On` |
| **Opacity Micromaps (OMM)** | `On` \| `Off` | `On` |
| **Direct Lighting** | `Off` \| `Streaming RIS` \| `ReSTIR DI` (`Temporal` / `Spatial` / `Temporal+Spatial` / `Reference`) | `Streaming RIS` or `ReSTIR DI Temporal` (`Basic`, Spatial OFF, History 4–8) |
| **Emissive Lights** | `On` \| `Off` | `On` |
| **Light Presampling** | `Power_RIS` \| `ReGIR_RIS` \| `Uniform` | `Power_RIS` (or `ReGIR_RIS` on dense Bistro) |
| **Indirect (Bounce 1)** | `Off` \| `Raw 1-Bounce PT` \| `ReSTIR GI` | `Raw 1-Bounce PT` |
| **Radiance Cache** | `Off` \| `NRC` \| `SHaRC` | `NRC` (independent toggle on **all** presets) |
| **Denoiser / Upscaler** | `DLSS-RR` \| `NRD` (`ReBLUR` / `ReLAX` + optional RTXDI confidence) \| `Off` (`No AA` / `Accumulation`) | `DLSS-RR` |
| **Auto Exposure / Tonemap** | `Auto` \| `Manual EV` · `AgX` \| `ACES` \| `Off` | `Auto` + `AgX` |
| **GPU GDeflate Decompression** | `On` (`vkCmdDecompressMemoryEXT`) \| `Off` (CPU fallback) | `On` |

**One-click Lighting Presets** (every preset keeps **Radiance Cache** independently switchable between `NRC`, `SHaRC`, and `Off`):

| Preset | Direct | Indirect (Bounce 1) | Radiance Cache (Toggle) | Denoiser | Key Sampling / Denoiser Tuning |
|---|---|---|---|---|---|
| **Our Default (`Streaming RIS`)** *(RTXGI w/ NRC, RTXPT w/ SHaRC)* | `Streaming RIS` *(or `ReSTIR DI Temporal`, History 4–8, Spatial OFF)* | `Raw 1-Bounce PT` | `NRC` *(default)* \| `SHaRC` \| `Off` | `DLSS-RR` *(toggleable)* | Uncorrelated 1-spp inputs prevent DLSS-RR boiling/clumping; full sky + emissives |
| **RTXDI (`DI + GI`)** | `ReSTIR DI` (`Temporal + Spatial`, `Pairwise`) | `ReSTIR GI` (`Temporal + Spatial`) | `NRC` \| `SHaRC` \| `Off` | `DLSS-RR` *(w/ decorrelation + boiling filter)* or `NRD ReLAX` | Matches NVIDIA `RTXDI FullSample` DI+GI path; adds optional NRC/SHaRC multi-bounce tail |
| **Solis-Like (`ReSTIR DI + NRD ReLAX`)** | `ReSTIR DI` (`Temporal + Spatial`, History 20, Spatial 1 / R=32, `Pairwise`, `visibilityShortcut = false`, `reuseFinalVisibility = false`, `materialSimilarity = true`, `discountNaive = true`) | `Raw 1-Bounce PT` *(or `Off` for direct+cache)* | `NRC` \| `SHaRC` \| `Off` | `NRD ReLAX` + 1/3-res RTXDI gradient confidence | Exposure-normalized NRD demodulation (`* exposure` before pack, `/ exposure` on remodulate); zero stale visibility reuse; smooth cache GI replaces Solis's DDGI |

**Denoiser-pairing lessons (verified from NVIDIA `RTXDI FullSample` & `D:\Solis`):**
1. **DLSS-RR boiling cause:** ReSTIR spatial reuse + long temporal reservoir history turns high-frequency pixel noise into correlated 32 px patches that shift together ("boiling") under DLSS-RR's temporal transformer. Keep inputs uncorrelated (`Streaming RIS` or short-history temporal-only `ReSTIR DI` + raw 1-bounce PT) for DLSS-RR, or enable NVIDIA's decorrelation + boiling filter when running full ReSTIR DI+GI under DLSS-RR.
2. **NRD accumulation error / ghosting causes & fixes:**
   - Stacking long ReSTIR reservoir history on top of NRD accumulation doubles temporal inertia; avoid visibility-reuse shortcuts (`visibilityShortcut = false`, `reuseFinalVisibility = false`) so stale shadows never leak into NRD.
   - Multiply demodulated diffuse/specular radiance by `exposure` **before** `REBLUR`/`RELAX_FrontEnd_PackRadianceAndHitDist` and divide by `exposure` after denoising so NRD's anti-firefly and variance thresholds operate in perceptual exposure space (preventing bright-light darkening / accumulation bias).
   - Feed 1/3-res RTXDI luminance gradient confidence (`IN_DIFF_CONFIDENCE` / `IN_SPEC_CONFIDENCE`, discarding visibility-reused pixels) into `NRD ReLAX` so moving lights/shadows drop stale history immediately.

---

## 12. Reconstruction, Post, and Transparency

### 12.1 DLSS Ray Reconstruction & NVIDIA NRD

- **DLSS-RR (default):** Direct NGX `DLSSD` integration (not Streamline), Quality mode, hardware reverse-Z depth, combined modulated linear HDR `noisyColor`, `diffuseAlbedo`, `specAlbedo`, `normalRoughness`, unjittered `motion`, Halton(2,3) jitter (`phaseCount = 8 · (display / render)²`), `lodBias = log2(render / display)`. Evaluated in its own command buffer (empty legacy descriptor set bound per NGX requirement; engine descriptor heaps rebound afterward).
- **NRD (`ReBLUR` / `ReLAX`, runtime toggle):** Vendored NVIDIA NRD SDK (`ThirdParty/_deps/src/nrd/`). When active, shading/combine writes exposure-normalized demodulated `diffuseRadianceHitDist` (`(diffuse / diffuseFactor) * exposure`) and `specularRadianceHitDist` (`(specular / specularFactor) * exposure`) packed via NRD front-end helpers, feeds optional 1/3-res RTXDI gradient confidence into ReLAX, runs NRD's compute passes, and remodulates (`(diffuse / exposure) * diffuseFactor + (specular / exposure) * specularFactor + emissive`). Allocates NRD pools lazily when active and costs 0 ms when inactive.
- **`Off` (`No AA` / `Accumulation`):** Raw noisy HDR output (`No AA`) or static-camera progressive accumulation (`Accumulation`, ground truth); 0 ms denoiser cost.

### 12.2 Post-Processing

- Log2 luminance histogram auto exposure (compute) → single tonemap (ACES or AgX) → sRGB swapchain → ImGui overlay.

### 12.3 Transparency

- 1.0 baseline: `AlphaBlend` alpha-tested at cutoff `0.5` (no forward raster transparency pass). Full path-traced refraction/volume/dispersion transmission uses the sparse `GpuMaterialExtension` fields (`transmission`, `volume`, `ior`, `dispersion`, `diffuseTransmission`) once path-traced transmission is implemented (§15).

---

## 13. Synchronization, Queues & Parallelism

| Producer → Consumer | Mechanism |
|---|---|
| CPU per-frame data & ReBAR table writes → GPU | Persistently mapped `HOST_COHERENT` ReBAR buffers written before `queue.submit2`; per-slot buffers written only after slot fence |
| Async compute (PTLAS + lights + decompression) → graphics | Timeline semaphore per frame |
| Radiance cache passes (NRC / SHaRC) | Graphics queue in frame order (NRC requires the queue passed to `EndFrame`) |
| GPU counters / timers / picking → CPU | `CounterReadback`: GPU writes `DeviceOnly` → copies to `HOST_CACHED` system RAM → CPU reads after slot fence |

### 13.1 CPU/GPU Parallelism Targets (Goal 7)

Rule: no `waitIdle` / `submitAndWait` inside active rendering (only startup, shutdown, swapchain recreation once background loading lands).

| # | Overlap | Mechanism |
|---|---|---|
| X1 | CPU prepares frame N+1 while GPU runs frame N | `MAX_FRAMES_IN_FLIGHT = 2`, per-slot ReBAR buffers, slot fences |
| X2 | RT builds & light prep overlap graphics cull/raster/resolve | Async compute queue (`Queue family 2`) + timeline semaphore |
| X3 | Asset loading & processing off main thread | Worker thread pool (parse, meshoptimizer, OMM bake, KTX2/GDeflate); render thread commits at frame boundary |
| X4 | GPU upload, GDeflate decompression, CLAS/BLAS build overlap CPU loading | ReBAR upload ring + `recordStagedCopies` / `vkCmdDecompressMemoryEXT` on async compute + timeline semaphore |
| X5 | Non-blocking unload & buffer growth | Deferred-destruction retire queue keyed by frame-slot fence / timeline value (replaces load/unload `waitIdle`) |
| X6 | Non-blocking readbacks | `CounterReadback` (`DeviceOnly` → `HOST_CACHED` system memory), read 1–2 frames late after slot fence |

---

## 14. Profiling, Validation & Verification

- **Tracy (mandatory):** `FrameMark`, `ZoneScopedN` per system/pass/job, calibrated `TracyVk` GPU zones per pass, memory pool tracking only for dynamic allocations, plots for counts/overflows/`VK_EXT_memory_budget`.
- **Validation & Logging (M0):** Two automated Vulkan layer profiles — (1) all CPU-centric validation (`core`, `stateless_param`, `object_lifetime`, `thread_safety`, `syncval`, `best_practices` + `nvidia`, excluding `arm` and `img`, `gpuav_enable = false`) and (2) pure GPU-AV only (`gpuav_enable = true`, all CPU checks off, `ENGINE_DGC=0`) — with severity `error,warn,perf` (excluding `info`). Debug logs to both console and `logs/engine.log`; Release logs to `logs/engine.log` only.
- **Automated Testing Module (M0):** Separate `engine_checks` shared library (`src/checks/`, opt-in via `-DENGINE_BUILD_CHECKS=ON`, zero dependency from `engine_core`/`engine_render`) running curated `gltf/2.0/` PBR asset checks, RT parity, convergence vs 8-bounce accumulation ground truth, and temporal stability (boiling/confetti/NRD-lag detection).
- **Performance runs:** release build (`windows-clang-release`), vkconfig and all validation layers **off**, GPU at P0 clocks, rolling averages over hundreds of frames.
- **Ground truth:** static-frame accumulation mode of the same path tracer (cache off, multi-bounce) + Khronos glTF 2.0 sample assets, Sponza, and Bistro.

---

## 15. Optional & Future Extensions

Added only after core milestones are clean and measured:
- **ReSTIR PT** (multi-bounce path resampling)
- **Path-traced transmission / volume / dispersion** (reading sparse `GpuMaterialExtension`)
- **Neural materials (`VK_NV_cooperative_vector` / RTXNS)** and **Neural Texture Compression (RTXNTC)**
- **Tessellated / displaced clusters** (`vk_tessellated_clusters` / RTXMG)
- **Compute software raster** for sub-pixel clusters (64-bit `{depth, payload}` atomic max)

---

## 16. Current State & Roadmap

### 16.1 Current State on Branch `pbr`

| Subsystem | Current State in Repo |
|---|---|
| Vulkan 1.4 base, `vk::raii`, VMA, ReBAR check & logging, shader objects, descriptor heaps (`VK_EXT_descriptor_heap`), BDA `GpuFrameRoot`, Tracy, mimalloc | **Built** (`src/core/vk_device`, `vk_allocator`, `vk_descriptors`, `vk_frame_sync`, `vk_swapchain`, `src/render/vk_shader_objects`, `src/util/`) |
| Asset loading (glTF 2.0 via tinygltf3, 64V/126T meshlets, all 12 KHR material extensions + `KHR_texture_transform`, `KHR_lights_punctual`, parallel decode, Vulkan 1.4 `hostImageCopy` + KTX2) | **Built** (`src/core/assets_loader`, `texture_manager`, `texture_color_space.hpp`) |
| PBR material storage & ReBAR upload: 128 B `GpuMaterial`, sparse 752 B 16 B-aligned `GpuMaterialExtension` with precomputed `GpuUvMatrix`, deduplicated/refcounted `MaterialStore`, direct ReBAR writes (`Materials`/`PbrExt`/`Lights`), streaming-ready `DeviceOnly` geometry buffers + `recordStagedCopies` | **Built** (`src/core/pbr.{hpp,cpp}`, `material_store.hpp`, `vk_asset_buffers`, `src/util/vk_utils`) |
| Forward mesh-shader rasterization (`mesh_raster`, `mesh_fragment`, `mesh_debug`), `VK_EXT_device_generated_commands`, ImGui inspector (`EngineUi`) | **Built** (`src/render/vk_renderer`, `vk_dgc`, `src/ui/engine_ui`, `shaders/passes/mesh_*.slang`) |
| GPU culling, reverse-Z Hi-Z, visibility buffer, material resolve & guides | **Not built yet** (M1) |
| CLAS + cluster BLAS + PTLAS + OMM + RT passes | **Not built yet** (M2, M5) |
| BRDF + lights + RTXDI (Streaming RIS / ReSTIR DI) + DLSS-RR + post | **Not built yet** (M3) |
| Indirect 1-bounce PT + NRC + SHaRC + ReSTIR GI toggle + combine | **Not built yet** (M4) |
| Material binning + emissive-triangle lights + light presampling | **Not built yet** (M6) |
| Async streaming, GDeflate cache, `VK_EXT_memory_decompression`, deferred destruction | **Not built yet** (M7) |

### 16.2 Version 1.0 Milestones

| # | Milestone | Scope |
|---|---|---|
| **M0** | **Testing Module, PBR Suite & Validation** | Dual-sink Debug / file-only Release logging, CPU-centric (no ARM/IMG) + GPU-AV-only validation profiles (`error,warn,perf`), separate `engine_checks` DLL (`src/checks/`), curated `gltf/2.0/` PBR test suite & progressive boiling/convergence harness |
| **M1** | **GPU Culling, Reverse-Z Hi-Z & Visibility Buffer** | Spatial meshlets (`meshopt_buildMeshletsSpatial`) + `GpuMeshletGroup` + `GpuMeshletBounds`, missing normal/tangent generation, GPU scene-update pass (deltas → `GpuNodeInstance`), 2-phase culling + reverse-Z Hi-Z, `R32_UINT` vis buffer, `IndirectCount` / `DGC` switch, tiled compute resolve with `sampleMaterial` + §9.2 guides + motion vectors |
| **M2** | **Mega Geometry RT Bring-Up** | Static CLAS per meshlet + cluster BLAS per primitive (move to exact size), GPU-written `GpuRayInstance` + PTLAS updated in place on async compute (timeline semaphore), `VK_KHR_ray_tracing_position_fetch`, unified `decodeHit` matching vis-buffer resolve |
| **M3** | **Direct Lighting, DLSS-RR / NRD & Post** | glTF Appendix B GGX + VNDF (`brdf.slang`), punctual lights (`light_world` on async compute), RTXDI (Streaming RIS + ReSTIR DI Temporal/Spatial/Off toggles), Halton jitter + `lodBias`, NGX DLSS-RR + NRD (`ReBLUR`/`ReLAX`) + `Off`/`Accumulation` denoiser toggles, histogram auto exposure + tonemap |
| **M4** | **Indirect 1-Bounce PT, NRC & SHaRC** | Full-res raw uncorrelated 1-bounce PT (`RayQuery`), NRC 0.16 integration (`VK_NVX_binary_import`), SHaRC compute BDA cache, optional ReSTIR GI toggle, `combine`, full composable §11.7 toggles & RTXPT/RTXDI/RTXGI presets |
| **M5** | **Alpha & OMM** | NVIDIA OMM SDK CPU bake per alpha primitive, per-cluster OMM index subranges on CLAS, `FORCE_OPACITY_MICROMAP_2_STATE`, `AlphaTested` raster bin with shared cutoff rule |
| **M6** | **Material Binning & Emissive Lights** | 8×8 tile classification + per-bin resolve (`DispatchIndirect` / `DGC` execution set switch), emissive-triangle lights in `light_world`, `Power_RIS` / `ReGIR_RIS` light presampling |
| **M7** | **Compressed Asset Pipeline & Async Loading** | Automatic KTX2 BC7/BC5 conversion, GDeflate disk cache, ReBAR upload ring + `vkCmdDecompressMemoryEXT` on async compute, worker-thread asset loading, timeline-keyed deferred destruction (`X3`–`X5`, removing load/unload `waitIdle`) |
| **M8** | **1.0 Acceptance: Full Bistro & Perf** | Full Bistro scene on the complete toggle-composable stack; optimize hot passes with Tracy/Nsight; beat NVIDIA RTXPT / RTXDI / RTXGI demo FPS on RTX 5070 at matched settings; validation clean |

### 16.3 Post-1.0: Nanite-Like Cluster LOD

| # | Milestone | Scope |
|---|---|---|
| **L1** | Cluster LOD raster | `clusterlod.h` DAG build + cache, persistent GPU traversal in display pixels, discrete distant LOD, optional 64-bit atomic software raster for sub-pixel clusters |
| **L2** | Cluster LOD RT | RT LOD traversal (frustum-only coarsening, never coarser than raster inside frustum), BLAS sharing/caching/merging, PTLAS `UPDATE_INSTANCE` swaps |
| **L3** | Bistro on full cluster LOD | Every mesh through the DAG in raster and RT with zero popping or raster/RT mismatch |

### 16.4 Post-1.0: Multithreaded CPU Rendering

| # | Milestone | Scope |
|---|---|---|
| **T1** | Job system | Unified task-graph scheduler for asset jobs and per-frame work with Tracy zones |
| **T2** | Main / render thread split | Main thread builds immutable frame snapshot; render thread owns Vulkan submission |
| **T3** | Parallel recording | Per-thread command pools recording independent primary command buffers in frame order (only if Tracy shows recording on the critical path) |
| **T4** | Parallel frame prep | Parallel delta gathering, readback processing, and threaded shader-object creation |

### 16.5 Post-1.0: SER Ray-Tracing Pipeline Toggle

| # | Milestone | Scope |
|---|---|---|
| **V1** | SER RT pipeline beside `RayQuery` | Gated on Slang EXT `HitObject` fixes. Add `HitObject::TraceRay` + `ReorderThread(hit, materialBin)` + minimal closest-hit RT pipeline variant for shaded rays alongside compute `RayQuery`, selectable via runtime toggle; becomes default if measured faster |

### 16.6 Post-1.0: GPU Animation on Mega Geometry

| # | Milestone | Scope |
|---|---|---|
| **AN1** | Rigid node animation | GPU glTF keyframe evaluation writing `GpuNodeInstance` + `prevWorldMatrix` + PTLAS `WRITE_INSTANCE` ops |
| **AN2** | GPU skinning & morph targets | Per-instance deformed position/normal/tangent streams feeding raster, resolve, and RT |
| **AN3** | Mega Geometry cluster templates | Per-meshlet cluster templates at load (`BUILD_TRIANGLE_CLUSTER_TEMPLATE`), per-frame CLAS instantiation (`INSTANTIATE_TRIANGLE_CLUSTER`) + cluster BLAS rebuild + PTLAS `UPDATE_INSTANCE` on async compute |
| **AN4** | Procedural foliage & large worlds | GPU wind deformation, `WRITE_PARTITION_TRANSLATION`, per-mesh BLAS merge for large instanced crowds/trees |

### 16.7 Post-1.0: Geometry & Texture Streaming

| # | Milestone | Scope |
|---|---|---|
| **ST1** | GPU-only CLAS/BLAS build pipeline | Implicit destinations + GPU allocator + `MOVE_OBJECTS` with zero CPU readback or `waitIdle` |
| **ST2** | LOD-group geometry streaming | Request / resident table / storage / update tasks bounded by `VK_EXT_memory_budget`; GDeflate pages decompressed into VRAM; position stripping for RT-only groups |
| **ST3** | Hit-based streaming for rays | Per-group hit frame + ray-cone width propagated upward so off-screen shadows/reflections stream needed detail |
| **ST4** | Texture mip streaming | Resident mip tails + GPU min-mip request buffer from `SampleGrad` and ray cones + descriptor mip-range clamping |

### 16.8 Post-1.0: Game-Like Hybrid RT & Cleanest Image Quality Toggle

| # | Milestone | Scope |
|---|---|---|
| **HQ1** | Game-like hybrid RT mode | Selective RT shadows, glossy reflections, and bounded diffuse GI over the visibility buffer |
| **HQ2** | Full DLSS-RR guide fidelity | Primary Surface Replacement (PSR), specular reflection motion vectors, diffuse/specular hit distances |
| **HQ3** | Cleanest Image Quality toggle | Uncorrelated low-variance inputs + full guides targeting minimal temporal noise/flicker under DLSS-RR |

---

## 17. Key Risks & Open Checks

| ID | Risk / Check | Mitigation |
|---|---|---|
| R1 | Slang EXT `HitObject` / SER gaps | Keep 1.0 shaded rays on compute `RayQuery`; enable V1 SER toggle once Slang fixes SPIR-V `HitObject` capabilities |
| R2 | Slang `NonUniform` on descriptor heap handles | Route non-uniform indices through one helper and inspect emitted SPIR-V after every Slang upgrade |
| R3 | NRC + NGX descriptor heap interaction | Isolate NRC and DLSS-RR in dedicated command buffers and rebind engine resource/sampler heaps before/after |
| R4 | GPU-AV vs indirect-bindable DGC shader objects | Keep `IndirectCount` / `DispatchIndirect` toggle usable for full GPU-AV verification passes |
| R5 | ReBAR direct-write synchronization once async loading removes `waitIdle` | Delay returning freed material/extension slots to free lists until the last referencing frame slot's fence/timeline value completes |

---

## 18. Reference Projects

| Subsystem | Upstream Reference |
|---|---|
| Vulkan 1.4, descriptor heaps, push data | `nvpro-samples/vk_minimal_latest` |
| DGC | `nvpro-samples/vk_device_generated_cmds` |
| Cluster LOD, 2-phase culling, CLAS, SW raster, streaming | `nvpro-samples/vk_lod_clusters`, `NVIDIA-RTX/RTXMG` |
| Partitioned TLAS | `nvpro-samples/vk_partitioned_tlas` |
| Animated cluster templates | `nvpro-samples/vk_animated_clusters` |
| Full RT stack (Streaming RIS, 1-bounce PT, SHaRC, DLSS-RR, PSR) | `NVIDIA-RTX/RTXPT` |
| Direct + indirect resampling | `NVIDIA-RTX/RTXDI` |
| Radiance caches (NRC & SHaRC) | `NVIDIA-RTX/RTXGI` |
| Neural shading / texture compression | `NVIDIA-RTX/RTXNS`, `NVIDIA-RTX/RTXNTC` |
| Reconstruction | `NVIDIA/DLSS` (NGX) |
| GPU decompression | `VK_EXT_memory_decompression` + Microsoft DirectStorage GDeflate |
| Geometry processing & cluster DAG | `zeux/meshoptimizer` (`clusterlod.h`) |
