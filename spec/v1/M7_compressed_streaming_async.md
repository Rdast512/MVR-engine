# M7 — Compressed Asset Pipeline & Async Loading

**Parent:** [README.md](./README.md) · **Normative:** [engine_spec.md §3, §6.4, §7.2, §13.1](../../docs/engine_spec.md) · **References:** `reference/vk_memory_decompression/`, `tools/gltf_ktx2/`, `ThirdParty/_deps/src/taskflow/`, `ThirdParty/_deps/src/KTXSoftware/`

## 1. Goal

Eliminate **every** load/unload frame hitch (`vkDeviceWaitIdle` / `submitAndWait`) and cut asset load time + PCIe bandwidth via:
- Timeline-keyed **deferred destruction** (`X5`),
- Automatic **KTX2 BC7/BC5** encoding + **GDeflate disk cache** (`§7.2`),
- **ReBAR upload ring + `VK_EXT_memory_decompression`** (`vkCmdDecompressMemoryEXT`) on async compute (`X4`),
- **Worker-thread asset loading** via `taskflow` (`X3`).

### Prerequisites
- M1–M6 complete (`DeviceOnly` geometry buffers, `Rebar` material/light tables, CLAS/BLAS/OMM allocations, async compute queue + timeline semaphore).
- `VK_EXT_memory_decompression` (`memoryDecompression = true`, `memoryDecompression` properties queried) already enabled in [vk_device.cpp](../../src/core/vk_device.cpp).

---

## 2. Logical Sub-Steps

### M7.1 — Timeline-Keyed Deferred Destruction (`X5` — Zero Load/Unload `waitIdle`)
- **Files:** `src/core/vk_retire_queue.{hpp,cpp}` (new), `src/core/vk_engine.cpp`, `src/core/vk_asset_buffers.{hpp,cpp}`, `src/core/texture_manager.{hpp,cpp}`, `src/core/material_store.hpp`, `src/core/vk_descriptors.{hpp,cpp}`
- **Work:**
  1. Implement `RetireQueue` keyed by monotonically increasing frame timeline value (`retireAfter(timelineValue, resource)`):
     - Polled once per frame after the frame slot's fence / timeline value completes (zero blocking!).
     - Holds retired `GpuBuffer`s (from buffer growth/compaction), `TextureAsset`s, CLAS/BLAS/OMM objects, and `StagingBuffer`s.
  2. **Mitigate R5 (ReBAR & descriptor-heap slot reuse safety):**
     - Do **not** return freed `MaterialStore` rows (`freeRows`, `freeExtensionRows`) or `DescriptorManager` image heap slots (`freeImageSlots`) to the active free list immediately on unload!
     - Hold freed indices in `RetireQueue` until `lastFrameUsingModel` completes, then release them back to the free lists — preventing in-flight frames from reading overwritten ReBAR material rows or rewritten descriptor-heap slots!
  3. Remove `device->vkdevice.waitIdle()` from `Engine::loadModelFromUi` and `Engine::unloadModel` (keeping `waitIdle` strictly for shutdown and swapchain recreation).
- **Exit check:** Loading/instancing/unloading Sponza or glTF assets while the camera moves produces **zero** `waitIdle` stalls, zero validation errors, and zero VMA leaks (verified via Tracy frame timeline + `RetireQueue` size plot).

### M7.2 — Automatic KTX2 BC7/BC5 Conversion & GDeflate Asset Disk Cache
- **Files:** `src/core/asset_cache.{hpp,cpp}` (new), `src/core/texture_manager.{hpp,cpp}`, `tools/gltf_ktx2/` (extract shared BC7/BC5 encoder lib)
- **Work:**
  1. Extract the KTX2 BC7 (sRGB/linear color & data) and BC5 (normal maps) encoder from `tools/gltf_ktx2` into a shared static helper callable both offline and at runtime.
  2. Define versioned binary cache format (`.ecache` keyed by `(sourcePath, mtime/hash, kAssetCacheVersion)`) storing **GDeflate 1.0 compressed pages** (64 KiB tiles) of:
     - Finalized M1.1 quantized geometry streams (`Positions`, `Normals`, `Tangents`, `Uv0`, `Uv1`, `Indices`), spatial `64V/126T` `Meshlets`, `MeshletVertices`, `MeshletTriangles`, `MeshletBounds`, `MeshletGroups`, `Primitives`, `Nodes`.
     - Baked M5.1 OMM payloads (`ommData`, `ommDesc`, `ommIndices`).
     - BC7/BC5 KTX2 mip chains (all mips resident in 1.0; layout ready for post-1.0 ST4 mip streaming).
  3. First load of an uncached glTF runs CPU processing + KTX2 encode and writes the `.ecache` file asynchronously to disk; subsequent loads read GDeflate pages directly from disk (skipping glTF parse, meshoptimizer, OMM bake, and BC encode!).
- **Exit check:** Second load of Bistro/Sponza hits `.ecache` and loads in a fraction of first-load time; cache version bump cleanly invalidates stale caches.

### M7.3 — ReBAR Upload Ring & `VK_EXT_memory_decompression` on Async Compute
- **Files:** `src/core/vk_upload_ring.{hpp,cpp}` (new), `src/core/vk_asset_buffers.{hpp,cpp}`, `src/core/texture_manager.{hpp,cpp}`
- **Work:**
  1. Implement `RebarUploadRing` (`BufferMemoryMode::Rebar`, `eShaderDeviceAddress | eTransferSrc`, e.g., 64–128 MiB persistently mapped WC ring with timeline-tracked head/tail):
     - CPU streams GDeflate-compressed pages directly into the ring (`std::memcpy`), avoiding host-RAM staging copies.
  2. Dispatch **`vkCmdDecompressMemoryEXT`** (`VK_MEMORY_DECOMPRESSION_METHOD_GDEFLATE_1_0_BIT_EXT`, verified against `capabilities.memoryDecompression.decompressionMethods`) on the **async compute queue** (never on the transfer-only queue!):
     - Geometry/OMM streams decompress directly into final `DeviceOnly` offsets inside `AssetBuffers` (`dstAddress` via BDA — zero intermediate staging buffer!).
     - Texture mips decompress into transient `DeviceOnly` linear scratch, followed by `vkCmdCopyBufferToImage2` into optimal KTX2 images with graphics queue ownership transfer (if exclusive).
  3. Uncompressed first-load textures keep using Vulkan 1.4 `hostImageCopy` (`vkCopyMemoryToImage`, already built in [texture_manager.cpp](../../src/core/texture_manager.cpp)) while background KTX2/GDeflate encoding writes the cache for next run.
  4. Keep a debug ImGui toggle **"GPU GDeflate decompression"** (vs CPU decompression + `recordStagedCopies`) for A/B load-time measurement.
- **Exit check:** Cached Bistro/Sponza loads through `RebarUploadRing` → `vkCmdDecompressMemoryEXT` with bit-identical geometry/textures, 0 validation errors, and measurable PCIe/load speedup.

### M7.4 — Worker-Thread Asset Loading (`taskflow`, `X3`–`X4`)
- **Files:** `src/core/asset_streamer.{hpp,cpp}` (new), `src/core/vk_engine.{hpp,cpp}`, `src/ui/engine_ui.cpp`
- **Work:**
  1. Wire vendored `ThirdParty/_deps/src/taskflow` thread pool (named worker threads via `tracy::SetThreadName`, `ZoneScopedN` per job).
  2. Move all CPU asset work off the main thread:
     - Cache hit: disk I/O → GDeflate page queue → async compute decompress + CLAS/BLAS/OMM build.
     - Cache miss: glTF parse → meshoptimizer spatial clustering/partitioning/quantization → OMM bake → KTX2 BC7/BC5 encode → cache write.
  3. **Render-thread commit at frame boundary:**
     - Once async compute signals the load's timeline value (geometry decompressed, textures transitioned, CLAS/BLAS/OMM built), the main thread atomically commits `ModelAllocation`, writes `Materials`/`PbrExt`/`Lights` via direct ReBAR `writeMaterialBatchDirect`, appends entity rows, and triggers PTLAS partition update on the next frame — with **zero** dropped frames during loading!
  4. Show active background load jobs and progress in `EngineUi`.
- **Exit check:** Loading Bistro or additional models from ImGui keeps the interactive viewport rendering smoothly with zero main-thread freeze and zero thread-safety validation warnings.

---

## 3. Synchronization & Tracy Plan

| Stage | Queue / Thread | Sync | Tracy Zone |
|---|---|---|---|
| Parse / cluster / OMM / BC encode / disk read | Taskflow workers | lock-free / `TracyLockable` staging handoff | `Job_AssetLoad`, `Job_Meshlets`, `Job_OmmBake`, `Job_KtxEncode` |
| GDeflate upload + `vkCmdDecompressMemoryEXT` + CLAS/BLAS/OMM build | Async Compute | timeline semaphore (`uploadTimeline`) | `GPU_DecompressGDeflate`, `GPU_AsyncAssetBuild` |
| Commit & Retire poll | Main thread (frame boundary) | non-blocking `getCounterValue()` check | `Engine::commitLoadedAssets`, `RetireQueue::collect` |

Tracy plots: `Upload/RingUsedBytes`, `Upload/RetireQueueSize`, `Upload/DecompressMBps`.

---

## 4. Verification & Exit Criteria

- **Validation:** 0 errors, 0 warnings including Khronos **thread-safety validation** across concurrent background loads, interactive camera movement, and rapid load/unload cycles.
- **Hitch-free:** Tracy capture shows zero `waitIdle` calls during model load/unload; frame times stay smooth while background loads run.
- **Load speedup:** Measure cold glTF load vs warm GDeflate `.ecache` load (GPU `vkCmdDecompressMemoryEXT` vs CPU fallback) on Bistro and Sponza.
