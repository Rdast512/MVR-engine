# Feature: Code cleanup (DRY, RAII, YAGNI, comments)

**Date:** 2026-11-28 · **Status:** planned, not started; findings only, nothing edited · **Milestone:** unscheduled; after the M8.5 stability lab
**Implements:** a read-only audit of `src/` (~40k lines C++) and `shaders/` (~10.5k lines Slang) at `14c19a183`
**Related:** [dead_code_removal.md](../done/dead_code_removal.md) (the earlier AU7 pass), [considerations.md](../../considerations.md), [validation-via-vkconfig] (`Device(window, false)` is intentional), SER shelved (not removed)

This is an audit of `src/core`, `src/render`, `src/checks` + `ui` + `util` + `scene`, and `shaders/`. Each finding below gives its location, the evidence, a fix and a confidence level. Most YAGNI claims were checked with word-boundary grep over `src`, `shaders`, `tests`, `tools` and the CMake files. On 2026-11-28 the claims marked **✔** were re-checked by hand, and one marked **✘** was found wrong. A finding without a mark has not been re-checked.

No behavior changes are intended, except for §6 (one possible bug). Every step ends with the full check suite (`-checks` preset, `ENGINE_CHECK_FPS=30`), core + sync + best-practices validation, and GPU-AV, all clean apart from the known NGX/NRC messages.

---

## 0. Recommended order

1. §6 presample guard (a possible invalid heap read).
2. §1.1 the VMA owner type (it removes most of §1 and several §2 rows).
3. §3 YAGNI deletions (mechanical; each must keep `layout_test` and `lab_registry_test` green).
4. §2 helpers: barriers, push data, `divideRoundUp` / `alignUp`, env flags, stability statistics.
5. §4 comments, starting with the stale ones (§4.2), then the tag strip (§4.3), then the essays (§4.4).

---

## 1. RAII

### 1.1 VMA memory has no owning type (core structural issue)

| | |
|---|---|
| **Where** | `util/vk_utils.hpp:11` `HostBuffer`, `:82` `CounterReadback`; `core/vk_asset_buffers.hpp:90` `DeviceBuffer`; `core/types.hpp:8` `TextureAsset`; `RayTracingScene::AlignedBuffer`, `SharcCache::CacheBuffer`, `WorldLights::SlotBuffer`, `NrcCache::SdkBuffer`, `RenderTargets::Target` / `AttachmentImage`, plus the DGC and RTXDI member pairs |
| **Issue** | Each pairs a `vk::raii::Buffer` or `vk::raii::Image` with a raw `VmaAllocation`, and 63 manual `destroyVmaBuffer` / `destroyVmaImage` / `destroyHostBuffer` / `destroyCounterReadback` calls across 12 render `.cpp` files free them. **✔** The implicit move copies the raw `VmaAllocation`, so a moved-from owner can free twice. That is why the grow paths destroy first and assign second (`vk_frame_data.cpp:342-346`, `vk_asset_buffers.cpp:225-229`). If an owner dies without its destroy call, the raii member destroys the handle and the memory leaks. |
| **Leak paths on throw** | `compactAssetBuffers` (`vk_asset_buffers.cpp:939-991`: `createAssetBuffer` / `copyBuffer` / `submitAndWait` leak every `Compacted` entry and leave `cmd` recording). `uploadKtx` (`texture_manager.cpp:471-538`) and `uploadRgba8` (`:549-631`) after `createImage2D`, e.g. on "resource heap full" (`vk_descriptors.cpp:96`). `createCounterReadback` (`vk_utils.cpp:176`) when the second `createBuffer` throws. |
| **Workarounds this forces** | `ScopeExit` (`vk_asset_buffers.cpp:20-35,383`); a hand try/catch in `vk_sharc.cpp:85-88` |
| **Fix** | **✔** `MegaGeometry::OwnedBuffer` (`core/vk_mega_geometry.hpp:61-77`) is already a correct move-only VMA buffer: allocator, buffer, allocation, address, mapped pointer, size, and a destructor that frees. Move it to `util/` as `VmaBuffer`, add a `VmaImage`, and rebuild every struct above on them. This deletes every `destroy*` helper, `destroyFrameResources` / `destroyFrameBuffers` / `destroySlot` / `destroyBufferSet` / `destroyAlignedBuffer`, `ScopeExit`, and the `RenderTargets` destructor list (§2.1 row 2). |
| **Confidence** | high |

### 1.2 Other owners

| # | Where | Issue | Fix | Conf. |
|---|---|---|---|---|
| 1 | `scene/vk_camera.cpp:55-90`, `vk_camera.hpp:91-94` | `Camera::createBuffers` re-implements `createHostBuffer` (same flags, then a manual `vmaMapMemory`). Its raw `cameraBuffersMemory[2]` and mapped pointers are unmapped and destroyed by hand in the destructor. **✘** The agent's "copy double-frees" claim is wrong: the `vk::raii::Buffer` array already deletes copying. | `std::array<VmaBuffer, 2>`; drop the destructor body and the `allocator` member | high |
| 2 | `core/vk_descriptors.hpp:33,59-66`, `.cpp:33-46,209-268` | `DescriptorManager` owns two VMA allocations plus an explicit `vmaMapMemory`, and has a user destructor. **✘** "Implicit copy would double-free" is wrong: the raii and reference members already delete copying. `createHeapBuffers` is two near-identical 28-line blocks (create, map, address, `BindHeapInfo`, log). | One `HeapBuffer` helper called twice, or `createHostBuffer(..., eDescriptorHeapEXT)`, whose `MAPPED_BIT` removes the manual map. The destructor then goes. | high |
| 3 | `core/vk_engine.cpp:725-782`, `vk_engine.hpp:43-59,106-110` | `cleanup()` resets 15 `unique_ptr`s by hand. The declaration order differs from the teardown order (`textureManager` is declared before `descriptorManager` but reset after it). The raw `SDL_Window*` and `SDL_Quit` are handled by hand, behind an `initialized` flag and a lazy `initialize()` from `run()`. `scene->objectStorage.clear()` (`:749-751`) runs just before `scene.reset()`. | Declare members in dependency order; `unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)>` plus an SDL init guard; initialize in the constructor; delete `cleanup` / `initialized` / the redundant clear | high |
| 4 | `core/vk_device.hpp:62` + `.cpp:385`, `vk_swapchain.hpp:19`, `vk_descriptors.hpp:36`, `texture_manager.hpp:51`; `render/vk_dgc.hpp:34` (`vk_renderer.cpp:47`), `vk_shader_objects.hpp:41-47` (`vk_engine.cpp:163-164`) | Two-phase construction: each `init()` runs on the line after construction (`vk_engine.cpp:90,96,108,118`). The only state set in between is `SwapChain::isUncapped` (`:107`). `ShaderObjects::create*Shaders` are public but only `init` calls them. | Fold `init` into the constructors; pass `isUncapped` to the constructor; make the create helpers private | high |
| 5 | `util/vk_tracy.hpp:21,26`, `core/vk_engine.cpp:159,736` | `VkTracyContext` has `init()` / `shutdown()` plus a destructor that calls `shutdown`; Engine drives both by hand | Construct it ready (or hold it in `std::optional`); drop the public `shutdown` | medium |
| 6 | `render/vk_nrc.cpp:101-103`; `render/vk_dlss.cpp:182-196` | If `createContext` or a later `createHostBuffer` throws in the NRC constructor, the destructor never runs, so `api.shutdown()` and `destroyContext` are skipped. DLSS copies its NGX shutdown into both a `catch` and the destructor. | `unique_ptr<nrc::vulkan::Context, Deleter>` plus small `NrcSession` / `NgxSession` init/shutdown owners (SDK handles still deserve an owner) | high |
| 7 | `core/texture_manager.cpp:540-614`; `core/vk_mega_geometry.cpp:206-213` | Outside a batch, `uploadRgba8` opens one with `beginUploadBatch()` and closes it by hand. A throw from `transitionImageLayout` or `generateMipmaps` leaves it open, so every later load throws "already open" (`:703-705`). `MegaGeometry::submit` leaves `cmd` recording on a throw. | Move the `TextureUploadBatch` guard (`assets_loader.cpp:1364-1378`) into `TextureManager` and use it here; reset `cmd` on unwind in `submit` | high |
| 8 | `render/vk_render_targets.cpp:63`, `vk_rtxdi.cpp:199`, `vk_hiz.cpp:56` | Three destructors skip freeing heap slots because "the descriptor manager may already be gone", so correctness depends on teardown order | Make `DescriptorManager` outlive the Renderer (it is engine-owned) and free in destructors, ideally through a move-only `HeapSlot` handle | medium |

---

## 2. DRY

### 2.1 Render

| # | Where | Duplication | Fix | Conf. |
|---|---|---|---|---|
| 1 | 23 sites, e.g. `vk_renderer.cpp:1069,1138,1301,1468,1515`, `vk_sharc.cpp:282`, `vk_rtxdi.cpp:1066`, `vk_indirect.cpp:335` | A `MemoryBarrier2{eComputeShader, eShaderStorageWrite → eComputeShader, …}` plus `pipelineBarrier2(DependencyInfo{1, &b})` block, written out each time. Local helpers already exist: `postComputeBarrier` (`vk_post.cpp:17`) and `nrcBoundary` (`vk_nrc.cpp:79`). | Shared `recordMemoryBarrier(cmd, srcStage, srcAccess, dstStage, dstAccess)` plus a `computeToCompute(cmd, dstAccess)` shorthand | high |
| 2 | `vk_render_targets.cpp:64-103` vs `:220-261` | The destructor and `destroyTargets()` repeat the same 20-target list | `forEachTarget(fn)` or an array of `Target*`; with §1.1 the destructor becomes `= default` | high |
| 3 | `vk_renderer.cpp:316-339,1445`; `vk_render_targets.cpp:372-450`; `vk_rtxdi.cpp:891-903`; `vk_sharc.cpp:110-121,138-147` | "ensure → `lastXFrame = frame`, else if allocated and `frame ≥ last + MAX_FRAMES_IN_FLIGHT` → release" appears 6 times. RenderTargets adds 4 identical ensure/release/has/`isXLayoutPending` quartets. | `LazyResource` with `use(frame)`, `retireIfIdle(frame)` and a pending-layout flag | high |
| 4 | `vk_gpu_timer.cpp:7-48,69-76`; `vk_rtxdi.cpp:174-184,1109-1166`; `vk_rt_scene.cpp:119-122,834-856`; `vk_renderer.cpp:577-606` | 4 copies of: a timestamp pool if `timestampPeriod > 0 && timestampValidBits`, a 120-entry ring with head/count, a `std::reduce` average, and a ticks→ms lambda | `RollingAverage<N, K>` and a `QueueTimestamps(device, family, queries)` reused by GpuTimer, light prep and PTLAS | high |
| 5 | `divideRoundUp`: `vk_hiz.cpp:19`, `vk_indirect.cpp:10`, `vk_meshlet_culling.cpp:59`, `vk_nrc.cpp:75`, `vk_renderer.cpp:24`, `vk_rtxdi.cpp:60`, `vk_rt_scene.cpp:65`, `vk_sharc.cpp:21`, `vk_world_lights.cpp:25`, plus `postGroupCount` (`vk_post.cpp:12`, `checks/check_passes.cpp:11`). `alignUp`: `render/vk_dgc.cpp:24`, `render/vk_rt_pipeline.cpp:15`, `core/vk_descriptors.cpp:10` (different formula), `core/vk_asset_buffers.cpp:104`, `core/vk_mega_geometry.cpp:30`. `formatBytes`: `vk_asset_buffers.cpp:88`, `vk_mega_geometry.cpp:51` (different output). | Identical one-liners | One `constexpr` template each in `util/` | high |
| 6 | `vk_indirect.cpp:30-33` vs `vk_renderer.cpp:901-909`; 18 `pushDataEXT` sites | bind + `FramePushData` + `pushDataEXT` + tiled dispatch, duplicated. `pushDataEXT(PushDataInfoEXT{.offset = 0, .data = {&push, sizeof push}})` appears 18 times, and `kIndirectTile` (8) equals `kFullscreenTile`. | `template<class T> pushData(cmd, const T&)`; a free `dispatchFullscreen(cmd, shader, frameRoot, extent, tile)` | high |
| 7 | `vk_renderer.cpp:643-646,716-719,824-827,924-927,1183-1186,1294-1297,1413-1416`, plus 21 `#ifdef TRACY_ENABLE TracyVkNamedZone` blocks | `gpuTrace` / `gpuCtx` prelude copied 7 times | `ENGINE_GPU_ZONE(ctx, cmd, "Name")`, empty without Tracy, plus a `tracyGpuCtx()` member | high |
| 8 | `settings_registry.cpp:54-98` and about 90 rows | Four identical template pairs (`getDi` / `setDi`, `getGi` / `setGi`, `getGlass` / `setGlass`, `getSharc` / `setSharc`); every row spells `getX<&F>, setX<&F>`; the `frame.*` and `nrc.*` rows hand-write the same lambdas | `template<auto Member, auto Field> LabSwitch fieldSwitch(name, type, names, source)`; roughly halves the 560-line table | high |
| 9 | `settings_registry.cpp:1145-1214` and `:807-826` | `applyLabConfig` and `captureLabConfig` mirror each other field by field, and `frame=shipped` copies 18 fields by hand, so a new `LabConfig` field takes 3 edits | `frame=shipped`: `LabConfig s; s.di = config.di; s.gi = config.gi; s.glass = config.glass; config = s;`. Apply/capture: one binding table. | medium |
| 10 | `settings_registry.cpp:828-874` vs `pipeline_modes.hpp:192-196` | The `frame.indirectMode` alias re-encodes the 3-entry `kLegacyIndirectModes` table under other spellings (`nrcRestirGi` vs `nrc-restir-gi`). Its comment says 57 lab files; there are 58. The shim is still needed (`vk_engine.cpp:173-178,375`, `engine_guide_capture.cpp:203,649`, `engine_temporal_check.cpp:371,400`, `tests/lab_registry_test.cpp:179`, 60 lab lines). | Add a lab-name column to `kLegacyIndirectModes` and look it up | high |
| 11 | `vk_hiz.cpp:59-71,89-101` vs `vk_rtxdi.cpp:311-324,356-368` | Full-chain sampled view plus one storage index per mip, and the matching free loop | `MipChainDescriptors` (create from image / format / mips, free) | medium |
| 12 | `vk_rtxdi.cpp:223-278` | `ensureDiReservoirs` / `releaseDiReservoirs` and `ensureGiReservoirs` / `releaseGiReservoirs`: 2 × 28 near-identical lines | `ensureReservoirs(VmaBuffer&, count, stride, name)`; trivial after §1.1 | medium |
| 13 | `vk_renderer.cpp:1125-1136,1170-1181,1275-1285,1356-1363,1425-1426` | Skipped passes close timer scopes one at a time (8 consecutive `gpuTimer.end` when Indirect is Off, then 3, 2, 2) | `GpuTimer::endThrough(cmd, lastScope)`; the scopes are a consecutive enum | medium |
| 14 | `vk_renderer.cpp:51`, `vk_nrc.cpp:111`, `vk_rtxdi.cpp:185,749`, `vk_rt_scene.cpp:113,116`, `vk_shader_objects.cpp:39,45`, `vk_world_lights.cpp:140` | 9 hand-rolled `getenv` parsers with inconsistent rules: `== "1"` (rt_scene, rtxdi, world_lights) vs `!= "0"` (renderer, shader_objects) | `envFlag(name)` / `envUint(name)` in `util/`, shared with §2.3 row 2 | medium |
| 15 | `vk_renderer.cpp:342-366` (also `:191`, `:230`) | `glass != appliedGlass` and `nrc.settings.resolveMode != appliedNrcResolveMode` are each computed twice; `if (x != applied) { isDlssHistoryValid = false; applied = x; }` appears 5 times | `template<class T> bool exchangeIfChanged(T& applied, const T& now)` | medium |

### 2.2 Core

| # | Where | Duplication | Fix | Conf. |
|---|---|---|---|---|
| 1 | `geometry_store.cpp:352-460` (`optimizeVertexFetch`), `:267-273`, `:279-285` | 7 copy-pasted 7-line blocks, one per vertex stream (positions, normals, tangents, uv0, uv1, colors, vertices) | `forEachVertexStream(auto&& fn)` over a `std::tie`; about 40 lines saved | high |
| 2 | `omm_baker.cpp:145-173` vs `:204-231`, `:130-141` vs `:188-200` | `decodeBcAlpha` / `decodeBcMaxRgb` and `extractAlpha` / `extractMaxRgb` differ only in the per-texel reduction | One `decodeBc<BlockBytes>(…, reduce)` and one `extractChannel(…, reduce)` | high |
| 3 | `assets_loader.cpp:2073-2107` vs `:2331-2367`; `:2039-2048` vs `:2524-2530`; `:2117-2121` vs `:2589-2594` | `loadOmmAlpha` / `loadEmissiveMaxRgb` repeat a 33-line decode ladder (decoded RGBA → encoded / path → KTX format switch); the glTF sampler wrap / mag lookup and the UV-matrix transform are also duplicated | `loadImageMask(image, Reduction)`, `gltfSamplerOf(model, texture)`, `applyUvMatrix(opt, uv)` | high |
| 4 | `vk_frame_sync.cpp:59-78,85-121` | "Allocate N primary buffers and name each with `std::format`" appears 5 times, and pool creation 3 times; the `.clear()` calls before assignment are redundant | `allocateNamed(pool, count, fmt)`, `makePool(family, name)` | high |
| 5 | `vk_engine.cpp:543-551,572-582,671-682`; `:604-606,683-685` | "try `loadModel`, catch and log, `flush()`, check `!loaded`" appears 3 times; setting the transform plus `prevModelMatrix` appears twice; the elapsed-seconds computation 5 times | `std::optional<EntityId> loadAndFlush(path, pos, context)`, `placeEntity(id, t)`, `secondsSince(start)` | high |
| 6 | `vk_allocator.hpp:55`, `util/vk_utils.cpp:124` | `kMinDedicatedAllocationBytes` is defined twice | Share one | high |
| 7 | `texture_manager.cpp:471-538` vs `:549-631` | `uploadKtx` / `uploadRgba8` share about 25 lines: `createImage2D`, debug name / Tracy alloc, host transition plus `copyMemoryToImage`, view, `writeImageDescriptor`, `registerTexture` | `createSampledImage(...)`, `finishTexture(asset, viewInfo, key)` | medium |
| 8 | `texture_manager.cpp:776-817` | The `mipLevels == 1` barrier is the `else` branch's "last level TransferDst → ShaderRead" barrier | Always emit the last-level barrier; add the source barrier only when `mipLevels > 1` | high |
| 9 | `object_storage.cpp:11-62`, `vk_asset_buffers.cpp:1034-1041` | The 9 SoA columns are listed by hand in `create`, `clear`, `erase` and compaction | `columns()` tuple of references plus `forEachColumn` | medium |
| 10 | `types.hpp:572-627` vs `:649-702`, `vk_asset_buffers.cpp:123-173` | `MaterialPbrExtension` and `GpuMaterialExtension` mirror each other field for field and need a 45-line `packMaterialExtensions`; `MaterialUvTransform` equals `GpuUvTransform` (only `uv` differs: `uint8_t` vs `uint32_t`) | Use 4-byte fields on the CPU side and upload directly (see also §3.2 row 6) | medium |
| 11 | `vk_device.cpp:407-409,463-465,512-514,545-549,844-846`; `:428-431,813-816` | `logError(msg)` plus `throw runtime_error(msg)` appears 5 times (`failStep` covers only "missing"); a hand-rolled name join appears twice although `joinNames` exists | `[[noreturn]] fail(msg)`; `joinNames` for both | high |
| 12 | `vk_mega_geometry.cpp:673-678,684-689,711-714`; `#ifdef TRACY_ENABLE { auto msg = std::format(...); TracyMessage(...); }` at `object_storage.cpp:30`, `texture_manager.cpp:566-568`, `vk_asset_buffers.cpp:505,784-788`, `vk_engine.cpp:525-530,707-712` | The "AS build → AS / compute / RT read" barrier triple appears 3 times; the Tracy message block 6 times | `kClusterOutputStages` / `kClusterOutputAccess`; a `tracyMessage(std::format_string, ...)` in `vk_tracy.hpp` | medium |

### 2.3 Checks, UI, util

| # | Where | Duplication | Fix | Conf. |
|---|---|---|---|---|
| 1 | `checks/engine_temporal_check.cpp:49` vs `checks/lab/lab_metrics.cpp:262`; `engine_temporal_check.cpp:731-760` vs `lab_metrics.cpp:40-135`; constants in `engine_dlss_check.hpp:57-58`, `engine_temporal_check.hpp:193-195`, `lab_metrics.hpp:20` | `blockNoise` is a verbatim 14-line copy. `logStability` (mean, std, lit cutoff, flicker CV, variation map) repeats `StabilityAccumulator::add` / `finish`. `kFlickerCv` and `kLitDisplayCutoff` are defined 3 times. | Shared `check_stability.hpp` with `StabilityAccumulator` and `blockNoise`, used by the temporal and DLSS checks | high |
| 2 | `engine_cull_check.cpp:9`, `engine_dlss_check.cpp:12`, `engine_gi_check.cpp:15`, `engine_guide_capture.cpp:95`, `engine_motion_test.cpp:15`, `engine_ray_check.cpp:30`, `engine_temporal_check.cpp:24`, `lab/engine_lab.cpp:36`; also `check_clock.hpp:17`, `check_images.cpp:54`, `check_poses.hpp:63` | The same 4-line `getenv(X) == "1"` test 8 times (`isRequested` × 6, `isVariableSet` × 2) | `isEnvFlagSet(name)` in `check_harness.hpp` (or the shared `util` one from §2.1 row 14) | high |
| 3 | `engine_cull_check.cpp:138`, `engine_motion_test.cpp:136`, `engine_gi_check.cpp:243`, `engine_guide_capture.cpp:407`, `engine_ray_check.cpp:92`, `engine_temporal_check.cpp:509`, `lab/engine_lab.cpp:1300` | `if (ok) logInfo(summary) else logError(summary)` 7 times | `logVerdict(bool ok, text, category)` | high |
| 4 | `engine_guide_capture.cpp:630` (`writePng`) vs `check_images.cpp:56` (`writeCheckCapturePng`); `encodeSrgb` at `guide_capture.cpp:34` (float) and `check_images.cpp:15` (double); `logs/<folder>` construction at `check_images.cpp:33`, `guide_capture.cpp:27`, `engine_lab.cpp:28` | Same half → sRGB RGBA8 loop, `stbi_write_png_compression_level = 1`, `stbi_write_png`, logError | Guide capture calls `writeCheckCapturePng` (extended with a file-name parameter); delete the local `encodeSrgb` / `outputDirectory` | high |
| 5 | `engine_temporal_check.hpp:145` / `lab/engine_lab.hpp:208` (`PoseView`); `:77` / `:163` (`SunState`); `temporal.cpp:331` / `lab.cpp:707` (`sunFor`); `temporal.cpp:346` / `lab.cpp:744` (`startPose`, `motionStart`); `kPanDegrees`, `kDollyMeters` | Identical types and maths in the temporal runner and the lab | Move to `check_poses.hpp`: `PoseView`, `motionStart(pose, Motion)`, the sun-move helper | high |
| 6 | `engine_dlss_check.hpp:67-76`, `engine_gi_check.hpp`, `engine_temporal_check.hpp`, `lab/engine_lab.hpp`; capture gates at `dlss.cpp:262`, `gi.cpp:85`, `temporal.cpp:490`, `lab.cpp:874`; `kStartupFrames = 8` × 4 plus `kWarmupFrames = 8` in cull and motion; `kCourtyardCenter` at `cull_check.hpp:65` and `motion_test.hpp:97`; glass sun constants | Four copies of accumulator state (`extent`, `sum`, `squaredSum`, `previous`, `frameChange`, `capturedFrames`, `nonFinitePixels`, `isCaptureMissing`) and of the `!capture \|\| extent mismatch → isCaptureMissing` gate | `FrameAccumulator { add(capture); mean(); stddev(); reset(); }`; shared `kCheckStartupFrames` and pose constants | high |
| 7 | `check_harness.cpp:56-64` (`isAutomated`), `:62` (`isRayCheckStandalone`), `:104-112`, `:115-119` | The runner list `bench \|\| motionTest \|\| … \|\| lab` is spelled out 4 times with slightly different subsets, so a new runner takes 4 edits | `Runners::anySceneRunner()` / `anyRunner()` | medium |
| 8 | `main.cpp:56-82` vs `util/debug.cpp:14-30` | Main re-runs the malloc / `new[]` / `std::vector` mimalloc-heap checks that `checkMimallocHeap()` does; `(void)mi_version();` is a no-op | One shared `requireMimalloc` (inline in a header so it checks the exe heap too) | medium |
| 9 | `ui/engine_ui.cpp:755-963` (`drawCullingPanel`, about 200 lines) | The table header block (`BeginTable`, 4 × `TableSetupColumn`, `TableHeadersRow`) appears 3 times; `row(label, early.X, late.X, sum(early.X, late.X))` about 15 times; two loops over `{Opaque, AlphaTested}` differ only in their label | `phaseRow(label, early, late, tip)`, `beginPhaseTable(title)` | medium |
| 10 | `ui/settings_window.cpp:926-939` (DI) vs `:1345-1356` (GI); threshold rows at `:906-914`, `:960-967`, `:1313-1319`, `:1366-1372` | The boiling-filter block (checkbox, `SameLine`, `PushItemWidth`, slider, `PopItemWidth`) appears twice; depth/normal threshold rows 4 times; `Checkbox` plus `beginRow` / `endRow` about 40 times | `boilingFilterRow(...)`, `thresholdRows(prefix, depth, normal, help, lo)` | medium |
| — | `util/debug.cpp:48-139` | 28 near-identical `setDebugName` overloads, all used | Could become one template over `vk::raii` handles; small gain, optional | low |

### 2.4 Shaders

| # | Where | Duplication | Fix | Conf. |
|---|---|---|---|---|
| 1 | `passes/meshlet_cull.slang:37-45` vs `core/counters.slang:5` | **✔** `waveCount` is a byte-identical copy; `meshlet_cull` does not import `core.counters` | `import core.counters`; keep `waveAppend` local | high |
| 2 | `passes/indirect.slang:254-271` vs `lighting/path_shading.slang:300`; the 3-draw `float3(RTXDI_GetNextRandom × 3)` at `path_shading.slang:308`, `rtxdi_bridge.slang:368`, `indirect.slang:71`; `sampleBrdf` callers at `indirect:72`, `indirect:263`, `path_shading:310`, `rtxdi_bridge:370` | The SHaRC query loop inlines `scatterBrdf` (u draw, `sampleBrdf`, pdf and geo-normal reject, throughput, ray set) | Add `out bool isSpecularLobe` to `scatterBrdf`; a shared `sampleBrdfFromSurface(RAB_Surface, rng)` | high |
| 3 | `checks/rt_check.slang:100` `hashUint`, `passes/debug_view.slang:25` `hashId`, `passes/rtxdi_gi_shade.slang:247` `hashUint` | `hashUint` (rt_check) and `hashId` are identical PCG hashes. `rtxdi_gi_shade`'s `hashUint` is lowbias32 under the same name, which is a trap. | One `pcgHash` in `core/math.slang`; rename the lowbias32 one | high |
| 4 | `passes/combine.slang:10`, `passes/exposure.slang:16,37` | **✔** Local Rec.709 luma (`lum()`, `kLuminanceWeights`) although `core/math.slang:8` has `luminance()`; `exposure.slang` also names a local `luminance` | `import core.math`; use `luminance()` | high |
| 5 | `passes/resolve.slang:52-55`, `passes/debug_view.slang:160-162,444-446`, `checks/motion_check.slang:24-34`, `geometry/hit.slang:55-60` | Five copies of `pixelToNdc(...) - jitterOffset` → `mul(invViewProj, float4(ndc, z, 1))` → `.xyz / .w` | `unjitteredNdc(camera, pixel, size)` and `worldFromNdc(camera, ndc, z)`, used by `primaryRay`, `resolveBackground`, `cameraOnlyMotion` and the debug view | high |
| 6 | 11 RTXDI / glass / NRC mains (`rtxdi_initial:22`, `rtxdi_temporal:25`, `rtxdi_gi_temporal:46`, `rtxdi_gi_shade:281`, `rtxdi_shade`, `rtxdi_streaming_ris`, `glass`, `nrc_resolve`, …); 35 passes load the root this way | Same 3-line prelude: `root = bdaPtr<GpuFrameRoot>(push.frameRoot)[0]`, `rtxdiBridgeInit(root)`, `loadRtxdiConstants(root)` | `loadFrameRoot(FramePushData)` in `core/frame.slang`; `rtxdiBridgeBegin(push, out root, out constants)` | medium |
| 7 | `passes/rtxdi_gi_shade.slang:291`, `passes/rtxdi_shade.slang:29`, `passes/rtxdi_streaming_ris.slang:29` | Raw `bdaPtr<GpuTargets>(root.targets)[0]` although `loadTargets` exists (`core/frame.slang:92`) | Use `loadTargets(root)` | high |
| 8 | `core/math.slang:112,125`, `passes/debug_view.slang:36` | The unorm8x3 unpack expression appears 3 times; `unpackSurfaceMaterial` re-inlines `unpackColorUnorm8` | `f0 = unpackColorUnorm8(packed)` | high |
| 9 | `lighting/glass.slang:116-147` vs `passes/glass.slang:122-176` | Two glass layer walks (loop, `traceClosest`, `evaluateGlassLayer`, throughput, early stop, `advancePastGlass`); the second adds shading | Leave: a callback walker would cost more than it saves | — |

---

## 3. YAGNI

### 3.1 Never called

| Where | Evidence | Fix | Conf. |
|---|---|---|---|
| `render/vk_rtxdi.hpp:390` `isDirectReferenceApplied`, `:430-431` `hasDiReservoirs` / `hasGiReservoirs` | **✔** No callers; `settings_window.cpp:1111` only has a local variable named `hasDiReservoirs` | Delete | high |
| `render/vk_renderer.hpp:53` / `.cpp:97` `setTracyContext` | **✔** No callers; the context comes through the constructor (`vk_engine.cpp:168`) | Delete | high |
| `render/nrc_library.cpp:90` `NrcApi::train` | **✔** Bound, never called; `load()` fails if the export is missing | Drop the member and its bind | high |
| `core/vk_descriptors.hpp:20,24,39,73`, `.cpp:150-151,271-277` | `getTextureDescriptorIndex` has no callers; `bufferDescriptorSize`, `bufferDescriptorAlignment` and `samplerDescriptorOffset` are written, never read; `alignUp(0, x)` is always 0 | Delete | high |
| `scene/vk_scene.hpp:26-31` | **✔** `startPosition`, `getStartPosition`, `setStartPosition` have zero references; the defaulted move constructor and destructor add nothing | Delete | high |
| `scene/vk_camera.hpp:47-59` `setNearPlane` / `setFarPlane`; `checks/lab/lab_metrics.hpp:42` `getFrames()` | No callers (only the getters are used, `vk_renderer.cpp:1625`) | Delete | high |
| `shaders/core/culling.slang:140` `intersectFrustumOnly` | **✔** No caller; `docs/culling_audit.md` M1 already schedules its removal | Delete | high |
| `shaders/lighting/triangle_lights.slang:75` `isLightHit` | **✔** No caller | Delete | high |
| `shaders/core/culling.slang:122` `intersectFrustumSphere` | Called only from `tests/shaders/hiz_footprint.slang` | Keep; mark it test-only or move it into the test | medium |

### 3.2 Constant, never set, or single-valued

| Where | Evidence | Fix | Conf. |
|---|---|---|---|
| `render/pipeline_modes.hpp:88-91` `isRadianceCacheBuilt` | **✔** Always `true`; its only caller (`ui/settings_window.cpp:357-360`) has a dead `BeginDisabled(!isBuilt)` and `&& isBuilt` | Delete it and the disabled wrapper | high |
| `render/debug_view.hpp:127,132-166` `DebugViewInfo::isImplemented` | `true` in all 34 rows; dead branches at `ui/engine_ui.cpp:626,631` | Delete the field | high |
| `render/vk_sharc.hpp:137`, `vk_sharc.cpp:174`, `settings_registry.cpp:20` `isContinuousClearEnabled` | **✔** Never set: no UI, no lab switch, no env var | Delete the field, the condition and the comment; update the size `static_assert` | high |
| `render/settings_registry.hpp:81-82`, `.cpp:1089-1097` `LabSwitch::plannedValues` | **✔** No row fills it; the parse branch is dead, and only `tests/lab_registry_test.cpp:107` reads it | Delete the field, the branch and the test loop | high |
| `core/vk_allocator.hpp:131-152` `resolveAllocationCreateInfo(…, isImage)` | **✔** Its one caller (`:65`) passes `true`, so the buffer-priority branch is dead; the `physicalDevice` and `instance` members are used only in the constructor | Drop the parameter and the branch; make the members constructor locals | high |
| `util/vk_utils.hpp:20-33`, `.cpp:29-58` `transitionImageLayout` | All 12 callers pass `VK_QUEUE_FAMILY_IGNORED` for both families. Of the default table, only `Undefined → DepthStencilAttachmentOptimal` (`render_targets.cpp:135`) is reached; every other caller passes explicit stage/access | Drop the queue-family parameters; make stage/access required, or keep only the depth branch | high |
| `Constants.h:20` plus 22 `#if ENGINE_ENABLE_IMGUI` sites | Fixed at 1 ("flip this; do not use CMake"); the `#else` branches (`vk_engine.cpp:78`) are dead, and the guard wraps all of `engine_ui.cpp` and `settings_window.cpp` | Remove the switch and the guards, or make it a real CMake option | medium |
| `core/vk_frame_sync.cpp:107-113` `transferCommandBuffer` | **✔** Allocates `MAX_FRAMES_IN_FLIGHT`, only `[0]` is used (`:46`) | Allocate one; single member | high |
| `ui/engine_ui.hpp:112-114`, `engine_ui.cpp:246` `depthFormat` | Always `VK_FORMAT_UNDEFINED` | Inline it | medium |
| `static_headers/logger.cpp:56-81` | On Windows `kRed == kBrightRed` (0x0C) and `kYellow == kBrightYellow` (0x0E); `colorForDll` has a `"post"` branch no target uses, and `"checks"` falls through to gray | Delete the `"post"` branch and the duplicate constants; give `"checks"` a colour | medium |
| `render/vk_shader_objects.hpp:91-95,176-181`, `.cpp:141-149`; `settings_registry.cpp:103,105` | `HiZShaders{build}` and `RtShaders{writeInstances}` are single-member wrappers; the `IndirectSpecData` defaults are never used (every field is set at `:177-184`); `kDiTemporalCorrectionNames` equals `kGiCorrectionNames` | Flatten the wrappers, drop the defaults, keep one name array | medium |

### 3.3 Written, never read

| Where | Evidence | Fix | Conf. |
|---|---|---|---|
| `core/assets_loader.cpp:380-478`, `types.hpp:798-817`, `geometry_store.hpp:70-72,86` | **✔** glTF extras / extensions serialize to JSON (`extrasJsonOf`, `appendJsonString`, `appendJsonValue`, `storeAux`, `AuxOwnerKind`, `AuxBlob`) and are stored, sliced, watermarked and compacted (`geometry_store.cpp:778,787`, `vk_asset_buffers.cpp:691,1009,1017,1047`); nothing reads them. `extensionsUsed` / `extensionsRequired` are only filled (`assets_loader.cpp:625,630`) and cleared (`vk_asset_buffers.cpp:909-910`). | Delete all of it, plus `ModelAllocation::auxBlobs` / `flushedAuxBlobCount`; probably also `opts.store_original_json` (`assets_loader.cpp:2791`) | high |
| `core/types.hpp:1285-1327`, `vk_device.cpp:594-769` | 19 `HardwareCapabilities` fields are never read outside `queryCapabilities`: `blendOperationAdvanced`, `descriptorIndexing`, `texelBufferAlignment`, `fragmentShadingRate`, `depthStencilResolve`, `driverProperties`, `maintenance3/4/6/7/9/10`, `pipelineBinary`, `vulkan11..14`, `hostImageCopySrcLayouts`, `isSerReordering`. `memoryDecompression`, `maintenance5` and `rayTracingInvocationReorder` are only logged. | Drop the fields and their chain entries; query the logged ones into locals | high |
| `core/object_storage.hpp:33` `EntityFlag::Dynamic` | Set (`object_storage.cpp:19`), never tested | Drop | medium |
| `types.hpp:880` / `shaders/types.slang:61-72` `GpuObjectUB` | Shaders read only `modelMatrix` (`core/frame.slang:123`). `prevModelMatrix`, `boundingSphere`, `modelIndex` and `instanceFlags` are written (`vk_frame_data.cpp:139-143`) but never read. (`rt_instances.slang`'s `instanceFlags` belongs to a different struct.) | Shrink the GPU struct from 320 B to 64 B per object, with `layout_test` updated; or comment that only `modelMatrix` is read | medium |
| `shaders/types.slang` `GpuNode` (`:152-155`), `GpuModel` (`:88,92`) | No shader reads `GpuNode.localToModel`, `.firstPrimitive`, `.primitiveCount`, `GpuModel.indices` or `.nodeCount`; `kModelAttributeIndices` and `kModelAttributeUvFloat` are never tested | Drop them from the shader mirror, or mark them host-only, together with the row above | medium |
| `shaders/types.slang:31-32,41,45,718,828-830` | Never read by a shader: `GpuCameraData.invView`, `.invProj`, `.invRenderTargetSize`, `.frameDeltaTime`; `GpuTargets.displaySampled`; `GpuFrameRoot.instanceCount`, `.primitiveCount`, `.nodeInstanceCount`. CPU checks use `invView` / `invProj` from the host copy. | Remove them from the GPU struct, or document them as host-only | medium |
| `core/types.hpp:649-702`, `assets_loader.cpp:878-946`; `shaders/types.slang` | Clearcoat, sheen, iridescence, anisotropy, volume / thickness / attenuation, dispersion and diffuse transmission are parsed and uploaded, and **their textures are loaded into VRAM and heap slots**, but no shader reads them; the shaders read only ior, specular and transmission (`lighting/glass.slang`). `specularColor` is unused too, and `emissiveStrength` is consumed on the host (`material_store.hpp:98`). The UI only lists the textures (`ui/engine_ui.cpp:183-187`). | Skip loading those textures until a shader uses them, or drop the fields | medium |
| `core/types.hpp:62-65`, `geometry_store.cpp:103-126`; `shaders/types.slang:349-351` | `GpuMeshletBounds::shortestEdge` / `longestEdge` are computed per triangle edge at load; no shader reads them | Keep the slots (32 B layout, `layout_test`) with a one-line "reserved: software raster" comment; stop computing them, or keep them by decision | medium |
| `Constants.h:15-17`, `src/CMakeLists.txt:40`, `CMakeLists.txt:327` | **✔** `ENGINE_TEXTURES_DIR` is defined twice and never read | Delete the define and the CMake variable | high |
| `util/vk_utils.cpp:96`, `scene/vk_camera.cpp:73` | `logInfo("createBuffer() started")` / `"createBuffers() started"` fire on every allocation and flood `engine.log` | Delete | high |

### 3.4 Kept by decision (no action)

- `core/vk_device.cpp:28,434-448,469-505` `enableValidationLayers` and the debug messenger path: its one caller passes `false` on purpose, because validation comes from vkconfig ([validation-via-vkconfig]). Delete it, or keep it and record the decision.
- `render/vk_rt_pipeline.*`, `shaders/raytracing/ser.slang`, `shaders/checks/rt_ser_check.slang`, `kIsSerReorderEnabled` (constant id 0), `checks/check_types.hpp:10-29,112-122` (`GpuSerCheckStats`, `SerCheckPushData`): shelved with SER, built nowhere (`CMakeLists.txt:290-293`).
- `kLegacyIndirectModes`: still used (§2.1 row 10).
- `nvidiaSettings()` / `defaultSettings()` aliases: needed so NVIDIA's set stays callable ([nvidia-tech-defaults]).
- `NrcApi` `getBuffers` / `getDevice` / `getVulkanDeviceFeatures`: used by `tests/nrc_library_test.cpp`.
- `shaders/types.slang:105-125,192-201`: C++ enum and flag mirrors that no shader references (`kDebugViewLit`, `Triangles`, `HiZPyramid`, `DiffuseAlbedo`, `RayNodeInstances`, `kMaterialFlag*`, `kRasterBinAlphaTested`, `kImageFormatRg16f` (test only)). Removing them gains little.
- No dead preprocessor permutations: `NRC_QUERY`, `NRC_UPDATE` and `SHARC_UPDATE` are all defined (`CMakeLists.txt:296-304`), and the `indirect.slang` spec constants (ids 2-6) and `kDebugRays` (id 1) are bound by `vk_shader_objects.cpp`.

---

## 4. Comments

House style: short, precise and technical; explain why, not what; lowercase, no periods, 2-8 words; omit a comment when it adds nothing. The milestone or ticket a change came from belongs in `spec/` and git history. The reason itself stays in the code.

### 4.1 Scale

| Area | Blocks > 4 lines | Blocks ≥ 3 lines | Tagged comments | Worst files |
|---|---|---|---|---|
| `src/core` | 8 | ~31 | types.hpp 28, vk_mega_geometry.cpp 9, assets_loader.cpp 5, vk_device.cpp 4, vk_engine.cpp 4, material_store.hpp 4 | vk_device.hpp, vk_device.cpp, types.hpp, vk_mega_geometry.cpp, vk_mega_geometry.hpp |
| `src/render` | 8 (`vk_rtxdi.cpp:527` 11 lines, `vk_dgc.hpp:15` 7, `vk_rt_scene.hpp:17` 7, `vk_world_lights.hpp:26` 7, `vk_driver_heap.hpp:8`, `vk_nrc.hpp:95`, `vk_render_targets.hpp:15`, `vk_rtxdi.hpp:358`) | ~40 | 21 lines carry ms or % measurements; `spec/m8/m8_3_pipeline_toggles.md` cited 8×, `C-E1-3` 8×, `C-G3-6` 5× | vk_rtxdi.cpp (98 comment lines, 26 metric/milestone hits), vk_rtxdi.hpp (156 of 540 lines), vk_renderer.cpp (138, 8 hits), vk_renderer.hpp (84 of 366, 9 hits), vk_meshlet_culling.hpp / vk_nrc.hpp (51 each) |
| `src/checks`, `ui`, `util`, `scene` | 9 (`engine_temporal_check.hpp:16` 11, `engine_gi_check.hpp:16` 9, `engine_guide_capture.hpp:19` 7, `lab/engine_lab.hpp:21` 6, `logger.hpp:14`, `engine_ray_check.hpp:8`, `engine_guide_capture.hpp:275`, `engine_dlss_check.hpp:13`, `engine_bench.hpp:16`, 5 each) | ~27 | ~116 | engine_guide_capture.hpp (16), engine_gi_check.hpp, engine_temporal_check.hpp (9), ui/settings_window.cpp (11), lab/engine_lab.hpp (6) |
| `shaders` | 12 (`rtxdi_bridge.slang:4` 17, `compact_lights.slang:6` 10, `rtxdi_gi_shade.slang:17` 8, `light_world.slang:13` 7, `rtxdi_shade.slang:13` 6, `nrc_update.slang:43` 6, `nrc_bridge.slang:4` 6, `hit.slang:131` 6, `rtxdi_streaming_ris.slang:13`, `rtxdi_gi_temporal.slang:16`, `nrc_update.slang:15`, `rtxdi_bridge.slang:93`, 5 each) | — | ~166 | lighting/rtxdi_bridge.slang (21), types.slang (19), lighting/path_shading.slang (12), passes/nrc_resolve.slang (11), passes/rtxdi_gi_shade.slang and passes/indirect.slang (10 each) |

### 4.2 Stale: contradicts the code (fix first)

| Where | Now | Replacement |
|---|---|---|
| `render/vk_renderer.hpp:184-187` | "waits on the host for the last NRC ray submit"; the wait is off by default (`isNrcHostWaitEnabled`, `:282-284`, `vk_renderer.cpp:610`) | `// presents the pending frame; host-waits NRC only with ENGINE_NRC_HOST_WAIT=1 (C-G3-6)` |
| `render/vk_gpu_timer.hpp:43` | "SER bounce ray"; SER is shelved and indirect is a compute pass | `// bounce-1 ray query pass, NRC query paths` |
| `render/vk_gpu_timer.hpp:28` | "DGC preprocess and execute"; the default is per-bin dispatch | `// material-bin resolve` |
| `render/vk_rtxdi.hpp:220-221` | "(isGiReference, NRC mode) overrides"; only `isGiReference` or inactive GI override | `// applied by the next prepareFrame; isGiReference forces no reuse` |
| `render/vk_renderer.hpp:197-198` | The `recordIndirect` pipeline description omits SHaRC and RawPt | `// NRC/SHaRC update -> indirect -> NRC train/resolve -> ReSTIR GI or raw` |
| `core/omm_baker.cpp:15` | "only BC7 is used"; BC1, BC3 and BC7 are used | `// static: decoder private to this file` |
| `core/types.hpp:337` | "M6: … empty until then"; the bin is used (`vk_renderer.cpp:1009`) | `// discard below the alpha cutoff` |
| `core/types.hpp:740,1177,1206,1208` | "(RT/PT later)", "0 until RT exists", "0 until the RT scene exists", "0 until M3" | Delete the "until" clauses |
| `core/vk_device.hpp:20-32` | The "Initialisation order" list misses `queryCapabilities` | See §4.4 |
| `shaders/lighting/rtxdi_bridge.slang:20,692` | "Not built yet: the environment light" / "no environment light before M7" | `// environment light unsupported: lightPresent = 0` |
| `shaders/core/math.slang:30` | "jitterOffset … zero until DLSS (M3)"; `vk_camera.cpp:197` jitters now | Delete the clause |
| `shaders/types.slang:840` | "rtxdiConstants // 0 until M3" | Delete the clause |
| `scene/vk_camera.hpp:60-62` | An orphaned `// ENGINE_JITTER=1` directly above `// ENGINE_JITTER: 0 off…` | Delete the orphan; see §4.4 for the rest |
| `render/settings_registry.cpp:828-874` | "all 57 tests/lab/*.lab files"; there are 58 | Drop the count |

### 4.3 Milestone, ticket and measurement tags (strip the tag, keep the why)

About 300 comments in total. Examples, with the tag-free form:

| Where | Replacement |
|---|---|
| `render/vk_renderer.hpp:259` (`M8.2 BUG-UI-7` …) | `// a bounce-count change resets history` |
| `render/vk_renderer.hpp:269` | `// last use; retired after MAX_FRAMES_IN_FLIGHT` |
| `render/vk_renderer.cpp:1142` | `// reservoirs are BDA storage only` |
| `render/vk_renderer.cpp` other tags (`M8.3 PERF-D2`, `MG-P7 (I4 §3)`, `M8.5 P2`, `M8.1 BUG-B4/E3`, `BUG-E5`, `BUG-UI-10`; 18 in the .hpp/.cpp) | Drop the tags |
| `render/vk_renderer.cpp:856-858` (MG-P7 PTLAS-before-light-prep block) | `// PTLAS before light prep: compute overlaps the build; heap rebind defensive` |
| `render/settings_registry.cpp:900-901` | `// path vertices keep NVIDIA Medium's 8 candidates` |
| `render/glass_settings.hpp:240` | `// RTXDI walks 8; 4 covers bottle behind window` |
| `render/glass_settings.hpp:245-246` | `// off: costly; RTXDI FullSample ignores glass too` |
| `render/vk_sharc.hpp` `updateLocalLightSamples` (3 lines) | `// per update vertex; 0: path vertex count` |
| `render/vk_dlss.cpp:202` (`M8.1 BUG-E8: …`) | `// release NGX VRAM pools on recreate` |
| `core/vk_mega_geometry.cpp:187,312,377,439,450,710` (`MG-B1:`, `m8 MG-P1:`, `MG-P6:`, `M8.1 BUG-B3:`, `MG-B2:`, `M8.1 BUG-B2:`) | Drop the tags |
| `core/vk_mega_geometry.cpp:405-408` (driver 621.01, "measured 144 B", model name, cluster counts) | `// pad cluster-BLAS scratch: driver under-reports it (C-GA-1)` |
| `core/geometry_store.cpp:16-17` ("inflated Bistro's clusters … measured faster") | `// spatial builder as clodDefaultConfigRT, min = max / 3, fill 0.75` |
| `core/types.hpp` (about 28: `FrameFlag` `:1091,1106`, `GpuTargets` `:1018-1037`, `GpuFrameRoot` `:1210,1213,1237,1240`) | Drop the tags |
| `core/vk_frame_sync.hpp:328-330` | Drop "(m8 MG-P7)" |
| `checks/check_harness.cpp:48,50,52` | `// ENGINE_DLSS_CHECK=1`, `// one temporal runner`, `// ENGINE_LAB=<plan>, alone in its process` |
| `checks/check_poses.hpp:21,28` (`m8 F21`, `I13 §8`); `ui/settings_window.cpp:44-50,1075` (`M8.2 BUG-UI-4 / M8.3`, `m8 I15`); `util/vk_utils.hpp` (`considerations C-M85-1`) | Drop the tags |
| `checks/engine_ray_check.hpp:28` ("0.0000 measured"), `:31` ("0.06 px on large Sponza triangles"); `checks/check_clock.hpp:13` ("every recorded baseline used") | Keep the limit's why only, e.g. `// snap tolerance` |
| `shaders/passes/indirect.slang:21` (`M8.5 P3: specialized by…`) | `// specialized per cache mode` |
| `shaders/passes/rtxdi_gi_shade.slang:134` (`M8.1 BUG-D3: guard pow(0,0) UB`) | `// guard pow(0, 0)` |
| `shaders/passes/rtxdi_gi_shade.slang:365` (`M8.1 BUG-D4: skip 25-tap…`) | `// skip stagnancy filter on sky` |
| `shaders/passes/nrc_resolve.slang:72` (`M8.3 PERF-D1: …`) | Drop the tag |
| `shaders/lighting/rtxdi_bridge.slang:55-59` ("1.4 ms ReGIR build and 1.2 ms initial sampling at 5,990 local lights (RTX 5070)") | `// ReGIR params by value spill to local memory: read fields through the pointer` (numbers go to spec) |
| `shaders/passes/nrc_update.slang:43-48` ("+10% bias on Sponza", "C-I16-5: 700x poisoned, ~1e6x measured", "~3000 mean") | `// NRC 0.16 leaks the last vertex's direct light with includeDirectLighting=false: end paths with a zero-radiance sentinel` |
| `shaders/passes/nrc_resolve.slang:19-27` ("m8 I7 (C-G5-3)") | `// divergence detector: traced-light scale compare, see spec` |

### 4.4 Essays and restating comments

| Where | Issue | Replacement |
|---|---|---|
| `render/vk_rtxdi.cpp:527-556` (`tunedSettings`), `:659-687` (`tunedGiSettings`) | About 45 lines of measurement history ("café Lit std 3.36 / 3.93% -> 2.76 / 2.95%", "+0.54 ms on Bistro street", "flicker 79% / 70% -> 33% / 37%"), already in spec/i6, i15, i16 | Header: `// NVIDIA Medium + I6/I15/I16 DLSS-RR tuning (spec/fixesM1-6/i6_restir_di_tuning.md)`. Per line: `// no ReGIR stall`, `// fresh final visibility`, `// sun outside RIS`, `// 4-frame history: fewer pops`, `// per-pixel tiles, 32 candidates`. GI: `// raytraced spatial: Basic darkens occlusion`, `// PT DLSS-RR profile`, `// age 30: dim-tile bias`, `// no dup reduction / swap bound: darken GI` |
| `render/vk_indirect.cpp:330-333` | Repeats the header comment at `vk_indirect.hpp:309-312` | Delete the .cpp copy |
| `render/vk_rtxdi.hpp:365-368` | The `recordLightPreparation` doc is separated from it by the `LightPrepStats` struct | Move it above `:380` |
| `render/vk_meshlet_culling.hpp:134-135` | A dangling comment plus a blank line | Join it to `isPyramidFrozen` |
| `render/vk_dgc.hpp:15`, `vk_rt_scene.hpp:17`, `vk_world_lights.hpp:26`, `vk_driver_heap.hpp:8`, `vk_nrc.hpp:95`, `vk_render_targets.hpp:15` | 5-7 line design blocks | 1-2 lines plus one spec link each |
| `core/vk_device.hpp:20-32,48-61,68-98` | Doxygen on the class, constructor and init that restates the code; `///<` on all 17 members restating their names | Class: `// instance, gpu, logical device and queues`. Delete the constructor/init docs and the `///<` comments, except `// may alias graphicsQueue` (present) and `// aliases another family when not dedicated` (transfer, compute) |
| `core/vk_device.cpp:1-13` (file header), `:27`, `:469-480` (debugCallback doxygen), `:599-606` ("Maybe not ext / after that comes only khr when baseline 2060") | Restating or conversational | Delete; debugCallback: `// stderr; never aborts the call` |
| `core/vk_device.cpp:187-194` | An 8-line essay on VVL internals for maintenance9 | `// maintenance9 off: VVL #12449 BP crash on QUEUE_FAMILY_IGNORED (SDK ≤1.4.357)`; details to considerations |
| `core/vk_mega_geometry.hpp:15-19`, `core/vk_asset_buffers.hpp:61-65` | 5-line design blocks | 2 lines plus one spec link |
| `core/omm_baker.cpp:285-286` | Two lines | `// SDK cuts alpha <= cutoff, glTF keeps >= cutoff` |
| `core/types.hpp:822-843` | Title-case comments that restate fields ("// Near clipping plane", "// Delta time in seconds", "// Primary Matrices") | Delete |
| `core/vk_engine.cpp:26,50` | Usage text | `// ENGINE_WINDOW_SIZE=WxH` |
| `core/vk_descriptors.hpp:38`; banners at `texture_manager.cpp:56` and `assets_loader.cpp:22` | Add nothing | Delete |
| `core/vk_swapchain.cpp:15` | A TODO in code | Move it to considerations |
| `core/assets_loader.cpp:2777-2779` | Three lines | `// generic separators: tg3 resolves .bin URIs with '/'` |
| `checks/engine_gi_check.hpp:16-25` | A 10-line essay with plan tags ("M8 I7", "C-G5-3", "C-G5-1", g5/g7 paths) and the full phase history | `// ReSTIR GI vs multi-bounce ground truth per pose; ENGINE_GI_CHECK=1, ENGINE_GI_CHECK_SEED=n` |
| `checks/engine_gi_check.hpp:109-136` (limits table) | Measurement history ("five-seed spread: gallery -3.63..-0.98% / p90 6.1..13.1%", "(2026-11-18)", "~2.1x floor", "(I1 seeds)", "M8 I7's sentinel zero-continuation fix") | One short why per limit, e.g. `// noise floor of two seeds`; the numbers go to the GI check spec |
| `checks/engine_temporal_check.hpp:16-26`, `engine_guide_capture.hpp:19-25`, `lab/engine_lab.hpp:21-26`, `engine_dlss_check.hpp:13-19`, `engine_bench.hpp:16-20` | Multi-line usage manuals with tags ("M8 I1", "m8 I13", "E1/A4", "F25", "C-C4-5 / I10") | One line each, e.g. `// temporal noise and settle checks; ENGINE_{STABILITY,LIGHT_CHANGE,SCREEN_EDGE}_CHECK=1`; the env-var list goes to spec (full_testing.md) |
| `scene/vk_camera.hpp` `isJitterEnabled` (4 lines with "PBR plan H1", "engine spec §12.2") | Tagged essay | `// DLSS-RR resolves jitter; unresolved frames are not jittered` |
| `util/vk_utils.hpp:20-21,36-37,60-64`, `util/vk_tracy.hpp:11-13` | "Pure utility — does not depend on any manager class." (twice), "Inserts a pipeline barrier to transition an image between layouts." | Delete |
| `static_headers/logger.hpp:14-18` | 5 lines restating the function name | `// stdout and stderr to logs/engine.log; false keeps the console` |
| `shaders/lighting/rtxdi_bridge.slang:4-20` | A 17-line header with a plan tag, a milestone list ("PBR plan F2 … M4 G2, G5") and spec citations | `// RTXDI RAB_* bridge: call rtxdiBridgeInit first; textual include, once per unit` |
| `shaders/lighting/rtxdi_bridge.slang:93-98` | Robust-buffer history ("3.1's fused pass … 3.2 dropped that pass") | `// RTXDI assumes robust buffers: CheckedBuffer and light loads bound-check, zeros out of range` |
| `shaders/passes/rtxdi_gi_shade.slang:17-26`, `rtxdi_shade.slang:13-18`, `rtxdi_streaming_ris.slang:13-18`, `rtxdi_gi_temporal.slang:16-21`, `light_world.slang:13-19`, `lighting/compact_lights.slang:6-15`, `geometry/hit.slang:131-137` | 5-10 line headers that restate the algorithm and repeat the "(spec/m4/g5_restir_gi.md)" and "RTXDI sample's X.hlsl" citations; `hit.slang:131` quotes a license inline | 1-2 lines each, e.g. `// spatial resample + shade, fused`, `// SafeSpawnPoint port, see licenses/` |
| `shaders/core/culling.slang:122` | — | `// test only: tests/shaders/hiz_footprint.slang` (§3.1) |
| `shaders/types.slang:349-351` | — | `// reserved: software raster` (§3.3) |

---

## 5. Safety checked, no change needed (shaders)

- Every other `kNoneIndex` heap field is checked before use: `specularHitDistanceStorage`, `dlssInputAccumulationStorage` and `rawIndirectWeightStorage` (`vk_render_targets.cpp:592-594`; `indirect.slang:176,402` check through `gRtxdiBridge`); `pbr.slang` `sampleSlot`; `rt_check.slang:160-161` (relies on `isAlphaTested`, which checks `kNoneIndex` at `pbr.slang:90`).
- `glass.slang:198-200`, `rtxdi_gi_shade.slang:337,369` and `rtxdi_gi_duplication.slang:28` use storage that is always allocated, guarded only by host flags; acceptable.
- RTXDI bridge BDA reads: reservoirs and RIS buffers go through `CheckedBuffer`. `RTXDI_NEIGHBOR_OFFSETS_BUFFER` is unchecked by design (indices are masked). `loadWorldLight` (`core/frame.slang:130`) is unchecked, but its callers loop to the light count. `nrcLoadQueryAnswer` is bounds-checked.
- Medium-low: `RAB_LoadLightInfo` checks the current `lightCount` only. With `prevWorldLights` it can read stale rows past the previous frame's count. That is safe only if the buffer is fixed capacity; verify.

---

## 6. Possible bug: presample with zero local lights

| | |
|---|---|
| **Where** | `shaders/passes/rtxdi_presample.slang:32` (`rtxdiPresampleMain`), `shaders/lighting/rtxdi_bridge.slang:196` `lightPdfTexture()`; host `render/vk_rtxdi.cpp:922-932` (PDF creation) and `:1089-1094` (dispatch) |
| **Chain** | **✔** The light PDF is created only when `localLightCount > lightPdfSide²`. `lightPdfSide` starts at 0, so with zero local lights it is never created and `lightPdfIndex` stays `kNoneIndex`. `isLightPreparationNeeded()` (`vk_renderer.hpp:96`) does not test the light count, and the presample dispatch runs whenever `IsLocalLightPowerRISEnabled()`, which covers the tuned DI and both Engine Target presets. The shader then calls `tex2D(kNoneIndex)` with only a comment ("only while there is a local light") as a guard. `RAB_GetLocalLightPdf` is guarded by `localLightCount`; the presample pass is not. |
| **Impact** | A sun-only scene under Power_RIS samples an invalid heap handle. Not seen at runtime: every validated scene (Sponza, Bistro, café) has local lights. |
| **Fix** | Skip the presample dispatch on the host when `localLightCount == 0`, plus an early-out in `rtxdiPresampleMain` when `lightPdf == kNoneIndex`. Verify with GPU-AV on a scene without emissive or local lights under `di=tuned`. |
| **Confidence** | medium (the chain was read, not run) |
