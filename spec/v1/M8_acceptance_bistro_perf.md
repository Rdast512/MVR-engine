# M8 — 1.0 Acceptance: Full Bistro, Visual Ground Truth & Performance

**Parent:** [README.md](./README.md) · **Normative:** [engine_spec.md §1.1, §2.1, §14, §16.2](../../docs/engine_spec.md)

## 1. Goal

Bring up the **full Amazon Lumberyard Bistro** scene (exterior + interior) on the complete toggle-composable 1.0 stack, verify **visual accuracy** against unbiased multi-bounce accumulation ground truth and Khronos glTF 2.0 PBR reference assets, achieve **0 validation errors/warnings**, and **profile + optimize on RTX 5070** (`windows-clang-release`, validation OFF) to hit **60+ fps at 2560×1440 (DLSS-RR Quality)** while beating NVIDIA's `RTXPT`, `RTXDI FullSample`, and `RTXGI IndirectDiffuse` demos at matched settings.

### Prerequisites
- M1 through M7 complete and individually verified.

---

## 2. Logical Sub-Steps

### M8.1 — Full Bistro Scene Bring-Up & 12 GB VRAM Budget Audit
- **Work:**
  1. Load full Bistro (exterior + interior, all foliage OMMs, all emissive signs/lamps, KTX2 BC7/BC5 textures, static CLAS + cluster BLAS + PTLAS) on the 12 GB RTX 5070.
  2. Audit `VK_EXT_memory_budget` and per-subsystem VRAM totals in Tracy / ImGui:
     - Quantized `DeviceOnly` geometry + meshlet/group/bounds tables,
     - Compacted CLAS + cluster BLAS + PTLAS + OMMs,
     - KTX2 BC7/BC5 textures,
     - ReBAR tables (`Materials`, `PbrExt`, `Lights`, per-frame slots),
     - Render targets, §9.2 guides, RTXDI reservoirs, NRC/SHaRC buffers, DLSS-RR internal scratch.
     - Verify comfortable headroom within 12 GB with **zero** `VK_EXT_pageable_device_local_memory` spills to system RAM and **zero** GPU list overflows (`Cull/OverflowCount == 0`, tile bin overflow == 0).
  3. Run full validation sweep on Bistro (startup, fly-through of interior & exterior, every §11.7 toggle and preset, every `DebugView`, resize, unload + reload):
     - Core validation + `synchronization2` + NVIDIA Best Practices + Thread Safety = **0 errors, 0 warnings**.
     - Periodic GPU-AV pass (in `IndirectCount` mode, R4) confirming zero out-of-bounds BDA or descriptor-heap accesses.
- **Exit check:** Full Bistro loads cleanly via `.ecache` + `vkCmdDecompressMemoryEXT`, fits comfortably inside 12 GB VRAM, and passes 100% validation-clean.

### M8.2 — Visual Ground-Truth & PBR Material Verification
- **Work:**
  1. **glTF 2.0 PBR sample asset check** (Khronos sample models covering core metallic-roughness + every supported KHR extension: `Clearcoat`, `Sheen`, `Transmission` fallback, `Ior`, `Specular`, `Iridescence`, `Anisotropy`, `Unlit`, `EmissiveStrength`, `SpecularGlossiness`, `TextureTransform`, `AlphaMask`, `DoubleSided`, `LightsPunctual`):
     - Verify every material debug view (`BaseColor`, `WorldNormals`, `MetallicRoughness`, `Emissive`) and converged `Accumulation` output against reference renders.
  2. **Sponza & Bistro multi-bounce ground-truth comparison:**
     - Capture fixed camera viewpoints (bright exterior sun, shadowed colonnade, dark café interior lit by emissive signs/lamps, dense foliage cutouts, glossy wet cobblestones) in:
       - Ground truth: `Denoiser = Accumulation` (≥ 256 spp, `Cache = Off`, `maxBounces = 8`),
       - **Our Default (`Streaming RIS`)** with `NRC` (RTXGI analog) and with `SHaRC` (RTXPT analog) + `DLSS-RR`,
       - **RTXDI (`DI + GI`)** with `Off`, `NRC`, and `SHaRC` + `DLSS-RR` / `NRD ReLAX`,
       - **Solis-Like (`ReSTIR DI + NRD ReLAX`)** with `NRC` and `SHaRC` + exposure-normalized demodulation + RTXDI gradient confidence.
     - Confirm zero NaNs/Infs/fireflies, no emissive double-counting, no light leaks, no OMM silhouette artifacts, no DLSS-RR motion-vector ghosting, and consistent multi-bounce energy between NRC, SHaRC, and 8-bounce accumulation.
- **Exit check:** All reference scenes and Bistro viewpoints pass visual parity checks with zero artifacts.

### M8.3 — Release Profiling, Hot-Pass Optimization & NVIDIA Demo Benchmarks
- **Measurement protocol (strict — [vulkan-dev §6.1](../../docs/engine_spec.md#14-profiling-validation--verification)):**
  - Build: `windows-clang-release` (`-O3 -march=native -flto=thin`).
  - Validation: **vkconfig closed, ALL validation layers OFF** (verify zero validation output in `logs/engine.log`).
  - Clocks: GPU locked/verified at P0 (`nvidia-smi --query-gpu=clocks.gr,pstate --format=csv`).
  - Rolling averages over ≥ 300 frames at **2560×1440** (DLSS-RR Quality ≈ 1707×960 render res) on RTX 5070.
- **Benchmark & optimization matrix:**
  1. Capture **Tracy** frame breakdown + **Nsight Graphics GPU Trace** (occupancy, long-scoreboard stalls, L1/L2 hit rates, RT traversal stalls) + **Nsight Systems** (CPU/GPU + async compute overlap) across 3 canonical Bistro viewpoints (exterior street, foliage/archway, interior café).
  2. **A/B toggle benchmarks** to lock in the fastest 1.0 defaults:
     - `IndirectCount` vs `DGC` (raster + binned resolve).
     - `Async Compute` vs `Serial Graphics` (PTLAS + light prep).
     - `Streaming RIS` vs `ReSTIR DI Temporal` (`History 4–8`, `Basic`, Spatial OFF).
     - `Power_RIS` vs `ReGIR_RIS` on Bistro's dense local/emissive lights.
     - `NRC` vs `SHaRC` multi-bounce cache cost and quality.
     - `DLSS-RR` vs `NRD (ReBLUR / ReLAX)` vs `Off (No AA)` denoiser cost and visual stability.
  3. Optimize any pass showing high long-scoreboard stalls, low occupancy, redundant barriers, or avoidable BDA dependent-load hops (always re-measuring before/after with GPU timers).
  4. **Head-to-head vs NVIDIA reference demos** (matched resolution 2560×1440, DLSS-RR Quality, Bistro scene):
     - Engine **RTXPT Analog** vs NVIDIA `RTXPT` → **beat in FPS**.
     - Engine **RTXDI Analog** vs NVIDIA `RTXDI FullSample` → **beat in FPS**.
     - Engine **RTXGI Analog** vs NVIDIA `RTXGI IndirectDiffuse` → **beat in FPS**.
     - Engine **1.0 Default** → **60+ fps** at 2560×1440 DLSS-RR Quality on RTX 5070.
  5. Document final per-pass GPU timings and benchmark comparison table in `spec/v1/M8_results.md` (created when M8 completes).

---

## 3. Version 1.0 Exit Checklist

- [ ] Full Bistro loads from GDeflate `.ecache` via `vkCmdDecompressMemoryEXT` + Taskflow workers with zero `waitIdle` hitches.
- [ ] Fits within 12 GB RTX 5070 VRAM budget with zero overflows and zero memory leaks on load/unload.
- [ ] **0 validation errors, 0 warnings** (core + `synchronization2` + NVIDIA best practices + thread-safety + GPU-AV pass).
- [ ] Every §11.7 runtime toggle and demo-analog preset switches cleanly at frame boundaries with 0.00 ms cost when off.
- [ ] Visual parity verified against 8-bounce `Accumulation` ground truth across Khronos glTF PBR suite, Sponza, and Bistro.
- [ ] **60+ fps** at 2560×1440 (DLSS-RR Quality) on RTX 5070 (`windows-clang-release`, validation OFF), beating NVIDIA `RTXPT`, `RTXDI`, and `RTXGI` demos at matched settings.
- [ ] Architecture cleanly ready for post-1.0 extensions (`L1–L3` cluster LOD, `T1–T4` multithreaded CPU, `V1` SER RT pipeline, `AN1–AN4` GPU animation templates, `ST1–ST4` streaming, `HQ1–HQ3` hybrid/PSR).
