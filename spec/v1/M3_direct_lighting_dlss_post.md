# M3 — Direct Lighting (RTXDI), DLSS-RR / NRD & Post-Processing

**Parent:** [README.md](./README.md) · **Normative:** [engine_spec.md §9.3, §11.2, §12](../../docs/engine_spec.md) · **References:** `docs/pbr_lighting_materials.html`, `ThirdParty/_deps/src/rtxdi/`, `ThirdParty/_deps/src/dlss/`, `ThirdParty/_deps/src/nrd/`, `reference/RTXDI/`, `reference/RTXPT-main/`, `reference/vk_denoise_dlssrr/`, `D:\Solis` (`RTXDIRenderer`, `NRDDenoiser`, `RtxdiApplicationBridge`)

## 1. Goal

Deliver the first end-to-end **real-time ray-traced PBR frame** from primary visibility guides through direct lighting (**RTXDI** with full runtime toggles), switchable denoising (**DLSS-RR**, **NRD `ReBLUR`/`ReLAX`**, or **`Off` (`No AA` / `Accumulation`)**), and **auto exposure + tonemapping**.

### Prerequisites
- M1 complete (§9.2 primary guides: `depth`, `normalRoughness`, `diffuseAlbedo`, `specAlbedo`, `emissive`, `motion`, `surface`).
- M2 complete (live PTLAS on async compute + `RayQuery` visibility/closest-hit helpers + `decodeHit`).

---

## 2. Logical Sub-Steps

### M3.1 — glTF 2.0 Appendix B PBR BRDF (`shaders/material/brdf.slang`)
- **Files:** `shaders/material/brdf.slang`, `shaders/material/pbr.slang`
- **Work:**
  1. Implement the normative glTF 2.0 Appendix B + [pbr_lighting_materials.html](../../docs/pbr_lighting_materials.html) BSDF in `shaders/material/brdf.slang`:
     - Diffuse Lambertian (`c_diff / π`) + Fresnel-modulated energy conservation.
     - GGX NDF (`D_GGX`), height-correlated Smith masking-shadowing visibility (`V_GGX`), Schlick Fresnel (`F_Schlick` with `f0`, `f90`).
     - Anisotropic GGX (`Anisotropy`), Clearcoat lobe (`Clearcoat` dielectric coat attenuating base), Charlie Sheen (`Sheen`), Iridescence thin-film Fresnel (`Iridescence`), Specular/IOR (`f0` override from `KHR_materials_ior` + `KHR_materials_specular`).
     - **Importance sampling:** GGX VNDF (`sampleGgxVndf`) + cosine-weighted hemisphere diffuse sampling + probabilistic diffuse-vs-specular lobe selection (by Fresnel/albedo energy) with exact joint PDF `pdf(V, L)` for MIS and M4 bounce-1 PT.
     - `envBrdfApprox(f0, NdotV, roughness)` feeding `specAlbedo` guide in `vis_resolve.slang`.
  2. Keep `brdf.slang` pure Slang (no resource bindings) so unit/reference shader tests, direct lighting (M3.2), and indirect PT (M4.1) share one exact implementation.
- **Exit check:** Compiles cleanly; energy conservation (`eval <= 1`, positive finite PDFs, white-furnace sanity) verified with no NaNs/Infs at grazing angles or `roughness = 0`.

### M3.2 — Async `light_world` & RTXDI Direct Lighting (Streaming RIS + ReSTIR DI)
- **Files:** `ThirdParty/CMakeLists.txt` (wire `ThirdParty/_deps/src/rtxdi`), `src/lighting/vk_rtxdi.{hpp,cpp}` (new), `shaders/passes/light_world.slang` (new), `shaders/passes/rtxdi_direct.slang` (new), `shaders/lighting/rtxdi_bridge.slang` (new)
- **Work:**
  1. **`light_world.slang`** (async compute, overlaps graphics stages 1–9 before `rtTimelineSemaphore` signal):
     - Transforms `GpuLight[]` (`Lights` ReBAR buffer from `LightStore`) by their entity `worldMatrix` into per-frame `DeviceOnly` `GpuWorldLight[]` (punctual directional, point, spot lights; M6 extends this with emissive triangles).
     - Adds a clean fallback sun/sky light toggle in ImGui when a loaded glTF scene defines zero punctual lights (e.g., default Sponza).
  2. **RTXDI SDK integration (`src/lighting/vk_rtxdi.{hpp,cpp}` + modular `shaders/lighting/rtxdi_bridge/`):**
     - Wire vendored `ThirdParty/_deps/src/rtxdi` with a clean modular `RAB_*` bridge (following NVIDIA's bridge contract and `D:\Solis`'s split into `RAB_Buffers`, `RAB_LightInfo`, `RAB_LightSample`, `RAB_LightSampling`, `RAB_Material`, `RAB_Surface`, `RAB_VisibilityTest`), using BDA + `VK_EXT_descriptor_heap` and **ping-ponged §9.2 guides** (zero per-frame history texture copies).
     - Implement **all runtime direct-lighting modes** on the same bridge:
       - `Off` (0 ms, skips all passes).
       - `Streaming RIS` (single-pass initial sampling + visibility + shade, zero reservoir traffic, low temporal correlation for DLSS-RR).
       - `ReSTIR DI Temporal` (`Max History = 4–8`, `Basic` bias correction, Spatial OFF — 1.0 default candidate).
       - `ReSTIR DI Spatial` / `Temporal + Spatial` / `Reference` (unbiased visibility reuse; best paired with NRD or RTXDI-analog testing).
     - Visibility rays use `traceVisibility` (`RayQuery`, `FORCE_OPAQUE` on opaque instances; M5 adds OMM 2-state).
     - Output format follows the active denoiser:
       - `DLSS-RR` / `Off`: combined modulated `directRadiance` (`RGBA16F`).
       - `NRD`: demodulated `diffuseRadianceHitDist` (`diffuse / diffuseFactor`) and `specularRadianceHitDist` (`specular / specularFactor`) packed with hit distance via NRD front-end packing, plus optional `luminance` + `temporalSamplePos` when NRD ReLAX confidence is enabled.
     - Optional ray counter for `DebugView::RtRayHeatmap`.
  3. Unlock `DebugView::RtDirect` and `DebugView::RtRayHeatmap` in [debug_view.hpp](../../src/render/debug_view.hpp).
- **Exit check:** Sponza renders crisp ray-traced direct shadows and GGX specular highlights from punctual/directional lights across all RTXDI modes; toggling `Direct = Off` costs 0.00 ms; 0 validation errors.

### M3.3 — Halton Jitter, Denoiser Toggle (`DLSS-RR` | `NRD` | `Off`) & Accumulation
- **Files:** `ThirdParty/CMakeLists.txt` (wire `ThirdParty/_deps/src/dlss` and `ThirdParty/_deps/src/nrd`), `src/scene/vk_camera.{hpp,cpp}`, `src/post/vk_dlss_rr.{hpp,cpp}` (new), `src/post/vk_nrd.{hpp,cpp}` (new), `shaders/passes/nrd_remodulate.slang` (new), `shaders/passes/rtxdi_confidence.slang` (new), `shaders/passes/accumulate.slang` (new), `shaders/postprocessing/dlss.slang`
- **Work:**
  1. **Render vs Display resolution split:**
     - Under `DLSS-RR`, query optimal render resolution from NGX `DLSSD` for the active quality mode (default `Quality`: ≈1707×960 for 2560×1440 display); apply Halton(2, 3) sub-pixel jitter (`phaseCount = 8 * (display / render)^2`) to raster projection only and `lodBias = log2(renderWidth / displayWidth)` in `vis_resolve.slang`. Culling, Hi-Z, and motion vectors always use **unjittered** matrices (`vulkan-dev §2.4`).
     - Under `NRD` or `Off` (`No AA` / `Accumulation`), run at native display resolution (zero upscaling jitter unless DLSS-SR is added later).
  2. **NGX `DLSSD` integration (`src/post/vk_dlss_rr.{hpp,cpp}` — default):**
     - Direct NGX Vulkan SDK (not Streamline), mirroring `reference/vk_denoise_dlssrr/`.
     - Feed exact §9.2 guides: combined modulated `noisyColor`, hardware reverse-Z `depth` (`InUseHWDepth`), `diffuseAlbedo`, `specAlbedo`, `normalRoughness`, unjittered `motion`, `jitterOffset`, `reset` flag (on camera cut / resize / toggle switch), optional `specHitDistance` (M4).
     - **Descriptor-heap isolation (R3):** Evaluate NGX in its **own dedicated command buffer** (empty legacy descriptor set before `NGX_VULKAN_EVALUATE_DLSSD_EXT`), then rebind engine resource + sampler heaps immediately afterward.
  3. **NVIDIA NRD integration (`src/post/vk_nrd.{hpp,cpp}` — runtime toggle, lazy pool allocation):**
     - Wire vendored `ThirdParty/_deps/src/nrd/` supporting **`NRD ReBLUR`** and **`NRD ReLAX`** (selectable in ImGui; NRD's built-in `REFERENCE` optional for debugging).
     - **Exposure-normalized demodulation (lesson from `D:\Solis`):** Multiply demodulated `diffuse / diffuseFactor` and `specular / specularFactor` by `exposure` *before* `REBLUR`/`RELAX_FrontEnd_PackRadianceAndHitDist`, and divide by `exposure` in `nrd_remodulate.slang` before remodulating (`(diffuse / exposure) * diffuseFactor + (specular / exposure) * specularFactor + emissive`). Keeps NRD's anti-firefly and luminance-variance thresholds in perceptual exposure space and prevents bright-light darkening / accumulation bias.
     - Pack NRD guide inputs from existing §9.2 guides (`viewZ`, `normalRoughness`, `motion`).
     - **RTXDI Gradient Confidence** toggle (`rtxdi_confidence.slang`: 1/3-res temporal luminance gradients discarding visibility-reused pixels → `IN_DIFF_CONFIDENCE` / `IN_SPEC_CONFIDENCE` for ReLAX; drops stale history immediately on shadow/light movement).
     - Under NRD, default ReSTIR DI to `Pairwise` bias correction, `visibilityShortcut = false`, `reuseFinalVisibility = false`, `materialSimilarity = true`, `discountNaive = true` so stale shadowed reservoirs never leak into NRD accumulation.
     - Allocate NRD transient/permanent texture pools lazily when `Denoiser == NRD`, retire cleanly when switched off (**0.00 ms** when inactive).
  4. **`Denoiser = Off` modes (0.00 ms denoiser cost):**
     - `Off — No AA`: direct noisy HDR passthrough to post-processing (essential for inspecting raw RTXDI/PT variance).
     - `Off — Accumulation` (`accumulate.slang`): progressive running-average HDR accumulation on static camera, resets automatically on camera move or any lighting toggle change (serves as **ground-truth reference** for M4 and M8).
  5. Unlock `DebugView::DlssInput`, `DlssMotionVectors`, `DlssDiffuseAlbedo`, `DlssSpecularAlbedo`, `DlssNormalsRoughness` in [debug_view.hpp](../../src/render/debug_view.hpp) and OR `DebugViewFeature::Dlss` into `Renderer::availableDebugFeatures()` when active.
- **Exit check:** Runtime switching `DLSS-RR` ↔ `NRD ReBLUR` ↔ `NRD ReLAX` ↔ `Off (No AA)` ↔ `Off (Accumulation)` works cleanly at frame boundaries with 0 validation errors; both DLSS-RR and NRD match Accumulation ground truth with no albedo/remodulation energy mismatch.

### M3.4 — Compute Auto Exposure & Tonemap → Swapchain
- **Files:** `src/post/vk_post.{hpp,cpp}` (new), `shaders/passes/auto_exposure.slang` (new), `shaders/passes/composite.slang`
- **Work:**
  1. **`auto_exposure.slang`:** 256-bin log2 luminance histogram (groupshared atomic bin accumulation → 1 atomic per bin per workgroup) + temporal eye-adaptation compute pass writing `GpuExposure` (`exposure`, `avgLuminance`) into `DeviceOnly` buffer (referenced via `GpuFrameRoot::exposureBuffer`), with manual EV override toggle in ImGui.
  2. **`composite.slang`** (display-resolution compute or fullscreen shader object):
     - Applies exposure, single tonemap operator (selectable **AgX** or **ACES** in ImGui), outputs linear-to-sRGB to the swapchain (leveraging hardware sRGB swapchain format `eB8G8R8A8Srgb`), or routes active debug view visualization (e.g., `HiZPyramid`, `Material`, `Rt*`, `Dlss*`) cleanly with `debugApplyChannel` / `debugScale` / `debugMotionVectorColor`.
     - ImGui renders directly over the swapchain image in a tiny `loadOp = eLoad` dynamic rendering pass at the end of the frame (replacing the old MSAA color resolve).
- **Exit check:** End-to-end HDR → DLSS-RR → auto exposure → AgX/ACES → swapchain + ImGui runs cleanly on Sponza with 0 validation errors.

---

## 3. Synchronization & Tracy Plan

| Pass | Queue | `sync2` / Timeline Edge | Tracy GPU Zone |
|---|---|---|---|
| `light_world` | Async Compute | runs alongside `ptlas_update` before `rtTimelineSemaphore` signal | `GPU_LightWorld` |
| `rtxdi_direct` | Graphics | waits on `rtTimelineSemaphore` + `vis_resolve` (`COMPUTE_WRITE → COMPUTE_READ`) | `GPU_RtxdiDirect` |
| `dlss_rr` OR `nrd` + `remodulate` | Graphics | `COMPUTE_WRITE` (guides + noisy/demod inputs) → DLSS-RR (isolated cmdbuf) or NRD compute passes → `COMPUTE_READ` (display HDR) | `GPU_DlssRR` / `GPU_NrdDenoise`, `GPU_NrdRemodulate` |
| `auto_exposure` + `composite` | Graphics | `COMPUTE_WRITE` → `COLOR_ATTACHMENT_WRITE` (ImGui) → `PRESENT_SRC_KHR` | `GPU_AutoExposure`, `GPU_Composite` |

---

## 4. Known External Workarounds (Verified)

- **NGX driver-heap switch (`VK_EXT_descriptor_heap` + `VK_NVX_image_view_handle`):** NGX indexes the driver descriptor heap; while engine heaps are bound it corrupts engine image slots, a new command buffer does not reset this, and binding an empty descriptor set with a null layout crashes `nvoglv64.dll`. Bind an empty legacy descriptor set with a **real 1-set `vk::PipelineLayout`** right before `NGX_VULKAN_EVALUATE_DLSSD_EXT`, isolate the evaluation in its own primary command buffer (`recordIsolated`), and rebind both engine heaps immediately afterward.
- **NGX internal validation messages (unfixable in engine):** Expect 2× `SYNC-HAZARD-WRITE-AFTER-WRITE` on the first evaluation after feature creation (NGX clears internal `nv.ngx.dlssd.resource` without barrier), 3× `BestPractices-SpirvDeprecated_WorkgroupSize`, and `NoPriority` / `small-dedicated-allocation` warnings from NGX internals (Vulkan lacks D3D11/12 allocation callbacks). Note: NGX MSVC static lib `--wrap=malloc` workaround is already in place in [mi_new_delete.cpp](../../src/util/mi_new_delete.cpp) (`-fno-lto`).
- **DLSS-RR jitter requirement:** Halton jitter must stay enabled for DLSS-RR (disabling it degrades static temporal stability ~25×).
- **RTXDI 3.2 (`b67f61c`) + BDA / Slang `2026.22.1` quirks (verified in vendored headers):**
  - *OOB zero assumption:* RTXDI reads off-screen reservoirs and light `0` even with 0 lights; add explicit bounds checks in BDA reservoir and `RAB_LoadLightInfo` accessors to prevent device loss.
  - *Missing geometric normal in `RAB_TraceRayForLocalLight`:* `InitialSampling.hlsli:527` passes raw `RAB_GetSurfaceWorldPos(surface)`; stash the offset origin inside the bridge during `RAB_SurfaceImportanceSampleBrdf`.
  - *Temporal bias modes:* `ReSTIRDI_TemporalBiasCorrectionMode` (`ReSTIRDIParameters.h:27-32`) supports `Off`, `Basic`, and `Raytraced` only (`Pairwise` is spatial-only).
  - *Slang module warning scoping:* Pass `-warnings-disable 30081` on RTXDI bridge compile units (RTXDI's `uint`→`bool` conversions).

---

## 5. Verification & Exit Criteria

- **Validation:** 0 errors, 0 warnings across all `Direct` toggles, `DLSS-RR` ↔ `NRD (ReBLUR/ReLAX)` ↔ `No AA` ↔ `Accumulation` switches, resize, and camera cuts (including descriptor-heap rebind integrity after NGX).
- **Ground truth:** Streaming RIS + DLSS-RR and ReSTIR DI + NRD ReBLUR/ReLAX both visually match static-camera Accumulation reference (no energy bias, no clipped specular, no dark/bright albedo or remodulation mismatch).
- **Perf baseline:** Measure release GPU timings (validation OFF) for `light_world`, `rtxdi_direct` (Streaming RIS vs ReSTIR DI Temporal/Spatial), `dlss_rr` vs `nrd` (`ReBLUR` / `ReLAX`), `auto_exposure`, `composite` at 2560×1440 on RTX 5070.
