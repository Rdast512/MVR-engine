# M8.5 · Stable engine settings (boiling, light pops, light leaks)

**Date:** 2026-11-27 → 2026-11-28 · **Status:** in progress; rounds 1 and 2 done, finalists `tuned` and `tuned_64` done, `tuned_e` running since 2026-11-28 15:37; `targetris_32` left to the user's hand testing (§3.1) · **Milestone:** M8.5 P5 ([README.md](./README.md) §4.1 item 2)
**Goal (user, 2026-11-27):** "pick up new engine settings for max stability: boiling, light pops, light leaks minimized (nvidia settings stay as a separate button). and run tests in 30 fps."
**Tree:** `14c19a183` plus uncommitted docs/tools (this file, `tests/lab/m85_stable_round2.lab`, `tools/{check_suite.ps1,run_lab.ps1,lab_table.py}`, [code_cleanup_audit.md](../features/planned/code_cleanup_audit.md), C-M85-10)

Metrics (lab `kinds`):
- Boiling = `Lit` temporal `std`, `flicker` and `lag1` (`stability`).
- Light pops = `rises` and `riseSize` (`stability`).
- Light leaks = DI `darkLeak` and `bias` / `dimBias` against RTXDI's reference (`diBias`), and GI `8b.darkLeak` and `8b.bias` against the 8-bounce truth (`giBias`).

Targets come from I16 ([i16_denoiser_friendly_noise.md](../fixesM1-6/i16_denoiser_friendly_noise.md)):

| Scene | `Lit` std | flicker |
|---|---|---|
| Café | ≤ 2 % | ≤ 5 % |
| Sponza, Bistro street | ≤ 1 % | ≤ 2 % |

DI must also stay within ±1 % of the reference.

**The clock:** every check and lab run is at **30 fps** (`ENGINE_CHECK_FPS=30`, new in `src/checks/check_clock.hpp`). It changes only exposure adaptation and DLSS-RR's `InFrameTimeDeltaInMsec`. ReSTIR, NRC and SHaRC are per-frame and do not see it.

---

## 1. Full suite at 30 fps (done 2026-11-27)

`tools/check_suite.ps1` on `build/windows-clang-release-checks` ran 23 runs, all exit 0. Logs are in `logs/suite_2026-11-27/`.

| Check | Result |
|---|---|
| Cull on vs off | 16/16 bit-identical |
| Motion vectors | 13/13 |
| RT vs vis buffer | 454/454, 318/318, 8890/8890 |
| Guide capture | normals 2/2, ReSTIR DI convergence 3/3, glass 2/2 |
| DLSS-RR check | 11 steps, 0 failed (static std 0.335 %, flicker 0.024 %) |
| ReSTIR GI convergence | 14/14 seed 0, 14/14 seed 1 |
| Stability | Sponza 28/28, café 44/44, glass 16/16 |
| Light change | Sponza 32/32, café 32/32 |
| Screen edge | Sponza 80/80, café 80/80, glass 40/40 |
| Validation (core + sync + BP + BP NVIDIA): shipped, targetRis, targetTemporal, rtxpt, rtxdi, rtxgi, Bistro targetRis | 0 engine messages. Known third-party only: 2 × NGX `SYNC-HAZARD-WRITE-AFTER-WRITE` on `nv.ngx.dlssd.resource`, 3 × NGX `SpirvDeprecated_WorkgroupSize`, NRC leaks at device destroy (51 objects with NRC, 22 without; C-G3-3) |
| GPU-AV: targetRis, rtxdi | 0 messages besides the same leaks |

---

## 2. Round 1 screen (done): `tests/lab/m85_stable_screen.lab`

- **Setup:** base `di=shipped gi=shipped frame=shipped` on 3 seeds; every set on seed 0. Cases: `cafe.tables cafe.dining sponza.gallery sponza.courtyard bistro.street`, `Lit`. Kinds: stability, diBias, giBias.
- **Run:** 233 rows, 0 failed, 49.4 min, in `build/cafe-release`.
- **Results:** `build/cafe-release/logs/lab/m85_stable_screen.{csv,engine.log}`.
- **Seed noise on the base:** café std ±3 %, flicker ±10 %, rises ±25 %, riseSize ±5 %.

`Lit` stability (mean of seeds where n > 1). `T` = `di=tuned` (`RtxdiContext::tunedSettings`, I16).

| Config | café tables std / flicker / rises / riseSize | café dining std / flicker / rises / riseSize | gallery std / flicker | courtyard std / flicker | street std / flicker |
|---|---|---|---|---|---|
| **shipped** (NVIDIA Medium DI) | 4.35 / 23.5 / 1.06 / 66.3 | 5.71 / 27.3 / 1.72 / 136.1 | 3.78 / 5.88 | 1.33 / 5.71 | 0.55 / 2.34 |
| **T** | **2.89 / 12.3 / 0.53 / 15.4** | **3.12 / 13.1 / 0.52 / 37.2** | 3.75 / 5.51 | 0.75 / 6.81 | 0.28 / 1.88 |
| T `di.history=8` | 3.17 / 14.3 / 0.30 / 23.3 | 3.33 / 14.5 / 0.64 / 42.5 | 3.75 / 5.28 | 0.78 / 7.34 | 0.28 / 1.61 |
| T `di.spatialSamples=1` | 2.89 / 12.2 / 0.38 / 17.3 | 3.07 / 12.8 / 0.49 / 32.7 | 3.65 / 5.22 | 0.74 / 6.78 | 0.29 / 1.89 |
| T `gi.pathLocalLightSamples=8` | 3.19 / 16.0 / **2.04** / 16.8 | 3.08 / 12.9 / 0.53 / 31.4 | 3.81 / 5.42 | 0.74 / 7.12 | 0.29 / 2.04 |
| T `frame.radianceCache=sharc` | 3.34 / 14.1 / 0.42 / 21.0 | 3.72 / 16.5 / 0.68 / 28.7 | 3.90 / 6.73 | 0.74 / 6.45 | 0.27 / 2.09 |
| T `frame.dlssPreset=d` | 2.91 / 11.6 / 0.33 / 17.9 | 3.08 / 12.8 / 0.53 / 32.4 | 3.74 / 5.33 | 0.75 / 7.10 | 0.30 / 2.06 |
| T `frame.dlssPreset=e` | 2.90 / 13.0 / 0.31 / 21.1 | 3.05 / 12.8 / 0.42 / 28.8 | 3.92 / 6.02 | 0.75 / 6.88 | 0.28 / 1.85 |
| T `gi=tuned frame.indirectBounce=restirGi` | 2.76 / 12.1 / 0.64 / 18.7 | 3.15 / 12.6 / 0.54 / 34.7 | 3.89 / 5.83 | 0.74 / 6.47 | 0.26 / 1.87 |
| NVIDIA DI + permutation, no boiling filter, history 4 | 4.16 / 22.7 / 0.69 / 101.9 | 5.09 / 24.2 / 1.28 / 111.5 | 3.72 / 5.49 | 1.14 / 6.04 | 0.47 / 1.87 |
| `pipeline=targetRis` | 3.13 / 13.3 / 0.52 / **13.5** | 3.43 / 14.9 / 0.63 / **20.4** | 3.77 / 5.25 | 0.75 / 6.91 | 0.29 / 1.96 |
| `pipeline=targetTemporal` | 4.37 / 21.3 / 0.55 / 33.0 | 4.95 / 25.1 / 0.78 / 77.5 | 3.72 / 5.15 | 0.75 / 6.94 | 0.29 / 1.99 |
| `pipeline=rtxpt` | 3.96 / 18.1 / 0.79 / 19.7 | 4.39 / 21.8 / 0.63 / 35.7 | 3.93 / 6.59 | 0.73 / 6.58 | 0.27 / 1.98 |
| `pipeline=rtxdi` (ReSTIR GI) | 5.23 / 33.1 / 1.06 / 111.3 | 7.65 / 38.6 / 2.42 / 207.1 | 7.53 / 45.7 | 1.57 / 14.4 | 0.54 / 4.67 |

Leaks and bias:

| Config | DI bias (tables / dining / gallery / courtyard / street, %) | DI darkLeak | DI dimBias tables / dining | 8b GI bias tables / dining / gallery / courtyard | 8b darkLeak |
|---|---|---|---|---|---|
| shipped | −1.9 / −8.5 / −19.9 / −24.1 / −2.7 | **0.10 / 0.06 / 0.04** (gallery / courtyard / street) | −13.6 / −11.8 | −2.0 / −1.7 / −1.1 / −0.8 | 0 |
| T and every T variant | within ±0.13 | 0 | −0.8 … +0.35 | −5.2 … +0.4 (single seed) | 0 |
| targetRis | −0.02 / +0.38 / 0 / 0 / 0 | 0 | +0.06 / −0.33 | −2.1 / −2.8 / −0.4 / −1.3 | 0 |
| targetTemporal | −0.4 / −2.6 / 0 / 0 / 0 | 0 | **−8.8 / −12.2** | −3.4 / −1.6 / −2.7 / −1.2 | 0 |
| rtxpt | ≈ 0 | 0 | +0.7 / −0.2 | −4.3 / −6.6 / −1.8 / −4.9 | 0 |
| rtxdi | −2.6 / −11.3 / −26.7 / −32.1 / −3.8 | 0.13 / 0.08 / 0.05 | −17.3 / −16.6 | **−27.8 / −36.7 / −55.0 / −19.8** | 0 |

What round 1 shows:

1. NVIDIA Medium DI (shipped) is the least stable of the engine sets, and it is biased dark with dark leaks on Sponza and Bistro. It stays the NVIDIA button, unchanged.
2. **T is the best overall:** it halves café std and flicker against shipped, with 0 DI bias and no leaks. It still misses the I16 café targets (2.9 / 3.1 % std against ≤ 2 %; 12–13 % flicker against ≤ 5 %).
3. `pipeline=targetRis` (Streaming RIS) is close behind T, has the **smallest café pops** (riseSize 13.5 / 20.4), and is cheaper (no DI reservoirs).
4. Rejected:
   - `targetTemporal`: café dim areas 9–12 % too dark.
   - `rtxpt`, and SHaRC instead of NRC: more boiling, worse 8b bias.
   - `rtxdi` / ReSTIR GI: flicker 33–46 %, 8b bias −20 to −55 %.
   - `gi.pathLocalLightSamples=8`: café tables pops ×4.
5. History 8 and DLSS-RR presets D / E move rises and riseSize only within one-seed noise. Decide them on 5 seeds.

## 3. Round 2 screen (done 2026-11-28): `tests/lab/m85_stable_round2.lab`

- **Base:** `di=tuned gi=shipped frame=shipped` on 3 seeds.
- **Sets:** `di.localSamples=64`, `di.spatialSamples=3`, `di.spatialSamples=1 frame.dlssPreset=e`, `frame.dlssQuality=dlaa`, `pipeline=targetRis frame.dlssPreset=e`, `pipeline=targetRis di.localSamples=32`, `pipeline=targetRis di.spatialSamples=2 di.permutation=on`. The last set is probably a no-op: Streaming RIS has no reservoirs to reuse.
- **Progress:** stopped at 00:31 after 54 of 149 runs (the Sponza cases only; café and Bistro not run). The partial log is `build/cafe-release/logs/lab/m85_stable_round2.partial.engine.log`. There is no CSV: the lab writes it at the end.

| Config | gallery std / flicker / rises / riseSize | courtyard std / flicker | DI bias, darkLeak | 8b bias gallery / courtyard |
|---|---|---|---|---|
| T (3 seeds) | 3.87 / 5.94 / 0.30 / 10.3 | 0.75 / 6.80 | 0, 0 | −1.1 / −0.4 |
| + 64 candidates | 3.75 / 5.49 / 0.08 / 16.8 | 0.74 / 6.70 | 0, 0 | −5.6 / +0.6 |
| + 3 spatial | 3.72 / 5.31 / 0.18 / 12.7 | 0.75 / 6.88 | 0, 0 | −1.5 / −0.7 |
| + 1 spatial + preset E | 3.82 / 5.28 / 0.08 / 25.9 | 0.75 / 6.61 | 0, 0 | −3.1 / +0.3 |
| + DLAA | 3.62 / 6.01 / 0.67 / 10.2 | **1.02 / 10.17** | 0, 0 | −2.9 / — |
| targetRis + preset E | 3.70 / 5.30 / 0.10 / 13.3 | — | 0, 0 | −2.1 / — |
| targetRis + 32 candidates | 3.85 / 5.48 / 0.14 / 12.9 | — | 0, 0 | −1.6 / — |
| targetRis + spatial / permutation | 3.77 / 5.32 / 0.11 / 17.7 | — | 0, 0 | +2.4 / — |

Sponza does not separate the sets: everything is within one-seed noise except DLAA, which is **worse** in the sunlit courtyard (flicker 10.2 against 6.8 %). DLAA was dropped from the rerun.

**Rerun on the café and Bistro (2026-11-28, 23.1 min, 78 rows, `logs/lab/m85_stable_round2.{csv,engine.log}`):**

| Config | café tables std / flicker / rises / riseSize | café dining std / flicker / rises / riseSize | street std / flicker | DI bias tables / dining | 8b bias tables / dining |
|---|---|---|---|---|---|
| T (3 seeds) | 2.97 / 13.4 / 0.46 / 19.5 | 3.12 / 13.1 / 0.42 / 33.8 | 0.29 / 2.01 | −0.09 / −0.15 | −2.3 / −0.7 |
| **+ 64 candidates** | **2.76 / 11.6** / 0.30 / 17.8 | **2.94 / 12.1** / 0.38 / 29.2 | 0.29 / 2.10 | +0.02 / −0.09 | −2.3 / −1.2 |
| + 3 spatial | 2.91 / 12.1 / 0.26 / 26.1 | 3.01 / 12.6 / 0.46 / 27.3 | 0.31 / **3.67** | 0 / −0.06 | −0.8 / −2.1 |
| + 1 spatial + preset E | 2.91 / 12.3 / 0.25 / 22.0 | 3.12 / 12.9 / 0.45 / 36.6 | 0.27 / 2.20 | −0.13 / +0.08 | −2.5 / −1.5 |
| targetRis + preset E | 3.17 / 14.8 / 0.26 / 24.7 | 3.33 / 14.6 / 0.50 / 25.6 | 0.28 / 1.91 | −0.05 / −0.07 | −2.4 / −2.1 |
| **targetRis + 32 candidates** | 3.04 / 12.2 / 0.38 / **15.4** | 3.17 / 13.4 / 0.44 / **25.0** | 0.30 / 2.31 | +0.13 / −0.03 | −3.8 / −3.5 |
| targetRis + spatial / permutation | 3.17 / 13.7 / 0.29 / 15.2 | 3.44 / 15.0 / 0.60 / 21.7 | 0.29 / 2.15 | −0.02 / +0.37 | −5.1 / +1.6 |

DI darkLeak and 8b darkLeak are 0 everywhere. Round 2 shows:

- 64 candidates is the only lever that lowers café boiling past T: std −7 / −6 %, flicker −13 / −7 %, with fewer and smaller pops. It costs about twice T's initial sampling, which needs measuring.
- 3 spatial samples doubles street flicker.
- Preset E and one spatial sample stay within noise of T.
- Streaming RIS with 32 candidates keeps the smallest café pops. Its 8b bias (−3.8 / −3.5) is single-seed and needs the 5-seed run.
- `targetRis + spatial / permutation` is not a no-op: it differs from the other RIS rows, so Streaming RIS reads at least one of those switches. Worth checking which one before keeping the set.

**Finalists (§4 step 2), started 2026-11-28 11:17:** `m85_final_tuned`, `m85_final_tuned_64`, `m85_final_tuned_e`, `m85_final_targetris_32`. They were dropped from round 1's list:
- `tuned_sp1`: no stability gain;
- plain `targetRis` 16: 32 candidates beat it.

Plan rules learned on the first launch:
- a block with no `sets` line schedules 0 runs, even for its base, so each block carries a seed-0 `shipped` set as reference;
- `cafe.toggle` is still planned (T8, `scene.emissiveScale`), so light change runs on `sponza.gallery sponza.courtyard`.

### 3.1 Finalists (paused 2026-11-28 13:51)

| Plan | State | Logs (`build/cafe-release/logs/lab/`) |
|---|---|---|
| `m85_final_tuned` | done 11:59, 41.6 min | `.csv`, `.engine.log` |
| `m85_final_tuned_64` | done 12:45, 46.0 min | `.csv`, `.engine.log` |
| `m85_final_tuned_e` | rerun from 15:37 with the light-change fix; stopped by the user at 16:16 with 114 measurements and no CSV. Missing: café dining screen edge, 3 of 7 café dining GI runs | `.engine.log` (`MEASURED` lines) |
| `m85_final_targetris_32` | not run: the user tests it by hand (2026-11-28 16:15) | — |

Both finished plans exit 1. That is the lab's failure verdict, not a crash: every `lightChange` row fails with "capture missing, resized, or the case has no camera" on `sponza.gallery` / `sponza.courtyard`, for the base and for `shipped` alike.

**Cause and fix (2026-11-28 15:35).** A light-change run is a `move.` pair (sun azimuth +30°), then a `toggle.` pair (sun off → on). Sponza has no light besides the sun. With the sun off, `Lit` presents unlit albedo at the render extent (`Renderer::isLitPresented`), so the capture extent changed mid-phase and the run failed. The `ENGINE_LIGHT_CHANGE` runner avoids this by measuring `IndirectRadiance`. The lab now leaves out the toggle pair in `Lit` when the case has no light besides the sun (`EngineLab::hasLightsBesidesSun`) and logs it once per case. Smoke plan `m85_lightchange_smoke`: 2 runs, 0 failed.

The phase seeds do not depend on the toggle pair, so the `move.*` values above were measured exactly as a fixed run measures them, and they stand.

Base on 5 seeds, `Lit`. Cells: std % / flicker % / rises / riseSize.

| Finalist | café tables | café dining | Sponza gallery | Sponza courtyard | Bistro street |
|---|---|---|---|---|---|
| T | 2.94 / 12.8 / 0.53 / 18.0 | 3.13 / 13.1 / 0.50 / 30.0 | 3.84 / 5.8 / 0.17 / 19.1 | 0.75 / 6.7 / 0.11 / 11.9 | 0.29 / 2.2 / 0.02 / 6.7 |
| **T + 64 candidates** | **2.81 / 12.5 / 0.39 / 15.5** | **2.97 / 12.3** / 0.56 / 26.6 | 3.79 / 5.6 / 0.26 / 13.8 | 0.75 / 6.7 / 0.09 / 12.9 | 0.28 / 2.0 / 0.01 / 20.7 |
| T + preset E | 2.96 / 13.4 / 0.37 / 19.1 | 3.10 / 13.0 / 0.54 / 27.7 | 3.89 / 5.9 / 0.46 / 14.2 | 0.75 / 6.7 / 0.09 / 12.3 | 0.28 / 2.0 / 0.01 / 9.6 |

Leaks and bias. Cells: DI bias % / DI dimBias % / 8b GI bias %. DI and 8b darkLeak are 0 in every case for both finalists.

| Finalist | café tables | café dining | Sponza gallery | Sponza courtyard | Bistro street (DI only) |
|---|---|---|---|---|---|
| T | −0.10 / −0.62 / −2.65 | −0.10 / +0.35 / −1.01 | 0.00 / 0.00 / −2.91 | 0.00 / 0.00 / −0.69 | 0.00 / −0.01 |
| T + 64 | −0.06 / −0.42 / −1.67 | −0.09 / +0.66 / −1.25 | 0.00 / 0.00 / −2.97 | 0.00 / 0.00 / −0.73 | 0.00 / 0.00 |
| T + preset E | −0.14 / −0.91 / −3.08 | −0.06 / +0.38 / −1.95 (4 of 7 runs) | 0.00 / 0.00 / −3.61 | 0.00 / 0.00 / −0.02 | 0.00 / 0.00 |

The seed-0 `shipped` reference matched round 1 in both plans: DI bias −2.6 / −11.1 / −27.0 / −32.0 / −3.8 %, with darkLeak 0.13 / 0.08 / 0.05 on Sponza and Bistro.

Screen edge (`pan.band` / `dolly.band` / `dolly.disoccluded`, raw lab values, not yet interpreted):

| Finalist | café tables | café dining | Sponza gallery |
|---|---|---|---|
| T | 257 / 257 / 257 | 255.2 / 184.2 / 257 | 257 / 257 / 227.6 |
| T + 64 | 257 / 257 / 257 | 257 / 217.8 / 255.2 | 257 / 255.2 / 243.8 |
| shipped (seed 0) | 257 / 257 / 257 | 224 / 257 / 240 | 257 / 257 / 192 |

Sun move (`move.settle` frames / `move.err16` %): T 226 / −19.1 (gallery), 171 / −18.4 (courtyard); T + 64 306 / −18.5, 147 / −18.1; T + preset E 344 / −20.2, 150 / −18.7.

So far:
- All three finalists pass the gates: DI within ±1 %, no leaks.
- Preset E brings nothing: café flicker is worse at the tables (13.4 against 12.8), GI bias is more negative, and gallery pops and sun settle are slower.
- T + 64 boils least: café std −4 / −5 %, flicker −2 / −6 % against T.
- Pop counts are mixed: fewer at tables, more at dining.
- Neither reaches the I16 café targets (std ≤ 2 %, flicker ≤ 5 %).

---

## 4. Resume here

1. **Done:** round 2 (§3); the lab's light-change failure on Sponza is fixed (§3.1).
   **Next:** compare `tuned`, `tuned_64` and `tuned_e` (§3.1), and add the user's hand-test verdict on `targetris_32` (Streaming RIS + 32 candidates). The lab cannot resume mid-plan, so a stopped plan restarts from the beginning.

   ```powershell
   cmake --build build/cafe-release
   foreach ($plan in "m85_final_tuned_e", "m85_final_targetris_32") { tools/run_lab.ps1 -Plan $plan }   # 30 fps, layers off
   python -I tools/lab_table.py build/cafe-release/logs/lab/m85_final_<plan>.csv std,flicker,lag1,rises,riseSize
   python -I tools/lab_table.py build/cafe-release/logs/lab/m85_final_<plan>.csv bias,darkLeak,dimBias,8b.bias,8b.darkLeak
   ```

   Do not run other GPU work beside the lab: on 2026-11-28 a parallel build plus validation runs stretched `tuned_e` from ~42 to 64+ min. The results stay byte-repeatable; only the time grows.
2. **5-seed finalists** (2 of 4 done, §3.1). Lab rule: only the base runs on N seeds, so each finalist is the `base` of its own plan, with `seeds 5`. The same cases apply, with kinds `stability diBias giBias lightChange screenEdge` (light change uses `cafe.toggle`). Candidates:
   - T (I16 tuned);
   - T + `frame.dlssPreset=e` (fewest café rises in round 1);
   - T + `di.spatialSamples=1` (same stability, cheaper);
   - `pipeline=targetRis` (smallest pops, cheapest);
   - any round-2 café winner.

   Decide with two rules:
   - The **gates**: DI bias within ±1 %, darkLeak 0, and 8b GI bias within the GI check limits.
   - **Ranking**: café std / flicker, then rises × riseSize, then GPU ms (`tools/bench_m85.ps1`, layers off).
3. **Implement the winner:**
   - As the Engine stability set: either update `RtxdiContext::tunedSettings` plus the Engine Target preset, or add a new `PipelinePreset` with UI combo, label and `pipelinePresetConfig` entries.
   - Keep `shipped` and the NVIDIA DI presets (`RtxdiAnalog`, the NVIDIA Fast…Reference combo entries) unchanged as separate buttons.
   - Changing the startup default (`kDefault*` in `pipeline_modes.hpp`) needs the user's sign-off (README §4.1 item 2).
4. **Re-run the gates** for the change: the full suite (`tools/check_suite.ps1`), the GI check on 2 seeds, café stability, light change and screen edge, and validation plus GPU-AV on the new preset.
5. **Record** the 5-seed tables here and in [m8_5_perf_and_nvidia_benchmark.md](./m8_5_perf_and_nvidia_benchmark.md) §7. Update C-I12-1 and C-M85-6 in [considerations.md](../considerations.md).

Levers not yet tried, if the finalists still miss the I16 café targets:
- `di.boostSamples` / `di.boostHistory` (disocclusion);
- `frame.historyConfidence`;
- `frame.preDenoiserClamp`;
- `di.radius`;
- `sharc` / NRC training rate with T.
