# Experiments

All streaming runs and the render benchmark were recorded on 13–14 October 2026 (UTC) on one laptop. Batches ran one
after another; image metrics were computed on the same machine while later batches were running.

## Client versions

Each batch was served from a frozen copy of the client in `build/<version>/`. The version is stored in every `run.json`
and in the `snapshot` column of `results/tables/all_runs.csv`.

| Version | Changes |
|---|---|
| v1 | WebGPU client, scheduler, baselines B1–B6 and the proposed policy |
| v2 | WebGL2 back end; optional latency compensation (`predictMs`) and void weighting (`wh`), both off by default |
| v3 | as v2, plus the task profile of the calibration tile in `profiles.json` |
| v4 | WebGPU compute rasterizer (render benchmark only; all streaming runs use the sprite renderer) |

Traversal, loader and baseline priorities are the same in v1 and v3, and the baselines do not run the visibility pass.

## Batches

| Batch | Matrix | Client | Runs | Content | Used in the paper |
|---|---|---|---|---|---|
| `main` | `main.json`, `main_sf.json` | v1 | 105 | 7 policies × 3 datasets × 5 paths, 10 Mbps / 40 ms, repetition 0; records the oracle frames | B1–B6: repetition 0 of the 10 Mbps results (Tables 4, 6–8, Figs. 3, 4, 7). `P_full` and B2 on AHN4 and Toronto-3D: Table 9. `P_full` on 3DEP: not used |
| `rep10` | `reps.json` | v3 | 435 | B1–B6 repetitions 1–4, calibrated proposed policy `P_cal` repetitions 0–4, 10 Mbps / 40 ms | Tables 3, 4, 6–8, Figs. 3, 4, 7 |
| `rep5` | `reps.json` | v3 | 525 | 7 policies × 3 datasets × 5 paths × 5 repetitions, 5 Mbps / 150 ms | Tables 3, 5–8, Figs. 5–7 |
| `ablation` | `ablation.json` | v1 | 70 | 7 variants × AHN4 and Toronto-3D × 5 paths, 10 Mbps, one repetition | Table 9 |
| `calib1`, `calib2` | `calib1.json`, `calib2.json` | v3 | 65 + 10 | Weight search on AHN4 37EN1_02, 5 Mbps / 150 ms; `calib1` records the oracle frames of this tile | Section 5.4, `results/calibration.json` |
| `novel` | `novel.json` | v2 | 30 | Latency compensation and void weighting against the v2 base, AHN4 and Toronto-3D, 10 Mbps | Section 5.4 |
| `igpu` | `igpu.json` | v3 | 60 | B1, B2, B3 and `P_cal` on the Intel UHD GPU, 3 datasets × 5 paths, 10 Mbps | Table 3, Section 5 |
| `low` | `low.json` | v1 | 30 | B1, B3 and `P_full` at 5 Mbps, one repetition | Superseded by `rep5` |
| `external` | – | – | 20 | CesiumJS 1.144 on the same tilesets and paths | Not used |
| render benchmark | `render_bench.mjs v4 … dgpu/igpu` | v4 | – | Sprite, compute and WebGL2 renderers, SSE threshold 16 to 1, with and without visibility pass; on the iGPU only partly recorded | Tables 2, 3, Fig. 2 |
| first render benchmark | `render_bench.mjs v2` | v2 | – | Sprite and WebGL2 only | Superseded |

The main matrix has 1,050 runs (`main` B1–B6, `rep10`, `rep5`); with the other batches there are 1,350.

## Protocol

- Viewport 1280 × 720, vertical field of view 60°, point size 2 px, SSE threshold 8, GPU memory budget 512 MB,
  16 concurrent requests, 3 decode workers.
- Five camera paths per dataset, 60 s each (`flyover`, `orbit`, `zoom`, `pan`, `abrupt`), each with a synthetic gaze
  trace (`harness/make_paths.py`).
- Network shaped with CDP `Network.emulateNetworkConditions`; browser cache disabled. The tileset description is loaded
  before playback.
- A frame is captured every 0.5 s of path time. 33 of the 60 iGPU runs captured fewer frames (108–120 instead of 121).
- Oracle: same client, renderer, point size and SSE threshold, 3,200 MB budget, unthrottled network; each pose is drawn
  only after all requested tiles are loaded.
- `cdp_bytes.json` is missing for the 70 `main` runs on AHN4 and Toronto-3D, which were recorded before it was added.

## Metrics and statistics

- `metrics/compute.py`: LPIPS (AlexNet) on frames downscaled to 640 × 360; attention-weighted LPIPS with a Gaussian
  (σ = 5°) around the gaze point; LPIPS–time integral over the captured frames (0.5 s step); time and bytes to
  LPIPS ≤ 0.1; time to first frame; coverage; SSIM; PSNR; frame rate; scheduler CPU and visibility-pass GPU time.
- `paper/build_stats.py`: pairs matched by dataset, path and repetition; Wilcoxon signed-rank test with Holm correction
  over the six baselines and matched-pairs rank-biserial r; two-sided sign test for time and bytes to LPIPS ≤ 0.1, with
  runs that never reach it counted as later.
- `paper/paper_tables.py`: censoring-aware medians (runs that never reach LPIPS ≤ 0.1 count as +∞) and Wilson 95 %
  intervals of the success rates.

## Deviations from the experiment design

- Weights were calibrated by a coordinate search (each weight over {0, 0.5, 1, 2, 4}, then the best combination against
  all ones) instead of the full grid; all ones was kept.
- The calibration tile 37EN1_02 adjoins the test tile 37EN1_01; the two GeoTiles sub-tiles share a 40 m buffer strip.
- 3DEP has no building class, so the semantic term is weak on this dataset. AHN4 vegetation is unclassified (class 1).
- In the general task profile the semantic term is constant, so it is tested only with the structure profile (Table 9).
- Ablation, extensions and the iGPU batch have one repetition. One device; no mobile device and no user study.
