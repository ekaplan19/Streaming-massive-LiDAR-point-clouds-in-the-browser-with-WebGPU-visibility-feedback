# Streaming massive LiDAR point clouds in the browser with WebGPU visibility feedback

Code, experiment configuration and per-run results of the article

> E. Kaplan, E. M. Karipçin and R. A. Kuçak. *Streaming massive LiDAR point clouds in the browser with WebGPU visibility feedback.*
> Engineering Science and Technology, an International Journal (submitted, 2026).

The repository contains the streaming client, the data pipeline, the measurement harness, the results of all 1,350
streaming runs and of the render benchmark, and the scripts that produce every table and figure of the paper.

## Reproducing the tables and figures

Requires Python 3.12.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-analysis.txt      # Linux/macOS: .venv/bin/python
PYTHON=.venv/Scripts/python bash scripts/reproduce_paper.sh
```

The script recomputes all statistics from `results/raw/runs/` and compares the result with the published files. It ends
with `All outputs identical to the published results.`

| Paper | Output |
|---|---|
| Tables 1–9 | `paper/build/tables/table1.csv` … `table9.csv` |
| Numbers in Sections 4 and 5.4 (run counts, client build check, repeatability) | `paper/build/tables/text_numbers.json` |
| Other statistics quoted in the text | `paper/build/stats.json` |
| Fig. 2 | `paper/build/fig_render_col.png` |
| Figs. 3 and 5 | `paper/build/fig_lpips_10.png`, `fig_lpips_5.png` |
| Figs. 4 and 6 | `paper/build/fig_reach_10.png`, `fig_reach_5.png` |
| Fig. 7 | `paper/build/fig_auc_box.png` |

The figures use Arial; with another font only the labels differ.

## Re-running the measurements

Measured on a Windows 11 laptop (Intel Core i5-10200H, 16 GB RAM, NVIDIA GeForce GTX 1650 4 GB with driver
32.0.15.8157, Intel UHD Graphics with driver 27.20.100.9365) with Google Chrome 155.0.8059.40, Node.js 24.18.1 and
Python 3.12.10. WebGPU was used with Chrome's default settings.

1. **Software**
   ```bash
   python -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
   (cd harness && npm ci) && (cd pipeline && npm ci)
   FORCE_DGPU=1 node harness/webgpu-check.mjs      # writes results/webgpu-check.dgpu.json; adapter vendor must be nvidia
   ```
   Set `CHROME_PATH` if Chrome is not installed in `C:/Program Files/Google/Chrome/Application/`. On laptops with two
   GPUs Chrome gives WebGPU the integrated GPU by default; the harness therefore starts Chrome with
   `--force_high_performance_gpu` (except for the `igpu` batch). Further switches: `--disable-background-timer-throttling`,
   `--disable-renderer-backgrounding`, `--disable-backgrounding-occluded-windows`, and for the render benchmark
   `--disable-gpu-vsync --disable-frame-rate-limit`. The first LPIPS computation downloads the AlexNet weights.

2. **Data**
   ```bash
   python scripts/fetch_datasets.py        # AHN4 tiles and the USGS 3DEP cut; prints the steps for Toronto-3D
   bash scripts/prepare_datasets.sh        # 3D Tiles 1.1 with per-tile metadata in data/3dtiles/<dataset>/
   ```
   `prepare_datasets.sh` needs gotiler 3.0.0 (`gotiler-windows-amd64-v3.0.0.zip` from
   https://github.com/mfbonfigli/gotiler/releases, unzipped to `tools/gotiler/`; SHA-256 in `data_checksums/TOOLS_SHA256SUMS`).

3. **Runs.** `results/raw/runs/` holds the published runs, and `harness/run.mjs` skips every run that already has a
   `run.json`. To re-measure a run, delete its directory first.
   ```bash
   node harness/run.mjs harness/matrices/main.json --only NONE      # oracle frames for AHN4 Delft and Toronto-3D
   node harness/run.mjs harness/matrices/main_sf.json --only NONE   # oracle frames for 3DEP San Francisco
   node harness/run.mjs harness/matrices/reps.json --only rep10_ahn4_delft_orbit_P_cal_net10_r0
   python metrics/compute.py --filter rep10_ahn4_delft_orbit_P_cal_net10_r0
   ```
   `bash scripts/run_experiments.sh` runs all batches in the original order (about 30 hours) and needs an empty
   `results/raw/runs/`. Each matrix names the frozen client in `build/v1` … `build/v4` that served it.

Absolute timings depend on GPU, driver and browser version. The statistics compare policies within the same dataset,
path and repetition.

## Data

The source point clouds are downloaded by `scripts/fetch_datasets.py` and checked against `data_checksums/SHA256SUMS`
(AHN4, Toronto-3D archive) or by point count (USGS 3DEP cut, Toronto-3D LAZ).

| Dataset | Role | Source | Licence |
|---|---|---|---|
| AHN4 GeoTiles 37EN1_01, Delft | test | https://geotiles.citg.tudelft.nl | CC BY 4.0 (GeoTiles); AHN4 public domain (CC0 1.0) |
| AHN4 GeoTiles 37EN1_02, Delft | weight calibration | same | same |
| USGS 3DEP CA_SanFrancisco_1_B23, 500 × 500 m | test | https://registry.opendata.aws/usgs-lidar/ | US public domain |
| Toronto-3D L001–L004 | test | https://github.com/WeikaiTan/Toronto-3D | CC BY-NC 4.0 |

## Contents

| Path | Content |
|---|---|
| `client/` | Streaming client: traversal, scheduler and priority policies, WebGPU sprite and compute renderers, visibility pass, WebGL2 back end |
| `build/v1` … `build/v4` | Frozen copies of the client used in the runs |
| `shared/` | GLB point decoder used by the client and the pipeline |
| `pipeline/` | Tiling (`convert.py`), per-tile metadata (`tile_metadata.mjs`), USGS cut (`fetch_ept.py`), Toronto-3D conversion (`ply_to_laz.py`), dataset list (`datasets.json`) |
| `harness/` | Run harness (`run.mjs`), render benchmark (`render_bench.mjs`), camera paths and gaze traces (`paths/`), run matrices (`matrices/`), calibration (`calibrate.py`) |
| `metrics/compute.py` | Per-frame LPIPS, attention-weighted LPIPS, SSIM, PSNR, coverage |
| `analysis/` | Per-run table (`aggregate.py`) and renderer image comparison (`render_quality.py`) |
| `paper/` | Statistics, tables and figures of the paper |
| `results/raw/runs/<run>/` | `run.json` (configuration, browser, GPU adapter), `metrics.json`, `frames_metrics.csv`, `frames.jsonl`, `cdp_bytes.json` |
| `results/raw/render_bench*.json` | Render benchmark measurements |
| `results/tables/all_runs.csv` | One row per run |
| `docs/EXPERIMENTS.md` | Experiment batches, protocol and deviations from the design |

## Licence

Code: MIT ([LICENSE](LICENSE)). Results and documentation: CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)).
`client/vendor/meshopt_decoder.module.js` is part of meshoptimizer 0.22 (MIT, `client/vendor/meshoptimizer.LICENSE.md`).

## Citation

See [CITATION.cff](CITATION.cff). Please also cite the datasets: AHN4 and GeoTiles, Toronto-3D (Tan et al., CVPRW 2020)
and USGS 3DEP.
