#!/usr/bin/env bash
# Re-runs the measurement campaign in the original order. Needs data/3dtiles/<dataset>/, Chrome (CHROME_PATH)
# and a WebGPU dGPU; the igpu batch needs a hybrid-graphics laptop. About 30 hours.
# run.mjs skips every run that already has results/raw/runs/<id>/run.json, so start from an empty results/raw/runs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
mkdir -p results/logs
run() { node harness/run.mjs "harness/matrices/$1.json" >> "results/logs/batch_$1.log" 2>&1; }

# Clients v1/v2, one repetition (main also records the oracle frames)
run main; run ablation; run main_sf
node harness/render_bench.mjs v2 > results/logs/render_bench.log 2>&1
run novel; run low
# Client v3: weight calibration on AHN4 37EN1_02, then five repetitions at 10 and 5 Mbps
run calib1; "$PY" metrics/compute.py --filter calib1_
run calib2; "$PY" metrics/compute.py --filter calib2_
run reps
# Client v4: render benchmark on both GPUs, then the iGPU streaming batch
node harness/render_bench.mjs v4 webgpu,webgpu-compute,webgl2 dgpu render_bench_v4_dgpu > results/logs/render_bench_v4_dgpu.log 2>&1
node harness/render_bench.mjs v4 webgpu,webgpu-compute,webgl2 igpu render_bench_v4_igpu > results/logs/render_bench_v4_igpu.log 2>&1
run igpu

"$PY" metrics/compute.py --threads 6
"$PY" analysis/render_quality.py render_bench_v4_dgpu
bash scripts/reproduce_paper.sh
