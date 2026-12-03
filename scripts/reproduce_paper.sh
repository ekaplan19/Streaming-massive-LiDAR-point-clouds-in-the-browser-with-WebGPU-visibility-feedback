#!/usr/bin/env bash
# Rebuilds Tables 1-9, Figs. 2-7 and the statistics of the paper from the per-run results in results/raw/runs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
"$PY" analysis/aggregate.py > /dev/null
"$PY" paper/build_stats.py > /dev/null
"$PY" paper/paper_tables.py > /dev/null
"$PY" paper/make_figures.py > /dev/null
"$PY" scripts/check_outputs.py
