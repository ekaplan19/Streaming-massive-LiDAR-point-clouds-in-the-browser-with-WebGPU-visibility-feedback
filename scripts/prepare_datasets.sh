#!/usr/bin/env bash
# Raw LiDAR -> 3D Tiles 1.1 with per-tile metadata, as used in the runs.
# Needs tools/gotiler/gotiler.exe (gotiler 3.0.0) and Node packages in pipeline/ (npm ci).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
"$PY" scripts/fetch_datasets.py
for ds in ahn4_delft ahn4_calib usgs3dep_sf toronto3d; do
  if ! ls data/raw/"$ds"/*.[lL][aA][zZ] >/dev/null 2>&1; then echo "skip $ds: no LAZ in data/raw/$ds"; continue; fi
  "$PY" pipeline/convert.py "$ds" --targets 3dtiles   # -> data/3dtiles/<ds>, results/conversion/<ds>.json
  node pipeline/tile_metadata.mjs "$ds"                # h_c(n), D(n), bytes -> tileset.json
done
