"""Removes LAS noise classes 7 (low noise) and 18 (high noise) from a LAZ file.

Used for the USGS 3DEP San Francisco cut: data/raw/usgs3dep/sf_downtown.laz -> data/raw/usgs3dep_sf/sf_downtown_clean.laz
Usage: python scripts/clean_noise.py <in.laz> <out.laz>
"""
import sys
from pathlib import Path

import laspy
import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
las = laspy.read(src)
keep = ~np.isin(np.asarray(las.classification), [7, 18])
out = laspy.LasData(las.header)
out.points = las.points[keep]
dst.parent.mkdir(parents=True, exist_ok=True)
out.write(dst)
print(f"{src.name}: {len(las.points):,} -> {int(keep.sum()):,} points (removed {int((~keep).sum()):,} noise points) -> {dst}")
