"""USGS 3DEP (AWS usgs-lidar-public, Entwine Point Tile) içinden bir kutu kesip tek LAZ yazar.

EPT'de her nokta tek bir düğümdedir; kutuyla kesişen tüm düğümler (tüm derinlikler) indirilip kutuya kırpılınca
tam çözünürlüklü alt küme elde edilir.

Kullanım: python pipeline/fetch_ept.py CA_SanFrancisco_1_B23 --lonlat -122.398 37.792 --size 500 --out data/raw/usgs3dep/sf_downtown.laz
(size metre cinsinden; EPSG:3857'de enlem ölçek faktörüyle çarpılır)
"""
import argparse
import io
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import laspy
import numpy as np

BASE = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"


def get(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--lonlat", nargs=2, type=float, required=True)
    ap.add_argument("--size", type=float, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ept = json.loads(get(f"{BASE}/{a.project}/ept.json"))
    assert ept["srs"]["horizontal"] == "3857"
    lon, lat = a.lonlat
    R = 6378137.0
    cx, cy = math.radians(lon) * R, math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * R
    half = a.size / 2 / math.cos(math.radians(lat))  # 3857 birimi
    bx = (cx - half, cy - half, cx + half, cy + half)
    b = ept["bounds"]

    def node_bounds(d, x, y, z):
        s = (b[3] - b[0]) / 2 ** d
        return b[0] + x * s, b[1] + y * s, b[0] + (x + 1) * s, b[1] + (y + 1) * s

    def hits(d, x, y, z):
        n = node_bounds(d, x, y, z)
        return not (n[2] < bx[0] or n[0] > bx[2] or n[3] < bx[1] or n[1] > bx[3])

    keys = []
    def walk_hier(key):
        h = json.loads(get(f"{BASE}/{a.project}/ept-hierarchy/{key}.json"))
        stack = [key]
        while stack:
            k = stack.pop()
            d, x, y, z = map(int, k.split("-"))
            if not hits(d, x, y, z):
                continue
            cnt = h.get(k)
            if cnt is None:
                continue
            if cnt == -1:  # alt hiyerarşi ayrı dosyada
                walk_hier(k)
                continue
            keys.append(k)
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        stack.append(f"{d + 1}-{2 * x + dx}-{2 * y + dy}-{2 * z + dz}")
    walk_hier("0-0-0-0")
    print(len(keys), "düğüm")

    def fetch(k):
        las = laspy.read(io.BytesIO(get(f"{BASE}/{a.project}/ept-data/{k}.laz")))
        m = (las.x >= bx[0]) & (las.x <= bx[2]) & (las.y >= bx[1]) & (las.y <= bx[3])
        return las.points[m], las.header

    parts = []
    with ThreadPoolExecutor(2) as ex:
        for i, (pts, hdr) in enumerate(ex.map(fetch, keys)):
            if len(pts):
                parts.append((pts, hdr))
            if i % 100 == 0:
                print(i, "/", len(keys), flush=True)
    hdr0 = parts[0][1]
    out = laspy.LasData(laspy.LasHeader(point_format=hdr0.point_format, version=hdr0.version))
    out.header.scales = hdr0.scales
    out.header.offsets = hdr0.offsets
    arr = np.concatenate([p.array for p, _ in parts])
    out.points = laspy.ScaleAwarePointRecord(arr, hdr0.point_format, hdr0.scales, hdr0.offsets)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.write(a.out, laz_backend=laspy.LazBackend.Lazrs)
    cls, cnt = np.unique(out.classification, return_counts=True)
    print(f"{len(arr):,} nokta -> {a.out}; sınıflar {dict(zip(cls.tolist(), cnt.tolist()))}")


if __name__ == "__main__":
    main()
