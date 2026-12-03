"""Toronto-3D PLY (CloudCompare binary) -> LAZ 1.4, point format 7.

Etiketler (scalar_Label 0..8) LAS classification alanına olduğu gibi yazılır; anlamları datasets.json'da.
UTM koordinatları double'dan LAS ölçek/ofsetine (1 mm) taşınır, bu yüzden hassasiyet kaybı olmaz.

Kullanım: python pipeline/ply_to_laz.py data/raw/toronto3d/L001.ply [...] --out data/raw/toronto3d
"""
import argparse
from pathlib import Path

import laspy
import numpy as np

PLY_TYPES = {"double": "<f8", "float": "<f4", "uchar": "u1", "int": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}


def read_ply(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        offset = f.tell()
    assert "format binary_little_endian 1.0" in header
    count = next(int(l.split()[2]) for l in header if l.startswith("element vertex"))
    fields = [(l.split()[2], PLY_TYPES[l.split()[1]]) for l in header if l.startswith("property")]
    return np.memmap(path, dtype=np.dtype(fields), mode="r", offset=offset, shape=(count,))


def convert(src, dst):
    v = read_ply(src)
    hdr = laspy.LasHeader(point_format=7, version="1.4")
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.offsets = np.floor(np.array([v["x"].min(), v["y"].min(), v["z"].min()]))
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = v["x"], v["y"], v["z"]
    las.red = v["red"].astype(np.uint16) * 257
    las.green = v["green"].astype(np.uint16) * 257
    las.blue = v["blue"].astype(np.uint16) * 257
    las.intensity = np.clip(np.nan_to_num(v["scalar_Intensity"]), 0, 65535).astype(np.uint16)
    las.gps_time = v["scalar_GPSTime"].astype(np.float64)
    las.classification = v["scalar_Label"].astype(np.uint8)
    las.write(dst, laz_backend=laspy.LazBackend.Lazrs)
    labels, counts = np.unique(las.classification, return_counts=True)
    print(f"{src.name}: {len(v):,} nokta -> {dst.name}; sınıflar {dict(zip(labels.tolist(), counts.tolist()))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for src in a.inputs:
        convert(src, a.out / (src.stem + ".laz"))


if __name__ == "__main__":
    main()
