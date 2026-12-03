"""LAZ -> Potree 2.0 octree ve 3D Tiles 1.1 (GLB) dönüşümü.

Kullanım:
    python pipeline/convert.py <dataset_id> [--targets potree,3dtiles] [--points-per-tile 50000]

Girdi: data/raw/<dataset_id>/*.laz|*.LAZ
Çıktı: data/potree/<dataset_id>/, data/3dtiles/<dataset_id>/, results/conversion/<dataset_id>.json
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
POTREE_CONVERTER = TOOLS / "PotreeConverter" / "PotreeConverter_2.1.5_x64_windows" / "PotreeConverter.exe"
GOTILER = TOOLS / "gotiler" / "gotiler.exe"


def load_registry():
    return json.loads((ROOT / "pipeline" / "datasets.json").read_text(encoding="utf-8"))["datasets"]


def input_files(ds_id, ds):
    raw = ROOT / "data" / "raw" / ds_id
    files = sorted(p for p in raw.glob("*") if p.suffix.lower() in (".laz", ".las"))
    if not files:
        sys.exit(f"{raw} altında LAZ/LAS yok. Erişim: {ds.get('access_url', ds.get('access'))}")
    return files


def dir_stats(path):
    files = [p for p in path.rglob("*") if p.is_file()]
    return {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}


def run(cmd):
    print(">", " ".join(str(c) for c in cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run([str(c) for c in cmd], check=True)
    return time.perf_counter() - t0


def to_potree(ds_id, files):
    out = ROOT / "data" / "potree" / ds_id
    out.mkdir(parents=True, exist_ok=True)
    # Potree'nin varsayılan octree'si: baseline'ın birebir standart hali, ek parametre yok.
    secs = run([POTREE_CONVERTER, *files, "-o", out, "--encoding", "BROTLI", "-m", "poisson"])
    return {"seconds": round(secs, 2), **dir_stats(out), "path": str(out.relative_to(ROOT))}


def to_3dtiles(ds_id, ds, files, points_per_tile):
    out = ROOT / "data" / "3dtiles" / ds_id
    out.mkdir(parents=True, exist_ok=True)
    cmd = [GOTILER, "-o", out, "-v", "1.1", "-p", points_per_tile,
           "--attributes", "intensity,classification"]
    if ds.get("crs"):
        cmd += ["-c", ds["crs"]]
    cmd += ["--plain"] + ([files[0]] if len(files) == 1 else ["--join", files[0].parent])
    secs = run(cmd)
    return {"seconds": round(secs, 2), **dir_stats(out), "path": str(out.relative_to(ROOT))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--targets", default="potree,3dtiles")
    ap.add_argument("--points-per-tile", type=int, default=50000)
    a = ap.parse_args()

    ds = load_registry()[a.dataset]
    files = input_files(a.dataset, ds)
    report = {"dataset": a.dataset, "inputs": [str(f) for f in files],
              "input_bytes": sum(f.stat().st_size for f in files)}
    targets = a.targets.split(",")
    if "potree" in targets:
        report["potree"] = to_potree(a.dataset, files)
    if "3dtiles" in targets:
        report["3dtiles"] = to_3dtiles(a.dataset, ds, files, a.points_per_tile)

    out = ROOT / "results" / "conversion" / f"{a.dataset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
