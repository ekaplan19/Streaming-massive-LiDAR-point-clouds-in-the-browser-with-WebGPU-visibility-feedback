"""Deney matrislerini üretir (harness/matrices/<batch>.json). Sıra tohumlu karıştırılır (gece boyunca sürüklenmeyi dağıtmak için).

Kullanım: python harness/make_matrix.py <batch> --snapshot v1 [--datasets ahn4_delft,toronto3d] [--reps 1]
Batch'ler:
  main     RQ1: B1–B6 + önerilen, 10 Mbps / 40 ms
  low      RQ1 (düşük bant): B1, B3, önerilen; 5 Mbps / 150 ms
  ablation RQ2/RQ3: tek ipuçları (+S, +D, +G, +V), tümü-CPU-V, tümü-bayt-normalizasyonsuz; 10 Mbps
  novel    Ek yenilikler: gecikme telafisi (predict), boşluk geri beslemesi; 10 Mbps
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATHS = ["flyover", "orbit", "zoom", "pan", "abrupt"]

POLICIES = {
    "B1_potree": {"policy": "potree"},
    "B2_sse": {"policy": "sse"},
    "B3_foveated": {"policy": "foveated"},
    "B4_progs": {"policy": "progs"},
    "B5_gaze": {"policy": "gaze"},
    "B6_random": {"policy": "random"},
    "P_full": {"policy": "proposed", "visibility": "gpu"},
}
ABLATION = {
    # "general" profilde S(n)=Σh_c=1 sabit olduğundan +S yalnızca "structure" profiliyle anlamlı
    "A_S": {"policy": "proposed", "visibility": "cpu", "ws": 1, "wd": 0, "wg": 0, "profile": "structure"},
    "A_D": {"policy": "proposed", "visibility": "cpu", "ws": 0, "wd": 1, "wg": 0},
    "A_G": {"policy": "proposed", "visibility": "cpu", "ws": 0, "wd": 0, "wg": 1},
    "A_V": {"policy": "proposed", "visibility": "gpu", "ws": 0, "wd": 0, "wg": 0},
    "A_allCpuV": {"policy": "proposed", "visibility": "cpu"},
    "A_allNoBytes": {"policy": "proposed", "visibility": "gpu", "bytesNorm": 0},
    "A_allStructure": {"policy": "proposed", "visibility": "gpu", "profile": "structure"},
}
NETS = {"10": {"mbps": 10, "rttMs": 40}, "5": {"mbps": 5, "rttMs": 150}, "25": {"mbps": 25, "rttMs": 40}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--datasets", default="ahn4_delft,toronto3d")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--rep-offset", type=int, default=0)
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--configs", default="", help="virgülle ayrılmış yapılandırma adları (novel için)")
    ap.add_argument("--extra", default="{}", help="tüm koşulara eklenecek parametreler (JSON)")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    datasets = a.datasets.split(",")
    extra = json.loads(a.extra)
    if a.batch == "main":
        configs, net = POLICIES, "10"
    elif a.batch == "low":
        configs, net = {k: POLICIES[k] for k in ["B1_potree", "B3_foveated", "P_full"]}, "5"
    elif a.batch == "ablation":
        configs, net = ABLATION, "10"
    elif a.batch == "external":  # E2: CesiumJS 1.144, aynı tileset ve yollar
        configs, net = {"E2_cesium": {"foveated": 0}, "E2_cesium_fov": {"foveated": 1}}, "10"
    elif a.batch == "novel":
        configs, net = {}, "10"
        for c in a.configs.split(";"):
            name, js = c.split("=", 1)
            configs[name] = json.loads(js)
    else:
        raise SystemExit("bilinmeyen batch")
    rng = random.Random(42 + a.rep_offset)
    runs = []
    for rep in range(a.rep_offset, a.rep_offset + a.reps):
        for ds in datasets:
            for p in PATHS:
                names = list(configs)
                rng.shuffle(names)
                for n in names:
                    runs.append({"id": f"{a.batch}_{ds}_{p}_{n}_net{net}_r{rep}", "dataset": ds, "path": p, "config": n,
                                 "params": {**configs[n], **extra}, "net": NETS[net], "rep": rep, "batch": a.batch,
                                 **({"viewer": "cesium-e2"} if a.batch == "external" else {})})
    oracle = [] if a.no_oracle else [{"dataset": ds, "path": p} for ds in datasets for p in PATHS]
    out = ROOT / "harness" / "matrices" / f"{a.name or a.batch}.json"
    out.write_text(json.dumps({"snapshot": a.snapshot, "oracle": oracle, "runs": runs}, indent=1))
    print(out, len(runs), "koşu,", len(oracle), "oracle")


if __name__ == "__main__":
    main()
