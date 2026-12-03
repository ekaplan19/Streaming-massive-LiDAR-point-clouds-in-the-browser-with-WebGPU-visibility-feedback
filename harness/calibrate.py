"""Ağırlık kalibrasyonu ve kalibrasyon sonrası tekrar matrisleri.

Kalibrasyon bölgesi: ahn4_calib (AHN4 37EN1_02; test alt paftası 37EN1_01 ile yalnızca 40 m'lik ortak tampon şeridi paylaşır). Ağ: 5 Mbps / 150 ms.
Birincil metrik: LPIPS–zaman AUC, 5 yol üzerinde medyan.
Arama: tam 5^3 grid (125 × 5 yol ≈ 11 saat) yerine koordinat bazlı arama:
  tur 1: her ağırlık {0, 0.5, 1, 2, 4} üzerinde, diğerleri 1 (13 farklı yapılandırma)
  tur 2: tur 1'de her ağırlık için en iyi değerin birleşimi ile tümü-1 karşılaştırılır; iyi olan seçilir.

Kullanım:
  python harness/calibrate.py round1 --snapshot v3
  python harness/calibrate.py round2 --snapshot v3
  python harness/calibrate.py final  --snapshot v3      # harness/calibrated_weights.json + tekrar matrisleri
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAT = ROOT / "harness" / "matrices"
RUNS = ROOT / "results" / "raw" / "runs"
PATHS = ["flyover", "orbit", "zoom", "pan", "abrupt"]
VALUES = [0, 0.5, 1, 2, 4]
NET5 = {"mbps": 5, "rttMs": 150}
NET10 = {"mbps": 10, "rttMs": 40}
BASE = {"policy": "proposed", "visibility": "gpu"}


def wname(w):
    return "W_s{}_d{}_g{}".format(*w).replace(".", "p")


def runs_for(batch, configs, snapshot, ds="ahn4_calib", oracle=True):
    runs = [{"id": f"{batch}_{ds}_{p}_{n}_net5_r0", "dataset": ds, "path": p, "config": n, "params": prm,
             "net": NET5, "rep": 0, "batch": batch} for n, prm in configs.items() for p in PATHS]
    random.Random(7).shuffle(runs)
    return {"snapshot": snapshot, "oracle": [{"dataset": ds, "path": p} for p in PATHS] if oracle else [], "runs": runs}


def score(batch, config):
    vals = []
    for p in PATHS:
        m = RUNS / f"{batch}_ahn4_calib_{p}_{config}_net5_r0" / "metrics.json"
        if m.exists():
            vals.append(json.loads(m.read_text())["lpips_auc"])
    return (float(np.median(vals)) if len(vals) == len(PATHS) else None), vals


def round1_configs():
    cfgs = {}
    for i in range(3):
        for v in VALUES:
            w = [1, 1, 1]
            w[i] = v
            cfgs[wname(w)] = {**BASE, "ws": w[0], "wd": w[1], "wg": w[2]}
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["round1", "round2", "final"])
    ap.add_argument("--snapshot", required=True)
    a = ap.parse_args()
    MAT.mkdir(parents=True, exist_ok=True)

    if a.step == "round1":
        m = runs_for("calib1", round1_configs(), a.snapshot)
        (MAT / "calib1.json").write_text(json.dumps(m, indent=1))
        print(len(m["runs"]), "koşu")
        return

    # tur 1 sonuçları
    table = {n: score("calib1", n) for n in round1_configs()}
    best = []
    for i, key in enumerate(["ws", "wd", "wg"]):
        cand = []
        for v in VALUES:
            w = [1, 1, 1]
            w[i] = v
            s, _ = table[wname(w)]
            if s is not None:
                cand.append((s, v))
        best.append(min(cand)[1] if cand else 1)
    report = {"round1": {n: {"median_auc": s, "per_path": v} for n, (s, v) in table.items()}, "round1_best_per_weight": best}

    if a.step == "round2":
        cfgs = {"W_combined": {**BASE, "ws": best[0], "wd": best[1], "wg": best[2]}, "W_ones": {**BASE, "ws": 1, "wd": 1, "wg": 1}}
        m = runs_for("calib2", cfgs, a.snapshot, oracle=False)
        (MAT / "calib2.json").write_text(json.dumps(m, indent=1))
        (ROOT / "results" / "calibration_round1.json").write_text(json.dumps(report, indent=1))
        print("tur 1 en iyi:", best, len(m["runs"]), "koşu")
        return

    # final: tur 2'den seç
    sc, vc = score("calib2", "W_combined")
    so, vo = score("calib2", "W_ones")
    chosen = best if (sc is not None and (so is None or sc <= so)) else [1, 1, 1]
    report.update({"round2": {"W_combined": {"weights": best, "median_auc": sc, "per_path": vc}, "W_ones": {"median_auc": so, "per_path": vo}},
                   "chosen": {"ws": chosen[0], "wd": chosen[1], "wg": chosen[2]},
                   "protocol": "ahn4_calib, 5 Mbps/150 ms, 5 yol, LPIPS AUC medyanı; koordinat bazlı arama + birleşim doğrulaması"})
    (ROOT / "harness" / "calibrated_weights.json").write_text(json.dumps(report["chosen"], indent=1))
    (ROOT / "results" / "calibration.json").write_text(json.dumps(report, indent=1))
    print("seçilen ağırlıklar:", report["chosen"])

    # Tekrar matrisi: 3 test veri seti × 5 yol × 7 politika × 5 tekrar, 10 ve 5 Mbps.
    # 10 Mbps r0 baseline'ları gece 1'den (main batch) yeniden kullanılır; P_cal her yerde yeni.
    pol = {"B1_potree": {"policy": "potree"}, "B2_sse": {"policy": "sse"}, "B3_foveated": {"policy": "foveated"},
           "B4_progs": {"policy": "progs"}, "B5_gaze": {"policy": "gaze"}, "B6_random": {"policy": "random"},
           "P_cal": {**BASE, "ws": chosen[0], "wd": chosen[1], "wg": chosen[2]}}
    rng = random.Random(2026)
    runs = []
    for rep in range(5):  # tekrar sırasına göre: her tekrar bittiğinde tablo dengeli
        block = []
        for ds in ["ahn4_delft", "toronto3d", "usgs3dep_sf"]:
            for p in PATHS:
                for n, prm in pol.items():
                    for tag, net in [("10", NET10), ("5", NET5)]:
                        if tag == "10" and rep == 0 and n != "P_cal":
                            continue  # gece 1'de ölçüldü
                        block.append({"id": f"rep{tag}_{ds}_{p}_{n}_net{tag}_r{rep}", "dataset": ds, "path": p, "config": n,
                                      "params": prm, "net": net, "rep": rep, "batch": f"rep{tag}"})
        rng.shuffle(block)
        runs += block
    oracle = []  # test veri setlerinin GT'si gece 1'den hazır
    (MAT / "reps.json").write_text(json.dumps({"snapshot": a.snapshot, "oracle": oracle, "runs": runs}, indent=1))
    print(len(runs), "koşu (reps.json)")


if __name__ == "__main__":
    main()
