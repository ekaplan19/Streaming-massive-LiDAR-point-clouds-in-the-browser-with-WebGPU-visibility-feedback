"""İkinci cihaz (Intel UHD iGPU): B1, B2, B3 ve kalibre önerilen; 10 Mbps, 3 veri × 5 yol, 1 tekrar."""
import json, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
w = json.loads((ROOT / "harness" / "calibrated_weights.json").read_text())
pol = {"B1_potree": {"policy": "potree"}, "B2_sse": {"policy": "sse"}, "B3_foveated": {"policy": "foveated"},
       "P_cal": {"policy": "proposed", "visibility": "gpu", **w}}
runs = [{"id": f"igpu_{ds}_{p}_{n}_net10_r0", "dataset": ds, "path": p, "config": n, "params": prm, "net": {"mbps": 10, "rttMs": 40},
         "rep": 0, "batch": "igpu"} for ds in ["ahn4_delft", "toronto3d", "usgs3dep_sf"] for p in ["flyover", "orbit", "zoom", "pan", "abrupt"] for n, prm in pol.items()]
random.Random(11).shuffle(runs)
(ROOT / "harness" / "matrices" / "igpu.json").write_text(json.dumps({"snapshot": "v3", "gpu": "igpu", "oracle": [], "runs": runs}, indent=1))
print(len(runs), "koşu")
