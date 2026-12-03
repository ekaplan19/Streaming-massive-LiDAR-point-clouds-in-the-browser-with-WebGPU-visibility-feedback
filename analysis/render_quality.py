"""RQ4: compute rasterizasyon ve WebGL2 çıktılarının sprite (referans) renderer'a görsel yakınlığı.
Aynı poz, aynı düğüm kümesi, render_bench ekran görüntüleri üzerinden LPIPS ve kaplama oranı.
Kullanım: python analysis/render_quality.py render_bench_v4_dgpu
Çıktı: results/tables/rq4_render_quality_<ad>.csv
"""
import sys
from pathlib import Path

import lpips
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
name = sys.argv[1]
d = ROOT / "results" / "raw" / "render_shots" / name
net = lpips.LPIPS(net="alex", verbose=False).eval()
SIZE = (640, 360)


def load(p):
    return np.asarray(Image.open(p).convert("RGB"))


def t(a):
    s = np.asarray(Image.fromarray(a).resize(SIZE, Image.BILINEAR)).astype(np.float32) / 127.5 - 1
    return torch.from_numpy(s).permute(2, 0, 1)[None]


rows = []
for ref in sorted(d.glob("*_webgpu.png")):
    stem = ref.name[: -len("_webgpu.png")]
    a = load(ref)
    cov_ref = (a.max(-1) > 0).mean()
    for other in ["webgpu-compute", "webgl2"]:
        p = d / f"{stem}_{other}.png"
        if not p.exists():
            continue
        b = load(p)
        with torch.no_grad():
            lp = float(net(t(a), t(b)))
        rows.append({"case": stem, "backend": other, "lpips_vs_sprite": round(lp, 4),
                     "coverage_ratio_vs_sprite": round(float((b.max(-1) > 0).mean() / cov_ref), 4) if cov_ref else None})
out = ROOT / "results" / "tables" / f"rq4_render_quality_{name}.csv"
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).groupby("backend")[["lpips_vs_sprite", "coverage_ratio_vs_sprite"]].median())
