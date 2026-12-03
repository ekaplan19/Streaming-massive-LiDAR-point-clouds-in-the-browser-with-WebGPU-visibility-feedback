"""Koşu başına görüntü ve sistem metrikleri.

Her koşu (results/raw/runs/<id>) için, aynı (veri seti, yol) GT karelerine (results/raw/gt/...) karşı:
  - kare başına: PSNR, SSIM (tam çözünürlük), LPIPS-Alex (640x360), dikkat ağırlıklı LPIPS (uzamsal LPIPS haritası,
    gaze noktasında σ=5° Gauss ağırlık), kaplama oranı (boş olmayan piksel / GT boş olmayan piksel),
    sınıf bazında PSNR (GT sınıf maskesi).
  - özet: LPIPS–zaman AUC (60 s), LPIPS<=0.1'e ulaşma süresi ve o andaki bayt, TTFF (ilk nokta ve %50 kaplama),
    FPS p50/p1, zamanlayıcı CPU ms/kare, görünürlük pass'ı GPU ms/kare, render GPU ms/kare, en yüksek GPU bellek, toplam bayt.

Kullanım: python metrics/compute.py [--threads 2] [--filter <alt-dize>]
Çıktı:   results/raw/runs/<id>/metrics.json ve frames_metrics.csv
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import lpips
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
CAPTURE_INTERVAL = 0.5
LPIPS_SIZE = (640, 360)
FOV_Y = math.radians(60)
SIGMA_DEG = 5.0
THRESH = 0.1

# client/src/rendererWebGPU.js classColor ile aynı palet (8-bit'e yuvarlanmış)
PALETTE = {0: (0.55, 0.55, 0.55), 1: (0.45, 0.65, 0.35), 2: (0.65, 0.5, 0.35), 3: (0.3, 0.75, 0.3), 4: (0.85, 0.3, 0.3),
           5: (0.95, 0.85, 0.2), 6: (0.85, 0.35, 0.25), 7: (0.3, 0.45, 0.95), 8: (0.85, 0.5, 0.95), 9: (0.2, 0.5, 0.9), 26: (0.95, 0.6, 0.15)}


def load_rgb(p):
    return np.asarray(Image.open(p).convert("RGB"))


def class_mask(img):
    """GT sınıf karesinden piksel başına sınıf kodu (-1 = boş/eşleşmeyen)."""
    m = np.full(img.shape[:2], -1, np.int16)
    for c, col in PALETTE.items():
        rgb = np.round(np.array(col) * 255).astype(np.int16)
        hit = np.all(np.abs(img.astype(np.int16) - rgb) <= 1, axis=-1)
        m[hit] = c
    return m


def to_tensor(img):
    small = np.asarray(Image.fromarray(img).resize(LPIPS_SIZE, Image.BILINEAR)).astype(np.float32) / 127.5 - 1
    return torch.from_numpy(small).permute(2, 0, 1)[None]


def gaze_weight(gaze, w, h):
    th = math.tan(FOV_Y / 2)
    sigma_px = math.tan(math.radians(SIGMA_DEG)) / th * (h / 2)
    gx = (gaze[0] + 1) / 2 * w
    gy = (1 - gaze[1]) / 2 * h
    yy, xx = np.mgrid[0:h, 0:w]
    g = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * sigma_px ** 2))
    return g / g.sum()


def psnr_from_mse(m):
    return float(10 * math.log10(255 ** 2 / m)) if m > 0 else 99.0


def percentile(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


class GTCache:
    def __init__(self):
        self.key = None
        self.frames = {}
        self.cls = {}

    def get(self, ds, path, k, net):
        key = (ds, path)
        if key != self.key:
            self.key, self.frames = key, {}
        if k not in self.frames:
            d = RAW / "gt" / ds / path
            col = load_rgb(d / "color" / f"{k:03d}.png")
            cls = class_mask(load_rgb(d / "class" / f"{k:03d}.png"))
            with torch.no_grad():
                self.frames[k] = (col, cls, to_tensor(col), (col.max(-1) > 0).mean())
            u, n = np.unique(cls, return_counts=True)
            self.cls[(key, k)] = [int(c) for c, m in zip(u, n) if c >= 0 and m >= 50]
        return self.frames[k]

    def classes(self, ds, path, k):
        return self.cls[((ds, path), k)]


def run_metrics(run_dir, net, gt):
    run = json.loads((run_dir / "run.json").read_text())
    ds, path = run["dataset"], run["path"]
    metas = {m["k"]: m for m in map(json.loads, (run_dir / "frames.jsonl").read_text().splitlines()) if m}
    rows = []
    for k in sorted(metas):
        fp = run_dir / "frames" / f"{k:03d}.png"
        gtp = RAW / "gt" / ds / path / "color" / f"{k:03d}.png"
        if not fp.exists() or not gtp.exists():
            continue
        img = load_rgb(fp)
        gcol, gcls, gten, gcov = gt.get(ds, path, k, net)
        cov = (img.max(-1) > 0).mean()
        row = {"k": k, "t": k * CAPTURE_INTERVAL, "coverage": cov / gcov if gcov > 0 else float("nan"),
               "bytes": metas[k].get("bytes"), "points": metas[k].get("points")}
        if np.array_equal(gcol, img):  # yakınsamış kare: GT ile piksel piksel aynı
            row.update({"lpips": 0.0, "lpips_att": 0.0, "mse": 0.0, "ssim": 1.0})
            for c in gt.classes(ds, path, k):
                row[f"mse_c{c}"] = 0.0
            rows.append(row)
            continue
        with torch.no_grad():
            lp_map = net(to_tensor(img), gten, normalize=False)[0, 0].numpy()  # spatial=True
        wmap = gaze_weight(metas[k].get("gaze", [0, 0]), lp_map.shape[1], lp_map.shape[0])
        diff2 = ((img.astype(np.float32) - gcol.astype(np.float32)) ** 2).mean(-1)
        # SSIM gri tonlamada, 640x360'ta (hız için; LPIPS ile aynı çözünürlük)
        ga = np.asarray(Image.fromarray(gcol).convert("L").resize(LPIPS_SIZE, Image.BILINEAR))
        ia = np.asarray(Image.fromarray(img).convert("L").resize(LPIPS_SIZE, Image.BILINEAR))
        row.update({"lpips": float(lp_map.mean()), "lpips_att": float((lp_map * wmap).sum()), "mse": float(diff2.mean()),
                    "ssim": float(structural_similarity(ga, ia, data_range=255))})
        lab = gcls.ravel() + 1
        sums = np.bincount(lab, weights=diff2.ravel(), minlength=256)
        cnts = np.bincount(lab, minlength=256)
        for c in gt.classes(ds, path, k):
            row[f"mse_c{c}"] = float(sums[c + 1] / cnts[c + 1])
        rows.append(row)

    fl = json.loads((run_dir / "framelog.json").read_text())
    fl_play = [f for f in fl if f["t"] >= 0]
    dts = np.array([f["dt"] for f in fl_play[1:]])
    fps = 1000 / dts if len(dts) else np.array([])
    first_pts = next((f["t"] for f in fl_play if f["points"] > 0), None)
    vis = [f["visMs"] for f in fl_play if f.get("visMs")]
    rend = [f["renderMs"] for f in fl_play if f.get("renderMs")]
    lps = np.array([r["lpips"] for r in rows])
    reach = next((r for r in rows if r["lpips"] <= THRESH), None)
    cov50 = next((r for r in rows if r["coverage"] >= 0.5), None)
    duration = rows[-1]["t"] if rows else 0
    summary = {
        "id": run["id"], "dataset": ds, "path": path, "rep": run.get("rep"), "net_mbps": run["net"]["mbps"] if run.get("net") else None,
        "rtt_ms": run["net"]["rttMs"] if run.get("net") else None, **{f"p_{k}": v for k, v in run["params"].items()},
        "frames": len(rows),
        "lpips_auc": float(np.trapezoid(lps, dx=CAPTURE_INTERVAL)) if len(lps) > 1 else float("nan"),
        "lpips_mean": float(lps.mean()) if len(lps) else float("nan"),
        "lpips_att_auc": float(np.trapezoid([r["lpips_att"] for r in rows], dx=CAPTURE_INTERVAL)) if len(rows) > 1 else float("nan"),
        # PSNR, kareler üzerinden ortalama MSE'den (yakınsamış karelerde sonsuz PSNR'ı önler)
        "psnr_of_mean_mse": psnr_from_mse(np.mean([r["mse"] for r in rows])) if rows else float("nan"),
        "ssim_mean": float(np.mean([r["ssim"] for r in rows])) if rows else float("nan"),
        "t_lpips_le_0_1": reach["t"] if reach else None,
        "bytes_at_lpips_le_0_1": reach["bytes"] if reach else None,
        "ttff_ms": first_pts,
        "t_cov50_s": cov50["t"] if cov50 else None,
        "fps_p50": percentile(fps, 50), "fps_p1": percentile(fps, 1),
        "sched_cpu_ms": float(np.mean([f["cpuMs"] for f in fl_play])) if fl_play else float("nan"),
        "vis_gpu_ms": float(np.mean(vis)) if vis else 0.0,
        "render_gpu_ms": float(np.mean(rend)) if rend else float("nan"),
        "gpu_mb_max": float(max(f["gpuMB"] for f in fl_play)) if fl_play else float("nan"),
        "bytes_total": run.get("cdpTileBytes"), "bytes_client": run["stats"]["bytes"], "requests": run["stats"]["requests"],
        "evictions": run["stats"]["evictions"], "errors": len(run.get("errors", [])), "duration_s": duration,
        "browser": run.get("browser"), "adapter": (run.get("adapter") or {}).get("vendor"),
    }
    for key in sorted({k for r in rows for k in r if k.startswith("mse_c")}):
        vals = [r[key] for r in rows if key in r]
        summary["psnr_c" + key[5:]] = psnr_from_mse(np.mean(vals))
    with open(run_dir / "frames_metrics.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda x: (x != "k", x))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--filter", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--loop", type=int, default=0, help="saniye: yeni koşular için sürekli tara (0 = tek sefer)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    try:  # ölçüm koşularını etkilememek için düşük öncelik (Windows BELOW_NORMAL)
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass
    net = lpips.LPIPS(net="alex", spatial=True, verbose=False).eval()
    gt = GTCache()
    while True:
        process_all(a, net, gt)
        if not a.loop:
            break
        import time
        time.sleep(a.loop)


def process_all(a, net, gt):
    runs = sorted(d for d in (RAW / "runs").iterdir() if (d / "run.json").exists() and a.filter in d.name)
    runs.sort(key=lambda d: (json.loads((d / "run.json").read_text())["dataset"], json.loads((d / "run.json").read_text())["path"]))
    for d in runs:
        if (d / "metrics.json").exists() and not a.force:
            continue
        r = json.loads((d / "run.json").read_text())
        if not (RAW / "gt" / r["dataset"] / r["path"] / "done.json").exists():
            continue
        s = run_metrics(d, net, gt)
        print(d.name, f"AUC={s['lpips_auc']:.2f} t<=0.1={s['t_lpips_le_0_1']} MB={((s['bytes_total'] or 0) / 1e6):.1f}", flush=True)


if __name__ == "__main__":
    main()
