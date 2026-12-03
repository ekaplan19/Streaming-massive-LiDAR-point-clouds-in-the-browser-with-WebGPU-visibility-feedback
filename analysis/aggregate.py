"""Koşu metriklerini makale tablolarına ve figürlerine dönüştürür.

Girdi : results/raw/runs/*/metrics.json, frames_metrics.csv; results/raw/render_bench.json
Çıktı : results/tables/*.csv, results/figures/*.png|pdf, results/tables/stats_*.csv

İstatistik: (veri seti, yol, tekrar) eşleştirmeli Wilcoxon signed-rank, Holm düzeltmesi;
etki büyüklüğü eşleştirilmiş rank-biserial korelasyon (r_rb). Medyan ve IQR raporlanır.
Kullanım: python analysis/aggregate.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

LABELS = {
    "B1_potree": "B1 Potree (piksel yarıçapı)", "B2_sse": "B2 SSE", "B3_foveated": "B3 SSE+foveation",
    "B4_progs": "B4 SSE×D (PRoGS tarzı)", "B5_gaze": "B5 SSE×G (dikkat)", "B6_random": "B6 Rastgele", "P_full": "Önerilen (S+D+G+V)",
    "A_S": "SSE·(1+S)/bayt, yapı profili", "A_D": "SSE·(1+D)/bayt", "A_G": "SSE·(1+G)/bayt", "A_V": "SSE·V/bayt (GPU V)",
    "A_bytesOnly": "SSE/bayt", "A_allCpuV": "Tümü, V=CPU frustum", "A_allNoBytes": "Tümü, bayt normalizasyonu yok", "A_allStructure": "Tümü, yapı inceleme profili",
}
SHORT = {"B1_potree": "B1", "B2_sse": "B2", "B3_foveated": "B3", "B4_progs": "B4", "B5_gaze": "B5", "B6_random": "B6", "P_full": "Önerilen",
         "A_S": "+S", "A_D": "+D", "A_G": "+G", "A_V": "+V", "A_allCpuV": "tümü,V=CPU", "A_allNoBytes": "tümü,/bayt yok", "A_allStructure": "tümü,yapı",
         "N_base": "Önerilen(v2)", "N_predict": "+tahmin", "N_holes": "+boşluk", "E2_cesium": "Cesium", "E2_cesium_fov": "Cesium+fov"}
METRICS = ["lpips_auc", "lpips_att_auc", "t_lpips_le_0_1", "bytes_at_lpips_le_0_1", "ttff_ms", "t_cov50_s", "ssim_mean", "psnr_of_mean_mse",
           "fps_p50", "fps_p1", "sched_cpu_ms", "vis_gpu_ms", "render_gpu_ms", "gpu_mb_max", "bytes_total"]
LOWER_BETTER = {"lpips_auc", "lpips_att_auc", "t_lpips_le_0_1", "bytes_at_lpips_le_0_1", "ttff_ms", "t_cov50_s"}


def load_runs():
    rows = []
    for d in sorted((RAW / "runs").glob("*")):
        m = d / "metrics.json"
        r = d / "run.json"
        if not m.exists():
            continue
        x = json.loads(m.read_text())
        run = json.loads(r.read_text())
        x["config"] = run.get("config")
        x["batch"] = run.get("batch")
        x["snapshot"] = run.get("snapshot")
        rows.append(x)
    return pd.DataFrame(rows)


def med_iqr(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if not len(s):
        return ""
    return f"{s.median():.3g} [{s.quantile(.25):.3g}–{s.quantile(.75):.3g}]"


def summary_table(df, name, configs):
    out = []
    for ds, g in df.groupby("dataset"):
        for c in configs:
            gc = g[g.config == c]
            if gc.empty:
                continue
            row = {"dataset": ds, "config": c, "label": LABELS.get(c, c), "n": len(gc)}
            for m in METRICS:
                if m in gc:
                    row[m] = med_iqr(gc[m])
            row["reached_0_1"] = f"{gc['t_lpips_le_0_1'].notna().sum()}/{len(gc)}"
            out.append(row)
    t = pd.DataFrame(out)
    t.to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8-sig")
    # sayısal (medyan) sürüm, figürler ve metin için
    num = df[df.config.isin(configs)].groupby(["dataset", "config"])[[m for m in METRICS if m in df]].median(numeric_only=True).reset_index()
    num.to_csv(TAB / f"{name}_median.csv", index=False, encoding="utf-8-sig")
    return t


def holm(pvals):
    p = np.array(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0
    for i, idx in enumerate(order):
        running = max(running, min(1, (m - i) * p[idx]))
        adj[idx] = running
    return adj


def paired_stats(df, ref, others, metric, name):
    rows = []
    key = ["dataset", "path", "rep"]
    a = df[df.config == ref].set_index(key)[metric]
    for o in others:
        b = df[df.config == o].set_index(key)[metric]
        j = pd.concat([a.rename("ref"), b.rename("other")], axis=1).dropna()
        n = len(j)
        if n < 3:
            rows.append({"ref": ref, "other": o, "metric": metric, "n": n})
            continue
        d = j["other"] - j["ref"]
        nz = d[d != 0]
        try:
            stat, p = wilcoxon(j["ref"], j["other"], zero_method="wilcox")
        except ValueError:
            stat, p = np.nan, 1.0
        # eşleştirilmiş rank-biserial: (T+ - T-) / (T+ + T-)
        ranks = pd.Series(np.abs(nz)).rank()
        tp, tn = ranks[nz.values > 0].sum(), ranks[nz.values < 0].sum()
        rrb = (tp - tn) / (tp + tn) if tp + tn > 0 else 0.0
        rows.append({"ref": ref, "other": o, "metric": metric, "n": n, "median_ref": j["ref"].median(), "median_other": j["other"].median(),
                     "median_diff_other_minus_ref": d.median(), "ref_better_count": int((d > 0).sum() if metric in LOWER_BETTER else (d < 0).sum()),
                     "W": stat, "p": p, "r_rb": rrb})
    t = pd.DataFrame(rows)
    if "p" in t and t["p"].notna().any():
        mask = t["p"].notna()
        t.loc[mask, "p_holm"] = holm(t.loc[mask, "p"])
    t.to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8-sig")
    return t


def lpips_curves(df, configs, name):
    dsets = sorted(df.dataset.unique())
    fig, axes = plt.subplots(1, len(dsets), figsize=(5.2 * len(dsets), 3.6), squeeze=False)
    for ax, ds in zip(axes[0], dsets):
        for c in configs:
            ids = df[(df.dataset == ds) & (df.config == c)].id
            curves = []
            for i in ids:
                f = RAW / "runs" / i / "frames_metrics.csv"
                if f.exists():
                    x = pd.read_csv(f)
                    curves.append(x.set_index("t")["lpips"])
            if not curves:
                continue
            m = pd.concat(curves, axis=1).median(axis=1)
            ax.plot(m.index, m.values, label=LABELS.get(c, c), lw=1.6 if c == "P_full" else 1.0, color="black" if c == "P_full" else None)
        ax.set_title(ds)
        ax.set_xlabel("zaman (s)")
        ax.set_ylabel("LPIPS (yollar üzerinde medyan)")
        ax.axhline(0.1, ls=":", c="gray", lw=0.8)
        ax.set_xlim(0, 60)
        ax.grid(alpha=0.3)
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def auc_bars(df, configs, name):
    dsets = sorted(df.dataset.unique())
    fig, axes = plt.subplots(1, len(dsets), figsize=(5.2 * len(dsets), 3.6), squeeze=False)
    for ax, ds in zip(axes[0], dsets):
        data = [df[(df.dataset == ds) & (df.config == c)]["lpips_auc"].dropna().values for c in configs]
        ax.boxplot(data, tick_labels=[SHORT.get(c, c) for c in configs], showfliers=True)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.set_title(ds)
        ax.set_ylabel("LPIPS–zaman AUC (60 s, düşük iyi)")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=200)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def render_bench():
    f = RAW / "render_bench.json"
    if not f.exists():
        return
    rb = pd.DataFrame(json.loads(f.read_text()))
    rb.to_csv(TAB / "rq4_render_bench.csv", index=False, encoding="utf-8-sig")
    # Not: WebGL2 + V koşullarında rAF aralıkları patlamalı (PBO/fence okuması), frame_ms_p50 güvenilir değil;
    # kare süresi karşılaştırması V kapalı satırlardan, V maliyeti ayrı tablodan okunur.
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for (ds, path, be), g in rb[~rb.visibility.astype(bool)].groupby(["dataset", "path", "backend"]):
        g = g.sort_values("points")
        ax.plot(g.points / 1e6, g.frame_ms_p50, marker="o" if be == "webgpu" else "s", ls="-" if be == "webgpu" else "--", label=f"{ds}/{path} {be}")
    ax.axhline(1000 / 60, ls=":", c="gray")
    ax.set_xlabel("çizilen nokta (milyon)")
    ax.set_ylabel("kare süresi p50 (ms), vsync kapalı")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "rq4_frame_time_vs_points.png", dpi=200)
    fig.savefig(FIG / "rq4_frame_time_vs_points.pdf")
    plt.close(fig)
    # 60 FPS'te çizilebilen nokta sayısı (doğrusal ara değer)
    rows = []
    for (ds, path, be, vis), g in rb[~rb.visibility.astype(bool)].groupby(["dataset", "path", "backend", "visibility"]):
        g = g.sort_values("points")
        x, y = g.points.values, g.frame_ms_p50.values
        cap = None
        for i in range(len(x) - 1):
            if y[i] <= 1000 / 60 < y[i + 1]:
                cap = x[i] + (x[i + 1] - x[i]) * (1000 / 60 - y[i]) / (y[i + 1] - y[i])
        if cap is None and len(y) and y.max() <= 1000 / 60:
            cap = f">{x.max():.0f}"
        rows.append({"dataset": ds, "path": path, "backend": be, "visibility": vis, "points_at_60fps": cap})
    pd.DataFrame(rows).to_csv(TAB / "rq4_points_at_60fps.csv", index=False, encoding="utf-8-sig")
    # V (görünürlük geri beslemesi) maliyeti: WebGPU compute pass GPU süresi vs WebGL2 kimlik okuma (GPU ek süresi + CPU sayımı)
    key = ["dataset", "path", "maxSSE", "points"]
    gpu_on = rb[(rb.backend == "webgpu") & rb.visibility.astype(bool)].set_index(key)
    gl_on = rb[(rb.backend == "webgl2") & rb.visibility.astype(bool)].set_index(key)
    gl_off = rb[(rb.backend == "webgl2") & ~rb.visibility.astype(bool)].set_index(key)
    cost = pd.DataFrame({
        "webgpu_vis_compute_gpu_ms": gpu_on["vis_gpu_ms_p50"],
        "webgl2_render_gpu_ms_with_readback": gl_on["render_gpu_ms_p50"],
        "webgl2_render_gpu_ms_without": gl_off["render_gpu_ms_p50"],
        "webgl2_cpu_count_ms": gl_on["vis_cpu_count_ms_p50"],
    })
    cost["webgl2_readback_gpu_ms"] = cost["webgl2_render_gpu_ms_with_readback"] - cost["webgl2_render_gpu_ms_without"]
    cost.reset_index().round(3).to_csv(TAB / "rq4_visibility_feedback_cost.csv", index=False, encoding="utf-8-sig")


def e1_bytes_per_point():
    """E1: aynı LAZ'tan Potree 2 (BROTLI, eşleşen öznitelikler) ve 3D Tiles 1.1 (meshopt) çıktılarının bayt/nokta karşılaştırması."""
    dss = ["ahn4_delft", "toronto3d", "usgs3dep_sf"]
    if not all((ROOT / "data" / "potree" / f"{ds}_attr" / "metadata.json").exists() and (ROOT / "results" / "conversion" / f"{ds}.json").exists() for ds in dss):
        print("E1 atlandı: data/potree/<veri>_attr ve results/conversion/<veri>.json gerekli")
        return
    rows = []
    for ds in ["ahn4_delft", "toronto3d", "usgs3dep_sf"]:
        meta = ROOT / "results" / "metadata" / f"{ds}.json"
        if not meta.exists():
            continue
        m = json.loads(meta.read_text())
        pts = m["points"]
        conv = json.loads((ROOT / "results" / "conversion" / f"{ds}.json").read_text())
        pot = ROOT / "data" / "potree" / f"{ds}_attr"
        pbytes = sum(f.stat().st_size for f in pot.rglob("*") if f.is_file()) if pot.exists() else None
        attrs = [a["name"] for a in json.loads((pot / "metadata.json").read_text())["attributes"]] if pot.exists() else []
        rows.append({"dataset": ds, "points": pts, "laz_bytes": conv["input_bytes"], "laz_B_per_pt": conv["input_bytes"] / pts,
                     "tiles3d_bytes": m["bytes"], "tiles3d_B_per_pt": m["bytes"] / pts, "tiles3d_files": m["tiles"],
                     "potree_bytes": pbytes, "potree_B_per_pt": pbytes / pts if pbytes else None, "potree_attributes": " ".join(attrs),
                     "tiles3d_attributes": "position(quantized) color intensity classification"})
    pd.DataFrame(rows).to_csv(TAB / "e1_bytes_per_point.csv", index=False, encoding="utf-8-sig")


def last_byte_time(run_id):
    """İndirmenin bittiği an (s): CDP bayt zaman çizelgesi varsa ondan, yoksa kare meta verisindeki bayt sayacından."""
    d = RAW / "runs" / run_id
    cb = d / "cdp_bytes.json"
    if cb.exists():
        x = json.loads(cb.read_text())
        if x:
            return x[-1][0]
    rows = [json.loads(l) for l in (d / "frames.jsonl").read_text().splitlines() if l]
    rows.sort(key=lambda r: r["k"])
    last = None
    for a, b in zip(rows, rows[1:]):
        if (b.get("bytes") or 0) > (a.get("bytes") or 0):
            last = b["t"]
    return last


def external_table(df):
    """E2: CesiumJS 1.144 (aynı tileset, aynı yollar) ile istemcimizin sistem düzeyi karşılaştırması.
    Görüntü kalitesi (LPIPS) karşılaştırılamaz: Cesium renk/gölgeleme farklı; yalnızca geometri kaplaması (t50) karşılaştırılabilir."""
    ext = df[df.batch == "external"]
    if ext.empty:
        return
    ref = df[(df.batch == "main") & df.config.isin(["B2_sse", "B3_foveated", "P_full"]) & df.dataset.isin(ext.dataset.unique())]
    d = pd.concat([ext, ref]).copy()
    d["t_download_done_s"] = [last_byte_time(i) for i in d.id]
    cols = ["bytes_total", "requests", "t_download_done_s", "ttff_ms", "t_cov50_s", "fps_p50", "fps_p1", "gpu_mb_max"]
    d.groupby(["dataset", "config"])[cols].median().round(3).to_csv(TAB / "e2_cesium_vs_client.csv", encoding="utf-8-sig")
    d.pivot_table(index=["dataset", "path"], columns="config", values="bytes_total").round(0).to_csv(TAB / "e2_bytes_by_path.csv", encoding="utf-8-sig")


FINAL_CFG = ["B1_potree", "B2_sse", "B3_foveated", "B4_progs", "B5_gaze", "B6_random", "P_cal"]


def final_tables(df):
    """Kalibrasyon sonrası 5 tekrarlı sonuçlar (gece 2+). 10 Mbps: baseline r0 gece 1'den (main), r1–4 ve P_cal rep10'dan."""
    LABELS["P_cal"] = "Önerilen, kalibre (S+D+G+V)"
    SHORT["P_cal"] = "Önerilen(kal.)"
    for net, d in [("10", pd.concat([df[(df.batch == "main") & (df.config != "P_full")], df[df.batch == "rep10"]])),
                   ("5", df[df.batch == "rep5"])]:
        d = d[d.config.isin(FINAL_CFG)]
        if d.empty or "P_cal" not in set(d.config):
            continue
        tag = f"final_{net}mbps"
        summary_table(d, tag, FINAL_CFG)
        for m in ["lpips_auc", "lpips_att_auc", "t_lpips_le_0_1", "bytes_at_lpips_le_0_1"]:
            paired_stats(d, "P_cal", [c for c in FINAL_CFG if c != "P_cal"], m, f"stats_{tag}_{m}")
            for ds in sorted(d.dataset.unique()):
                paired_stats(d[d.dataset == ds], "P_cal", [c for c in FINAL_CFG if c != "P_cal"], m, f"stats_{tag}_{m}_{ds}")
        lpips_curves(d, FINAL_CFG, f"{tag}_lpips_curves")
        auc_bars(d, FINAL_CFG, f"{tag}_auc_box")
        x = d.copy()
        x["rank"] = x.groupby(["dataset", "path", "rep"])["lpips_auc"].rank()
        x.groupby(["dataset", "config"])["rank"].mean().unstack(0).round(2).to_csv(TAB / f"{tag}_mean_rank.csv", encoding="utf-8-sig")
        # tekrarlar arası değişkenlik (aynı yol/politika içinde CV)
        cv = d.groupby(["dataset", "path", "config"])["lpips_auc"].agg(lambda v: v.std() / v.mean() if len(v) > 1 else np.nan)
        cv.unstack("config").round(3).to_csv(TAB / f"{tag}_rep_cv.csv", encoding="utf-8-sig")


def rq4_v4():
    """Compute rasterizasyonu dahil render ölçümü, dGPU ve iGPU."""
    frames = []
    for name in ["render_bench_v4_dgpu", "render_bench_v4_igpu"]:
        f = RAW / f"{name}.json"
        if f.exists():
            x = pd.DataFrame(json.loads(f.read_text()))
            frames.append(x)
    if not frames:
        return
    rb = pd.concat(frames, ignore_index=True)
    rb.to_csv(TAB / "rq4_v4_render_bench.csv", index=False, encoding="utf-8-sig")
    off = rb[(rb.visibility == False) & rb.points.notna()]
    off.pivot_table(index=["gpu", "dataset", "path", "maxSSE", "points"], columns="backend", values="frame_ms_p50").round(2).to_csv(TAB / "rq4_v4_frame_ms.csv", encoding="utf-8-sig")
    rows = []
    for (gpu, ds, path, be), g in off.groupby(["gpu", "dataset", "path", "backend"]):
        g = g.sort_values("points")
        x, y = g.points.values, g.frame_ms_p50.values
        cap = None
        for i in range(len(x) - 1):
            if y[i] <= 1000 / 60 < y[i + 1]:
                cap = x[i] + (x[i + 1] - x[i]) * (1000 / 60 - y[i]) / (y[i + 1] - y[i])
        if cap is None and len(y) and y.max() <= 1000 / 60:
            cap = f">{x.max():.0f}"
        if cap is None and len(y) and y.min() > 1000 / 60:
            cap = f"<{x.min():.0f}"
        rows.append({"gpu": gpu, "dataset": ds, "path": path, "backend": be, "points_at_60fps": cap})
    pd.DataFrame(rows).to_csv(TAB / "rq4_v4_points_at_60fps.csv", index=False, encoding="utf-8-sig")
    on = rb[rb.visibility == True]
    on.groupby(["gpu", "backend"])[["vis_gpu_ms_p50", "vis_cpu_count_ms_p50"]].median().round(3).to_csv(TAB / "rq4_v4_visibility_cost.csv", encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, gpu in zip(axes, ["dgpu", "igpu"]):
        g0 = off[(off.gpu == gpu) & (off.dataset == "ahn4_delft")]
        for (path, be), g in g0.groupby(["path", "backend"]):
            g = g.sort_values("points")
            ax.plot(g.points / 1e6, g.frame_ms_p50, marker="o", ls="-" if path == "orbit" else "--", label=f"{path} {be}")
        ax.axhline(1000 / 60, ls=":", c="gray")
        ax.set_title(f"AHN4, {'GTX 1650' if gpu == 'dgpu' else 'Intel UHD'}")
        ax.set_xlabel("çizilen nokta (milyon)"); ax.set_ylabel("kare süresi p50 (ms)"); ax.grid(alpha=0.3)
    axes[1].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(FIG / "rq4_v4_frame_time.png", dpi=200); fig.savefig(FIG / "rq4_v4_frame_time.pdf"); plt.close(fig)


def igpu_table(df):
    d = df[df.batch == "igpu"]
    if d.empty:
        return
    cfg = ["B1_potree", "B2_sse", "B3_foveated", "P_cal"]
    summary_table(d, "device2_igpu_10mbps", cfg)
    for m in ["lpips_auc", "lpips_att_auc"]:
        paired_stats(d, "P_cal", ["B1_potree", "B2_sse", "B3_foveated"], m, f"stats_device2_igpu_{m}")
    d.groupby("config")[["fps_p50", "fps_p1", "vis_gpu_ms", "sched_cpu_ms", "render_gpu_ms"]].median().round(3).to_csv(TAB / "device2_igpu_system.csv", encoding="utf-8-sig")


def main():
    e1_bytes_per_point()
    df = load_runs()
    if df.empty:
        print("metrik yok")
        return
    df.to_csv(TAB / "all_runs.csv", index=False, encoding="utf-8-sig")
    main_cfg = ["B1_potree", "B2_sse", "B3_foveated", "B4_progs", "B5_gaze", "B6_random", "P_full"]
    abl_cfg = ["B2_sse", "A_S", "A_D", "A_G", "A_V", "A_allCpuV", "A_allNoBytes", "A_allStructure", "P_full"]
    for batch, cfgs, tag in [("main", main_cfg, "rq1_main_10mbps"), ("low", ["B1_potree", "B3_foveated", "P_full"], "rq1_low_5mbps")]:
        d = df[df.batch == batch]
        if d.empty:
            continue
        summary_table(d, tag, cfgs)
        for m in ["lpips_auc", "lpips_att_auc", "t_lpips_le_0_1"]:
            d.pivot_table(index=["dataset", "path"], columns="config", values=m).reindex(columns=[c for c in cfgs if c in set(d.config)]).round(3).to_csv(TAB / f"{tag}_{m}_by_path.csv", encoding="utf-8-sig")
        for metric in ["lpips_auc", "lpips_att_auc", "t_lpips_le_0_1"]:
            paired_stats(d, "P_full", [c for c in cfgs if c != "P_full"], metric, f"stats_{tag}_{metric}")
        lpips_curves(d, cfgs, f"{tag}_lpips_curves")
        auc_bars(d, cfgs, f"{tag}_auc_box")
    # Ablation: main batch'teki B2 ve P_full ile birleştirilir (aynı ağ ve tekrar)
    d = df[(df.batch == "ablation") | ((df.batch == "main") & df.config.isin(["B2_sse", "P_full"]))]
    if not d[d.batch == "ablation"].empty:
        summary_table(d, "rq2_rq3_ablation", abl_cfg)
        auc_bars(d, abl_cfg, "rq2_ablation_auc_box")
        d.pivot_table(index=["dataset", "path"], columns="config", values="lpips_auc").reindex(columns=abl_cfg).round(3).to_csv(TAB / "rq2_rq3_ablation_lpips_auc_by_path.csv", encoding="utf-8-sig")
        paired_stats(d, "P_full", [c for c in abl_cfg if c != "P_full"], "lpips_auc", "stats_rq2_ablation_lpips_auc")
        paired_stats(d, "A_allCpuV", ["P_full"], "lpips_auc", "stats_rq3_gpuV_vs_cpuV_lpips_auc")
        paired_stats(d, "A_allCpuV", ["P_full"], "lpips_att_auc", "stats_rq3_gpuV_vs_cpuV_lpips_att_auc")
    nov = df[df.batch == "novel"]
    if not nov.empty:
        d = pd.concat([nov, df[(df.batch == "main") & (df.config == "P_full")]])
        cfgs = ["P_full"] + sorted(nov.config.unique())
        summary_table(d, "novel_extensions", cfgs)
        # Referans aynı snapshot'taki N_base (v2); P_full(v1)–N_base(v2) karşılaştırması tekrarlanabilirlik ölçüsü
        others = [c for c in sorted(nov.config.unique()) if c != "N_base"]
        for m in ["lpips_auc", "lpips_att_auc", "t_lpips_le_0_1"]:
            paired_stats(d, "N_base", others, m, f"stats_novel_{m}")
        paired_stats(d, "P_full", ["N_base"], "lpips_auc", "repeatability_Pfull_v1_vs_v2")
    # Sınıf bazında PSNR (ortalama MSE'den), önerilen vs B2
    cls_cols = [c for c in df.columns if c.startswith("psnr_c")]
    if cls_cols:
        d = df[df.batch.isin(["main", "ablation", "novel", "low"])]
        d.groupby(["batch", "dataset", "config"])[cls_cols].median().round(2).to_csv(TAB / "class_psnr_median.csv", encoding="utf-8-sig")
    final_tables(df)
    igpu_table(df)
    rq4_v4()
    external_table(df)
    render_bench()
    print("tablolar:", sorted(p.name for p in TAB.glob("*.csv")))


if __name__ == "__main__":
    main()
