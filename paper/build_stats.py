"""Makale için tüm sayıları ham koşu tablosundan (results/tables/all_runs.csv) yeniden hesaplar.

Çıktı: paper/build/stats.json  (metin ve tablolar yalnızca buradan beslenir)

Kurallar:
  * 10 Mbps son set: gece-1 baseline'ları (batch=main, P_full hariç) + rep10 (r1–4 baseline'lar, r0–4 P_cal).
  * 5 Mbps son set: rep5.
  * Eşleştirme anahtarı: (veri seti, yol, tekrar). Referans: önerilen (P_cal).
  * LPIPS-AUC ve dikkat-AUC: Wilcoxon signed-rank (sıfır farklar atılır), Holm (aile: 6 karşılaştırma),
    eşleştirilmiş rank-biserial r (pozitif = önerilen lehine, düşük metrik iyi).
  * t0.1 ve bayt@0.1: 60 s içinde ulaşılmayan koşu "sansürlü, daha kötü" sayılır. İşaret testi (binom),
    Holm; ayrıca yalnız iki tarafın da ulaştığı çiftlerde Wilcoxon (eski analizle karşılaştırma için).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "build"
OUT.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(ROOT / "results" / "tables" / "all_runs.csv")
CFG = ["B1_potree", "B2_sse", "B3_foveated", "B4_progs", "B5_gaze", "B6_random", "P_cal"]
DS = ["ahn4_delft", "toronto3d", "usgs3dep_sf"]
KEY = ["dataset", "path", "rep"]

final = {
    "10": pd.concat([d[(d.batch == "main") & (d.config != "P_full")], d[d.batch == "rep10"]]),
    "5": d[d.batch == "rep5"],
}
for k in final:
    final[k] = final[k][final[k].config.isin(CFG)].copy()


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, idx in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[idx]))
        adj[idx] = run
    return adj


def rrb(diff):
    nz = diff[diff != 0]
    if len(nz) == 0:
        return 0.0
    ranks = pd.Series(np.abs(nz)).rank().values
    tp, tn = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    return float((tp - tn) / (tp + tn))


def auc_tests(x, metric):
    """Önerilene karşı Wilcoxon; diff = diğer − önerilen (pozitif = önerilen iyi)."""
    a = x[x.config == "P_cal"].set_index(KEY)[metric]
    rows = []
    for c in CFG[:-1]:
        b = x[x.config == c].set_index(KEY)[metric]
        j = pd.concat([a.rename("p"), b.rename("o")], axis=1).dropna()
        diff = (j.o - j.p).values
        try:
            p = wilcoxon(j.p, j.o, zero_method="wilcox").pvalue
        except ValueError:
            p = 1.0
        rows.append({"other": c, "n": int(len(j)), "better": int((diff > 0).sum()), "worse": int((diff < 0).sum()),
                     "ties": int((diff == 0).sum()), "p": float(p), "r": rrb(diff),
                     "med_p": float(j.p.median()), "med_o": float(j.o.median())})
    adj = holm([r["p"] for r in rows])
    for r, h in zip(rows, adj):
        r["p_holm"] = float(h)
    return rows


def censored_tests(x, metric):
    """t0.1 / bayt@0.1: ulaşılmayan = +inf (sansürlü, daha kötü). İşaret testi + Holm.
    Ek olarak: iki tarafın da ulaştığı çiftlerde Wilcoxon (eski, iyimser analiz)."""
    a = x[x.config == "P_cal"].set_index(KEY)[metric]
    rows = []
    for c in CFG[:-1]:
        b = x[x.config == c].set_index(KEY)[metric]
        j = pd.concat([a.rename("p"), b.rename("o")], axis=1)
        j = j.loc[a.index.intersection(b.index)]
        pv = j.p.fillna(np.inf).values
        ov = j.o.fillna(np.inf).values
        better = int(((pv < ov)).sum())
        worse = int(((pv > ov)).sum())
        ties = int(len(j) - better - worse)
        p_sign = binomtest(better, better + worse, 0.5).pvalue if better + worse > 0 else 1.0
        both = j.dropna()
        try:
            p_w = wilcoxon(both.p, both.o, zero_method="wilcox").pvalue
        except ValueError:
            p_w = 1.0
        rows.append({"other": c, "n": int(len(j)), "better": better, "worse": worse, "ties": ties, "p_sign": float(p_sign),
                     "n_both": int(len(both)), "p_wilcox_both": float(p_w), "r_both": rrb((both.o - both.p).values)})
    adj = holm([r["p_sign"] for r in rows])
    adj2 = holm([r["p_wilcox_both"] for r in rows])
    for r, h, h2 in zip(rows, adj, adj2):
        r["p_sign_holm"] = float(h)
        r["p_wilcox_both_holm"] = float(h2)
    return rows


def summary(x):
    out = {}
    for c in CFG:
        g = x[x.config == c]
        out[c] = {
            "n": int(len(g)),
            "lpips_auc": float(g.lpips_auc.median()),
            "lpips_auc_q1": float(g.lpips_auc.quantile(.25)), "lpips_auc_q3": float(g.lpips_auc.quantile(.75)),
            "lpips_att_auc": float(g.lpips_att_auc.median()),
            "t01": float(g.t_lpips_le_0_1.median()) if g.t_lpips_le_0_1.notna().any() else None,
            "mb01": float(g.bytes_at_lpips_le_0_1.median() / 1e6) if g.bytes_at_lpips_le_0_1.notna().any() else None,
            "reached": int(g.t_lpips_le_0_1.notna().sum()),
            "ttff_ms": float(g.ttff_ms.median()),
            "t_cov50": float(g.t_cov50_s.median()),
            "ssim": float(g.ssim_mean.median()),
            "mb_total": float(g.bytes_total.median() / 1e6),
            "fps_p50": float(g.fps_p50.median()), "fps_p1": float(g.fps_p1.median()),
            "sched_ms": float(g.sched_cpu_ms.median()), "vis_ms": float(g.vis_gpu_ms.median()),
            "gpu_mb": float(g.gpu_mb_max.median()),
        }
    return out


def mean_rank(x):
    y = x.copy()
    y["rk"] = y.groupby(KEY)["lpips_auc"].rank()
    return {ds: {c: float(v) for c, v in y[y.dataset == ds].groupby("config").rk.mean().items()} for ds in DS}


S = {"final": {}}
for net, x in final.items():
    blk = {"pooled": summary(x), "by_dataset": {ds: summary(x[x.dataset == ds]) for ds in DS},
           "tests": {m: auc_tests(x, m) for m in ["lpips_auc", "lpips_att_auc"]},
           "tests_censored": {m: censored_tests(x, m) for m in ["t_lpips_le_0_1", "bytes_at_lpips_le_0_1"]},
           "tests_by_dataset": {ds: {"lpips_auc": auc_tests(x[x.dataset == ds], "lpips_auc"),
                                     "t_lpips_le_0_1": censored_tests(x[x.dataset == ds], "t_lpips_le_0_1"),
                                     "bytes_at_lpips_le_0_1": censored_tests(x[x.dataset == ds], "bytes_at_lpips_le_0_1")} for ds in DS},
           "mean_rank": mean_rank(x),
           "rep_cv": float(x.groupby(["dataset", "path", "config"]).lpips_auc.agg(lambda v: v.std() / v.mean()).median()),
           "n_runs": int(len(x))}
    S["final"][net] = blk

# Ablation (tek tekrar, AHN4 + Toronto, 10 Mbps, istemci v1)
ab = pd.concat([d[d.batch == "ablation"], d[(d.batch == "main") & d.config.isin(["B2_sse", "P_full"]) & d.dataset.isin(["ahn4_delft", "toronto3d"])]])
ABL = ["B2_sse", "A_S", "A_D", "A_G", "A_allCpuV", "A_V", "P_full", "A_allNoBytes", "A_allStructure"]
S["ablation"] = {}
for c in ABL:
    row = {}
    for ds in ["ahn4_delft", "toronto3d"]:
        g = ab[(ab.config == c) & (ab.dataset == ds)]
        # Tablo 8 ile aynı kural: eşiğe ulaşamayan koşu +inf sayılır (sansürlü medyan); yarıdan fazlası sansürlüyse None (">60")
        t = float(np.median(g.t_lpips_le_0_1.fillna(np.inf).values))
        row[ds] = {"auc": float(g.lpips_auc.median()), "t01": None if np.isinf(t) else t,
                   "reached": int(g.t_lpips_le_0_1.notna().sum()), "n": int(len(g))}
    g = ab[ab.config == c]
    row["pooled_auc"] = float(g.lpips_auc.median())
    S["ablation"][c] = row
a = ab[ab.config == "P_full"].set_index(KEY)
abt = []
for c in ABL:
    if c == "P_full":
        continue
    b = ab[ab.config == c].set_index(KEY)
    j = pd.concat([a.lpips_auc.rename("p"), b.lpips_auc.rename("o")], axis=1).dropna()
    try:
        p = wilcoxon(j.p, j.o).pvalue
    except ValueError:
        p = 1.0
    abt.append({"other": c, "n": int(len(j)), "p": float(p)})
for r, h in zip(abt, holm([r["p"] for r in abt])):
    r["p_holm"] = float(h)
S["ablation_tests"] = abt

# Uzantılar (tek tekrar, istemci v2, AHN4 + Toronto)
nv = d[d.batch == "novel"]
ext = {}
for c in ["N_base", "N_predict", "N_holes"]:
    g = nv[nv.config == c]
    ext[c] = {"pooled_auc": float(g.lpips_auc.median()), "pooled_att": float(g.lpips_att_auc.median()),
              **{ds: float(g[g.dataset == ds].lpips_auc.median()) for ds in ["ahn4_delft", "toronto3d"]}}
base = nv[nv.config == "N_base"].set_index(KEY)
et = []
for c in ["N_predict", "N_holes"]:
    b = nv[nv.config == c].set_index(KEY)
    for m in ["lpips_auc", "lpips_att_auc"]:
        j = pd.concat([base[m].rename("p"), b[m].rename("o")], axis=1).dropna()
        diff = (j.p - j.o).values  # pozitif = uzantı iyi
        et.append({"ext": c, "metric": m, "n": int(len(j)), "ext_better": int((diff > 0).sum()), "p": float(wilcoxon(j.p, j.o).pvalue)})
for m in ["lpips_auc", "lpips_att_auc"]:
    sub = [r for r in et if r["metric"] == m]
    for r, h in zip(sub, holm([r["p"] for r in sub])):
        r["p_holm"] = float(h)
S["extensions"] = {"medians": ext, "tests": et}

# Tekrarlanabilirlik: aynı yöntem, istemci v1 (main P_full) ve v2 (novel N_base)
v1 = d[(d.batch == "main") & (d.config == "P_full") & d.dataset.isin(["ahn4_delft", "toronto3d"])].set_index(KEY).lpips_auc
v2 = d[(d.batch == "novel") & (d.config == "N_base")].set_index(KEY).lpips_auc
j = pd.concat([v1.rename("a"), v2.rename("b")], axis=1).dropna()
S["repeatability"] = {"n": int(len(j)), "median_diff": float((j.b - j.a).median()), "p": float(wilcoxon(j.a, j.b).pvalue)}

# iGPU (ikinci cihaz)
ig = d[d.batch == "igpu"]
S["igpu"] = {c: {"auc": float(ig[ig.config == c].lpips_auc.median()), "fps_p50": float(ig[ig.config == c].fps_p50.median()),
                 "vis_ms": float(ig[ig.config == c].vis_gpu_ms.median()), "n": int((ig.config == c).sum())}
             for c in ["B1_potree", "B2_sse", "B3_foveated", "P_cal"]}
pa = ig[ig.config == "P_cal"].set_index(KEY).lpips_auc
it = []
for c in ["B1_potree", "B2_sse", "B3_foveated"]:
    b = ig[ig.config == c].set_index(KEY).lpips_auc
    jj = pd.concat([pa.rename("p"), b.rename("o")], axis=1).dropna()
    diff = (jj.o - jj.p).values
    it.append({"other": c, "n": int(len(jj)), "better": int((diff > 0).sum()), "p": float(wilcoxon(jj.p, jj.o).pvalue)})
for r, h in zip(it, holm([r["p"] for r in it])):
    r["p_holm"] = float(h)
S["igpu_tests"] = it

# Kalibrasyon
S["calibration"] = json.loads((ROOT / "results" / "calibration.json").read_text())

# Render ölçümleri (v4, dGPU ve iGPU)
rb = pd.DataFrame(json.loads((ROOT / "results" / "raw" / "render_bench_v4_dgpu.json").read_text()))
rbi = pd.DataFrame(json.loads((ROOT / "results" / "raw" / "render_bench_v4_igpu.json").read_text()))
S["render_dgpu"] = rb.where(pd.notna(rb), None).to_dict(orient="records")
S["render_igpu"] = rbi.where(pd.notna(rbi), None).to_dict(orient="records")
q = pd.read_csv(ROOT / "results" / "tables" / "rq4_render_quality_render_bench_v4_dgpu.csv")
S["render_quality"] = {be: {"lpips": float(g.lpips_vs_sprite.median()), "cov": float(g.coverage_ratio_vs_sprite.median())} for be, g in q.groupby("backend")}

# Veri setleri
S["datasets"] = {ds: json.loads((ROOT / "results" / "metadata" / f"{ds}.json").read_text()) for ds in DS + ["ahn4_calib"]}
S["counts"] = d.groupby("batch").size().to_dict()

(OUT / "stats.json").write_text(json.dumps(S, indent=1, default=float))
print("stats.json yazıldı")
