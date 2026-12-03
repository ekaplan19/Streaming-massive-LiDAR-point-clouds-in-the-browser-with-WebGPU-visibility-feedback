"""Regenerates the numeric content of Tables 1-9 of the manuscript.

Inputs : paper/build/stats.json (from paper/build_stats.py), results/tables/all_runs.csv,
         results/metadata/*.json, results/raw/render_bench_v4_{dgpu,igpu}.json
Outputs: paper/build/tables/table{1..9}.csv and paper/build/tables/text_numbers.json

Table numbers follow the submitted manuscript. Every cell is formatted as printed in the paper, so the
output can be compared with the PDF line by line. Usage: python paper/paper_tables.py
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "paper" / "build"
OUT = B / "tables"
OUT.mkdir(parents=True, exist_ok=True)
S = json.loads((B / "stats.json").read_text())
d = pd.read_csv(ROOT / "results" / "tables" / "all_runs.csv")

CFG = ["B1_potree", "B2_sse", "B3_foveated", "B4_progs", "B5_gaze", "B6_random", "P_cal"]
SHORT = {"B1_potree": "B1", "B2_sse": "B2", "B3_foveated": "B3", "B4_progs": "B4", "B5_gaze": "B5", "B6_random": "B6", "P_cal": "Proposed"}
DS = ["ahn4_delft", "toronto3d", "usgs3dep_sf"]
DSN = {"ahn4_delft": "AHN4", "toronto3d": "Toronto-3D", "usgs3dep_sf": "3DEP SF"}
NETS = [("10", "40"), ("5", "150")]

# Same run selection as paper/build_stats.py
final = {
    "10": pd.concat([d[(d.batch == "main") & (d.config != "P_full")], d[d.batch == "rep10"]]),
    "5": d[d.batch == "rep5"],
}
final = {k: v[v.config.isin(CFG)] for k, v in final.items()}


def fp(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "–"
    if p < 0.001:
        return "<0.001"
    if p < 0.1:
        return f"{p:.3f}"
    return f"{p:.2f}"


def cmed(s):
    """Censoring-aware median: runs that never reach the threshold count as +inf."""
    return float(np.median(s.fillna(np.inf).values))


def fmt_cmed_s(m):
    return ">60" if math.isinf(m) else f"{m:.1f}"


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


TABLES = {}


def emit(num, title, head, rows):
    df = pd.DataFrame(rows, columns=head)
    df.to_csv(OUT / f"table{num}.csv", index=False, encoding="utf-8-sig")
    TABLES[num] = (title, df)


# Table 1: datasets (from the tileset metadata written by pipeline/tile_metadata.mjs)
info = {
    "ahn4_delft": ("AHN4 Delft, GeoTiles 37EN1_01 (1 × 1.25 km)", "Test"),
    "toronto3d": ("Toronto-3D, sections L001 to L004", "Test"),
    "usgs3dep_sf": ("USGS 3DEP CA_SanFrancisco_1_B23, 500 × 500 m", "Test"),
    "ahn4_calib": ("AHN4 Delft, GeoTiles 37EN1_02", "Calibration"),
}
rows = []
for ds in DS + ["ahn4_calib"]:
    m = S["datasets"][ds]
    rows.append([info[ds][0], f"{m['points'] / 1e6:.1f}", f"{m['tiles']:,}", f"{m['bytes'] / 1e6:.1f}", info[ds][1]])
emit(1, "Open LiDAR datasets and their experimental role", ["Dataset", "Points (M)", "Tiles", "Payload (MB)", "Role"], rows)

# Table 2: render benchmark, GTX 1650, vsync off
rb = pd.DataFrame(S["render_dgpu"])
r = rb[rb.visibility == False]


def ms(g, be):
    ok = be in g.index and g.loc[be, "frame_ms_p50"] is not None and not pd.isna(g.loc[be, "frame_ms_p50"])
    return float(g.loc[be, "frame_ms_p50"]) if ok else None


def cap60(ds, path, be):
    """Point count at 16.7 ms, linear interpolation between neighbouring SSE levels."""
    g = r[(r.dataset == ds) & (r.path == path) & (r.backend == be)].dropna(subset=["frame_ms_p50", "points"]).sort_values("points")
    x, y = g.points.values, g.frame_ms_p50.values
    for i in range(len(x) - 1):
        if y[i] <= 1000 / 60 < y[i + 1]:
            return x[i] + (x[i + 1] - x[i]) * (1000 / 60 - y[i]) / (y[i + 1] - y[i])
    return None


rows = []
for ds, path, label in [("ahn4_delft", "orbit", "AHN4 orbit"), ("ahn4_delft", "flyover", "AHN4 flyover"), ("toronto3d", "pan", "Toronto-3D pan")]:
    for sse in [16, 8, 4, 2, 1]:
        g = r[(r.dataset == ds) & (r.path == path) & (r.maxSSE == sse)].set_index("backend")
        sp, cp, gl = ms(g, "webgpu"), ms(g, "webgpu-compute"), ms(g, "webgl2")
        rows.append([f"{label}, SSE {sse}", f"{g.loc['webgpu-compute', 'points'] / 1e6:.2f}",
                     "n/r" if sp is None else f"{sp:.1f}", f"{cp:.1f}", f"{gl:.1f}", f"{gl / cp:.2f}×"])
for path in ["orbit", "flyover"]:
    c = {be: cap60("ahn4_delft", path, be) for be in ["webgpu", "webgpu-compute", "webgl2"]}
    rows.append([f"Interpolated capacity at 16.7 ms, AHN4 {path} (M points)", "", f"{c['webgpu'] / 1e6:.2f}",
                 f"{c['webgpu-compute'] / 1e6:.2f}", f"{c['webgl2'] / 1e6:.2f}", f"{c['webgpu-compute'] / c['webgl2']:.2f}×"])
emit(2, "Median frame time at fixed poses on the GTX 1650 (vertical synchronization off)",
     ["Pose and SSE threshold", "Points (M)", "WebGPU sprite (ms)", "WebGPU compute (ms)", "WebGL2 points (ms)", "Compute speed up vs WebGL2"], rows)

# Table 3: visibility feedback cost
vis_stream = [S["final"][n]["by_dataset"][ds]["P_cal"]["vis_ms"] for n in ["10", "5"] for ds in DS]
ri = pd.DataFrame(S["render_igpu"])
gl_i = ri[(ri.visibility == True) & (ri.backend == "webgl2")].vis_cpu_count_ms_p50.dropna()
gl_d = rb[(rb.visibility == True) & (rb.backend == "webgl2")].vis_cpu_count_ms_p50.dropna()
gp_d = rb[(rb.visibility == True) & rb.backend.isin(["webgpu", "webgpu-compute"])].vis_gpu_ms_p50.dropna()
rows = [["WebGPU visibility and void pass, render benchmark", "GTX 1650", "Median", f"{gp_d.median():.2f} ms", "GPU time"],
        ["WebGPU pass in streaming runs", "GTX 1650", "Per run median, range over dataset and profile",
         f"{min(vis_stream):.2f} to {max(vis_stream):.2f} ms", "GPU time"],
        ["WebGPU pass in streaming runs", "Intel UHD", "Median", f"{S['igpu']['P_cal']['vis_ms']:.2f} ms", "GPU time"],
        ["WebGL2 identifier buffer to PBO, fence, CPU counting", "GTX 1650", "Median", f"{gl_d.median():.2f} ms", "Main thread CPU time"],
        ["WebGL2 identifier buffer to PBO, fence, CPU counting", "Intel UHD", f"Median of {len(gl_i)} (maximum {gl_i.max() / 1000:.1f} s)",
         f"{gl_i.median():.0f} ms", "Main thread CPU time"]]
emit(3, "Cost of per tile visibility counts at 1280 × 720", ["Method", "Device", "Statistic", "Cost per frame", "Resource"], rows)

# Tables 4 and 5: policy summaries
NAME = {"B1_potree": "B1 Potree style (pixel radius)", "B2_sse": "B2 SSE (3D Tiles default)", "B3_foveated": "B3 SSE with screen centre foveation",
        "B4_progs": "B4 SSE × (1 + D), PRoGS style", "B5_gaze": "B5 SSE × G, attention only", "B6_random": "B6 Random order", "P_cal": "Proposed"}
for num, (net, rtt) in zip([4, 5], NETS):
    x = final[net]
    rows = []
    for c in CFG:
        g = x[x.config == c]
        k, n = int(g.t_lpips_le_0_1.notna().sum()), len(g)
        lo, hi = wilson(k, n)
        mb = cmed(g.bytes_at_lpips_le_0_1 / 1e6)
        rows.append([NAME[c], f"{g.lpips_auc.median():.2f} [{g.lpips_auc.quantile(.25):.2f}–{g.lpips_auc.quantile(.75):.2f}]",
                     f"{g.lpips_att_auc.median():.2f}", fmt_cmed_s(cmed(g.t_lpips_le_0_1)), "n/a" if math.isinf(mb) else f"{mb:.1f}",
                     f"{k}/{n} ({100 * lo:.0f} to {100 * hi:.0f}%)", f"{g.ttff_ms.median():.0f}", f"{g.bytes_total.median() / 1e6:.1f}"])
    emit(num, f"Policy comparison at {net} Mbps/{rtt} ms RTT ({len(x[x.config == 'P_cal'])} runs per policy)",
         ["Policy", "LPIPS AUC, median [IQR]", "Gaze AUC", "t0.1 (s)", "Bytes to threshold (MB)", "Success, n/75 (95% CI)", "TTFF (ms)", "Total (MB)"], rows)

# Table 6: paired comparisons, pooled
rows = []
for net, rtt in NETS:
    rows.append([f"{net} Mbps/{rtt} ms RTT"] + [""] * 9)
    tb = S["final"][net]
    for i, c in enumerate(CFG[:-1]):
        a, g = tb["tests"]["lpips_auc"][i], tb["tests"]["lpips_att_auc"][i]
        t, by = tb["tests_censored"]["t_lpips_le_0_1"][i], tb["tests_censored"]["bytes_at_lpips_le_0_1"][i]
        rows.append([SHORT[c], f"{a['better']}/{a['worse']}", fp(a["p_holm"]), f"{a['r']:+.2f}".replace("-", "−"),
                     f"{g['better']}/{g['worse']}", fp(g["p_holm"]), f"{t['better']}/{t['worse']}/{t['ties']}", fp(t["p_sign_holm"]),
                     f"{by['better']}/{by['worse']}/{by['ties']}", fp(by["p_sign_holm"])])
emit(6, "Paired comparisons of the proposed policy with each baseline (n = 75 pairs)",
     ["Baseline", "AUC better/worse", "pH", "r", "Gaze AUC better/worse", "pH", "t0.1 earlier/later/tied", "pH", "Bytes fewer/more/tied", "pH"], rows)


# Table 7: AUC per dataset
def mark(t):
    if t["p_holm"] < 0.05:
        return " ▲" if t["better"] > t["worse"] else " ▼"
    return ""


rows = []
for i, c in enumerate(CFG[:-1]):
    row = [SHORT[c]]
    for net, _ in NETS:
        for ds in DS:
            t = S["final"][net]["tests_by_dataset"][ds]["lpips_auc"][i]
            row.append(f"{t['better']}/{t['worse']} ({fp(t['p_holm'])}){mark(t)}")
    rows.append(row)
rows.append(["Mean rank, proposed"] + [f"{S['final'][n]['mean_rank'][ds]['P_cal']:.2f}" for n, _ in NETS for ds in DS])
rows.append(["Best mean rank"] + [f"{SHORT[min(S['final'][n]['mean_rank'][ds], key=S['final'][n]['mean_rank'][ds].get)]} "
                                  f"({min(S['final'][n]['mean_rank'][ds].values()):.2f})" for n, _ in NETS for ds in DS])
head = ["Baseline"] + [f"{DSN[ds]}, {n} Mbps" for n, _ in NETS for ds in DS]
emit(7, "LPIPS time integral per dataset: pairs in which the proposed policy is better/worse (Holm adjusted p)", head, rows)

# Table 8: time to LPIPS <= 0.1 per dataset (censoring-aware median, successful runs of 25)
NAME8 = {"B1_potree": "B1 Potree style", "B2_sse": "B2 SSE", "B3_foveated": "B3 SSE with foveation", "B4_progs": "B4 SSE × (1 + D)",
         "B5_gaze": "B5 SSE × G", "B6_random": "B6 Random", "P_cal": "Proposed"}
rows = []
for c in CFG:
    row = [NAME8[c]]
    for net, _ in NETS:
        for ds in DS:
            g = final[net][(final[net].dataset == ds) & (final[net].config == c)]
            row.append(f"{fmt_cmed_s(cmed(g.t_lpips_le_0_1))} ({g.t_lpips_le_0_1.notna().sum()})")
    rows.append(row)
emit(8, "Time to reach LPIPS ≤ 0.1 per dataset: censoring aware median in seconds (successful runs of 25)",
     ["Policy"] + head[1:], rows)

# Table 9: exploratory ablation (single repetition, client v1)
AB = [("B2_sse", "Baseline SSE (B2)", "None"), ("A_S", "+ Semantic S, structure profile", "CPU (V = 1)"), ("A_D", "+ Detail D", "CPU (V = 1)"),
      ("A_G", "+ Attention G", "CPU (V = 1)"), ("A_allCpuV", "All terms, V = 1", "CPU (V = 1)"), ("A_V", "Only GPU measured V", "GPU feedback"),
      ("P_full", "Proposed full model", "GPU feedback"), ("A_allNoBytes", "All terms, no bytes division", "GPU feedback"),
      ("A_allStructure", "All terms, structure profile", "GPU feedback")]
rows = []
for k, lab, v in AB:
    a = S["ablation"][k]

    def t01(ds, a=a):
        x = a[ds]
        return f"{x['t01']:.1f} ({x['reached']}/5)" if x["t01"] is not None else f">60 ({x['reached']}/5)"
    rows.append([lab, v, f"{a['ahn4_delft']['auc']:.2f}", f"{a['toronto3d']['auc']:.2f}", f"{a['pooled_auc']:.2f}", t01("ahn4_delft"), t01("toronto3d")])
emit(9, "Exploratory component ablation at 10 Mbps (single repetition, 10 pairs)",
     ["Variant", "Visibility mode", "AUC AHN4", "AUC Toronto-3D", "AUC pooled", "t0.1 AHN4 (s)", "t0.1 Toronto-3D (s)"], rows)

# Numbers quoted in Section 4 / 5.4 of the text (client build check and repeatability)
a = d[(d.batch == "main") & (d.config != "P_full")].set_index(["config", "dataset", "path"]).lpips_auc
b = d[(d.batch == "rep10") & (d.config != "P_cal")].groupby(["config", "dataset", "path"]).lpips_auc.median()
j = pd.concat([a.rename("v1"), b.rename("v3")], axis=1).dropna()
text = {
    "run_counts_by_batch": {k: int(v) for k, v in d.batch.value_counts().items()},
    "total_runs": int(len(d)),
    "v1_baselines_vs_later_reps": {"n": int(len(j)), "median_abs_diff_auc": round(float((j.v1 - j.v3).abs().median()), 3),
                                   "median_rel_diff_pct": round(float(100 * ((j.v1 - j.v3).abs() / j.v3).median()), 2)},
    "repeatability_v1_vs_v2": S["repeatability"],
}
(OUT / "text_numbers.json").write_text(json.dumps(text, indent=1), encoding="utf-8")

print("tables written:", ", ".join(f"table{n}.csv" for n in sorted(TABLES)), "->", OUT.relative_to(ROOT))
