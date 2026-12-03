"""Makale şekilleri (İngilizce etiketler). Çıktı: paper/build/fig_*.svg
Renkler: kategorik slot 1–3 (blue, orange, aqua; all-pairs doğrulandı) + nötr griler + önerilen için mürekkep siyahı.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRL = "tr" in sys.argv  # Türkçe etiketler, çıktılar fig_*_tr.*
TRM = {"B1 Potree (pixel radius)": "B1 Potree (piksel yarıçapı)", "B4 SSE×D (PRoGS-style)": "B4 SSE×D (PRoGS tarzı)",
       "B5 SSE×G (gaze only)": "B5 SSE×G (yalnızca bakış)", "B6 Random": "B6 Rastgele", "Proposed": "Önerilen", "Prop.": "Öner.",
       "WebGPU compute rasterizer": "WebGPU compute rasterleştirici", "WebGPU sprite (6 vertices/point)": "WebGPU sprite (nokta başına 6 köşe)",
       "Points drawn (millions)": "Çizilen nokta (milyon)", "Frame time, median (ms)": "Kare süresi, medyan (ms)", "Time (s)": "Zaman (s)",
       "LPIPS (median of 25 runs)": "LPIPS (25 koşunun medyanı)", "Share of runs with LPIPS ≤ 0.1": "LPIPS ≤ 0.1 olan koşu oranı",
       "AHN4, orbit pose": "AHN4, orbit pozu", "AHN4, flyover pose": "AHN4, flyover pozu", "Toronto-3D, pan pose": "Toronto-3D, pan pozu"}


def T(t):
    return TRM.get(t, t) if TRL else t
OUT = ROOT / "paper" / "build"
RAW = ROOT / "results" / "raw" / "runs"
plt.rcParams.update({
    "svg.fonttype": "none", "font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#898781", "axes.linewidth": 0.6, "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.labelcolor": "#0b0b0b", "grid.color": "#e6e5e1", "grid.linewidth": 0.5,
})

INK, BLUE, ORANGE, AQUA = "#0b0b0b", "#2a78d6", "#eb6834", "#1baf7a"
STYLE = {  # renk varlığı izler, sırayı değil; griler çizgi deseniyle ikincil kodlanır
    "B1_potree": dict(color=BLUE, ls="-", lw=1.2, label="B1 Potree (pixel radius)"),
    "B2_sse": dict(color=ORANGE, ls="-", lw=1.2, label="B2 SSE"),
    "B3_foveated": dict(color=AQUA, ls="-", lw=1.2, label="B3 SSE + foveation"),
    "B4_progs": dict(color="#52514e", ls=(0, (4, 2)), lw=1.0, label="B4 SSE×D (PRoGS-style)"),
    "B5_gaze": dict(color="#898781", ls=(0, (5, 1.5, 1, 1.5)), lw=1.0, label="B5 SSE×G (gaze only)"),
    "B6_random": dict(color="#b5b3ad", ls=(0, (1, 1.5)), lw=1.0, label="B6 Random"),
    "P_cal": dict(color=INK, ls="-", lw=2.0, label="Proposed"),
}
for _v in STYLE.values():
    _v["label"] = T(_v["label"])
ORDER = ["B1_potree", "B2_sse", "B3_foveated", "B4_progs", "B5_gaze", "B6_random", "P_cal"]
SHORT = {"B1_potree": "B1", "B2_sse": "B2", "B3_foveated": "B3", "B4_progs": "B4", "B5_gaze": "B5", "B6_random": "B6", "P_cal": T("Prop.")}
DSN = {"ahn4_delft": "AHN4 Delft (ALS)", "toronto3d": "Toronto-3D (MLS)", "usgs3dep_sf": "3DEP San Francisco (ALS)"}
DS = list(DSN)

d = pd.read_csv(ROOT / "results" / "tables" / "all_runs.csv")
final = {
    "10": pd.concat([d[(d.batch == "main") & (d.config != "P_full")], d[d.batch == "rep10"]]),
    "5": d[d.batch == "rep5"],
}
final = {k: v[v.config.isin(ORDER)] for k, v in final.items()}


def save(fig, name):
    name = name + ("_tr" if TRL else "")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# --- Şekil: render ölçeklenmesi (GTX 1650, vsync kapalı)
rb = pd.DataFrame(json.loads((ROOT / "results" / "raw" / "render_bench_v4_dgpu.json").read_text()))
rb = rb[(rb.visibility == False) & rb.points.notna() & rb.frame_ms_p50.notna()]
BE = {"webgpu-compute": dict(color=BLUE, marker="o", label="WebGPU compute rasterizer"),
      "webgl2": dict(color=ORANGE, marker="s", label="WebGL2 gl.POINTS"),
      "webgpu": dict(color=AQUA, marker="^", label="WebGPU sprite (6 vertices/point)")}
for _v in BE.values():
    _v["label"] = T(_v["label"])
cases = [("ahn4_delft", "orbit", "AHN4, orbit pose"), ("ahn4_delft", "flyover", "AHN4, flyover pose"), ("toronto3d", "pan", "Toronto-3D, pan pose")]
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3), sharey=True)
for ax, (ds, p, title) in zip(axes, cases):
    for be, st in BE.items():
        g = rb[(rb.dataset == ds) & (rb.path == p) & (rb.backend == be)].sort_values("points")
        ax.plot(g.points / 1e6, g.frame_ms_p50, color=st["color"], marker=st["marker"], ms=4, lw=1.4, label=st["label"],
                markeredgecolor="white", markeredgewidth=0.6)
    ax.axhline(1000 / 60, color="#898781", ls=(0, (3, 2)), lw=0.8)
    ax.set_title(T(title))
    ax.set_xlabel(T("Points drawn (millions)"))
    ax.grid(True, axis="y")
axes[0].set_ylabel(T("Frame time, median (ms)"))
axes[2].text(4.02, 1000 / 60 + 1.0, "16.7 ms = 60 FPS", color="#52514e", fontsize=6.5)
axes[2].legend(loc="upper left", frameon=False)
save(fig, "fig_render")


# --- Tek sütunluk render şekli (orijinal tasarımdaki gibi tek panel): renk = renderer, çizgi/işaret = poz
POSE = {("ahn4_delft", "orbit"): ("-", "o", "AHN4 orbit"), ("ahn4_delft", "flyover"): ("--", "s", "AHN4 flyover"), ("toronto3d", "pan"): (":", "^", "Toronto-3D pan")}
fig, ax = plt.subplots(figsize=(3.35, 2.45))
for be, st in BE.items():
    for (ds, p), (ls, mk, lab) in POSE.items():
        g = rb[(rb.dataset == ds) & (rb.path == p) & (rb.backend == be)].sort_values("points")
        ax.plot(g.points / 1e6, g.frame_ms_p50, color=st["color"], ls=ls, marker=mk, ms=3.2, lw=1.2,
                markeredgecolor="white", markeredgewidth=0.4)
ax.axhline(1000 / 60, color="#898781", ls=(0, (3, 2)), lw=0.8)
ax.text(27.2, 1000 / 60 + 1.0, "60 FPS", color="#52514e", fontsize=6.3, ha="right")
ax.set_xlabel(T("Points drawn (millions)"))
ax.set_ylabel(T("Frame time, median (ms)"))
ax.grid(True, axis="y")
from matplotlib.lines import Line2D
h1 = [Line2D([0], [0], color=st["color"], lw=1.6, label=st["label"].replace(" (6 vertices/point)", "").replace(" (nokta başına 6 köşe)", "")) for st in BE.values()]
h2 = [Line2D([0], [0], color="#52514e", ls=ls, marker=mk, ms=3.2, lw=1.0, label=lab) for ls, mk, lab in POSE.values()]
l1 = ax.legend(handles=h1, loc="upper left", frameon=False, fontsize=6.3)
ax.add_artist(l1)
ax.legend(handles=h2, loc="lower right", frameon=False, fontsize=6.3)
save(fig, "fig_render_col")

# --- LPIPS-zaman eğrileri
def curves(net):
    x = final[net]
    out = {}
    for (ds, c), g in x.groupby(["dataset", "config"]):
        ser = []
        for rid in g.id:
            f = RAW / rid / "frames_metrics.csv"
            if f.exists():
                ser.append(pd.read_csv(f).set_index("t")["lpips"])
        out[(ds, c)] = pd.concat(ser, axis=1).median(axis=1)
    return out


for net in ["10", "5"]:
    cv = curves(net)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.75), sharey=True)
    for ax, ds in zip(axes, DS):
        for c in ORDER:
            s = cv[(ds, c)]
            st = STYLE[c]
            ax.plot(s.index, s.values, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"], zorder=3 if c == "P_cal" else 2)
        ax.axhline(0.1, color="#898781", ls=(0, (3, 2)), lw=0.7)
        ax.set_title(DSN[ds])
        ax.set_xlabel(T("Time (s)"))
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 0.9)
        ax.grid(True, axis="y")
    axes[0].set_ylabel(T("LPIPS (median of 25 runs)"))
    h, l = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.31, wspace=0.12)
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save(fig, f"fig_lpips_{net}")

# --- LPIPS-AUC kutu grafikleri (2 satır: 10 ve 5 Mbps)
fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.1))
for r, net in enumerate(["10", "5"]):
    x = final[net]
    for ax, ds in zip(axes[r], DS):
        data = [x[(x.dataset == ds) & (x.config == c)].lpips_auc.values for c in ORDER]
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                        flierprops=dict(marker="o", ms=2.2, markerfacecolor="#898781", markeredgecolor="none"),
                        medianprops=dict(color=INK, lw=1.1), whiskerprops=dict(color="#898781", lw=0.7),
                        capprops=dict(color="#898781", lw=0.7))
        for patch, c in zip(bp["boxes"], ORDER):
            patch.set_facecolor(STYLE[c]["color"] if c != "P_cal" else "#d9d8d4")
            patch.set_alpha(0.55 if c != "P_cal" else 1.0)
            patch.set_edgecolor(STYLE[c]["color"] if c != "P_cal" else INK)
            patch.set_linewidth(0.8 if c != "P_cal" else 1.4)
        ax.set_xticks(range(1, len(ORDER) + 1), [SHORT[c] for c in ORDER])
        ax.grid(True, axis="y")
        if r == 0:
            ax.set_title(DSN[ds])
    axes[r][0].set_ylabel(f"LPIPS–zaman AUC, {net} Mbps\n(düşük olan daha iyi)" if TRL else f"LPIPS–time AUC, {net} Mbps\n(lower is better)")
fig.tight_layout(h_pad=1.0)
save(fig, "fig_auc_box")

# --- Hedef kaliteye ulaşma: zamana göre ulaşan koşu oranı (60 s'de sansürlü), 10 Mbps
for net in ["10", "5"]:
    x = final[net]
    tgrid = np.arange(0, 60.01, 0.5)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.75), sharey=True)
    for ax, ds in zip(axes, DS):
        for c in ORDER:
            t = x[(x.dataset == ds) & (x.config == c)].t_lpips_le_0_1.values
            frac = [(np.nan_to_num(t, nan=np.inf) <= tt).mean() for tt in tgrid]
            st = STYLE[c]
            ax.step(tgrid, frac, where="post", color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"], zorder=3 if c == "P_cal" else 2)
        ax.set_title(DSN[ds])
        ax.set_xlabel(T("Time (s)"))
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 1.02)
        ax.grid(True, axis="y")
    axes[0].set_ylabel(T("Share of runs with LPIPS ≤ 0.1"))
    h, l = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.31, wspace=0.12)
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save(fig, f"fig_reach_{net}")
print("şekiller yazıldı:", sorted(p.name for p in OUT.glob("fig_*.svg")))
