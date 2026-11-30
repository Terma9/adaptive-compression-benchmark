"""Final figure set for paper 2 (one clean sans-serif style for all figures).

  fig_overview  (column) real degradation curves on one dataset + full grid runs + one TS run (fixed seed 3)
  fig_heatmap   (column) benchmark grid: degradation per dataset x level, own answer framed
  fig_results   (text, 2x2) correct answers AutoGluon / FLAML, unsafe answers, 3x noise
  fig_results_col (column, 4x1) the same four panels stacked (alternative layout)
  fig_safety    (column) unsafe answers after 9 runs (AutoGluon, FLAML, 3x noise)
Usage: python -I fig_final.py <results_dir> <out_dir> [overview_dataset]
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_bench as ab  # noqa: E402
from fig_options import COL, TXT, INK, SOFT, FAINT, RULE, HERO, MCOL, LV, NAMES, COLS, frame, save, ts_trace  # noqa: E402
import fig_options2  # noqa: E402

METH = ["DCT", "DFT", "DWT"]
BAND, GBAND = "#edf4fc", "#f1f2f4"   # tolerance band (Fig. 1) and grid-size band (Fig. 3)
ORDER = ["grid", "random", "TS-shared", "bisection", "TS-shared-hier"]
SHORT = {"AppliancesEnergy": "Appliances", "BeijingPM10Quality": "PM10", "BeijingPM25Quality": "PM2.5",
         "BenzeneConcentration": "Benzene", "Covid3Month": "Covid3Month", "FloodModeling1": "Flood1",
         "FloodModeling2": "Flood2", "HouseholdPowerConsumption1": "Household1",
         "HouseholdPowerConsumption2": "Household2", "IEEEPPG": "IEEEPPG", "NewsTitleSentiment": "NewsTitle"}


# ---------------------------------------------------------------- overview
def fig_overview(res, out, ds):
    r, f, tr, ans = ts_trace(res, B=7, seed=3, ds=ds)
    x = np.arange(7)
    dx = {0: -0.22, 1: 0.0, 2: 0.22}
    top = 5 * np.ceil((np.nanmax(100 * np.r_[r.ravel(), [t[2] for t in tr]]) + 3) / 5)
    fig, ax = plt.subplots(figsize=(COL, 2.25))
    ax.axhspan(-10, 10, color=BAND, zorder=0, lw=0)
    ax.axhline(10, color=HERO, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.text(-0.25, -1.2, "within the 10% tolerance", color=HERO, fontsize=6.2, va="top")
    for mi in range(3):
        ax.plot(x + dx[mi], 100 * f[mi], color=MCOL[mi], lw=1.3, alpha=0.9, zorder=2)
        ax.scatter(x + dx[mi], 100 * r[mi], s=10, color=FAINT, zorder=2, edgecolor="none")
    ends = sorted([(100 * f[mi, -1], mi) for mi in range(3)]); prev = -1e9
    for yv, mi in ends:
        yl = max(yv, prev + top * 0.07); prev = yl
        ax.text(6.42, yl, METH[mi], color=MCOL[mi], fontsize=6.6, va="center", fontweight="bold")
    for n, (mi, li, y) in enumerate(tr, 1):
        ax.scatter(li + dx[mi], 100 * y, s=60, color=MCOL[mi], edgecolor="white", linewidth=0.9, zorder=4)
        ax.text(li + dx[mi], 100 * y, str(n), color="white", fontsize=5.6, ha="center", va="center", zorder=5,
                fontweight="bold")
    li, mi = ans
    ya = 100 * f[mi, li]
    ax.scatter(li + dx[mi], ya, s=85, facecolor="none", edgecolor=INK, linewidth=1.0, zorder=3.5)
    ax.annotate(f"answer: {METH[mi]}, {LV[li]}", xy=(li + dx[mi] + 0.12, ya - top * 0.035),
                xytext=(li + 0.9, -0.05 * top), fontsize=6.6, color=INK, va="top",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=1, shrinkB=2))
    ax.set_xticks(x); ax.set_xticklabels(LV); ax.set_xlim(-0.35, 7.05)
    ax.set_ylim(-6 if top > 30 else -3, top)
    ax.set_ylabel("AutoML error increase (%)"); ax.set_xlabel("Share of coefficients dropped")
    frame(ax)
    hd = [Line2D([], [], ls="", marker="o", ms=3.2, color=FAINT, label="full grid: all 21 runs"),
          Line2D([], [], ls="", marker="o", ms=6, color=SOFT, mec="white", label="Thompson sampling: 7 runs (in order)")]
    ax.legend(handles=hd, loc="upper left", frameon=False, fontsize=6.3, handletextpad=0.3, borderaxespad=0.1)
    save(fig, out, "fig_overview")
    return METH[mi], LV[li], ab.best_level(f, 0.10)


# ---------------------------------------------------------------- heatmap
def fig_heatmap(res, out):
    g = json.load(open(os.path.join(res, "thesis_grid.json")))["AutoGluon"]
    names = sorted(g)
    M = np.full((len(names), 7), np.nan)
    for i, ds in enumerate(names):
        base = g[ds]["NONE"]
        for j, d in enumerate(ab.LEVELS):
            v = [g[ds][f"{m}@{d:.2f}"] / base - 1 for m in ab.METHODS if f"{m}@{d:.2f}" in g[ds]]
            M[i, j] = 100 * min(v)
    data = ab.load(res, "AutoGluon")
    bl = {n: ab.best_level(ab.truth(data[n])[0], 0.10) for n in names}
    order = sorted(range(len(names)), key=lambda i: (bl[names[i]], -M[i, 0]), reverse=True)
    cmap = LinearSegmentedColormap.from_list("b", ["#f7fafd", "#d7e6f6", "#a9c9ec", "#6fa3dc", "#3d7cc4", "#1f5fa8", "#123f74"])
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for rr, i in enumerate(order):
        for j in range(7):
            v = M[i, j]
            ax.add_patch(FancyBboxPatch((j + 0.05, rr + 0.08), 0.9, 0.84, boxstyle="round,pad=0,rounding_size=0.14",
                                        fc=cmap(np.clip(v, 0, 60) / 60), ec="none"))
            ax.text(j + 0.5, rr + 0.5, f"{v:.0f}".replace("-0", "0"), ha="center", va="center", fontsize=6.2,
                    color="white" if v > 30 else INK)
        b = bl[names[i]]
        if b >= 0:
            ax.add_patch(FancyBboxPatch((b + 0.02, rr + 0.04), 0.96, 0.92, boxstyle="round,pad=0,rounding_size=0.18",
                                        fc="none", ec=INK, lw=1.1, zorder=3))
    ax.set_xlim(0, 7); ax.set_ylim(len(names), 0)
    ax.set_yticks(np.arange(len(names)) + 0.5)
    ax.set_yticklabels([SHORT[names[i]] + (" (none)" if bl[names[i]] < 0 else "") for i in order])
    ax.set_xticks(np.arange(7) + 0.5); ax.set_xticklabels(LV)
    ax.set_xlabel("Share of coefficients dropped", labelpad=3)
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, out, "fig_heatmap")


# ---------------------------------------------------------------- results curves
def panel(ax, summ, field, ylim, title, yticks, ylab, gapf=0.085):
    ax.axvspan(20.3, 21.7, color=GBAND, zorder=0, lw=0)
    ends = []
    for k in ORDER:
        b = sorted(int(v) for v in summ[k]); y = [100 * summ[k][str(v)][field] for v in b]
        hero = k == "TS-shared-hier"
        ax.plot(b, y, color=COLS[k], lw=2.1 if hero else 1.25, zorder=3 if hero else 2,
                ls="-" if k in ("TS-shared-hier", "TS-shared", "bisection") else (0, (3, 2)))
        if k in ("TS-shared-hier", "bisection"):
            ax.scatter(b, y, s=13 if hero else 9, color=COLS[k], edgecolor="white", linewidth=0.5, zorder=4)
        ends.append([y[-1], k])
    ends.sort(); pos = [e[0] for e in ends]; gap = (ylim[1] - ylim[0]) * gapf
    for _ in range(300):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap:
                m = (pos[i] + pos[i - 1]) / 2; pos[i - 1], pos[i] = m - gap / 2, m + gap / 2; moved = True
        if not moved:
            break
    hi = ylim[1] - gap * 0.3
    if pos[-1] > hi:
        pos = [p_ - (pos[-1] - hi) for p_ in pos]
    lo = ylim[0] + gap * 0.3
    if pos[0] < lo:
        pos = [p_ + (lo - pos[0]) for p_ in pos]
    for (yv, k), yl in zip(ends, pos):
        ax.text(43.2, yl, NAMES[k], fontsize=6.4, color=COLS[k] if k != "random" else SOFT, va="center")
    ax.set_xlim(5, 42.6); ax.set_ylim(*ylim); ax.set_xticks([6, 9, 12, 15, 21, 30, 42])
    ax.set_yticks(yticks)
    ax.set_title(title, loc="left", fontsize=7.3, pad=4)
    ax.set_ylabel(ylab)
    frame(ax)


def results_data(res):
    J = lambda fn: json.load(open(os.path.join(res, fn)))["summary"]
    return (J("adaptive_bench_AutoGluon_tau0.10_d0.02_noise1_shift0.01.json"),
            J("adaptive_bench_FLAML_tau0.10_d0.02_noise1_shift0.01.json"),
            J("adaptive_bench_AutoGluon_tau0.10_d0.02_noise3_shift0.01.json"))


PANELS = [("p_correct", (40, 101), "(a) Correct answers, AutoGluon (settings tuned)", [40, 60, 80, 100], "Correct (%)"),
          ("p_correct", (40, 101), "(b) Correct answers, FLAML (settings frozen)", [40, 60, 80, 100], "Correct (%)"),
          ("p_unsafe", (0, 13), "(c) Unsafe answers, AutoGluon (lower is better)", [0, 5, 10], "Unsafe (%)"),
          ("p_correct", (40, 101), "(d) Correct answers, AutoGluon with 3x run-to-run noise", [40, 60, 80, 100], "Correct (%)")]


def fig_results(res, out):
    fa, ff, f3 = results_data(res)
    data = [fa, ff, fa, f3]
    fig, axes = plt.subplots(2, 2, figsize=(TXT, 3.8), gridspec_kw={"wspace": 0.5, "hspace": 0.55})
    for ax, summ, (field, ylim, title, yt, yl) in zip(axes.ravel(), data, PANELS):
        panel(ax, summ, field, ylim, title, yt, yl)
    for ax in axes[1]:
        ax.set_xlabel("AutoML runs per dataset (shaded: size of the full grid)")
    save(fig, out, "fig_results")


def fig_results_col(res, out):
    fa, ff, f3 = results_data(res)
    spec = [(fa, "p_correct", (40, 101), "(a) Correct answers", [40, 60, 80, 100], "Correct (%)"),
            (fa, "p_unsafe", (0, 13), "(b) Unsafe answers (lower is better)", [0, 5, 10], "Unsafe (%)"),
            (f3, "p_correct", (40, 101), "(c) Correct answers with 3x run-to-run noise", [40, 60, 80, 100], "Correct (%)")]
    fig, axes = plt.subplots(3, 1, figsize=(COL, 5.0), gridspec_kw={"hspace": 0.62})
    for ax, (summ, field, ylim, title, yt, yl) in zip(axes, spec):
        panel(ax, summ, field, ylim, title, yt, yl, gapf=0.11)
    axes[-1].set_xlabel("AutoML runs per dataset (shaded: size of the full grid)")
    save(fig, out, "fig_results")


def fig_safety(res, out):
    R = fig_options2.load(res)
    groups = [("AutoGluon", R["AutoGluon"]), ("FLAML", R["FLAML (held out)"]), ("3x noise", R["AutoGluon, 3x noise"])]
    order = fig_options2.ORDER
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    n = len(order); w = 0.15
    for gi, (gname, summ) in enumerate(groups):
        for k, key in enumerate(order):
            v = 100 * summ[key]["9"]["p_unsafe"]
            xx = gi + (k - (n - 1) / 2) * (w + 0.015)
            ax.bar(xx, v, width=w, color=COLS[key], zorder=2)
            ax.text(xx, v + 0.5, f"{v:.0f}", ha="center", va="bottom", fontsize=5.9,
                    color=INK if key.startswith("TS") else SOFT, fontweight="bold" if key == "TS-shared-hier" else "normal")
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g for g, _ in groups]); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 36); ax.set_ylabel("Unsafe answers after 9 runs (%)")
    frame(ax)
    hd = [plt.Rectangle((0, 0), 1, 1, color=COLS[k], label=NAMES[k]) for k in order]
    fig.legend(handles=hd, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.13), fontsize=6.4,
               handlelength=1.0, columnspacing=1.0)
    save(fig, out, "fig_safety")


def main(res, out, ds="FloodModeling1"):
    os.makedirs(out, exist_ok=True)
    m, l, b = fig_overview(res, out, ds)
    print("overview", ds, "TS answer", m, l, "true best", LV[b] if b >= 0 else "none")
    fig_heatmap(res, out)
    fig_results_col(res, out)
    fig_safety(res, out)
    print("ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
