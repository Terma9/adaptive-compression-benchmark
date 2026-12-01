"""Clearer heatmap for paper 2 (Fig. 2), preview version.

Changes to fig_final.fig_heatmap:
  - colour encodes the 10% tolerance: green tint = better than uncompressed (< 0), light = within 10%,
    blue = above 10% (darker = worse)
  - signed numbers (+13, -6), header with the unit, legend under the plot
  - frame = dataset's compression limit (monotone fit, as in the simulation)
  - cells right of the frame that are within 10% when measured get a small marker (bump smoothed by the fit)
Usage: python -I fig_heatmap_v2.py <results_dir> <out_dir>
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_bench as ab  # noqa: E402
from fig_options import COL, INK, LV, save  # noqa: E402
from fig_final import SHORT  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]})
GOOD, OK = "#e3f1e6", "#f3f4f6"          # better than uncompressed / within tolerance
BLUE = LinearSegmentedColormap.from_list("b", ["#cfe0f3", "#9fc1e8", "#6fa3dc", "#3d7cc4", "#1f5fa8", "#123f74"])
MARK = "°"


def fmt(v):
    if 9.5 <= v <= 10.5:                     # near the tolerance: enough decimals that the colour is never contradicted
        return f"+{v:.2f}" if f"{v:.1f}" == "10.0" else f"+{v:.1f}"
    r = int(round(v))
    return "0" if r == 0 else (f"+{r}" if r > 0 else f"−{-r}")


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

    fig, ax = plt.subplots(figsize=(COL, 2.7))
    marked = 0
    for rr, i in enumerate(order):
        b = bl[names[i]]
        for j in range(7):
            v = M[i, j]
            fc = GOOD if v < -0.5 else (OK if v <= 10 else BLUE(np.clip((v - 10) / 50, 0, 1)))
            ax.add_patch(FancyBboxPatch((j + 0.05, rr + 0.08), 0.9, 0.84, boxstyle="round,pad=0,rounding_size=0.14",
                                        fc=fc, ec="none"))
            txt = fmt(v)
            if b >= 0 and j > b and v <= 10:
                txt += MARK; marked += 1
            ax.text(j + 0.5, rr + 0.5, txt, ha="center", va="center", fontsize=6.4,
                    color="white" if v > 35 else INK)
        if b >= 0:
            ax.add_patch(FancyBboxPatch((b + 0.02, rr + 0.04), 0.96, 0.92, boxstyle="round,pad=0,rounding_size=0.18",
                                        fc="none", ec=INK, lw=1.1, zorder=3))
    n = len(names)
    ax.set_xlim(0, 7); ax.set_ylim(n, -0.75)
    ax.text(3.5, -0.45, "Prediction error increase vs. uncompressed (%)",
            ha="center", va="center", fontsize=7.3, color=INK)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels([SHORT[names[i]] + (" – no safe level" if bl[names[i]] < 0 else "") for i in order],
                       fontsize=7.0)
    ax.set_xticks(np.arange(7) + 0.5); ax.set_xticklabels(LV, fontsize=7.0)
    ax.set_xlabel("Compression level (share of coefficients dropped)", labelpad=3, fontsize=7.4)
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)

    # legend under the plot
    lx, ly, w = 0.02, -0.225, 0.04
    items = [("box", GOOD, "improved"), ("box", OK, "≤ 10%"),
             ("box", BLUE(0.55), "> 10%"), ("frame", None, "dataset's limit")]
    x = lx
    for kind, c, lab in items:
        if kind == "box":
            ax.add_patch(FancyBboxPatch((x, ly), w, 0.045, transform=ax.transAxes, clip_on=False,
                                        boxstyle="round,pad=0,rounding_size=0.008", fc=c, ec="#b9bec6", lw=0.4))
        else:
            ax.add_patch(FancyBboxPatch((x, ly), w, 0.045, transform=ax.transAxes, clip_on=False,
                                        boxstyle="round,pad=0,rounding_size=0.008", fc="white", ec=INK, lw=1.0))
        t = ax.text(x + w + 0.012, ly + 0.0225, lab, transform=ax.transAxes, fontsize=7.0, va="center", color=INK)
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(ax.transAxes.inverted())
        x = bb.x1 + 0.06
    print("cells marked:", marked)
    fig.subplots_adjust(bottom=0.2, top=0.97, left=0.27, right=0.99)
    save(fig, out, "fig_heatmap")


if __name__ == "__main__":
    os.makedirs(sys.argv[2], exist_ok=True)
    fig_heatmap(sys.argv[1], sys.argv[2])
