"""'Real data' look for Figures 1, 3 and 4 (same content and layout as fig_final.py):
measured values instead of smoothed curves, 95% confidence bands / error bars, thin lines,
plain markers, black axes with normal ticks, dotted reference line instead of shaded bands.
Usage: python -I fig_real.py <results_dir> <out_dir>
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_bench as ab  # noqa: E402
from fig_options import COL, LV, ts_trace  # noqa: E402

N = 11 * 100          # simulated cases behind every plotted share (11 datasets x 100 repetitions)
COLS = {"TS-shared-hier": "#1f5fa8", "TS-shared": "#4f97d6", "bisection": "#b5a33a", "random": "#9a9a9a", "grid": "#4d4d4d"}
NAMES = {"TS-shared-hier": "TS, shared prior", "bisection": "Binary search", "TS-shared": "TS, own data only",
         "random": "Random order", "grid": "Full grid"}
MCOL = {0: "#c2408f", 1: "#e09a2b", 2: "#2e9a5e"}      # DCT, DFT, DWT
METH = ["DCT", "DFT", "DWT"]
INK, SOFT = "#111111", "#555555"
SKIP_GREY_BANDS = False      # True: no confidence bands for the grey baselines (random order, full grid)
SOFT_COLS = {"TS-shared-hier": "#24617a", "TS-shared": "#b3cdd8", "bisection": "#8f7a5a",
             "random": "#a9a9a9", "grid": "#5e5e5e"}   # palette V1 (petrol TS, taupe halving)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.2,
    "axes.titlesize": 7.4, "axes.labelsize": 7.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "axes.edgecolor": "#222222", "axes.linewidth": 0.6, "xtick.color": "#222222", "ytick.color": "#222222",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "out", "ytick.direction": "out", "axes.labelcolor": INK, "text.color": INK,
    "lines.solid_capstyle": "butt", "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42})


def axes_style(ax, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color="#e6e6e6", lw=0.4)
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), dpi=240); fig.savefig(os.path.join(out, name + ".pdf")); plt.close(fig)


def ci(p):
    se = np.sqrt(np.clip(p * (1 - p), 1e-9, None) / N)
    return 1.96 * se


# ---------------------------------------------------------------- Figure 1
def fig_overview(res, out, ds="FloodModeling1"):
    r, f, tr, ans = ts_trace(res, B=7, seed=3, ds=ds)
    x = np.arange(7)
    dx = {0: -0.18, 1: 0.0, 2: 0.18}
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    ax.plot([-0.4, 6.25], [10, 10], color=INK, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.text(6.4, 10, "10%\ntolerance", fontsize=6.0, color=INK, va="center", linespacing=0.95)
    for mi in range(3):
        ok = ~np.isnan(r[mi])
        ax.plot(x[ok] + dx[mi], 100 * r[mi, ok], color=MCOL[mi], lw=0.9, marker="o", ms=2.6, zorder=2)
    ends = sorted([(100 * r[mi, -1], mi) for mi in range(3)]); prev = -1e9
    for yv, mi in ends:
        yl = max(yv, prev + 3.2); prev = yl
        ax.text(6.4, yl, METH[mi], color=MCOL[mi], fontsize=6.6, va="center")
    # Thompson sampling runs mark WHICH configuration was evaluated, in order: the first evaluation of a
    # configuration sits on its measured point, repeated evaluations are stacked directly below it
    FIRST, STACK = 2.9, 3.2   # first circle just below the measured point (which stays visible), repeats below it
    seen = {}
    for n, (mi, li, y) in enumerate(tr, 1):
        k = seen.get((mi, li), 0); seen[(mi, li)] = k + 1
        yy = 100 * r[mi, li] - FIRST - k * STACK
        ax.scatter(li + dx[mi], yy, s=46, facecolor="white", edgecolor=MCOL[mi], linewidth=1.0, zorder=4)
        ax.text(li + dx[mi], yy, str(n), color=INK, fontsize=5.4, ha="center", va="center", zorder=5)
    li, mi = ans
    ybot = 100 * r[mi, li] - FIRST - (seen[(mi, li)] - 1) * STACK
    ax.annotate(f"answer: {METH[mi]}, {LV[li]}", xy=(li + dx[mi] - 0.1, ybot - 0.6),
                xytext=(li - 1.25, -4.2), fontsize=6.4, va="top",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=1, shrinkB=2))
    ax.set_xticks(x); ax.set_xticklabels(LV); ax.set_xlim(-0.4, 7.0)
    ax.set_ylim(-9, 50); ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_ylabel("AutoML error increase (%)"); ax.set_xlabel("Share of coefficients dropped")
    axes_style(ax)
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], color="#777777", lw=0.9, marker="o", ms=2.6, label="measured (full grid, 21 runs)"),
          Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec="#777777", label="Thompson sampling runs, in order")]
    ax.legend(handles=hd, loc="upper left", frameon=False, fontsize=6.2, handletextpad=0.4)
    save(fig, out, "fig_overview")


# ---------------------------------------------------------------- Figure 3
ORDER = ["grid", "random", "TS-shared", "bisection", "TS-shared-hier"]


def panel(ax, summ, field, ylim, title, yticks, ylab, label_21=False):
    ax.axvline(21, color="#777777", lw=0.6, ls=(0, (1, 1.5)), zorder=0)
    if label_21:
        ax.text(21.5, ylim[0] + 0.04 * (ylim[1] - ylim[0]), "full grid", fontsize=6, color=SOFT)
    ends = []
    for k in ORDER:
        b = np.array(sorted(int(v) for v in summ[k])); p = np.array([summ[k][str(v)][field] for v in b])
        hero = k == "TS-shared-hier"
        ls = "-" if k in ("TS-shared-hier", "TS-shared", "bisection") else (0, (3, 2))
        if not (SKIP_GREY_BANDS and k in ("random", "grid")):
            ax.fill_between(b, 100 * (p - ci(p)), 100 * (p + ci(p)), color=COLS[k], alpha=0.18, lw=0, zorder=1)
        ax.plot(b, 100 * p, color=COLS[k], lw=1.5 if hero else 1.0, ls=ls, zorder=3 if hero else 2,
                marker="o" if k in ("TS-shared-hier", "bisection") else None, ms=2.6 if hero else 2.2)
        ends.append([100 * p[-1], k])
    ends.sort(); pos = [e[0] for e in ends]; gap = (ylim[1] - ylim[0]) * 0.11
    for _ in range(300):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap:
                m = (pos[i] + pos[i - 1]) / 2; pos[i - 1], pos[i] = m - gap / 2, m + gap / 2; moved = True
        if not moved:
            break
    hi, lo = ylim[1] - gap * 0.3, ylim[0] + gap * 0.3
    if pos[-1] > hi:
        pos = [q - (pos[-1] - hi) for q in pos]
    if pos[0] < lo:
        pos = [q + (lo - pos[0]) for q in pos]
    for (yv, k), yl in zip(ends, pos):
        ax.text(43.0, yl, NAMES[k], fontsize=6.3, color=COLS[k] if k not in ("random", "grid") else "#444444", va="center")
    ax.set_xlim(5, 42.6); ax.set_ylim(*ylim); ax.set_xticks([6, 9, 12, 15, 21, 30, 42]); ax.set_yticks(yticks)
    ax.set_title(title, loc="left", fontsize=7.2, pad=3); ax.set_ylabel(ylab)
    axes_style(ax)


def results_data(res):
    J = lambda fn: json.load(open(os.path.join(res, fn)))["summary"]
    return (J("adaptive_bench_AutoGluon_tau0.10_d0.02_noise1_shift0.01.json"),
            J("adaptive_bench_FLAML_tau0.10_d0.02_noise1_shift0.01.json"),
            J("adaptive_bench_AutoGluon_tau0.10_d0.02_noise3_shift0.01.json"))


def fig_results(res, out):
    fa, ff, f3 = results_data(res)
    spec = [(fa, "p_correct", (40, 101), "(a) Correct answers", [40, 60, 80, 100], "Correct (%)", True),
            (fa, "p_unsafe", (0, 13), "(b) Unsafe answers (lower is better)", [0, 5, 10], "Unsafe (%)", False),
            (f3, "p_correct", (40, 101), "(c) Correct answers with 3x run-to-run noise", [40, 60, 80, 100], "Correct (%)", False)]
    fig, axes = plt.subplots(3, 1, figsize=(COL, 5.0), gridspec_kw={"hspace": 0.6})
    for ax, (summ, field, ylim, title, yt, yl, l21) in zip(axes, spec):
        panel(ax, summ, field, ylim, title, yt, yl, l21)
    axes[-1].set_xlabel("AutoML runs per dataset")
    save(fig, out, "fig_results")


# ---------------------------------------------------------------- Figure 4
def fig_safety(res, out):
    fa, ff, f3 = results_data(res)
    groups = [("AutoGluon", fa), ("FLAML", ff), ("3x noise", f3)]
    order = ["TS-shared-hier", "TS-shared", "bisection", "random", "grid"]
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    n = len(order); w = 0.15
    for gi, (gname, summ) in enumerate(groups):
        for k, key in enumerate(order):
            p = summ[key]["9"]["p_unsafe"]
            xx = gi + (k - (n - 1) / 2) * (w + 0.015)
            ax.bar(xx, 100 * p, width=w, color=COLS[key], zorder=2)
            ax.errorbar(xx, 100 * p, yerr=100 * ci(np.array(p)), color="#222222", lw=0.6, capsize=1.4, capthick=0.6, zorder=3)
            ax.text(xx, 100 * (p + ci(np.array(p))) + 0.6, f"{100 * p:.0f}", ha="center", va="bottom", fontsize=5.8, color=INK)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g for g, _ in groups]); ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 38); ax.set_ylabel("Unsafe answers after 9 runs (%)")
    axes_style(ax)
    hd = [plt.Rectangle((0, 0), 1, 1, color=COLS[k], label=NAMES[k]) for k in order]
    fig.legend(handles=hd, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.13), fontsize=6.3,
               handlelength=1.0, columnspacing=1.0)
    save(fig, out, "fig_safety")


def main(res, out):
    os.makedirs(out, exist_ok=True)
    fig_overview(res, out); fig_results(res, out); fig_safety(res, out)
    names = ["fig_overview", "fig_results", "fig_safety"]
    imgs = [plt.imread(os.path.join(out, n + ".png")) for n in names]
    fig = plt.figure(figsize=(13, 9.2)); gs = fig.add_gridspec(2, 2)
    a1 = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[:, 1]); a3 = fig.add_subplot(gs[1, 0])
    for ax, im, t in zip([a1, a2, a3], imgs, ["Figure 1", "Figure 3", "Figure 4"]):
        ax.imshow(im); ax.axis("off"); ax.set_title(t, loc="left", fontsize=12)
    fig.suptitle("'Real data' look", fontsize=16, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "sheet_real.png"), dpi=100); plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
