"""Alternative designs for Figure 1 (overview) and Figure 3 (results), for the user to choose from.
Writes paper2/options/fig1_A/B/C.png, fig3_A/B/C.png and two comparison sheets.
Usage: python -I fig_options.py <results_dir> <out_dir>
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_bench as ab  # noqa: E402

COL, TXT = 3.33, 7.0
INK, SOFT, FAINT, RULE = "#1f2328", "#6a6f76", "#c3c7cc", "#eceef0"
HERO, HALF, TSOWN, RAND, GRIDC = "#1f5fa8", "#d9822b", "#8fb8e3", "#a3a8ae", "#5b6066"
MCOL = {0: "#1f5fa8", 1: "#d9822b", 2: "#3a9a6a"}   # DCT, DFT, DWT
NAMES = {"TS-shared-hier": "TS, shared prior", "bisection": "Halving search", "TS-shared": "TS, own data only",
         "random": "Random order", "grid": "Full grid"}
COLS = {"TS-shared-hier": HERO, "bisection": HALF, "TS-shared": TSOWN, "random": RAND, "grid": GRIDC}
LV = [f"{int(round(100 * d))}%" for d in ab.LEVELS]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 7.4, "axes.titlesize": 7.6, "axes.labelsize": 7.4, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
    "axes.edgecolor": FAINT, "axes.linewidth": 0.6, "xtick.color": SOFT, "ytick.color": SOFT,
    "xtick.major.size": 2, "ytick.major.size": 0, "axes.labelcolor": INK, "text.color": INK,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.04})


def frame(ax, grid="y"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=RULE, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), dpi=230); fig.savefig(os.path.join(out, name + ".pdf")); plt.close(fig)


def ts_trace(res, B=7, seed=3, ds="BenzeneConcentration"):
    ab.CELL_SD, ab.CONF = 0.015, 0.5
    data = ab.load(res, "AutoGluon"); names = sorted(data)
    th = {d: ab.theta_fit(data[d]) for d in names}
    Th = np.array([th[o] for o in names if o != ds])
    prior = (np.r_[Th.mean(0), np.zeros(21)], np.r_[np.maximum(Th.std(0) * 1.5, 0.02), np.full(21, ab.CELL_SD)])
    f, s = ab.truth(data[ds])
    ab.TRACE = []
    ans = ab.run("TS-shared-hier", f, s, B, 0.11, np.random.default_rng([99, seed]), prior, 0.04)
    tr = ab.TRACE; ab.TRACE = None
    return data[ds], f, tr, ans


# ---------------------------------------------------------------- Figure 1 options
def fig1_A(res, out):
    r, f, tr, ans = ts_trace(res)
    x = np.arange(7)
    fig, ax = plt.subplots(figsize=(COL, 2.15))
    ax.axhspan(-10, 10, color="#eaf2fb", zorder=0, lw=0)
    ax.axhline(10, color=HERO, lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax.text(6.35, 11.2, "10% tolerance", color=HERO, fontsize=6.6, ha="right", va="bottom")
    for mi, nm in enumerate(["DCT", "DFT", "DWT"]):
        ax.plot(x, 100 * f[mi], color=MCOL[mi], lw=1.4, zorder=2)
        ax.scatter(x, 100 * r[mi], s=9, color=FAINT, zorder=2, edgecolor="none")
        ax.text(6.12, 100 * f[mi, -1], nm, color=MCOL[mi], fontsize=6.8, va="center")
    for n, (mi, li, y) in enumerate(tr, 1):
        ax.scatter(li, 100 * y, s=58, color=MCOL[mi], edgecolor="white", linewidth=0.8, zorder=4)
        ax.text(li, 100 * y, str(n), color="white", fontsize=5.6, ha="center", va="center", zorder=5, fontweight="bold")
    ax.annotate("answer: DCT at 75%", xy=(ans[0], 100 * f[ans[1], ans[0]]), xytext=(1.6, 42), fontsize=6.6,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    ax.set_xticks(x); ax.set_xticklabels(LV); ax.set_xlim(-0.3, 6.6)
    ax.set_ylim(-4, 76); ax.set_yticks([0, 10, 25, 50, 75])
    ax.set_ylabel("AutoML error increase (%)"); ax.set_xlabel("Share of coefficients dropped")
    ax.set_title("Benzene: grey dots = full grid (21 runs), numbered = Thompson sampling (7 runs)",
                 loc="left", fontsize=6.9, color=SOFT)
    frame(ax)
    save(fig, out, "fig1_A")


def box(ax, x, y, w, h, text, fc="#f4f6f8", ec=FAINT, tc=INK, fs=6.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, a, b, color=SOFT, rad=0.0, lw=0.9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig1_B(res, out):
    fig, ax = plt.subplots(figsize=(COL * 1.25, 1.9))
    ax.set_xlim(0, 10.4); ax.set_ylim(0, 5); ax.axis("off")
    box(ax, 0.0, 2.9, 2.2, 1.3, "time series\ndataset", fs=6.2)
    box(ax, 2.7, 2.9, 2.3, 1.3, "compress\nmethod, level", fs=6.2)
    box(ax, 5.5, 2.9, 2.2, 1.3, "AutoML\n20 min per run", fc="#fdf1e6", ec="#f0c9a2", fs=6.2)
    box(ax, 8.2, 2.9, 2.2, 1.3, "error vs.\nuncompressed", fs=6.2)
    for a, b in [((2.2, 3.55), (2.7, 3.55)), ((5.0, 3.55), (5.5, 3.55)), ((7.7, 3.55), (8.2, 3.55))]:
        arrow(ax, a, b)
    box(ax, 3.2, 0.2, 4.6, 1.45, "strategy: which configuration next?\nfull grid · halving · Thompson sampling",
        fc="#eaf2fb", ec="#a9c8ea", fs=6.2)
    arrow(ax, (9.3, 2.9), (7.85, 1.0), color=HERO, rad=-0.25)
    arrow(ax, (3.2, 0.9), (3.4, 2.9), color=HERO, rad=-0.45)
    ax.text(10.3, 1.55, "result", fontsize=6.0, color=HERO, ha="right")
    ax.text(1.55, 1.3, "next\nconfiguration", fontsize=6.0, color=HERO, ha="center")
    ax.text(0.1, 4.75, "Each evaluation is a full AutoML run, so the order of runs matters.", fontsize=6.6, color=SOFT)
    save(fig, out, "fig1_B")


def fig1_C(res, out):
    r, f, tr, ans = ts_trace(res)
    fig, ax = plt.subplots(figsize=(COL, 1.45))
    cmap = matplotlib.colormaps["Blues"]
    for mi in range(3):
        for li in range(7):
            v = 100 * r[mi, li]
            c = cmap(0.08 + 0.75 * np.clip(v, 0, 60) / 60)
            ax.add_patch(FancyBboxPatch((li + 0.06, mi + 0.08), 0.88, 0.84, boxstyle="round,pad=0,rounding_size=0.12",
                                        fc=c, ec="none"))
            ax.text(li + 0.5, mi + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=6.2,
                    color="white" if v > 30 else SOFT)
    seen = {}
    for n, (mi, li, y) in enumerate(tr, 1):
        k = seen.get((mi, li), 0); seen[(mi, li)] = k + 1
        ax.text(li + 0.88, mi + 0.2 + 0.24 * k, str(n), ha="right", va="center", fontsize=5.8, color="#c2410c",
                fontweight="bold")
    ax.add_patch(FancyBboxPatch((ans[0] + 0.02, ans[1] + 0.04), 0.96, 0.92, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="none", ec=INK, lw=1.2))
    ax.set_xlim(0, 7); ax.set_ylim(3, 0); ax.set_aspect("equal")
    ax.set_xticks(np.arange(7) + 0.5); ax.set_xticklabels(LV)
    ax.set_yticks(np.arange(3) + 0.5); ax.set_yticklabels(["DCT", "DFT", "DWT"])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Benzene: error increase in % per configuration; orange numbers = order of the 7 TS runs",
                 loc="left", fontsize=6.6, color=SOFT)
    save(fig, out, "fig1_C")


# ---------------------------------------------------------------- Figure 3 options
def summaries(res):
    J = lambda fn: json.load(open(os.path.join(res, fn)))["summary"]
    return (J("adaptive_bench_AutoGluon_tau0.10_d0.02_noise1_shift0.01.json"),
            J("adaptive_bench_FLAML_tau0.10_d0.02_noise1_shift0.01.json"))


def runs_to_reach(summ, key, target):
    b = sorted(int(k) for k in summ[key]); y = [summ[key][str(k)]["p_correct"] for k in b]
    if y[0] >= target:
        return float(b[0])
    for i in range(1, len(b)):
        if y[i] >= target:
            return b[i - 1] + (target - y[i - 1]) / (y[i] - y[i - 1]) * (b[i] - b[i - 1])
    return None


def fig3_A(res, out):
    fa, ff = summaries(res)
    order = ["TS-shared-hier", "bisection", "TS-shared", "random", "grid"]
    fig, axes = plt.subplots(1, 2, figsize=(TXT, 1.75), sharey=True, gridspec_kw={"wspace": 0.15})
    for ax, summ, ttl in zip(axes, [fa, ff], ["AutoGluon, tuned", "FLAML, held out"]):
        target = summ["grid"]["21"]["p_correct"]
        for i, k in enumerate(order):
            v = runs_to_reach(summ, k, target)
            y = len(order) - 1 - i
            if v is None:
                ax.barh(y, 44, color=RULE, height=0.6); ax.text(43.5, y, "> 42", va="center", ha="right", fontsize=6.6, color=SOFT)
                continue
            ax.barh(y, v, color=COLS[k], height=0.6)
            ax.text(v + 0.8, y, f"{v:.0f}", va="center", fontsize=6.8, color=INK)
        ax.axvline(21, color=INK, lw=0.7, ls=(0, (3, 2)))
        ax.text(21.6, -0.75, "full grid: 21 runs", fontsize=6.0, color=SOFT)
        ax.set_xlim(0, 45); ax.set_xticks([0, 10, 21, 30, 40])
        ax.set_title(f"{ttl}  (target: {100 * target:.0f}% correct)", loc="left", fontsize=7.0, color=INK)
        ax.set_xlabel("AutoML runs per dataset (fewer is better)")
        frame(ax, grid="x")
    fig.suptitle("AutoML runs needed to be as reliable as the full grid", x=0.12, ha="left", y=1.1, fontsize=7.6)
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([NAMES[k] for k in order[::-1]])
    axes[0].tick_params(axis="y", length=0)
    save(fig, out, "fig3_A")


def fig3_B(res, out):
    fa, ff = summaries(res)
    order = ["grid", "random", "TS-shared", "bisection", "TS-shared-hier"]
    fig, axes = plt.subplots(1, 2, figsize=(TXT, 2.15), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, summ, ttl in zip(axes, [fa, ff], ["AutoGluon (settings tuned)", "FLAML (settings frozen)"]):
        ax.add_patch(plt.Rectangle((0, 0.85), 0.05, 0.17, color="#eaf2fb", lw=0, zorder=0))
        ax.text(0.003, 1.005, "accurate and safe", fontsize=6.2, color=HERO, va="bottom")
        for k in order:
            pts = [(summ[k][b]["p_unsafe"], summ[k][b]["p_correct"]) for b in ("6", "9", "21")]
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=COLS[k], lw=1.0, alpha=0.7, zorder=2)
            for j in range(2):
                ax.annotate("", xy=pts[j + 1], xytext=pts[j], arrowprops=dict(arrowstyle="-|>", color=COLS[k], lw=1.0,
                                                                             mutation_scale=7), zorder=3)
            ax.scatter(xs, ys, s=[10, 18, 34], color=COLS[k], edgecolor="white", linewidth=0.6, zorder=4)
            ax.text(xs[-1] + 0.004, ys[-1], NAMES[k], fontsize=6.3, color=COLS[k] if k != "random" else SOFT, va="center")
        ax.set_xlim(-0.005, 0.26); ax.set_ylim(0.42, 1.03)
        ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2]); ax.set_xticklabels(["0", "5", "10", "15", "20"])
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_yticklabels(["50", "60", "70", "80", "90", "100"])
        ax.set_xlabel("Unsafe answers (%)")
        ax.set_title(ttl + "  (arrows: 6 → 9 → 21 runs)", loc="left", fontsize=6.9)
        frame(ax, grid="both")
    axes[0].set_ylabel("Correct answers (%)")
    save(fig, out, "fig3_B")


def fig3_C(res, out):
    fa, ff = summaries(res)
    order = ["grid", "random", "TS-shared", "bisection", "TS-shared-hier"]
    fig, axes = plt.subplots(1, 2, figsize=(TXT, 2.0), sharey=True, gridspec_kw={"wspace": 0.3})
    for ax, summ, ttl in zip(axes, [fa, ff], ["AutoGluon (settings tuned)", "FLAML (settings frozen)"]):
        ax.axvline(21, color=FAINT, lw=0.8, zorder=0)
        ax.text(21.5, 0.43, "full grid size", fontsize=6.2, color=SOFT)
        ends = []
        for k in order:
            b = sorted(int(v) for v in summ[k]); y = [summ[k][str(v)]["p_correct"] for v in b]
            hero = k == "TS-shared-hier"
            ax.plot(b, y, color=COLS[k], lw=2.0 if hero else 1.2, zorder=3 if hero else 2,
                    ls="-" if k in ("TS-shared-hier", "bisection", "TS-shared") else (0, (3, 2)))
            if hero:
                ax.scatter(b, y, s=12, color=HERO, zorder=4, edgecolor="white", linewidth=0.5)
            ends.append([y[-1], k])
        ends.sort(); pos = [e[0] for e in ends]
        for _ in range(200):
            moved = False
            for i in range(1, len(pos)):
                if pos[i] - pos[i - 1] < 0.045:
                    m = (pos[i] + pos[i - 1]) / 2; pos[i - 1], pos[i] = m - 0.0225, m + 0.0225; moved = True
            if not moved:
                break
        for (yv, k), yl in zip(ends, pos):
            ax.text(43.5, yl, NAMES[k], fontsize=6.5, color=COLS[k] if k != "random" else SOFT, va="center")
        ax.set_xlim(5, 42.5); ax.set_ylim(0.4, 1.02)
        ax.set_xticks([6, 9, 12, 15, 21, 30, 42])
        ax.set_yticks([0.4, 0.6, 0.8, 1.0]); ax.set_yticklabels(["40", "60", "80", "100"])
        ax.set_xlabel("AutoML runs per dataset"); ax.set_title(ttl, loc="left", fontsize=7.2)
        frame(ax)
    axes[0].set_ylabel("Correct answers (%)")
    save(fig, out, "fig3_C")


def sheet(out, names, title, fname, ncol=1):
    imgs = [plt.imread(os.path.join(out, n + ".png")) for n in names]
    fig, axes = plt.subplots(len(imgs), 1, figsize=(9, 3.1 * len(imgs)))
    for ax, im, n in zip(axes, imgs, names):
        ax.imshow(im); ax.axis("off")
        ax.set_title("Option " + n.split("_")[1], loc="left", fontsize=13, fontweight="bold", color=INK)
    fig.suptitle(title, fontsize=14, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname), dpi=110); plt.close(fig)


def main(res, out):
    os.makedirs(out, exist_ok=True)
    fig1_A(res, out); fig1_B(res, out); fig1_C(res, out)
    fig3_A(res, out); fig3_B(res, out); fig3_C(res, out)
    sheet(out, ["fig1_A", "fig1_B", "fig1_C"], "Figure 1 alternatives", "sheet_fig1.png")
    sheet(out, ["fig3_A", "fig3_B", "fig3_C"], "Figure 3 alternatives", "sheet_fig3.png")
    print("ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
