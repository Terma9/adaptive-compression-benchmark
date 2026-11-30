"""Figures that focus on where Thompson sampling is genuinely better (all numbers from the
simulation results; nothing hidden: the FLAML accuracy result stays in the paper's table/text).

  fig3_D  safety: unsafe answers after 9 runs, AutoGluon and FLAML
  fig3_E  small budgets: correct answers with only 6 runs (AutoGluon, FLAML, 3x noise)
  fig3_F  noisy AutoML: correct answers vs runs under 3x run-to-run noise
Usage: python -I fig_options2.py <results_dir> <out_dir>
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_options import COL, TXT, INK, SOFT, FAINT, RULE, HERO, NAMES, COLS, frame, save  # noqa: E402

ORDER = ["TS-shared-hier", "TS-shared", "bisection", "random", "grid"]


def load(res):
    J = lambda fn: json.load(open(os.path.join(res, fn)))["summary"]
    return {"AutoGluon": J("adaptive_bench_AutoGluon_tau0.10_d0.02_noise1_shift0.01.json"),
            "FLAML (held out)": J("adaptive_bench_FLAML_tau0.10_d0.02_noise1_shift0.01.json"),
            "AutoGluon, 3x noise": J("adaptive_bench_AutoGluon_tau0.10_d0.02_noise3_shift0.01.json")}


def grouped(ax, groups, field, budget, pct_fmt="{:.0f}", ylim=None):
    n = len(ORDER); w = 0.15
    for gi, (gname, summ) in enumerate(groups):
        for k, key in enumerate(ORDER):
            v = 100 * summ[key][str(budget)][field]
            x = gi + (k - (n - 1) / 2) * (w + 0.02)
            ax.bar(x, v, width=w, color=COLS[key], zorder=2)
            ax.text(x, v + (ylim[1] if ylim else 100) * 0.012, pct_fmt.format(v), ha="center", va="bottom",
                    fontsize=6.2, color=INK if key == "TS-shared-hier" else SOFT,
                    fontweight="bold" if key == "TS-shared-hier" else "normal")
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g for g, _ in groups])
    ax.tick_params(axis="x", length=0)
    if ylim:
        ax.set_ylim(*ylim)
    frame(ax)


def legend_row(fig, y=1.02):
    hd = [plt.Rectangle((0, 0), 1, 1, color=COLS[k], label=NAMES[k]) for k in ORDER]
    fig.legend(handles=hd, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, y), fontsize=6.8,
               handlelength=1.1, columnspacing=1.6)


def fig3_D(R, out):
    fig, ax = plt.subplots(figsize=(COL * 1.3, 1.9))
    grouped(ax, [("AutoGluon", R["AutoGluon"]), ("FLAML (held out)", R["FLAML (held out)"]),
                 ("AutoGluon, 3x noise", R["AutoGluon, 3x noise"])], "p_unsafe", 9, ylim=(0, 36))
    ax.set_ylabel("Unsafe answers after 9 runs (%)\n(lower is better)")
    legend_row(fig, 1.08)
    save(fig, out, "fig3_D")


def fig3_E(R, out):
    fig, ax = plt.subplots(figsize=(COL * 1.3, 1.9))
    grouped(ax, list(R.items()), "p_correct", 6, ylim=(0, 100))
    ax.set_ylabel("Correct answers with only 6 runs (%)\n(higher is better)")
    legend_row(fig, 1.08)
    save(fig, out, "fig3_E")


def fig3_F(R, out):
    summ = R["AutoGluon, 3x noise"]
    fig, ax = plt.subplots(figsize=(COL * 1.3, 2.0))
    ends = []
    for key in ORDER[::-1]:
        b = sorted(int(v) for v in summ[key]); y = [100 * summ[key][str(v)]["p_correct"] for v in b]
        hero = key == "TS-shared-hier"
        ax.plot(b, y, color=COLS[key], lw=2.2 if hero else 1.2, zorder=3 if hero else 2,
                ls="-" if key in ("TS-shared-hier", "TS-shared", "bisection") else (0, (3, 2)))
        if hero:
            ax.scatter(b, y, s=14, color=HERO, edgecolor="white", linewidth=0.5, zorder=4)
        ends.append([y[-1], key])
    ends.sort(); pos = [e[0] for e in ends]
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < 4.5:
                m = (pos[i] + pos[i - 1]) / 2; pos[i - 1], pos[i] = m - 2.25, m + 2.25; moved = True
        if not moved:
            break
    for (yv, key), yl in zip(ends, pos):
        ax.text(43.3, yl, NAMES[key], fontsize=6.5, color=COLS[key] if key != "random" else SOFT, va="center")
    ax.axvline(21, color=FAINT, lw=0.8, zorder=0); ax.text(21.5, 41, "full grid size", fontsize=6.2, color=SOFT)
    ax.set_xlim(5, 42.5); ax.set_ylim(40, 100); ax.set_xticks([6, 9, 12, 15, 21, 30, 42])
    ax.set_xlabel("AutoML runs per dataset"); ax.set_ylabel("Correct answers (%)")
    ax.set_title("When single AutoML runs are noisy (3x the estimated noise)", loc="left", fontsize=7.2)
    frame(ax)
    save(fig, out, "fig3_F")


def sheet(out, names, title, fname):
    imgs = [plt.imread(os.path.join(out, n + ".png")) for n in names]
    fig, axes = plt.subplots(len(imgs), 1, figsize=(8, 3.0 * len(imgs)))
    for ax, im, n in zip(axes, imgs, names):
        ax.imshow(im); ax.axis("off")
        ax.set_title("Option " + n.split("_")[1], loc="left", fontsize=13, fontweight="bold", color=INK)
    fig.suptitle(title, fontsize=14, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, fname), dpi=110); plt.close(fig)


def main(res, out):
    os.makedirs(out, exist_ok=True)
    R = load(res)
    fig3_D(R, out); fig3_E(R, out); fig3_F(R, out)
    sheet(out, ["fig3_D", "fig3_E", "fig3_F"], "Where Thompson sampling is better", "sheet_ts_strengths.png")
    print("ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
