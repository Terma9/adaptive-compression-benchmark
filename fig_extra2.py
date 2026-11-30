"""Two more candidate figures for a TS-specific advantage (AutoGluon and FLAML, final paper settings).

  A  fig_tiny.png  : correct answers with very small budgets (3, 4, 5, 6 runs per dataset)
  B  fig_calib.png : calibration of TS's stated confidence P(answer within tolerance) vs. how often
                     the answer really is within tolerance (TS shared prior, 9 runs)
Usage: python -I fig_extra2.py <results_dir> <out_dir>
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_bench as ab  # noqa: E402
from fig_options import COL, INK, SOFT, FAINT, HERO, NAMES, COLS, frame, save  # noqa: E402

TAU, DELTA, SEEDS = 0.10, 0.02, 100
STRATS = ["TS-shared-hier", "bisection", "TS-shared", "random", "grid"]
TINY = [3, 4, 5, 6]


def setup(res, fw):
    ab.CELL_SD, ab.CONF = 0.015, 0.5
    data = ab.load(res, fw); names = sorted(data)
    th = {d: ab.theta_fit(data[d]) for d in names}
    vague = (np.r_[[0.05, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0, 0], np.zeros(21)],
             np.r_[[0.15, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.05, 0.05], np.full(21, ab.CELL_SD)])
    return data, names, th, vague


def prior_for(s, ds, names, th, vague):
    if s != "TS-shared-hier":
        return vague
    Th = np.array([th[o] for o in names if o != ds])
    return (np.r_[Th.mean(0), np.zeros(21)], np.r_[np.maximum(Th.std(0) * 1.5, 0.02), np.full(21, ab.CELL_SD)])


def tiny(res, fw):
    data, names, th, vague = setup(res, fw)
    out = {s: [] for s in STRATS}
    for B in TINY:
        for s in STRATS:
            ok = []
            for di, ds in enumerate(names):
                f, sigma = ab.truth(data[ds]); strict = ab.best_level(f, TAU - DELTA)
                for seed in range(SEEDS):
                    rng = np.random.default_rng([di, STRATS.index(s), B, seed, 11])
                    li, mi = ab.run(s, f, sigma, B, TAU + 0.01, rng, prior_for(s, ds, names, th, vague), 0.04)
                    unsafe = li >= 0 and mi is not None and not (f[mi, li] <= TAU + DELTA)
                    ok.append(li >= strict and not unsafe)
            out[s].append(float(np.mean(ok)))
    return out


def calib(res, fw, B=9):
    data, names, th, vague = setup(res, fw)
    conf, hit = [], []
    for di, ds in enumerate(names):
        f, sigma = ab.truth(data[ds])
        for seed in range(SEEDS):
            rng = np.random.default_rng([di, seed, 23])
            ab.LAST_PSAFE = None
            li, mi = ab.run("TS-shared-hier", f, sigma, B, TAU + 0.01, rng, prior_for("TS-shared-hier", ds, names, th, vague), 0.04)
            if li is None or li < 0 or mi is None or ab.LAST_PSAFE is None:
                continue
            conf.append(ab.LAST_PSAFE); hit.append(f[mi, li] <= TAU + DELTA)
    return np.array(conf), np.array(hit)


def fig_tiny(ta, tf, out):
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.85), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, t, ttl in zip(axes, [ta, tf], ["AutoGluon", "FLAML (held out)"]):
        for s in STRATS[::-1]:
            hero = s == "TS-shared-hier"
            ax.plot(TINY, [100 * v for v in t[s]], color=COLS[s], lw=2.0 if hero else 1.1, zorder=3 if hero else 2,
                    ls="-" if s in ("TS-shared-hier", "TS-shared", "bisection") else (0, (3, 2)),
                    marker="o" if hero else None, ms=3.5, mec="white", mew=0.5)
        ax.set_xticks(TINY); ax.set_xlabel("AutoML runs"); ax.set_title(ttl, loc="left", fontsize=7.2)
        ax.set_ylim(0, 100); frame(ax)
    axes[0].set_ylabel("Correct answers (%)")
    hd = [plt.Line2D([], [], color=COLS[s], lw=2.0 if s == "TS-shared-hier" else 1.1, label=NAMES[s],
                     ls="-" if s in ("TS-shared-hier", "TS-shared", "bisection") else (0, (3, 2))) for s in STRATS]
    fig.legend(handles=hd, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.52, 1.2), fontsize=6.2,
               handlelength=1.8, columnspacing=1.0)
    save(fig, out, "fig_tiny")


def fig_calib(ca, ha, cf, hf, out):
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    ax.plot([0.5, 1], [0.5, 1], color=FAINT, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.text(0.53, 0.56, "perfectly calibrated", color=SOFT, fontsize=6.2, rotation=38)
    edges = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001]
    for c, h, col, lab in [(ca, ha, HERO, "AutoGluon"), (cf, hf, "#7a8a9a", "FLAML (held out)")]:
        xs, ys, ns = [], [], []
        for lo, hi in zip(edges, edges[1:]):
            m = (c >= lo) & (c < hi)
            if m.sum() >= 15:
                xs.append(c[m].mean()); ys.append(h[m].mean()); ns.append(m.sum())
        ax.plot(xs, ys, color=col, lw=1.6, marker="o", ms=4, mec="white", mew=0.6, label=lab, zorder=3)
    ax.set_xlim(0.5, 1.0); ax.set_ylim(0.5, 1.0)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_xticklabels(["50", "60", "70", "80", "90", "100"])
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); ax.set_yticklabels(["50", "60", "70", "80", "90", "100"])
    ax.set_xlabel("Confidence stated by TS that its answer is safe (%)")
    ax.set_ylabel("Answers that are truly safe (%)")
    ax.legend(frameon=False, fontsize=6.4, loc="lower right")
    frame(ax, grid="both")
    save(fig, out, "fig_calib")


def main(res, out):
    os.makedirs(out, exist_ok=True)
    ta, tf = tiny(res, "AutoGluon"), tiny(res, "FLAML")
    for nm, t in [("AutoGluon", ta), ("FLAML", tf)]:
        print(nm, {s: [round(100 * v) for v in t[s]] for s in STRATS})
    ca, ha = calib(res, "AutoGluon"); cf, hf = calib(res, "FLAML")
    for nm, c, h in [("AutoGluon", ca, ha), ("FLAML", cf, hf)]:
        print(nm, "n", len(c), "mean stated conf", round(c.mean(), 3), "actual safe", round(h.mean(), 3))
        for lo, hi in [(0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
            m = (c >= lo) & (c < hi)
            if m.sum():
                print(f"   conf {lo}-{hi}: n={m.sum()} stated {c[m].mean():.2f} actual {h[m].mean():.2f}")
    json.dump({"tiny_AutoGluon": ta, "tiny_FLAML": tf}, open(os.path.join(res, "extra_tiny.json"), "w"), indent=1)
    fig_tiny(ta, tf, out); fig_calib(ca, ha, cf, hf, out)
    print("ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
