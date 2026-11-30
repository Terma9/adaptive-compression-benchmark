"""Robustness and sensitivity checks for the adaptive benchmark (adaptive_bench.py).

Same strategies, seeds and frozen settings as the paper; only the simulator or the task changes:
  truth = "iso"  : monotone (isotonic) fit of the measured grid (paper)
          "raw"  : the measured grid itself, bumps included (breaks the monotone model)
  noise_df       : None = Gaussian noise (paper); 3 = Student-t noise with 3 degrees of freedom
                   (occasional large outliers), scaled to the same standard deviation
  noise_mult     : run-to-run noise as a multiple of the estimated noise (0 = no noise)
  tau, delta     : tolerance and indifference zone

Results are stored per dataset, so that one can count datasets and bootstrap over datasets.
Usage: python -I robustness.py <results_dir> <variant> [variant ...]     (or "all")
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_bench as ab

BUDGETS = [6, 9, 12, 21]
METHODS = ["grid", "random", "bisection", "TS-shared", "TS-shared-hier"]   # same order = same seeds as the paper

VARIANTS = {}
for fw in ["AutoGluon", "FLAML"]:
    VARIANTS[f"{fw}_base"] = dict(fw=fw)
    VARIANTS[f"{fw}_raw"] = dict(fw=fw, truth="raw")
    VARIANTS[f"{fw}_t3"] = dict(fw=fw, noise_df=3)
    VARIANTS[f"{fw}_raw_t3"] = dict(fw=fw, truth="raw", noise_df=3)
    for nm in [0, 0.5, 2]:
        VARIANTS[f"{fw}_noise{nm:g}"] = dict(fw=fw, noise_mult=nm)
    for tau in [0.05, 0.15]:
        VARIANTS[f"{fw}_tau{tau:.2f}"] = dict(fw=fw, tau=tau)
    for delta in [0.01, 0.03]:
        VARIANTS[f"{fw}_delta{delta:.2f}"] = dict(fw=fw, delta=delta)


def simulate(results_dir, fw="AutoGluon", tau=0.10, delta=0.02, noise_mult=1.0, noise_df=None, truth="iso",
             sigma_model=0.04, dec_shift=0.01):
    ab.CONF, ab.CELL_SD, ab.GREEDY, ab.NOISE_DF = 0.5, 0.015, 0.0, noise_df
    data = ab.load(results_dir, fw)
    names = sorted(data)
    T = {ds: ab.truth(data[ds]) for ds in names}
    thetas = {ds: ab.theta_fit(data[ds]) for ds in names}
    cm, cs = np.zeros(21), np.full(21, ab.CELL_SD)
    vague = (np.r_[[0.05, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0, 0], cm],
             np.r_[[0.15, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.05, 0.05], cs])
    out = {m: {B: {} for B in BUDGETS} for m in METHODS}
    for ds in names:
        f_iso, sigma = T[ds]
        f = f_iso if truth == "iso" else data[ds]
        sigma = sigma * noise_mult
        strict = ab.best_level(f, tau - delta)
        Th = np.array([thetas[o] for o in names if o != ds])
        hier = (np.r_[Th.mean(0), cm], np.r_[np.maximum(Th.std(0) * 1.5, 0.02), cs])
        for m in METHODS:
            for B in BUDGETS:
                c = u = 0
                for s in range(ab.SEEDS):
                    rng = np.random.default_rng([names.index(ds), METHODS.index(m), B, s])
                    li, mi = ab.run(m, f, sigma, B, tau + dec_shift, rng, hier if m == "TS-shared-hier" else vague, sigma_model)
                    unsafe = li >= 0 and mi is not None and not (f[mi, li] <= tau + delta)
                    c += (li >= strict and not unsafe); u += unsafe
                out[m][B][ds] = {"correct": c / ab.SEEDS, "unsafe": u / ab.SEEDS}
    return out


def main(results_dir, *variants):
    if variants == ("all",):
        variants = list(VARIANTS)
    os.makedirs(os.path.join(results_dir, "robust"), exist_ok=True)
    for v in variants:
        res = simulate(results_dir, **VARIANTS[v])
        with open(os.path.join(results_dir, "robust", f"{v}.json"), "w") as fh:
            json.dump({"variant": v, "settings": VARIANTS[v], "per_dataset": res}, fh, indent=1)
        print(v)
        for m in METHODS:
            print(f"  {m:15s} correct " + " ".join(f"{np.mean([x['correct'] for x in res[m][B].values()]):.2f}" for B in BUDGETS)
                  + "   unsafe " + " ".join(f"{np.mean([x['unsafe'] for x in res[m][B].values()]):.2f}" for B in BUDGETS))


if __name__ == "__main__":
    main(*sys.argv[1:])
