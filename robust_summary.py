"""Summarise results/robust/*.json: main numbers per variant, per-dataset win counts and a
bootstrap over datasets (the honest unit of uncertainty: 11 datasets, not 1,100 cases).
Usage: python -I robust_summary.py <results_dir>   -> prints tables, writes results/robust_summary.json
"""
import sys, os, json, glob
import numpy as np

M = ["grid", "random", "bisection", "TS-shared", "TS-shared-hier"]
SHORT = {"grid": "grid", "random": "rand", "bisection": "bin", "TS-shared": "TSown", "TS-shared-hier": "TSsh"}


def arr(res, m, B, key):
    d = res[m][str(B)]
    return np.array([d[ds][key] for ds in sorted(d)])


def main(results_dir):
    out = {}
    files = sorted(glob.glob(os.path.join(results_dir, "robust", "*.json")))
    print(f"{'variant':22s} | correct@6 " + " ".join(f"{SHORT[m]:>5s}" for m in M) + " | correct@9 " +
          " ".join(f"{SHORT[m]:>5s}" for m in M) + " | unsafe@9 " + " ".join(f"{SHORT[m]:>5s}" for m in M))
    for fn in files:
        v = os.path.basename(fn)[:-5]
        res = json.load(open(fn))["per_dataset"]
        row = {B: {m: {k: float(arr(res, m, B, k).mean()) for k in ["correct", "unsafe"]} for m in M} for B in [6, 9, 12, 21]}
        # per-dataset counts at B = 9: TS-shared-hier safer (fewer unsafe) than / as safe as each other strategy
        counts = {}
        for o in ["grid", "random", "bisection"]:
            a, b = arr(res, "TS-shared-hier", 9, "unsafe"), arr(res, o, 9, "unsafe")
            counts[o] = {"fewer": int((a < b - 1e-9).sum()), "equal": int((abs(a - b) < 1e-9).sum()), "more": int((a > b + 1e-9).sum())}
        # bootstrap over datasets
        rng = np.random.default_rng(0)
        n = len(arr(res, "grid", 9, "unsafe"))
        idx = rng.integers(n, size=(5000, n))
        boot = {}
        for B, key in [(6, "correct"), (9, "correct"), (9, "unsafe"), (21, "correct")]:
            boot[f"{key}@{B}"] = {}
            for m in M:
                x = arr(res, m, B, key)[idx].mean(1)
                boot[f"{key}@{B}"][m] = [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]
            for o in ["grid", "bisection"]:
                dlt = (arr(res, "TS-shared-hier", B, key) - arr(res, o, B, key))[idx].mean(1)
                boot[f"{key}@{B}"][f"TSsh-{o}"] = [round(float(np.percentile(dlt, 2.5)), 3), round(float(np.percentile(dlt, 97.5)), 3)]
        out[v] = {"mean": row, "unsafe9_counts_TSsh_vs": counts, "bootstrap95": boot}
        print(f"{v:22s} |           " + " ".join(f"{row[6][m]['correct']:5.2f}" for m in M) + " |           " +
              " ".join(f"{row[9][m]['correct']:5.2f}" for m in M) + " |          " +
              " ".join(f"{row[9][m]['unsafe']:5.2f}" for m in M))
    print("\nTS, shared prior vs. others, unsafe@9, datasets with fewer / equal / more unsafe answers:")
    for v in out:
        c = out[v]["unsafe9_counts_TSsh_vs"]
        print(f"  {v:22s} " + "  ".join(f"{o}: {c[o]['fewer']}/{c[o]['equal']}/{c[o]['more']}" for o in c))
    print("\nBootstrap over datasets (95%), base variants:")
    for v in [k for k in out if k.endswith("_base")]:
        for k, d in out[v]["bootstrap95"].items():
            print(f"  {v:15s} {k:11s} " + "  ".join(f"{SHORT.get(m, m)} {lo:.2f}-{hi:.2f}" for m, (lo, hi) in d.items()))
    json.dump(out, open(os.path.join(results_dir, "robust_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
