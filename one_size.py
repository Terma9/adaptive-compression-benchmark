""""One size does not fit all datasets": what if every dataset used the SAME compression level?

Uses the monotone (isotonic) truth from adaptive_bench.py. For each shared level d, each dataset
uses its best method at that level; the dataset is "too strong" if AutoML is then more than
tau worse than uncompressed, and "too careful" if a stronger level would still be within tau.
Usage: python -I one_size.py <results_dir> [framework] [tau]
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adaptive_bench as ab  # noqa: E402


def main(results_dir, fw="AutoGluon", tau="0.10"):
    tau = float(tau)
    data = ab.load(results_dir, fw)
    names = sorted(data)
    best = {}
    rows = []
    for ds in names:
        f, _ = ab.truth(data[ds])
        best[ds] = ab.best_level(f, tau)
        rows.append(np.nanmin(f, 0))           # best method per level
    rows = np.array(rows)                       # datasets x levels
    out = {"individual_answers": {ds: (float(ab.LEVELS[b]) if b >= 0 else None) for ds, b in best.items()},
           "shared_level": {}}
    print(f"{fw}, tau {tau}: individual answers:",
          {ds: (ab.LEVELS[b] if b >= 0 else 'none') for ds, b in best.items()})
    for li, d in enumerate(ab.LEVELS):
        too_strong = [ds for k, ds in enumerate(names) if rows[k, li] > tau]
        too_careful = [ds for ds in names if best[ds] > li]
        out["shared_level"][f"{d:.2f}"] = {"too_strong": too_strong, "too_careful": too_careful}
        print(f"  one level {d:.2f} for all: too strong for {len(too_strong):2d}/{len(names)} {too_strong}; "
              f"too careful for {len(too_careful):2d}/{len(names)}")
    with open(os.path.join(results_dir, f"one_size_{fw}.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
