"""Rebuild the bachelor thesis' full results grid (ground truth for "adaptive benchmarking").

Reads the saved AutoML test-set predictions (one file per dataset x method x dropout level,
plus NONE = uncompressed) for AutoGluon and FLAML, and the true test targets from the TSER
archive (TEST split, target = value after the last ':' of each line). Computes test RMSE per
configuration and how much worse it is than uncompressed (relative RMSE change).

Output: results/thesis_grid.json  {framework: {dataset: {"NONE": rmse, "<method>@<level>": rmse}}}
Usage: python -I thesis_grid.py <thesis_dir> <tser.zip> <out_dir>
"""
import sys, os, io, re, json, zipfile
import numpy as np

FRAMEWORKS = {"AutoGluon": "PredictionsAllDatasets_agluon", "FLAML": "PredictionsAllDatasets"}


def test_targets(zf, name):
    ys, data = [], False
    with zf.open(f"{name}/{name}_TEST.ts") as fh:
        for raw in io.TextIOWrapper(fh, encoding="utf-8"):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("@data"):
                data = True; continue
            if data:
                ys.append(float(line.rsplit(":", 1)[1]))
    return np.array(ys)


def main(thesis_dir, tser_zip, out_dir):
    zf = zipfile.ZipFile(tser_zip)
    out, ycache = {}, {}
    for fw, sub in FRAMEWORKS.items():
        out[fw] = {}
        root = os.path.join(thesis_dir, sub)
        for ds in sorted(os.listdir(root)):
            if ds not in ycache:
                ycache[ds] = test_targets(zf, ds)
            y = ycache[ds]
            res = {}
            for fn in sorted(os.listdir(os.path.join(root, ds))):
                m = re.match(r"(NONE|([\d.]+)_(dct|dft|dwt))_" + re.escape(ds) + r"_predictions\.npy$", fn)
                if not m:
                    continue
                p = np.load(os.path.join(root, ds, fn), allow_pickle=False).astype(float).ravel()
                if len(p) != len(y):
                    print(f"  ! length mismatch {fw} {ds} {fn}: {len(p)} vs {len(y)}"); continue
                key = "NONE" if m.group(1) == "NONE" else f"{m.group(3)}@{float(m.group(2)):.2f}"
                res[key] = float(np.sqrt(np.mean((p - y) ** 2)))
            out[fw][ds] = res
            base = res.get("NONE")
            line = " ".join(f"{k}:{100 * (v / base - 1):+.0f}%" for k, v in sorted(res.items()) if k != "NONE" and base)
            print(f"{fw:9s} {ds:27s} n_test={len(y):6d} configs={len(res):2d} raw RMSE={base}\n   {line}", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "thesis_grid.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
