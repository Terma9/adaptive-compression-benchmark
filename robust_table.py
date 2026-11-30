"""LaTeX table for the robustness section from results/robust_summary.json.
Usage: python -I robust_table.py <results_dir> <out.tex>"""
import sys, json, os

ROWS = [("Paper setting", "base"), ("Measured grid as truth", "raw"), ("Heavy-tailed noise ($t_3$)", "t3"),
        ("Both of the above", "raw_t3"), ("No noise", "noise0"), ("Half the noise", "noise0.5"),
        ("Double the noise", "noise2"), ("$\\tau = 5\\%$", "tau0.05"), ("$\\tau = 15\\%$", "tau0.15"),
        ("$\\delta = 1$ point", "delta0.01"), ("$\\delta = 3$ points", "delta0.03")]
OTHERS = ["grid", "random", "bisection"]


def cell(a, b, higher_better):
    fa, fb = f"{a:.2f}"[1:] if a < 1 else "1.0", f"{b:.2f}"[1:] if b < 1 else "1.0"
    a, b = round(a, 2), round(b, 2)
    win = a > b if higher_better else a < b
    return (f"\\textbf{{{fa}}}" if win else fa) + " / " + fb


def main(results_dir, out):
    S = json.load(open(os.path.join(results_dir, "robust_summary.json")))
    lines = []
    for label, key in ROWS:
        row = [label]
        for fw in ["AutoGluon", "FLAML"]:
            m = S[f"{fw}_{key}"]["mean"]
            c6 = m["6"]; u9 = m["9"]
            row.append(cell(c6["TS-shared-hier"]["correct"], max(c6[o]["correct"] for o in OTHERS), True))
            row.append(cell(u9["TS-shared-hier"]["unsafe"], min(u9[o]["unsafe"] for o in OTHERS), False))
        lines.append(" & ".join(row) + " \\\\")
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
