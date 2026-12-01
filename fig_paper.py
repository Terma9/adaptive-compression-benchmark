"""Final paper figures (chosen 30.11.): 'real data' look with bright colours for Figs. 1, 3, 4
(fig_real.py, grey confidence bands kept) and the heatmap (fig_final.py) in the same font.
Usage: python -I fig_paper.py <results_dir> <out_dir>
"""
import sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_final as ff  # noqa: E402
import fig_real as fr  # noqa: E402  (sets the Arial 'real' rcParams on import)
import fig_heatmap_v2 as fh  # noqa: E402


def main(res, out):
    os.makedirs(out, exist_ok=True)
    fr.SKIP_GREY_BANDS = False
    fr.fig_overview(res, out)
    fr.fig_results(res, out)
    fr.fig_safety(res, out)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]})
    fh.fig_heatmap(res, out)   # clearer heatmap (1 Dec): tolerance colours, signed values, legend
    print("ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
