# One Compression Level Does Not Fit All

Code and data for the working paper *"One Compression Level Does Not Fit All: Adaptive Benchmarking of Lossy Time Series Compression with Thompson Sampling"* (Simon Kraus, Hasso Plattner Institute, 2026).

Paper: [doi:10.5281/zenodo.24691460](https://doi.org/10.5281/zenodo.24691460)

**Question.** How strongly can a time series dataset be compressed before an AutoML model trained on it gets noticeably worse? The answer differs a lot between datasets, and finding it by evaluating every configuration (a full grid of 20-minute AutoML runs) is expensive and, because AutoML runs are noisy, not even reliable. The paper compares strategies that choose the next AutoML run adaptively: full grid, random order, binary search, and Thompson sampling with a monotone model, with and without a prior shared across datasets.

**Main results (simulation that replays the measured benchmark):**
- One shared compression level fails: 90% is too aggressive for 5 of 11 datasets.
- Thompson sampling with a shared prior finds an acceptable level in 85% of cases after 6 runs and 92% after 9 runs, while the full grid of 21 runs is correct in 88% of cases.
- Thompson sampling gives the fewest unsafe answers (2–4% after 9 runs vs. 7–17%).
- A simple binary search is just as accurate from 9 runs on and is the most accurate strategy on the held-out FLAML grid.
- Robustness (Section 5.3): with a simulator that violates the model's assumptions (measured grid as truth, heavy-tailed noise), with half/double/no noise and with other tolerances, Thompson sampling stays the safest strategy whenever runs are noisy; per dataset it gives fewer unsafe answers than binary search on 7 of 11 datasets on both systems. Its accuracy advantage at 6 runs is not significant in a bootstrap over datasets.

## Contents

| Path | What it is |
|---|---|
| `results/thesis_grid.csv`, `results/thesis_grid.json` | The benchmark: test RMSE of AutoGluon and FLAML for 11 TSER datasets × {DCT, DFT, DWT} × 7 compression levels, plus the uncompressed baseline (one 20-minute AutoML run each, from the author's bachelor thesis) |
| `results/dataset_info.json` | Train/test sizes, dimensions and series lengths of the datasets |
| `results/adaptive_bench_*.json` | Simulation results used in the paper (AutoGluon, FLAML, AutoGluon with 3× noise) |
| `results/one_size_*.json` | "One level for all" analysis (Table 2) |
| `results/extra_tiny.json` | Very small budgets (3–6 runs) reported in the text |
| `adaptive_bench.py` | The simulation: ground truth, noise model, all five strategies, evaluation |
| `one_size.py` | One shared level for all datasets |
| `fig_paper.py` (+ `fig_real.py`, `fig_final.py`, `fig_options*.py`) | All paper figures |
| `fig_extra2.py` | Very small budgets and calibration of the stated confidence |
| `robustness.py`, `robust_summary.py`, `robust_table.py` | Robustness and sensitivity checks (Table 4): misspecified simulator, noise levels, tolerances; per-dataset counts and bootstrap over datasets |
| `results/robust/`, `results/robust_summary.json` | Their results, stored per dataset |
| `thesis_grid.py` | Builds the benchmark table from the saved AutoML predictions (raw predictions not included) |
| `figures/` | The paper figures (PDF and PNG) |
| `paper/` | LaTeX source of the paper (ACM template) |

## Reproduce

Python 3.10 with `numpy`, `scipy` and `matplotlib` (see `requirements.txt`). All random seeds are fixed; each simulation takes a few minutes on a laptop.

```bash
pip install -r requirements.txt

# simulations (write results/adaptive_bench_*.json)
python adaptive_bench.py results AutoGluon
python adaptive_bench.py results FLAML
python adaptive_bench.py results AutoGluon 0.10 0.02 0.06 0.5 3    # 3x run-to-run noise

# one shared level for all datasets
python one_size.py results AutoGluon
python one_size.py results FLAML

# figures
python fig_paper.py results figures

# very small budgets and calibration (numbers quoted in the text)
python fig_extra2.py results figures_extra

# robustness checks (22 settings, about 3 minutes each; Table 4)
python robustness.py results all
python robust_summary.py results
python robust_table.py results robust_rows.tex
```

The defaults in `adaptive_bench.py` are the final settings of the paper. They were chosen on the AutoGluon grid and kept fixed for FLAML, which serves as a held-out check.

## Data sources

The datasets come from the Monash, UEA and UCR Time Series Extrinsic Regression archive (Tan et al., 2020; <https://tseregression.org>). The AutoML results were produced in the author's bachelor thesis at TU Berlin (2024), supervised by Prof. Dr. Matthias Boehm and Carlos Enrique Muniz-Cuza. Compression details follow the working paper "Time Series Lossy Compression Using Wavelet, Fourier, and Cosine Transforms" (Zenodo, doi:10.5281/zenodo.17772242).

## License

Code: MIT License (see `LICENSE`). The benchmark table may be reused with a citation of the paper; the underlying datasets keep the licenses of their original sources.
