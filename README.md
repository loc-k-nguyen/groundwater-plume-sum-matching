# Oracle Sum Matching in Groundwater Surrogates

[![CPU checks](https://github.com/loc-k-nguyen/groundwater-plume-sum-matching/actions/workflows/ci.yml/badge.svg)](https://github.com/loc-k-nguyen/groundwater-plume-sum-matching/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Evaluation code and seed-level summaries for **Oracle Sum Matching in Groundwater Surrogates: Log-SSIM and
Plume-Overlap Trade-Offs** by Loc K. Nguyen, Theo S. Sarris and Binh P. Nguyen (ICMLSC 2027, accepted).

Matching a surrogate's concentration field to a supplied concentration sum can raise log-SSIM and lower overlap with
the simulated plume at the same time. Across 49 frozen runs, four of five configurations showed this trade-off under
seed-level tests with Holm adjustment. The log-SSIM gain comes from the luminance term: in all 40 runs of the four
transport-conditioned configurations, the contrast–structure contribution decreased. For FNO-TC, the mean log-SSIM
change was +0.0027 with a shared log floor and +0.0450 when the raw arm was scored on unprocessed cached logs.

![Historical log-SSIM and IoU changes, with marginal intervals over trained seeds](figures/historical_tradeoff.png)

## Installation

Python 3.9 or newer. Everything runs on CPU.

```shell
python -m pip install -r requirements.txt
```

## Run the synthetic demo

```shell
python -m plume_audit.demo
```

The demo generates two analytic fields and writes `outputs/demo/synthetic_demo.png` and `outputs/demo/metrics.json`.
It adds a weak skirt around an underpredicted plume. Sum matching raises log-SSIM by about 0.051 and lowers
thresholded IoU by about 0.112 as the skirt crosses the threshold. A second case records an all-zero prediction as
infeasible when the supplied sum is positive.

![Synthetic plume target, raw prediction, and sum-matched prediction](figures/synthetic_demo.png)

## Evaluate a pair of fields

```python
from plume_audit import evaluate_frame

report = evaluate_frame(target_concentration, cached_log10_prediction)
```

Pass two finite, equally shaped 2D arrays. `target_concentration` is in linear concentration units and
`cached_log10_prediction` holds base-10 logarithms. The default supplied sum is the clipped target sum, which is
oracle information. Pass `supplied_sum=...` to evaluate a total obtained elsewhere. The total is an unweighted
concentration sum; a physical mass budget would also need cell water volumes, boundary fluxes and source or sink terms.

Both prediction arms are scored as `log10(concentration + 1e-12)`. Log-SSIM uses a 7 × 7 uniform window with sample
covariance, a fixed data range of 14 and a target-derived crop padded by eight cells around the `1e-8` target mask,
which must contain at least 64 pixels. IoU and threshold crossings use the full grid. The report also gives the
luminance, contrast–structure and interaction contributions to the log-SSIM change. Undefined metrics are `None`, and
a zero predicted sum with a positive supplied sum returns the status `infeasible_zero_prediction_sum`. The opt-in
`cached_log_diagnostic=True` adds the legacy score of the raw arm on unprocessed cached logs, for comparison only.

## Regenerate the paper's summary statistics

```shell
python -m plume_audit.replay
python -m unittest discover -s tests
```

The replay writes `outputs/replay/historical_summary.csv` and regenerates the main figure. It computes seed means,
sample SDs, marginal Student-t 95% intervals and two-sided Wilcoxon signed-rank tests with Holm adjustment, and
reproduces every value printed in these tables of the paper:

| Paper table | Input in `results/` |
| --- | --- |
| 1 · Paired oracle changes | `historical_oracle_by_seed.csv`: 49 runs, matched-floor log-SSIM, IoU and the unmatched diagnostic |
| 2 · Log-SSIM decomposition | `historical_ssim_components_by_seed.csv`: 49 runs, luminance, contrast–structure and interaction |
| 4 · Sensitivity to the supplied sum | `historical_sensitivity_by_seed.csv`: 245 rows, multipliers 0.8 to 1.2 |

Each row summarizes one trained run over 168 retrospectively screened historical simulations and 25 snapshots, so the
intervals condition on those cases. Column definitions and verification steps are in
[docs/PROVENANCE.md](docs/PROVENANCE.md).

Numerical checks used Python 3.9.13, NumPy 1.26.4, SciPy 1.11.4, scikit-image 0.19.2 and Matplotlib 3.9.4.

## Repository layout

```
plume_audit/
  evaluation.py   frame-level evaluator (shared log floor, IoU, threshold crossings, SSIM decomposition)
  demo.py         synthetic example
  replay.py       seed-level statistics and the main figure
results/          seed-level summaries behind Tables 1, 2 and 4
figures/          committed copies of the two generated figures
tests/            regression tests
docs/             provenance and verification notes
```

## Scope

The simulator assets, cached prediction fields and trained checkpoints are subject to access restrictions and are not
included. The fresh-realization check, the frame-level rescoring and model training in the paper therefore cannot be
rerun from this repository. The evaluator and the synthetic demo are independent of those assets.

## Citation

Please cite the paper; [CITATION.cff](CITATION.cff) gives the reference, and GitHub's "Cite this repository" button
formats it.

## License

MIT; see [LICENSE](LICENSE).
