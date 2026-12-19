# Provenance

This repository was assembled for the paper from an explicit list of files. The research project's development history,
simulator assets, cached prediction fields and model checkpoints are not included.

## Result files

The three CSV files in `results/` are seed-level summaries. Each row is one trained run averaged over the
168 retrospectively screened historical simulations and 25 snapshots (4,200 paired frames per run).

| File | Rows | Contents | Origin |
| --- | --- | --- | --- |
| `historical_oracle_by_seed.csv` | 49 | Matched-floor Δlog-SSIM, ΔIoU and the unmatched (cached-log) Δlog-SSIM diagnostic | Matched-floor rescoring of the archived prediction caches |
| `historical_ssim_components_by_seed.csv` | 49 | Luminance, contrast–structure and interaction contributions to Δlog-SSIM | Per-pixel SSIM decomposition of 205,800 paired frame scores, averaged per run |
| `historical_sensitivity_by_seed.csv` | 245 | Δlog-SSIM and ΔIoU after scaling to 0.8, 0.9, 1.0, 1.1 and 1.2 times the target sum | Same rescoring, five supplied-sum multipliers |

Configuration keys: `cta_ffl_tc` (CTA-TC), `cta_ffl_konly` (CTA-K), `fno_tc` (FNO-TC), `pix2pix_tc` (Pix2Pix-TC) and
`ms_tmo_tc` (MS-TMO-TC). CTA-K has nine available runs; the others have ten.

## Verification

Before release, the following checks were run:

- Every value in the three CSV files equals the corresponding value in the analysis outputs from which the paper's
  tables were built (largest difference 0, or 1e-16 for the decomposition means).
- `python -m plume_audit.replay` reproduces all 190 values printed in Tables 1, 2 and 4 of the paper at their printed
  precision, including the Holm-adjusted significance marks.
- The evaluator reproduces the paper's frame-level raw scores, scales and corrected scores on spot-checked cached
  frames, and the Figure 1 frame's IoU and threshold crossings.
- The regression tests, the demo and the replay pass from a clean copy, and the committed figures are regenerated
  byte for byte with the package versions listed in the README.

## Relation to the archived evaluator

The paper's original evaluator scored the raw arm on unprocessed cached logarithms, which reach far below the log
floor, and the corrected arm after the shared `log10(x + 1e-12)` conversion. That mixed convention inflates the apparent
log-SSIM gain. The evaluator released here applies the shared conversion to both arms. The cached-log score is
available only as the opt-in `cached_log_diagnostic`. The archived evaluator also returned the raw field after an
infeasible request; the released evaluator instead reports `infeasible_zero_prediction_sum` with undefined corrected
metrics.

## Use of language-model tools

Language-model tools assisted with assembling the repository, writing documentation and checking code and statistics.
The authors reviewed the content and are responsible for it.
