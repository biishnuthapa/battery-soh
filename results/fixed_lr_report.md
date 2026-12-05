# Task 1b: fixed linear regression (development evaluation)

Change from the earlier version that re-selected the model in every fold: the deployed model is
fixed to linear regression. The band rule is unchanged (max of per-cell 90th-percentile residuals,
each calibration cell predicted by a model fitted without it). No band tuning against outer results.

Rationale: capacity keeps fading below the training label range, and tree models cannot
extrapolate (they flatten on B0006); per-fold selection on 2–3 cells was unstable.
**Caveat:** this choice was informed by development results on these same 4 NASA cells,
so it must be confirmed on cells not used during development (Task 4).

| Cell | MAE (SOH pts) | Band ± (SOH pts) | Coverage (%) | R1 | R2 | R3 |
|---|---:|---:|---:|---|---|---|
| B0005 | 2.02 | 25.24 | 100.0 | pass | fail (30.0 %, just under) | pass |
| B0006 | 3.14 | 5.49 | 78.3 | fail | fail | **fail** |
| B0007 | 1.28 | 10.44 | 100.0 | pass | pass | pass |
| B0018 | 1.56 | 17.80 | 100.0 | pass | pass | pass |

| Weighting | MAE | vs best baseline | Coverage | Avg full width |
|---|---:|---:|---:|---:|
| equal-cell | 2.00 | −33.6 % | 94.6 % | 29.5 pts |
| session-weighted | 2.03 | −33.7 % | 94.3 % | 29.1 pts |

Compared with Task 1 (per-fold selection): aggregate R1 and R2 now pass; R3 fails on B0006;
bands remain wide (±5 to ±25 points).

## Why the band is still wide
Each calibration residual comes from a model fitted on only 2 cells. Per-cell 90th-percentile
errors range from 3 to 25 SOH points depending on which 2 cells are used, so with 4 cells
no rule is both narrow and reliable. Next step: more cells (Task 4) before Task 2.

Demo bundle: linear regression, band ±0.209 Ah (±10.4 SOH points), trained on B0005/B0006/B0018;
B0007 excluded from fitting and calibration. Input tests: 20/20 broken rejected, 0 crashes,
3/3 good accepted (saved as `fixed_lr_input_tests.csv`; reference `input_tests.csv` restored).
Unit tests: 6 pass (adds a test that the default deploys linear regression only).
