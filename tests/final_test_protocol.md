# Final-test protocol (written 2026-11-20, after the freeze, before any model run on these cells)

System: as recorded in `frozen_system.json` (verified unchanged before the run).
Model: NASA profile, fixed linear regression + empirical cell-aware band, trained on the four
development cells B0005/B0006/B0007/B0018 (same as all earlier development results).

## Test cells (never used in development)
NASA cells charged with the supported protocol (1.5 A CC to 4.2 V, CV to 20 mA) at 24 °C ambient:
- B0033, B0034: all 24 °C charges
- B0038, B0039, B0040: only charges at 24 °C ambient (11 per cell)

No unused cell matches the development label definition (capacity at a ~2 A discharge, 24 °C):
B0038–B0040 have 2 A discharges only at 44 °C. The labels here are **capacity at a 4 A
discharge**, which reads lower than at 2 A. Therefore absolute error is NOT a test of R1/R3.

## Metrics (fixed before running)
1. Input checks: share of sessions passing (they use the supported charging protocol).
2. Status distribution: Estimated / Out of range / Rejected.
3. Trend tracking per cell (valid sessions): Pearson r between estimated and measured capacity.
4. Constant offset per cell: mean(estimated − measured), expected positive (4 A label lower).
5. Trend error per cell: MAE in SOH points after subtracting that cell's mean offset.
Reported as-is, once. Nothing in the system is changed in response.
