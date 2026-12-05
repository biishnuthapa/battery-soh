# Should dT_cc_C be dropped? Ridge vs. linear regression (2026-11-05)

**Trigger:** the fresh NASA cell B0036 was overestimated by ~6.5 SOH points; its charge-time
temperature rise (dT_cc_C) is negative, unlike the training cells. dT depends on thermal history.

**Test:** linear regression and ridge (alpha 0.1–100, standardized features), with and without dT.
Selection rule stated before running: lowest equal-cell MAE on the 4 NASA development cells.
B0036 (frozen 4-cell fit) and Oxford (8-cell LOCO) reported as checks. Full table: `ridge_study.csv`.

| Option | NASA dev MAE | B0036 MAE | Oxford MAE |
|---|---:|---:|---:|
| Linear regression + dT (kept) | 2.00 | 5.88 | 0.39 |
| Ridge 0.1 + dT (rule's pick) | 1.91 | 5.95 | 0.38 |
| Any option without dT | 3.73–6.89 | 2.57–2.76 | 0.38–0.40 |

**Decision:** keep linear regression with all 7 features. Ridge gains only 0.09 points and has worse
minimum coverage (72 % vs 78 %); the proposal's rule is to choose the simplest model.

**Finding (for the report):** no feature set works on both the development cells and B0036. The
features overlap strongly (at constant current, charge ≈ current × time), and with only 3 training
cells per fold the linear fit shifts when any one feature is removed. Thermal history is a real
confounder that 4 NASA cells cannot resolve; Oxford (8 cells, constant 40 °C chamber) is insensitive
to dT. Limitation: B0036 estimates are biased; the decision logic flags 111/195 of its sessions as
Out of range, mostly via dT. B0036 was used in this decision, so it is no longer a fresh test cell.
