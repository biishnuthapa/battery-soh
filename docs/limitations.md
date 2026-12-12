# Limitations found after the final review

Run: `python scripts/limitations_study.py` (about 10 s). It uses the frozen system unchanged
(`soh/` is not modified; `freeze_system.py --verify` still passes) and the GUI model
(trained on B0005/B0006/B0018, band ±10.4 SOH points). Outputs: `results/limitations_study.csv`,
`results/limitations_novelty.csv`, and GUI demo files in `data/limitations_demo/`.

Numbers below are for the example session B0007 charge 287 (GUI estimate 80.1 %) unless stated.
The other two examples are in the CSV.

## 1. Large sampling gaps — not detected
The sampling check looks only at the **median** time step (limit 30 s). One long gap does not
change the median.

| Case | Status | SOH | Change |
|---|---|---:|---:|
| 5 min of rows removed in the CC window | Estimated | 78.7 % | −1.4 |
| 10 min removed | Estimated | 76.6 % | −3.5 |
| 20 min removed | Estimated | 71.0 % | −9.0 |
| every 10th row kept (~29 s steps) | Estimated | 80.5 % | +0.4 |
| every 20th row kept (~58 s steps) | Rejected (sampling) | – | – |

Uniform thinning is handled. A single long gap is not: charge across the gap is filled in by a
straight line, so the features and the estimate shift while the status still says Estimated.
**Fix (not applied, would change the frozen system):** add a maximum-gap check, e.g. reject if any
step inside the CC window is longer than a few times the median.

## 2. Inconsistent charging current — partly detected
The protocol check compares the **median** current inside the CC window with 1.5 A ± 10 %.

| Case | Status | SOH | Change |
|---|---|---:|---:|
| current ×0.7 over the whole window | Rejected (protocol) | – | – |
| current alternating ±0.5 A around 1.5 A | Estimated | 80.1 % | 0.0 |
| current ×1.3 on the first 40 % of the window | Estimated | 90.0 % | +10.0 |

A wrong but steady current is caught. Fluctuation around the right value does no harm (charge is
integrated, so it averages out). A **partial** step is not caught: the median stays at 1.5 A, but
the charge feature is inflated and the estimate moves by up to 10 points.
**Fix (not applied):** also check the spread of the current in the window (e.g. 10th–90th
percentile within ± 10 %), not just its median.

## 3. Unsupported battery with similar charging — not detected
**Real cell B0040** (same 18650 type and same 1.5 A / 4.2 V charge, but a different usage
history; its labels are 4 A discharges). 11 of 12 sessions pass every check and are
**Estimated at 77–83 %**, while the 4 A label is 36–40 %. Part of the gap is the 4 A label
(other 4 A cells, B0033/B0034, were about 15–16 points off), but B0040 is about 38 points off and
its estimates move the wrong way as it ages (r = −0.64, final test).

Why it passes: every feature is inside the training range plus the 10 % margin. Its charge in the
3.9–4.15 V window is very small (0.09–0.22 Ah vs 0.6–0.8 Ah for the development cells), but the
other features look normal, and the linear model adds them up to a normal-looking capacity.
The model-disagreement check would not help either: B0040's disagreement (0.09–0.15 Ah) is below
the band (0.21 Ah). It is off for NASA anyway, because it flags 60 % of normal NASA sessions.

**Simulated cell with 25 % more capacity** (same data, time stretched ×1.25): Estimated in 3 of 3
examples, 4–7 points higher. The system cannot tell battery type from the charge curve; it relies
on the user choosing the right profile. A cell with 25 % less capacity is flagged (Out of range).

**Could a stricter novelty check catch B0040?** Not with 4 training cells
(`results/limitations_novelty.csv`):

| Cell | Role | Distance from training data (median) | Flagged, 10 % margin | Flagged, no margin |
|---|---|---:|---:|---:|
| B0005 | held-out development cell, model works | 3.3 | 7 % | 25 % |
| B0006 | held-out development cell, model works | 10.2 | 57 % | 68 % |
| B0007 | held-out development cell, model works | 18.6 | 0 % | 2 % |
| B0018 | held-out development cell, model works | 6.3 | 71 % | 77 % |
| B0040 | unsupported, estimate far too high | 10.2 | 8 % | 92 % |

B0040 is no further from the training data than the development cells where the model works.
Removing the margin would flag B0040 but also most sessions of good cells. With only 4 training
cells the system cannot tell "new but fine" from "new and wrong". The real fix is more training
cells, not a tighter threshold.

## What this means
- The system's "Estimated" status is only as reliable as the input checks and the training data.
- Two input-check gaps (long gaps, partial current steps) have simple fixes.
- The unsupported-battery problem has no simple fix with 4 cells. Accuracy on new cells is not
  demonstrated (as already stated in `docs/final_test_limitation.md`).

## GUI demo files (`data/limitations_demo/`)
Upload with the NASA profile:

| File | GUI shows | Should be |
|---|---|---|
| `1_gap_20min.csv` | Estimated 71.0 % | ~80 % or Rejected |
| `2_current_step_x1.3.csv` | Estimated 90.0 % | Rejected |
| `3_current_wrong_x0.7.csv` | Rejected (protocol) | Rejected — check works |
| `4_bigger_cell_simulated.csv` | Estimated 86.6 % | Rejected (wrong battery) |
| `5_B0040_c011_label0.741Ah_at_4A.csv` | Estimated 80.8 % | Out of range |
