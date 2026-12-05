# Code guide

## How one estimate flows through the code
`app.py` (GUI) → `gui_io.read_upload()` → `soh/pipeline.run()`:
1. `soh/checks.run_checks()` – 10 input checks against the selected battery profile. First failure → **Rejected**, model not run.
2. `soh/features.extract()` – charging-curve features (7 for NASA, 5 for Oxford).
3. `bundle["model"].predict()` – **the only AI step**: estimates capacity in Ah.
4. Software after the model: SOH = capacity / rated capacity; error band from the bundle;
   `soh/pipeline.decide()` sets **Estimated** or **Out of range** with a reason.

## Files

### Estimation code (`soh/`, frozen – fingerprinted in `frozen_system.json`)
| File | What it does | Key functions |
|---|---|---|
| `nasa_loader.py` | Reads NASA `.mat` files; pairs each charge with the capacity of the **next** discharge (the label). | `load_cell`, `load_folder` |
| `profiles.py` | One `BatteryProfile` per supported battery: rated capacity, expected charge current, voltage window, temperature limit, feature list, whether the uncertainty check is on. | `PROFILES` |
| `checks.py` | The 10 input checks: columns, numeric values (≤1 % bad rows tolerated), length, time order, sampling step, voltage range, temperature range, complete charge, charging protocol (current), CV phase present. | `run_checks`, `first_failure` |
| `features.py` | Features from the constant-current part (charge and time across the voltage window), the constant-voltage phase (charge and time), the incremental-capacity peak (height, voltage), and the temperature rise. | `extract`, `ic_curve`, `FEATURES` |
| `calibration.py` | Candidate models, leave-one-cell-out (LOCO) prediction, the deployed model (fixed linear regression), the error band, and the leave-one-cell-out sub-models. | `deployed_models`, `loco_predict`, `fit_calibrated`, `predict_outer` |
| `pipeline.py` | Runs the whole chain for one session and applies the decision rules. | `run`, `decide`, `submodel_spread` |

### GUI
| File | What it does |
|---|---|
| `app.py` | Streamlit GUI: profile drop-down, example or upload, Estimate button, status, SOH ± band, curves, check table. Loads the model bundle that matches the profile. |
| `gui_io.py` | Safe CSV reader: empty, binary or unparseable files become a Rejected result instead of crashing the app (bug found by the extended input test). |

### Scripts (`scripts/`)
| File | Purpose |
|---|---|
| `extract_nasa_zip.py`, `extract_oxford.py` | Turn the public downloads into `raw/`, `raw_other/`, `raw_oxford/`. |
| `build_dataset.py` | NASA: checks + features for every session → `data/features.csv`; writes GUI examples and the 20 original broken files. |
| `evaluate.py` | NASA development evaluation: all models under LOCO, then the deployed model with its band per held-out cell. |
| `evaluate_oxford.py` | Same for Oxford, plus cross-profile rejection checks. |
| `evaluate_decision.py` | Compares "range check only" with "range + disagreement check". |
| `test_unsupported.py` | R6: NASA sessions charged at 4 °C or 43/44 °C must be flagged. |
| `fresh_cell_test.py`, `ridge_study.py` | Development studies on B0036 and on dropping the temperature feature / ridge regression. |
| `train_demo_model.py` | Builds the two GUI model bundles (NASA without B0007, Oxford without OX8). |
| `freeze_system.py` | Records every estimation choice + SHA-256 of `soh/*.py` and the feature tables; `--verify` checks them. |
| `final_test.py` | One-shot test of the frozen system on never-used NASA cells; refuses to run if `--verify` fails. |
| `measure_timing.py`, `measure_gui_latency.py` | Processing time; full GUI response time and peak memory on the laptop. |
| `scorecard.py` | Collects R1–R7 from the saved results. |

### Tests (`tests/`)
`test_calibration.py` (9 unit tests: no leakage between cells, band rule, decision rules),
`test_inputs.py` (original 20 broken files), `test_inputs_extended.py` (64 files, both profiles),
`final_test_protocol.md` (written before the final test was run).

## Main design decisions and why
1. **The model only predicts capacity.** SOH, the band and the status are plain software, so each decision can be explained and tested.
2. **Battery profiles.** A CSV alone does not tell you the rated capacity or the expected charging protocol, so the user picks a profile and the checks compare against it.
3. **Leave-one-cell-out, never split by session.** Sessions from the same cell are very similar; splitting by session would leak information and overstate accuracy.
4. **Fixed linear regression.** Cells keep fading below the capacities seen in training, and tree models cannot predict outside their training range (their estimates flatten). Re-selecting the model in every fold was unstable with only three training cells. On Oxford, tree models are slightly better on average (0.30–0.32 vs 0.39 SOH pts), but linear regression was fixed on NASA before Oxford was loaded, and its worst-case error (6.99) is lower than random forest (11.75) or Gaussian process (17.75).
5. **Error band = max over training cells of the 90th-percentile error of a model fitted without that cell.** Each training cell is treated as "unseen" once, so the band reflects cell-to-cell differences. It is empirical: there is no coverage guarantee, and with few cells it can be wide (NASA) or too narrow for an unusual cell (B0006, OX4).
6. **Model-disagreement check** (sub-models trained without one training cell disagree by more than the band → Out of range): kept only for Oxford, where the flagged sessions really had larger errors; on NASA it flagged 60 % of sessions with no benefit.
7. **Temperature-rise feature kept**, although it mostly reflects how warm the cell was when charging started (r = −0.92 with start temperature). Dropping it fixed B0036 but raised NASA development error from 2.0 to 6.9 points.
8. **Freeze before the final test.** Every choice above was informed by the development cells. The final test was run once, after freezing, on cells never used before.

## Known limitations
- R3 (85 % coverage on every cell) fails on NASA B0006 and Oxford OX4.
- No fresh cell has the same label as the development cells (2 A discharge, 24 °C); the final
  test uses 4 A labels, so accuracy on new cells is not demonstrated (`docs/final_test_limitation.md`).
- Only 4 NASA development cells; results rest on few cells.
