# Battery Health Estimation from Charging Measurements

Bishnu Thapa · AI System Design (EN 5885), University of Wyoming · Fall 2026

A user picks a battery profile and gives one charging session (CSV: time, voltage, current,
temperature). The system checks the input, extracts features from the charging curve, estimates the
cell's capacity with a model, converts it to state of health (SOH), adds an error band, and decides
whether to show the estimate, flag it as **Out of range**, or **Reject** the input with a reason.

```
CSV -> input checks -> features -> AI model (capacity, Ah) -> decision logic -> GUI
        (software)      (software)   (only AI part)          (SOH, band, status)
```

## Install and run (about 5 minutes)
Requires **Python 3.9–3.12** (tested on 3.9 on macOS and 3.10 on Linux; the pinned versions do not install on 3.13).
```bash
git clone https://github.com/biishnuthapa/battery-soh.git && cd battery-soh
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/freeze_system.py --verify   # should print: FROZEN SYSTEM UNCHANGED
streamlit run app.py                       # opens the GUI in the browser
```
In the GUI: pick a battery profile, choose a prepared example (or upload a CSV), press **Estimate**.
Good first tries: `B0007_c287_cap1.611Ah.csv` (NASA, estimated), then `broken_13_wrong_current_1A.csv`
(rejected with a reason), then switch to the Oxford profile and try `OX8_cyc4200_cap0.625Ah.csv`.
The examples come from cells held out of the GUI models (NASA B0007, Oxford OX8).
The trained GUI models are included (`models/`); `python scripts/train_demo_model.py` rebuilds them.

## Data (included)
| Folder | Contents | Source |
|---|---|---|
| `raw/` | NASA cells B0005, B0006, B0007, B0018 (development) | NASA Battery Data Set (Saha & Goebel, 2007), public |
| `raw_other/` | All other NASA cells (B0025–B0056): unsupported-condition and final tests | same |
| `raw_oxford/` | 1C charge sessions + labels extracted from Oxford Battery Degradation Dataset 1 | Birkl & Howey (2017), ODbL; see `DATA_NOTICE.md` |

To rebuild these folders from the original downloads: `python scripts/extract_nasa_zip.py <NASA zip>` and
`python scripts/extract_oxford.py <Oxford .mat>` (both reproduce the included files exactly).

## Reproduce the results
| Result | Command | Uses | Output |
|---|---|---|---|
| NASA features + input checks | `python scripts/build_dataset.py raw` | raw data | `data/features.csv` |
| NASA development evaluation (R1-R3) | `python scripts/evaluate.py` | included tables | `results/fixed_lr_*` |
| Oxford development evaluation | `python scripts/evaluate_oxford.py` | `raw_oxford/` | `results/oxford_*` |
| Decision-rule evaluation | `python scripts/evaluate_decision.py` | `raw_other/` (B0036) | `results/decision_rule_*` |
| Unsupported conditions (R6) | `python scripts/test_unsupported.py` | `raw_other/` | `results/r6_*` |
| Freeze check | `python scripts/freeze_system.py --verify` | included tables | prints FROZEN SYSTEM UNCHANGED |
| One-shot final test (fresh cells) | `python scripts/final_test.py` | `raw_other/` | `results/final_test_*` |
| Invalid-input test (R4) | `python tests/test_inputs_extended.py` | included tables | `results/input_tests_extended.csv` |
| Unit tests | `python tests/test_calibration.py` | included tables | 9 tests |
| Laptop timing and memory (R5, R7) | `python scripts/measure_gui_latency.py` | included tables | `results/laptop_measurement.txt` |
| R1-R7 summary | `python scripts/scorecard.py` | included tables | `results/scorecard.txt` |
| Report figures | `python scripts/make_figures.py` | `raw/` + saved results | `results/dev_investigation.png`, `results/final_test_plot.png`, `docs/figures/` |
| Limitations study (gaps, current, B0040) | `python scripts/limitations_study.py` | `data/examples/`, `raw_other/` | `results/limitations_*`, `data/limitations_demo/` |
| Backup demo video | `python tests/record_demo.py <out_dir>` (app running on port 8599) | GUI | `.webm` video |

`build_dataset.py` and `evaluate_oxford.py` rewrite the frozen feature tables. If you rerun them,
small floating-point differences between library versions can make `--verify` report a change;
the shipped tables are the frozen ones.

## Results in one place (`results/scorecard.txt`)
- **Development** (results that influenced design choices): NASA MAE 2.00 SOH pts, Oxford 0.39;
  both beat the best baseline by more than 30 % (R1, R2 pass).
- **Coverage (R3) fails**: NASA B0006 78.3 %, Oxford OX4 76.1 % (target 85 % on every cell).
- **Fresh cells** (frozen system, B0033/B0034/B0038-B0040): labels are capacity at 4 A, not 2 A,
  so R1/R3 cannot be judged; estimates track the fade only moderately. See `docs/final_test_limitation.md`.
- R4 (60/60 broken files rejected), R5 (0.23 s GUI response on the laptop), R6 (100 % of
  unsupported sessions flagged), R7 (311 MB peak) pass.

- **Known limitations** (`docs/limitations.md`): a single long sampling gap and a partial change in
  charging current are not detected (estimate shifts by up to 9-10 points while still "Estimated");
  an unsupported cell with the same charging (B0040) passes every check and is estimated far too high.

See `docs/CODE_GUIDE.md` for what each file does and the main design decisions.
