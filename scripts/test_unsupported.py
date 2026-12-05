"""R6: sessions charged at unsupported ambient temperatures (NASA 4 C and 43/44 C groups)
must be marked Out of range or Rejected. Runs the full pipeline with the demo bundle.
Also reports an ablation without the temperature check, to see what the later layers catch.
Writes results/r6_unsupported_sessions.csv and results/r6_summary.csv.
"""
import sys, warnings, glob, dataclasses
from pathlib import Path
from unittest.mock import patch
import joblib
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.nasa_loader import load_cell  # noqa: E402
from soh.pipeline import run  # noqa: E402
from soh.profiles import PROFILES  # noqa: E402

UNSUPPORTED_AMBIENT = {4.0, 43.0, 44.0}
bundle = joblib.load(ROOT / "models/demo_bundle.joblib")
wide = dataclasses.replace(PROFILES["nasa_18650_24C"], temp_range_C=(-50.0, 100.0))
rows = []
for f in sorted(glob.glob(str(ROOT / "raw_other/*.mat"))):
    S, T = load_cell(f)
    for s, meta in zip(S, T.to_dict("records")):
        if meta["ambient_C"] not in UNSUPPORTED_AMBIENT:
            continue
        full = run(s, "nasa_18650_24C", bundle)
        with patch.dict(PROFILES, {"nasa_18650_24C": wide}):
            abl = run(s, "nasa_18650_24C", bundle)
        rows.append({"cell": meta["cell"], "ambient_C": meta["ambient_C"],
                     "charge_cycle": meta["charge_cycle"], "status": full.status,
                     "reason": full.reason, "status_without_temp_check": abl.status,
                     "reason_without_temp_check": abl.reason})
r = pd.DataFrame(rows)
r.to_csv(ROOT / "results/r6_unsupported_sessions.csv", index=False)
flag = lambda s: s.isin(["Out of range", "Rejected"])
summ = r.groupby("ambient_C").agg(n=("status", "size"), cells=("cell", "nunique"),
                                  flagged_pct=("status", lambda s: 100 * flag(s).mean()),
                                  flagged_pct_without_temp_check=("status_without_temp_check",
                                                                  lambda s: 100 * flag(s).mean()))
tot = pd.DataFrame([{"n": len(r), "cells": r.cell.nunique(), "flagged_pct": 100 * flag(r.status).mean(),
                     "flagged_pct_without_temp_check": 100 * flag(r.status_without_temp_check).mean()}],
                   index=["all"])
summ = pd.concat([summ, tot])
summ.to_csv(ROOT / "results/r6_summary.csv")
print(summ.round(1).to_string())
print("\nWithout temperature check:\n", r.status_without_temp_check.value_counts().to_string())
