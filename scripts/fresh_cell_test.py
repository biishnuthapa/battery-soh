"""One-shot test of the FROZEN 4-cell system on B0036, a NASA cell never used during
development (same 24 C, 1.5 A charge, 2 A / 2.7 V discharge label as B0005/6/7).
Model + band are fitted with the existing procedure on B0005/B0006/B0007/B0018 only.
Run once; do not tune anything against its output. Writes results/fresh_B0036_*.
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.calibration import fit_calibrated, interval_metrics  # noqa: E402
from soh.checks import first_failure, run_checks  # noqa: E402
from soh.features import FEATURES, extract  # noqa: E402
from soh.nasa_loader import load_cell  # noqa: E402
from soh.pipeline import decide  # noqa: E402
from soh.profiles import PROFILES  # noqa: E402

P = PROFILES["nasa_18650_24C"]
dev = pd.read_csv(ROOT / "data/features.csv")
dev = dev[dev.check_ok & dev.cell.isin(["B0005", "B0006", "B0007", "B0018"])].dropna(subset=FEATURES)
fitted, _ = fit_calibrated(dev)
bundle = {**fitted, "feat_min": dev[FEATURES].min().to_dict(), "feat_max": dev[FEATURES].max().to_dict(),
          "y_min": float(dev.capacity_Ah.min()), "y_max": float(dev.capacity_Ah.max())}

S, T = load_cell(ROOT / "raw_other/B0036.mat")
rows = []
for s, meta in zip(S, T.to_dict("records")):
    checks, clean = run_checks(s, P)
    fail = first_failure(checks)
    if fail is not None:
        rows.append({**meta, "status": "Rejected", "reason": fail.name}); continue
    f = extract(clean, P)
    cap = float(fitted["model"].predict(pd.DataFrame([f])[FEATURES])[0])
    status, reason = decide(f, cap, bundle)
    rows.append({**meta, **f, "pred_Ah": cap, "status": status, "reason": reason})
r = pd.DataFrame(rows)
v = r[r.status != "Rejected"]
m = interval_metrics(v.capacity_Ah, v.pred_Ah, fitted["band_Ah"], P.rated_capacity_Ah)
base = 100 * (dev.capacity_Ah.mean() - v.capacity_Ah).abs().mean() / P.rated_capacity_Ah
out = ROOT / "results"
r.to_csv(out / "fresh_B0036_sessions.csv", index=False)
summary = {"model": fitted["model_name"], "train_cells": "B0005|B0006|B0007|B0018",
           "n_sessions": len(r), "n_rejected": int((r.status == "Rejected").sum()),
           "n_out_of_range": int((r.status == "Out of range").sum()),
           "n_scored": len(v), **m, "mean_baseline_MAE_soh_pts": base}
pd.DataFrame([summary]).to_csv(out / "fresh_B0036_summary.csv", index=False)
for k, val in summary.items():
    print(f"{k:28s} {val:.3f}" if isinstance(val, float) else f"{k:28s} {val}")
print(r.status.value_counts().to_string())
