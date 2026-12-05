"""Train the model used by the GUI demo.

B0007 is excluded from all fitting, selection and calibration. These cells
have informed method development; this is not fresh independent validation.
Uses the shared empirical cell-aware band, with no conformal guarantee.
Writes models/demo_bundle.joblib.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.calibration import fit_calibrated  # noqa: E402
from soh.features import FEATURES  # noqa: E402

HELD_OUT = "B0007"
OX_HELD_OUT = "OX8"


def main():
    d = pd.read_csv(ROOT / "data/features.csv")
    d = d[d.check_ok].dropna(subset=FEATURES)
    tr = d[d.cell != HELD_OUT]
    fitted, _ = fit_calibrated(tr)
    bundle = {
        **fitted, "features": FEATURES,
        "train_cells": sorted(tr.cell.unique()), "held_out": HELD_OUT,
        "feat_min": tr[FEATURES].min().to_dict(), "feat_max": tr[FEATURES].max().to_dict(),
        "y_min": float(tr.capacity_Ah.min()), "y_max": float(tr.capacity_Ah.max()),
        "profile": "nasa_18650_24C",
    }
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(bundle, ROOT / "models/demo_bundle.joblib")
    print(f"selected {bundle['model_name']}; band ±{bundle['band_Ah']:.3f} Ah; trained on {bundle['train_cells']}")
    train_oxford()


def train_oxford():
    """Oxford GUI model: OX8 excluded from fitting and calibration; its sessions become GUI examples."""
    from soh.profiles import PROFILES
    F = list(PROFILES["oxford_kokam_740mAh_40C"].features)
    d = pd.read_csv(ROOT / "results/oxford_features.csv")
    d = d[d.check_ok].dropna(subset=F)
    tr = d[d.cell != OX_HELD_OUT]
    fitted, _ = fit_calibrated(tr, features=F)
    bundle = {**fitted, "features": F, "train_cells": sorted(tr.cell.unique()), "held_out": OX_HELD_OUT,
              "feat_min": tr[F].min().to_dict(), "feat_max": tr[F].max().to_dict(),
              "y_min": float(tr.capacity_Ah.min()), "y_max": float(tr.capacity_Ah.max()),
              "profile": "oxford_kokam_740mAh_40C"}
    joblib.dump(bundle, ROOT / "models/demo_bundle_oxford.joblib")
    ex = ROOT / "data/examples_oxford"
    ex.mkdir(parents=True, exist_ok=True)
    S = pd.read_csv(ROOT / "raw_oxford/oxford_c1_charge_sessions.csv.gz")
    held = d[d.cell == OX_HELD_OUT].sort_values("cycle")
    for _, r in held.iloc[[0, len(held) // 2, len(held) - 1]].iterrows():
        s = S[S.session_id == r.session_id][["time_s", "voltage_V", "current_A", "temperature_C"]]
        s.to_csv(ex / f"{r.session_id}_cap{r.capacity_Ah:.3f}Ah.csv", index=False)
    print(f"Oxford: {bundle['model_name']}; band ±{bundle['band_Ah']:.4f} Ah; trained on {bundle['train_cells']}")


if __name__ == "__main__":
    main()
