"""One-shot final test of the frozen system on never-used NASA cells (protocol: tests/final_test_protocol.md).
Refuses to run if the system changed since the freeze. Writes results/final_test_*.
"""
import subprocess, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if subprocess.run([sys.executable, str(ROOT / "scripts/freeze_system.py"), "--verify"]).returncode:
    sys.exit("System changed since freeze: final test not run.")
from soh.calibration import fit_calibrated  # noqa: E402
from soh.checks import first_failure, run_checks  # noqa: E402
from soh.features import extract  # noqa: E402
from soh.pipeline import decide  # noqa: E402
from soh.profiles import PROFILES  # noqa: E402

P = PROFILES["nasa_18650_24C"]
F = list(P.features)
CELLS = {"B0033": None, "B0034": None, "B0038": 24.0, "B0039": 24.0, "B0040": 24.0}  # None = all charges


def sessions(cell, amb):
    m = loadmat(ROOT / f"raw_other/{cell}.mat", squeeze_me=True, struct_as_record=False)
    pending = None
    for i, c in enumerate(np.atleast_1d(m[cell].cycle)):
        kind = str(c.type).strip()
        if kind == "charge":
            pending = (i, c)
        elif kind == "discharge" and pending is not None:
            ci, ch = pending
            pending = None
            cap = np.atleast_1d(c.data.Capacity)
            if not cap.size or (amb is not None and float(ch.ambient_temperature) != amb):
                continue
            d = ch.data
            yield ci, float(cap[0]), pd.DataFrame({
                "time_s": np.atleast_1d(d.Time).astype(float), "voltage_V": np.atleast_1d(d.Voltage_measured).astype(float),
                "current_A": np.atleast_1d(d.Current_measured).astype(float),
                "temperature_C": np.atleast_1d(d.Temperature_measured).astype(float)})


def main():
    dev = pd.read_csv(ROOT / "data/features.csv")
    dev = dev[dev.check_ok].dropna(subset=F)
    fitted, _ = fit_calibrated(dev, features=F)
    bundle = {**fitted, "features": F, "feat_min": dev[F].min().to_dict(), "feat_max": dev[F].max().to_dict(),
              "y_min": float(dev.capacity_Ah.min()), "y_max": float(dev.capacity_Ah.max())}
    rows = []
    for cell, amb in CELLS.items():
        for ci, cap, s in sessions(cell, amb):
            checks, clean = run_checks(s, P)
            fail = first_failure(checks)
            rec = {"cell": cell, "charge_cycle": ci, "label_4A_Ah": cap}
            if fail is not None:
                rows.append({**rec, "status": "Rejected", "reason": fail.name}); continue
            try:
                f = extract(clean, P)
            except ValueError as e:
                rows.append({**rec, "status": "Rejected", "reason": f"Features: {e}"}); continue
            est = float(fitted["model"].predict(pd.DataFrame([f])[F])[0])
            status, reason = decide(f, est, bundle, use_uncertainty=P.use_uncertainty_check)
            rows.append({**rec, "est_Ah": est, "status": status, "reason": reason})
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "results/final_test_sessions.csv", index=False)
    out = []
    for cell, g in r.groupby("cell"):
        v = g.dropna(subset=["est_Ah"])
        off = v.est_Ah - v.label_4A_Ah
        out.append({"cell": cell, "sessions": len(g), "pass_checks_pct": 100 * len(v) / len(g),
                    "Estimated": int((g.status == "Estimated").sum()), "Out_of_range": int((g.status == "Out of range").sum()),
                    "Rejected": int((g.status == "Rejected").sum()),
                    "pearson_r": v.est_Ah.corr(v.label_4A_Ah) if len(v) > 2 else np.nan,
                    "mean_offset_pts": 50 * off.mean(), "trend_MAE_pts": 50 * (off - off.mean()).abs().mean()})
    out = pd.DataFrame(out)
    out.to_csv(ROOT / "results/final_test_summary.csv", index=False)
    print(out.round(2).to_string(index=False))
    print("\nRejection reasons:", r.loc[r.status == "Rejected", "reason"].value_counts().to_dict())


if __name__ == "__main__":
    main()
