"""Task 2: does the uncertainty rule make 'Estimated' results more trustworthy?

For every held-out session, the status is computed twice with the same model and band:
  A) range check only (previous decision logic)
  B) range check + uncertainty check (sub-model disagreement > band -> Out of range)
Reported per dataset: how many sessions each rule flags, and the error / band coverage of the
sessions left as 'Estimated'. Datasets: NASA 4-cell LOCO, B0036 (frozen 4-cell system; used in the
dT decision, so not fresh), Oxford 8-cell LOCO. Writes results/decision_rule_*.
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.calibration import deployed_models, fit_calibrated  # noqa: E402
from soh.checks import first_failure, run_checks  # noqa: E402
from soh.features import extract  # noqa: E402
from soh.nasa_loader import load_cell  # noqa: E402
from soh.pipeline import decide  # noqa: E402
from soh.profiles import PROFILES  # noqa: E402


def make_bundle(tr, F):
    fitted, _ = fit_calibrated(tr, deployed_models(), F)
    return {**fitted, "features": F, "feat_min": tr[F].min().to_dict(), "feat_max": tr[F].max().to_dict(),
            "y_min": float(tr.capacity_Ah.min()), "y_max": float(tr.capacity_Ah.max())}


def score(te, bundle, F, dataset, test_cell):
    rows = []
    for rec in te.to_dict("records"):
        feats = {f: rec[f] for f in F}
        cap = float(bundle["model"].predict(pd.DataFrame([feats])[F])[0])
        a = decide(feats, cap, bundle, use_uncertainty=False)[0]
        b, reason = decide(feats, cap, bundle, use_uncertainty=True)
        rows.append({"dataset": dataset, "test_cell": test_cell, "true_Ah": rec["capacity_Ah"], "pred_Ah": cap,
                     "band_Ah": bundle["band_Ah"], "status_range_only": a, "status_with_uncertainty": b,
                     "reason": reason})
    return rows


def main():
    rows = []
    nasa = pd.read_csv(ROOT / "data/features.csv")
    FN = list(PROFILES["nasa_18650_24C"].features)
    nasa = nasa[nasa.check_ok].dropna(subset=FN)
    for c in sorted(nasa.cell.unique()):
        rows += score(nasa[nasa.cell == c], make_bundle(nasa[nasa.cell != c], FN), FN, "NASA (LOCO)", c)

    P = PROFILES["nasa_18650_24C"]
    S, T = load_cell(ROOT / "raw_other/B0036.mat")
    b36 = []
    for s, meta in zip(S, T.to_dict("records")):
        checks, clean = run_checks(s, P)
        if first_failure(checks) is None:
            b36.append({**meta, **extract(clean, P)})
    rows += score(pd.DataFrame(b36), make_bundle(nasa, FN), FN, "B0036 (frozen 4-cell)", "B0036")

    ox = pd.read_csv(ROOT / "results/oxford_features.csv")
    FO = list(PROFILES["oxford_kokam_740mAh_40C"].features)
    ox = ox[ox.check_ok].dropna(subset=FO)
    for c in sorted(ox.cell.unique()):
        rows += score(ox[ox.cell == c], make_bundle(ox[ox.cell != c], FO), FO, "Oxford (LOCO)", c)

    r = pd.DataFrame(rows)
    rated = {"NASA (LOCO)": 2.0, "B0036 (frozen 4-cell)": 2.0, "Oxford (LOCO)": 0.74}
    r["err_pts"] = 100 * (r.pred_Ah - r.true_Ah).abs() / r.dataset.map(rated)
    r["covered"] = (r.pred_Ah - r.true_Ah).abs() <= r.band_Ah
    r.to_csv(ROOT / "results/decision_rule_sessions.csv", index=False)

    out = []
    for ds, g in r.groupby("dataset", sort=False):
        for rule, col in (("A: range only", "status_range_only"), ("B: range + uncertainty", "status_with_uncertainty")):
            est = g[g[col] == "Estimated"]
            fl = g[g[col] != "Estimated"]
            out.append({"dataset": ds, "rule": rule, "sessions": len(g),
                        "flagged": len(fl), "flagged_pct": 100 * len(fl) / len(g),
                        "Estimated_MAE_pts": est.err_pts.mean() if len(est) else np.nan,
                        "Estimated_max_err_pts": est.err_pts.max() if len(est) else np.nan,
                        "Estimated_coverage_pct": 100 * est.covered.mean() if len(est) else np.nan,
                        "worst_cell_Estimated_coverage_pct": est.groupby("test_cell").covered.mean().min() * 100 if len(est) else np.nan,
                        "flagged_MAE_pts": fl.err_pts.mean() if len(fl) else np.nan})
    out = pd.DataFrame(out)
    out.to_csv(ROOT / "results/decision_rule_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
