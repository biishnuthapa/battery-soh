"""Second dataset: Oxford Battery Degradation Dataset 1 (8 Kokam pouch cells, different
chemistry/format from NASA). Same system, own battery profile and feature list.

Steps: input checks -> features -> leave-one-cell-out with the deployed model (fixed linear
regression) and the unchanged empirical cell-aware band rule. Baselines as for NASA.
Also cross-profile checks: Oxford sessions under the NASA profile and NASA example sessions
under the Oxford profile must be Rejected (R6, wrong battery type).
Input: raw_oxford/ (extracted on the user's machine from Oxford_Battery_Degradation_Dataset_1.mat;
current derived as dq/dt from the logged charge). Writes results/oxford_*.
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.calibration import candidates, deployed_models, interval_metrics, loco_predict, predict_outer  # noqa
from soh.checks import first_failure, run_checks  # noqa: E402
from soh.features import extract  # noqa: E402
from soh.profiles import PROFILES  # noqa: E402

P = PROFILES["oxford_kokam_740mAh_40C"]
NASA = PROFILES["nasa_18650_24C"]
F = list(P.features)
OUT = ROOT / "results"


def build():
    S = pd.read_csv(ROOT / "raw_oxford/oxford_c1_charge_sessions.csv.gz")
    L = pd.read_csv(ROOT / "raw_oxford/oxford_labels.csv")
    rows, cross = [], []
    for sid, s in S.groupby("session_id", sort=False):
        raw = s[["time_s", "voltage_V", "current_A", "temperature_C"]].reset_index(drop=True)
        checks, clean = run_checks(raw, P)
        fail = first_failure(checks)
        rec = {"session_id": sid, "check_ok": fail is None,
               "reject_reason": "" if fail is None else f"{fail.name}: {fail.message}"}
        if fail is None:
            try:
                rec.update(extract(clean, P))
            except ValueError as e:
                rec.update(check_ok=False, reject_reason=f"Features: {e}")
        rows.append(rec)
        nf = first_failure(run_checks(raw, NASA)[0])
        cross.append({"session_id": sid, "under_profile": NASA.key,
                      "status": "Rejected" if nf else "NOT rejected", "reason": nf.name if nf else ""})
    d = L.merge(pd.DataFrame(rows), on="session_id")
    d.to_csv(OUT / "oxford_features.csv", index=False)
    for f in sorted((ROOT / "data/examples").glob("*.csv")):
        nf = first_failure(run_checks(pd.read_csv(f), P)[0])
        cross.append({"session_id": f.stem, "under_profile": P.key,
                      "status": "Rejected" if nf else "NOT rejected", "reason": nf.name if nf else ""})
    pd.DataFrame(cross).to_csv(OUT / "oxford_cross_profile.csv", index=False)
    return d, pd.DataFrame(cross)


def main():
    d, cross = build()
    print("Sessions per cell (pass / total):")
    print(d.groupby("cell").check_ok.agg(["sum", "size"]).T.to_string())
    print("Rejections:", d.loc[~d.check_ok, "reject_reason"].str.split(":").str[0].value_counts().to_dict())
    print("Cross-profile rejections:", cross.groupby(["under_profile", "status"]).size().to_dict())
    d = d[d.check_ok].dropna(subset=F).reset_index(drop=True)
    print("Correlation with capacity:", d[F + ["capacity_Ah"]].corr()["capacity_Ah"].round(3).drop("capacity_Ah").to_dict())

    cells = sorted(d.cell.unique())
    R = P.rated_capacity_Ah
    comp = []
    for name, m in candidates(F).items():
        err = 100 * (loco_predict(m, d, F) - d.capacity_Ah).abs() / R
        pc = err.groupby(d.cell).mean()
        comp.append({"model": name, "MAE_equal_cell": pc.mean(), "MAE_all": err.mean(), "max_err": err.max(),
                     **{f"MAE_{c}": pc[c] for c in cells}})
    comp = pd.DataFrame(comp)
    best_base = comp[comp.model.str.startswith("Baseline")].MAE_equal_cell.min()

    folds, preds = [], []
    for test in cells:
        fitted, p, _ = predict_outer(d, test, deployed_models(), F)
        te = d[d.cell == test]
        m = interval_metrics(te.capacity_Ah, p, fitted["band_Ah"], R)
        folds.append({"test_cell": test, "n_test": len(te), **m})
        preds.append(pd.DataFrame({"cell": test, "cycle": te.cycle, "true_Ah": te.capacity_Ah,
                                   "pred_Ah": p, "band_Ah": fitted["band_Ah"]}))
    folds = pd.DataFrame(folds)
    preds = pd.concat(preds)
    mae = folds.MAE_soh_pts.mean()
    summary = pd.DataFrame([{"dataset": "Oxford", "cells": len(cells), "sessions": len(d),
                             "MAE_equal_cell": mae, "best_baseline_MAE": best_base,
                             "improvement_pct": 100 * (1 - mae / best_base),
                             "coverage_equal_cell": folds.coverage_pct.mean(),
                             "avg_full_width": folds.average_full_width_soh_pts.mean(),
                             "R1_pass": mae <= 3, "R2_pass": 100 * (1 - mae / best_base) >= 30,
                             "R3_all_cells_pass": bool(folds.R3_pass.all())}])
    comp.to_csv(OUT / "oxford_model_comparison.csv", index=False)
    folds.to_csv(OUT / "oxford_outer_folds.csv", index=False)
    preds.to_csv(OUT / "oxford_predictions.csv", index=False)
    summary.to_csv(OUT / "oxford_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nLOCO comparison (SOH points, rated 0.74 Ah):")
    print(comp[["model", "MAE_equal_cell", "max_err"]].round(2).to_string(index=False))
    print("\nDeployed model (fixed linear regression) + band, per held-out cell:")
    print(folds[["test_cell", "n_test", "MAE_soh_pts", "max_err_soh_pts", "band_soh_pts", "coverage_pct"]].round(2).to_string(index=False))
    print("\n" + summary.round(2).T.to_string(header=False))
    plot(preds, OUT / "oxford_pred_vs_true.png", R)


def plot(preds, path, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = sorted(preds.cell.unique())
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.6), sharey=True)
    for ax, c in zip(axes.flat, cells):
        s = preds[preds.cell == c].sort_values("cycle")
        b = 100 * s.band_Ah.iloc[0] / R
        sp = 100 * s.pred_Ah / R
        ax.fill_between(s.cycle, sp - b, sp + b, color="#f4a261", alpha=0.3, lw=0, label="error band")
        ax.plot(s.cycle, 100 * s.true_Ah / R, "k-", lw=1.3, label="measured")
        ax.plot(s.cycle, sp, color="#e76f51", lw=1.1, label="estimated")
        ax.set_title(f"{c} (unseen)", fontsize=8); ax.tick_params(labelsize=7); ax.grid(alpha=.3)
    for ax in axes[1]: ax.set_xlabel("drive cycles", fontsize=8)
    for ax in axes[:, 0]: ax.set_ylabel("SOH (%)", fontsize=8)
    axes[0, 0].legend(fontsize=6, loc="lower left")
    fig.suptitle("Oxford dataset: fixed linear regression, leave-one-cell-out", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()
