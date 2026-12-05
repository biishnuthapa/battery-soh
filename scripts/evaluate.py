"""Development evaluation with cell-level selection/calibration separation.

Outputs use the fixed_lr_* prefix.
These cells informed method development, so results are not fresh validation.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.calibration import (candidates, deployed_models, loco_predict, predict_outer,
                             interval_metrics, MODEL_POLICY, MODEL_POLICY_NOTE)
from soh.features import FEATURES
from soh.profiles import PROFILES

RATED = PROFILES["nasa_18650_24C"].rated_capacity_Ah
PREFIX = "fixed_lr_"


def main():
    d = pd.read_csv(ROOT / "data/features.csv")
    d = d[d.check_ok].dropna(subset=FEATURES).reset_index(drop=True)
    cells = sorted(d.cell.unique())
    print(f"{len(d)} valid sessions from cells {cells}", flush=True)
    print("Development evaluation; empirical bands, no coverage guarantee.", flush=True)
    print(f"Model policy: {MODEL_POLICY}. {MODEL_POLICY_NOTE}", flush=True)
    models = candidates()
    comp, baseline_errors = [], {}
    for name, model in models.items():
        p = loco_predict(model, d)
        err = 100 * (p - d.capacity_Ah).abs() / RATED
        per_cell = err.groupby(d.cell).mean()
        comp.append({"model": name, "MAE_all": err.mean(),
                     "MAE_equal_cell": per_cell.mean(), "max_err": err.max(),
                     **{f"MAE_{c}": per_cell[c] for c in cells}})
        if name.startswith("Baseline"):
            baseline_errors[name] = err
        print(f"Compared {name}", flush=True)

    folds, predictions, audits = [], [], []
    for test in cells:
        fitted, p, audit = predict_outer(d, test, deployed_models())
        te = d[d.cell == test]
        q = fitted["band_Ah"]
        metrics = interval_metrics(te.capacity_Ah, p, q, RATED)
        baseline = min(float(e.loc[te.index].mean()) for e in baseline_errors.values())
        improvement = 100 * (1 - metrics["MAE_soh_pts"] / baseline) if baseline else np.nan
        folds.append({"test_cell": test, "selected_model": fitted["model_name"],
                      "n_test": len(te), **metrics, "best_baseline_MAE": baseline,
                      "baseline_improvement_pct": improvement,
                      "R1_pass": metrics["MAE_soh_pts"] <= 3, "R2_pass": improvement >= 30})
        predictions.append(pd.DataFrame({"cell": test, "charge_cycle": te.charge_cycle,
            "true_Ah": te.capacity_Ah, "pred_Ah": p, "band_Ah": q,
            "lower_Ah": p - q, "upper_Ah": p + q, "model": fitted["model_name"]}))
        audits.extend({"outer_test_cell": test, **r} for r in audit)
        print(f"Finished {test}: {fitted['model_name']}, coverage={metrics['coverage_pct']:.2f}%", flush=True)
    folds, predictions = pd.DataFrame(folds), pd.concat(predictions, ignore_index=True)
    aggregate = []
    for weighting in ("equal_cell", "session_weighted"):
        weights = np.ones(len(folds)) if weighting == "equal_cell" else folds.n_test.to_numpy()
        baseline_scores = {name: (e.groupby(d.cell).mean().mean() if weighting == "equal_cell" else e.mean())
                           for name, e in baseline_errors.items()}
        baseline_name = min(baseline_scores, key=baseline_scores.get)
        mae = float(np.average(folds.MAE_soh_pts, weights=weights))
        improvement = 100 * (1 - mae / baseline_scores[baseline_name]) if baseline_scores[baseline_name] else np.nan
        aggregate.append({"weighting": weighting, "MAE_soh_pts": mae,
            "best_baseline": baseline_name, "baseline_MAE_soh_pts": baseline_scores[baseline_name],
            "baseline_improvement_pct": improvement,
            "coverage_pct": np.average(folds.coverage_pct, weights=weights),
            "average_full_width_soh_pts": np.average(folds.average_full_width_soh_pts, weights=weights),
            "R1_pass": mae <= 3, "R2_pass": improvement >= 30,
            "R3_all_cells_pass": bool(folds.R3_pass.all())})
    aggregate = pd.DataFrame(aggregate)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    for name, frame in (("model_comparison", pd.DataFrame(comp)), ("outer_folds", folds),
                        ("predictions", predictions), ("calibration_audit", pd.DataFrame(audits)),
                        ("summary", aggregate)):
        frame.to_csv(out / f"{PREFIX}{name}.csv", index=False)
    print("\nPer-cell results:\n" + folds.round(3).to_string(index=False))
    print("\nAggregate results:\n" + aggregate.round(3).to_string(index=False))
    plot(predictions, out / f"{PREFIX}pred_vs_true.png")
    plot_coverage(folds, out / f"{PREFIX}coverage_width.png")


def plot(preds, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = sorted(preds.cell.unique())
    fig, axes = plt.subplots(1, len(cells), figsize=(3.1 * len(cells), 2.7), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), cells):
        s = preds[preds.cell == c].sort_values("charge_cycle")
        x = np.arange(len(s))
        soh_t, soh_p = (100 / RATED) * s.true_Ah, (100 / RATED) * s.pred_Ah
        b = (100 / RATED) * s.band_Ah.iloc[0]
        ax.fill_between(x, soh_p - b, soh_p + b, color="#f4a261", alpha=0.3, lw=0, label="error band")
        ax.plot(x, soh_t, "k-", lw=1.4, label="measured")
        ax.plot(x, soh_p, "-", color="#e76f51", lw=1.2, label="estimated")
        ax.set_title(f"{c} (unseen) – {s.model.iloc[0]}", fontsize=8)
        ax.set_xlabel("labelled charge session", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("SOH (%)", fontsize=8)
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Development evaluation — fixed linear regression, empirical cell-aware bands", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}")



def plot_coverage(folds, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].bar(folds.test_cell, folds.coverage_pct, color="#287271")
    axes[0].axhline(85, color="#b23a48", linestyle="--", label="R3: 85%")
    axes[0].set(ylabel="Coverage (%)", ylim=(0, 105))
    axes[0].legend()
    axes[1].bar(folds.test_cell, folds.average_full_width_soh_pts, color="#e9a23b")
    axes[1].set(ylabel="Average full interval width (SOH points)")
    fig.suptitle("Development evaluation — coverage and full width")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
