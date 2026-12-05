"""Cell-grouped selection and empirical calibration; no conformal guarantee.

All callers supply training cells only. Calibration selection excludes the
calibration cell, including its labels. The rule is frozen at percentile 0.90.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES

CALIBRATION_PERCENTILE = 0.90
METHOD = "empirical_cell_aware_max_q90"
MODEL_POLICY = "fixed_linear_regression"
MODEL_POLICY_NOTE = (
    "Deployed model family fixed to linear regression (no per-fold selection). "
    "Reason: capacity keeps fading below the training label range and tree models "
    "cannot extrapolate; per-fold selection on 2-3 cells was unstable. This choice was "
    "informed by development results on these same 4 NASA cells, so it must be "
    "confirmed on cells not used during development.")

def candidates(features=FEATURES):
    return {
        "Baseline: training mean": DummyRegressor(strategy="mean"),
        "Baseline: line on q_window": make_pipeline(
            ColumnTransformer([("q", "passthrough", ["q_window_Ah"])]), LinearRegression()),
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=300, max_depth=2,
                                                       learning_rate=0.05, random_state=0),
        "Gaussian process": make_pipeline(StandardScaler(), GaussianProcessRegressor(
            ConstantKernel() * RBF(np.ones(len(features))) + WhiteKernel(1e-4),
            normalize_y=True, random_state=0)),
    }


def deployed_models():
    """Model(s) the system may deploy. Other candidates stay in comparison tables only."""
    return {"Linear regression": candidates()["Linear regression"]}


def loco_predict(model, d, features=FEATURES):
    """LOCO predictions for every row of d (each cell predicted by a model trained on the others)."""
    pred = pd.Series(index=d.index, dtype=float)
    for c in d.cell.unique():
        tr, te = d[d.cell != c], d[d.cell == c]
        m = clone(model).fit(tr[features], tr.capacity_Ah)
        pred[te.index] = m.predict(te[features])
    return pred



def equal_cell_mae(errors, cells):
    return float(errors.groupby(cells).mean().mean())


def select_model(d, models, features=FEATURES):
    if d.cell.nunique() < 2:
        raise ValueError("Selection requires at least two cells")
    scores = {}
    for name, model in models.items():
        if name.startswith("Baseline"):
            continue
        residuals = (loco_predict(model, d, features) - d.capacity_Ah).abs()
        scores[name] = equal_cell_mae(residuals, d.cell)
    # Dict insertion order resolves exact ties deterministically.
    return min(scores, key=scores.get), scores


def empirical_quantile(residuals):
    values = np.asarray(residuals, dtype=float)
    if not values.size or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Calibration requires finite nonnegative residuals")
    return float(np.quantile(values, CALIBRATION_PERCENTILE, method="higher"))


def calibration_prediction(d, cell, models, features=FEATURES):
    fit = d[d.cell != cell]
    held = d[d.cell == cell]
    name, _ = select_model(fit, models, features)
    model = clone(models[name]).fit(fit[features], fit.capacity_Ah)
    return name, model.predict(held[features])


def fit_calibrated(d, models=None, features=FEATURES):
    if d.cell.nunique() < 3:
        raise ValueError("Cell-aware calibration requires at least three training cells")
    models = deployed_models() if models is None else models
    name, scores = select_model(d, models, features)
    audit = []
    for cell in sorted(d.cell.unique()):
        chosen, prediction = calibration_prediction(d, cell, models, features)
        held = d[d.cell == cell]
        q = empirical_quantile(np.abs(prediction - held.capacity_Ah.to_numpy()))
        fitting = sorted(d.loc[d.cell != cell, "cell"].unique())
        audit.append({"calibration_cell": cell, "selected_model": chosen,
                      "fit_cells": "|".join(fitting),
                      "selection_cells": "|".join(fitting),
                      "n_calibration": len(held), "quantile_Ah": q})
    model = clone(models[name]).fit(d[features], d.capacity_Ah)
    # Leave-one-cell-out sub-models of the deployed family: used by the decision logic as an
    # uncertainty signal (how much the estimate depends on which training cells were used).
    submodels = {c: clone(models[name]).fit(d.loc[d.cell != c, features], d.loc[d.cell != c, "capacity_Ah"])
                 for c in sorted(d.cell.unique())}
    metadata = {"method": METHOD, "model_policy": MODEL_POLICY if set(models) == {"Linear regression"} else "per_fold_selection", "nominal_percentile": CALIBRATION_PERCENTILE,
                "calibration_cells": [r["calibration_cell"] for r in audit],
                "cell_quantiles_Ah": {r["calibration_cell"]: r["quantile_Ah"] for r in audit},
                "selection_mae_Ah": scores,
                "evaluation_context": "development evaluation; fold-level leakage controls"}
    return {"model": model, "model_name": name, "submodels": submodels,
            "band_Ah": max(r["quantile_Ah"] for r in audit),
            "calibration": metadata}, audit


def predict_outer(d, test_cell, models=None, features=FEATURES):
    # Split before any selection, preprocessing fit, or calibration.
    fitted, audit = fit_calibrated(d[d.cell != test_cell], models, features)
    predictions = fitted["model"].predict(d.loc[d.cell == test_cell, features])
    return fitted, predictions, audit


def interval_metrics(truth, prediction, half_width, rated):
    error = np.abs(np.asarray(prediction) - np.asarray(truth))
    scale = 100.0 / rated
    coverage = float(np.mean(error <= half_width))
    return {"MAE_soh_pts": float(error.mean() * scale),
            "max_err_soh_pts": float(error.max() * scale),
            "band_soh_pts": half_width * scale,
            "average_full_width_soh_pts": 2 * half_width * scale,
            "coverage_pct": 100 * coverage, "R3_pass": coverage >= 0.85}
