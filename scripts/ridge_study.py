"""Ridge vs. plain linear regression, with and without dT_cc_C.
Selection rule (stated before running): pick the option with the lowest equal-cell MAE on the
4 NASA development cells (LOCO, same band rule). B0036 and Oxford are reported as checks only.
Writes results/ridge_study.csv.
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.calibration import fit_calibrated, interval_metrics, predict_outer  # noqa
from soh.checks import first_failure, run_checks  # noqa
from soh.features import extract  # noqa
from soh.nasa_loader import load_cell  # noqa
from soh.profiles import PROFILES  # noqa
import dataclasses

NASA_F7 = ["q_window_Ah", "t_window_s", "q_cv_Ah", "t_cv_s", "ic_peak_AhV", "ic_peak_V", "dT_cc_C"]
OX_F5 = ["q_window_Ah", "t_window_s", "ic_peak_AhV", "ic_peak_V", "dT_cc_C"]
nasa = pd.read_csv(ROOT / "data/features.csv")
nasa = nasa[nasa.check_ok].dropna(subset=NASA_F7).reset_index(drop=True)
ox = pd.read_csv(ROOT / "results/oxford_features.csv")
ox = ox[ox.check_ok].dropna(subset=OX_F5).reset_index(drop=True)

# B0036 features with dT (all 7), computed once
P = PROFILES["nasa_18650_24C"]
S, T = load_cell(ROOT / "raw_other/B0036.mat")
rows = []
for s, meta in zip(S, T.to_dict("records")):
    checks, clean = run_checks(s, P)
    if first_failure(checks) is None:
        out = extract(clean, P)
        t, v, T_ = clean.time_s.to_numpy(), clean.voltage_V.to_numpy(), clean.temperature_C.to_numpy()
        vs = pd.Series(v).rolling(5, center=True, min_periods=1).median().to_numpy()
        a = int(np.argmax(vs >= P.v_window[0])); top = int(np.argmax(vs >= P.v_max - 0.01))
        out["dT_cc_C"] = float(T_[top] - T_[a])
        rows.append({**meta, **out})
b36 = pd.DataFrame(rows)

def model(alpha):
    return make_pipeline(StandardScaler(), LinearRegression() if alpha == 0 else Ridge(alpha=alpha))

def loco(d, F, m, rated):
    res = []
    for c in sorted(d.cell.unique()):
        fitted, p, _ = predict_outer(d, c, {"m": m}, F)
        te = d[d.cell == c]
        res.append(interval_metrics(te.capacity_Ah, p, fitted["band_Ah"], rated))
    r = pd.DataFrame(res)
    return r.MAE_soh_pts.mean(), r.coverage_pct.min(), r.band_soh_pts.mean()

out = []
for with_dT in (True, False):
    Fn = NASA_F7 if with_dT else NASA_F7[:-1]
    Fo = OX_F5 if with_dT else OX_F5[:-1]
    for alpha in (0, 0.1, 1, 10, 100):
        m = model(alpha)
        n_mae, n_cov, n_band = loco(nasa, Fn, m, 2.0)
        fitted, _ = fit_calibrated(nasa, {"m": m}, Fn)
        p = fitted["model"].predict(b36[Fn]); e = np.abs(p - b36.capacity_Ah.to_numpy())
        o_mae, o_cov, o_band = loco(ox, Fo, m, 0.74)
        out.append({"dT": with_dT, "alpha": alpha,
                    "NASA_MAE": n_mae, "NASA_min_cov": n_cov, "NASA_band": n_band,
                    "B0036_MAE": 50 * e.mean(), "B0036_band": 50 * fitted["band_Ah"],
                    "B0036_cov": 100 * np.mean(e <= fitted["band_Ah"]),
                    "OX_MAE": o_mae, "OX_min_cov": o_cov, "OX_band": o_band})
        print(out[-1], flush=True)
r = pd.DataFrame(out).round(2)
r.to_csv(ROOT / "results/ridge_study.csv", index=False)
best = r.loc[r.NASA_MAE.idxmin()]
print("\n" + r.to_string(index=False))
print(f"\nSelected by NASA dev MAE: dT={best.dT}, alpha={best.alpha}")
