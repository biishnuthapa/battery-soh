"""Feature extraction from one validated charging session (traditional software)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


FEATURES = [
    "q_window_Ah",   # charge taken in while CC voltage rises through the window
    "t_window_s",    # time for the CC voltage to cross the window
    "q_cv_Ah",       # charge taken in during the CV phase (until I < cv_end)
    "t_cv_s",        # duration of that CV phase
    "ic_peak_AhV",   # height of the incremental-capacity (dQ/dV) peak in the window
    "ic_peak_V",     # voltage of that peak
    "dT_cc_C",       # temperature rise from window start to end of CC
]
# Removing dT_cc_C was tested on 2026-11-05 (results/ridge_study.csv): it fixed the B0036
# overestimate but raised NASA dev-cell MAE from 2.0 to 6.9; kept (see results/ridge_study_report.md).
FEATURES_NO_CV = [f for f in FEATURES if f not in ("q_cv_Ah", "t_cv_s")]


def _first(mask: np.ndarray) -> int | None:
    idx = np.flatnonzero(mask)
    return int(idx[0]) if idx.size else None


def _charge_Ah(t, i, a, b):
    return float(np.trapezoid(i[a:b + 1], t[a:b + 1]) / 3600.0)


def ic_curve(df: pd.DataFrame, p, step=0.005):
    """Incremental-capacity curve dQ/dV over the CC part of the charge."""
    t, v, i = (df[c].to_numpy() for c in ("time_s", "voltage_V", "current_A"))
    top = _first(v >= p.v_max - 0.01) or len(v) - 1
    q = np.concatenate([[0], np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))]) / 3600
    vv, qq = np.maximum.accumulate(v[:top + 1]), q[:top + 1]
    vv, keep = np.unique(vv, return_index=True)
    qq = qq[keep]
    grid = np.arange(max(vv.min(), 3.5), vv.max(), step)
    if grid.size < 5:
        return grid, np.zeros_like(grid)
    qg = np.interp(grid, vv, qq)
    dqdv = gaussian_filter1d(np.gradient(qg, grid), 3)
    return grid, dqdv


def extract(df: pd.DataFrame, p) -> dict:
    t, v, i, T = (df[c].to_numpy() for c in ("time_s", "voltage_V", "current_A", "temperature_C"))
    vs = pd.Series(v).rolling(5, center=True, min_periods=1).median().to_numpy()
    wl, wh = p.v_window
    a = _first(vs >= wl)
    b = _first(vs >= wh)
    top = _first(vs >= p.v_max - 0.01)
    if a is None or b is None or top is None or not (a < b <= top):
        raise ValueError("charging curve does not cross the feature window in order")
    if p.has_cv:
        end = _first((np.arange(len(i)) > top) & (i < p.cv_end_current_A))
        if end is None:
            raise ValueError("CV phase does not taper below the end current")

    grid, dqdv = ic_curve(df, p)
    win = (grid >= wl) & (grid <= wh)
    if win.sum() >= 3:
        k = int(np.argmax(dqdv[win]))
        ic_h, ic_v = float(dqdv[win][k]), float(grid[win][k])
    else:
        ic_h, ic_v = np.nan, np.nan

    out = {
        "q_window_Ah": _charge_Ah(t, i, a, b),
        "t_window_s": float(t[b] - t[a]),
        "ic_peak_AhV": ic_h,
        "ic_peak_V": ic_v,
        "dT_cc_C": float(T[top] - T[a]),
    }
    if p.has_cv:
        out["q_cv_Ah"] = _charge_Ah(t, i, top, end)
        out["t_cv_s"] = float(t[end] - t[top])
    return {f: out[f] for f in (FEATURES if p.has_cv else FEATURES_NO_CV)}  # model inputs only
