"""Input checks (traditional software, runs before the model).

Every check returns a CheckResult. If any check fails, the session is
Rejected with the reason and the model is not run.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .profiles import BatteryProfile

REQUIRED = ["time_s", "voltage_V", "current_A", "temperature_C"]
ALIASES = {
    "time_s": ["time_s", "time", "t", "time(s)"],
    "voltage_V": ["voltage_v", "voltage", "v", "voltage_measured"],
    "current_A": ["current_a", "current", "i", "current_measured"],
    "temperature_C": ["temperature_c", "temperature", "temp", "temperature_measured"],
}


@dataclass
class CheckResult:
    name: str
    passed: bool
    message: str


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map common column spellings to the standard four names."""
    lower = {c.strip().lower(): c for c in df.columns}
    out = {}
    for std, names in ALIASES.items():
        for n in names:
            if n in lower:
                out[std] = df[lower[n]]
                break
    return pd.DataFrame(out)


def run_checks(raw: pd.DataFrame, p: BatteryProfile) -> tuple[list[CheckResult], pd.DataFrame | None]:
    res: list[CheckResult] = []

    df = normalise_columns(raw)
    missing = [c for c in REQUIRED if c not in df.columns]
    res.append(CheckResult("Columns", not missing,
                           "time, voltage, current, temperature present" if not missing
                           else f"Missing column(s): {', '.join(missing)}"))
    if missing:
        return res, None

    df = df.apply(pd.to_numeric, errors="coerce")
    bad = int(df.isna().any(axis=1).sum())
    ok = bad <= 0.01 * len(df)
    res.append(CheckResult("Numeric values", ok,
                           f"{bad} of {len(df)} rows non-numeric or empty"))
    if not ok:
        return res, None
    df = df.dropna().reset_index(drop=True)

    ok = len(df) >= p.min_rows
    res.append(CheckResult("Length", ok, f"{len(df)} rows (minimum {p.min_rows})"))
    if not ok:
        return res, None

    dt = np.diff(df["time_s"].to_numpy())
    ok = bool(np.all(dt > 0))
    res.append(CheckResult("Time order", ok,
                           "time strictly increasing" if ok else
                           f"time goes backwards or repeats at {int(np.sum(dt <= 0))} rows"))
    if not ok:
        return res, None
    med = float(np.median(dt))
    ok = med <= p.max_median_dt_s
    res.append(CheckResult("Sampling", ok,
                           f"median step {med:.1f} s (limit {p.max_median_dt_s:.0f} s)"))

    v, i, T = df["voltage_V"], df["current_A"], df["temperature_C"]
    ok = v.between(2.0, p.v_max + 0.3).all()
    res.append(CheckResult("Voltage range", ok,
                           f"{v.min():.2f}–{v.max():.2f} V"))
    lo, hi = p.temp_range_C
    ok_T = T.between(lo, hi).all()
    res.append(CheckResult("Temperature range", ok_T,
                           f"{T.min():.1f}–{T.max():.1f} °C (allowed {lo:.0f}–{hi:.0f} °C)"))

    wl, wh = p.v_window
    ok = v.min() <= wl and v.max() >= p.v_max - 0.01
    res.append(CheckResult("Complete charge", ok,
                           f"voltage spans {v.min():.2f}→{v.max():.2f} V; needs ≤{wl} V and ≥{p.v_max - 0.01:.2f} V"
                           ))

    # protocol: median current while voltage is inside the CC window
    first_top = int(np.argmax(v.to_numpy() >= wh)) if (v >= wh).any() else len(v)
    cc = i.iloc[:first_top][v.iloc[:first_top].between(wl, wh)]
    if len(cc) >= 3:
        cc_med = float(cc.median())
        dev = abs(cc_med - p.cc_current_A) / p.cc_current_A
        ok = dev <= p.cc_current_tol
        msg = (f"charging current {cc_med:.2f} A, profile expects {p.cc_current_A:.2f} A "
               f"± {p.cc_current_tol:.0%}")
    else:
        ok, msg = False, "too few samples inside the CC voltage window"
    res.append(CheckResult("Charging protocol", ok, msg))

    if not p.has_cv:
        return res, df
    reached = np.where(v.to_numpy() >= p.v_max - 0.01)[0]
    ok = reached.size > 0 and (i.iloc[reached[0]:] < p.cv_end_current_A).any()
    res.append(CheckResult("CV phase present", ok,
                           "current tapers below "
                           f"{p.cv_end_current_A} A at constant voltage" if ok else
                           f"current never falls below {p.cv_end_current_A} A after reaching {p.v_max} V"))

    return res, df


def first_failure(results: list[CheckResult]) -> CheckResult | None:
    return next((r for r in results if not r.passed), None)
