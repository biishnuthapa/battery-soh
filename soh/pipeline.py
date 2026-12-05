"""End-to-end system: checks -> features -> AI model -> decision logic.

Only `capacity_Ah` comes from the AI model. SOH, the error band, the status
and the reason are produced by ordinary software here.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .checks import CheckResult, first_failure, run_checks
from .features import FEATURES, extract
from .profiles import PROFILES


@dataclass
class SystemResult:
    status: str                       # Estimated | Out of range | Rejected
    reason: str = ""
    checks: list[CheckResult] = field(default_factory=list)
    features: dict | None = None
    capacity_Ah: float | None = None
    soh_pct: float | None = None
    band_pct: float | None = None
    clean: pd.DataFrame | None = None
    seconds: float = 0.0


def submodel_spread(feats: dict, bundle: dict) -> float | None:
    """Max - min capacity estimate (Ah) across the leave-one-cell-out sub-models."""
    subs = bundle.get("submodels")
    if not subs:
        return None
    x = pd.DataFrame([feats])[bundle.get("features", FEATURES)]
    p = [float(m.predict(x)[0]) for m in subs.values()]
    return max(p) - min(p)


def decide(feats: dict, cap: float, bundle: dict, use_uncertainty: bool = True) -> tuple[str, str]:
    """1) Range check against what the model saw in training (margin 10 % of span).
    2) Uncertainty check: if models trained without one of the training cells disagree by more
       than the error band's half-width, the band cannot be trusted -> Out of range.
       The threshold is the band itself; nothing is tuned."""
    names = bundle.get("features", FEATURES)
    lo, hi = bundle["feat_min"], bundle["feat_max"]
    for f in names:
        span = hi[f] - lo[f]
        if not (lo[f] - 0.1 * span <= feats[f] <= hi[f] + 0.1 * span):
            return "Out of range", f"feature '{f}' = {feats[f]:.4g} is outside the training range [{lo[f]:.4g}, {hi[f]:.4g}]"
    ylo, yhi = bundle["y_min"], bundle["y_max"]
    if not (ylo - 0.05 <= cap <= yhi + 0.05):
        return "Out of range", f"estimated capacity {cap:.3f} Ah is outside the training labels [{ylo:.2f}, {yhi:.2f}] Ah"
    spread = submodel_spread(feats, bundle) if use_uncertainty else None
    if spread is not None and spread > bundle["band_Ah"]:
        return "Out of range", (f"uncertain: models trained without one training cell disagree by "
                                f"{spread:.3f} Ah, more than the error band ±{bundle['band_Ah']:.3f} Ah")
    return "Estimated", ""


def run(raw: pd.DataFrame, profile_key: str, bundle: dict) -> SystemResult:
    t0 = time.perf_counter()
    p = PROFILES[profile_key]
    checks, df = run_checks(raw, p)
    fail = first_failure(checks)
    if fail is not None:
        return SystemResult("Rejected", f"{fail.name}: {fail.message}", checks, clean=df,
                            seconds=time.perf_counter() - t0)
    try:
        feats = extract(df, p)
    except ValueError as e:
        return SystemResult("Rejected", f"Feature extraction: {e}", checks, clean=df,
                            seconds=time.perf_counter() - t0)
    names = bundle.get("features", FEATURES)
    if any(not np.isfinite(feats[f]) for f in names):
        return SystemResult("Rejected", "Feature extraction: incremental-capacity peak not found",
                            checks, feats, clean=df, seconds=time.perf_counter() - t0)

    x = pd.DataFrame([feats])[names]
    cap = float(bundle["model"].predict(x)[0])          # <- the only AI output
    soh = 100.0 * cap / p.rated_capacity_Ah              # software conversion
    band = 100.0 * bundle["band_Ah"] / p.rated_capacity_Ah
    status, reason = decide(feats, cap, bundle, use_uncertainty=p.use_uncertainty_check)
    return SystemResult(status, reason, checks, feats, cap, soh, band, df,
                        time.perf_counter() - t0)
