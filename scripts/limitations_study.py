"""Limitations study (after the final review). Runs the frozen system, unchanged, on:
  1. sampling gaps        - rows removed from the middle of the CC window, or the file thinned
  2. inconsistent current - current changed over part of the CC window
  3. similar but unsupported batteries - real cell B0040 (same charger, different usage history)
                                         and a simulated cell with 25 % more capacity
  4. novelty check        - can a distance check separate B0040 from the held-out development cells?
Nothing in soh/ is changed. Writes results/limitations_study.csv, results/limitations_novelty.csv
and demo files for the GUI in data/limitations_demo/.
"""
import sys, warnings, glob
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.checks import first_failure, run_checks  # noqa: E402
from soh.features import extract  # noqa: E402
from soh.nasa_loader import load_cell  # noqa: E402
from soh.pipeline import run, submodel_spread  # noqa: E402
from soh.profiles import PROFILES  # noqa: E402

P = PROFILES["nasa_18650_24C"]
F = list(P.features)
BUNDLE = joblib.load(ROOT / "models/demo_bundle.joblib")   # same model the GUI uses (B0007 held out)
DEMO = ROOT / "data/limitations_demo"


def window_rows(d):
    """Row index where the CC voltage enters and leaves the 3.9-4.15 V feature window."""
    vs = d.voltage_V.rolling(5, center=True, min_periods=1).median().to_numpy()
    return int(np.argmax(vs >= P.v_window[0])), int(np.argmax(vs >= P.v_window[1]))


def gap(d, minutes):
    a, b = window_rows(d)
    mid = (d.time_s[a] + d.time_s[b]) / 2
    keep = ~d.time_s.between(mid - 30 * minutes, mid + 30 * minutes, inclusive="neither")
    return d[keep].reset_index(drop=True)


def scale_current(d, factor, part=1.0):
    """Multiply the current over the first `part` of the CC window (voltage left unchanged)."""
    a, b = window_rows(d)
    e = d.copy()
    e.loc[a:a + int((b - a) * part) - 1, "current_A"] *= factor
    return e


def oscillate(d, amp):
    a, b = window_rows(d)
    e = d.copy()
    e.loc[a:b - 1, "current_A"] += np.where(np.arange(b - a) % 2 == 0, amp, -amp)
    return e


def stretch(d, k):
    """Simulated cell with k times the capacity: same current, every step takes k times longer."""
    e = d.copy()
    e["time_s"] *= k
    return e


CASES = {
    "1 Sampling gaps": {
        "gap 5 min in CC window": lambda d: gap(d, 5),
        "gap 10 min in CC window": lambda d: gap(d, 10),
        "gap 20 min in CC window": lambda d: gap(d, 20),
        "every 10th row kept": lambda d: d.iloc[::10].reset_index(drop=True),
        "every 20th row kept": lambda d: d.iloc[::20].reset_index(drop=True),
    },
    "2 Inconsistent current": {
        "current x1.3 on first 40% of window": lambda d: scale_current(d, 1.3, 0.4),
        "current alternating +/-0.5 A": lambda d: oscillate(d, 0.5),
        "current x0.7 whole window": lambda d: scale_current(d, 0.7),
    },
    "3 Similar unsupported battery (simulated)": {
        "cell with 25% more capacity": lambda d: stretch(d, 1.25),
        "cell with 25% less capacity": lambda d: stretch(d, 0.75),
    },
}


def record(group, case, source, d, baseline_soh=None):
    r = run(d, P.key, BUNDLE)
    sp = submodel_spread(r.features, BUNDLE) if r.features else None
    return {"group": group, "case": case, "source": source, "status": r.status,
            "soh_pct": None if r.soh_pct is None else round(r.soh_pct, 1),
            "change_vs_original_pts": None if (r.soh_pct is None or baseline_soh is None)
            else round(r.soh_pct - baseline_soh, 1),
            "model_disagreement_Ah": None if sp is None else round(sp, 3),
            "disagreement_above_band": None if sp is None else bool(sp > BUNDLE["band_Ah"]),
            "reason": r.reason}


def main():
    rows = []
    examples = sorted(glob.glob(str(ROOT / "data/examples/*.csv")))
    for f in examples:
        d = pd.read_csv(f)
        name = Path(f).stem
        base = run(d, P.key, BUNDLE)
        rows.append(record("0 Original", "original file", name, d))
        for group, cases in CASES.items():
            for case, make in cases.items():
                rows.append(record(group, case, name, make(d), base.soh_pct))

    # Real unsupported-but-similar cell: B0040 (24 C charges; 4 A discharge label, mixed-temperature history)
    S, T = load_cell(ROOT / "raw_other/B0040.mat")
    for s, m in zip(S, T.to_dict("records")):
        if m["ambient_C"] != 24.0:
            continue
        rec = record("3 Similar unsupported battery (real B0040)", f"charge cycle {m['charge_cycle']}",
                     f"B0040 label {m['capacity_Ah']:.3f} Ah at 4 A = {50 * m['capacity_Ah']:.1f} %", s)
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/limitations_study.csv", index=False)

    # 4 Novelty: distance of each held-out dev cell from the other three vs B0040 from all four
    dev = pd.read_csv(ROOT / "data/features.csv")
    dev = dev[dev.check_ok].dropna(subset=F)

    def maha(train, X):
        Ci = np.linalg.inv(np.cov(train[F].T) + 1e-9 * np.eye(len(F)))
        D = (X[F] - train[F].mean()).to_numpy()
        return np.sqrt(np.einsum("ij,jk,ik->i", D, Ci, D))

    def flagged(train, X, margin):
        lo, hi = train[F].min(), train[F].max()
        sp = hi - lo
        return 100 * (~((X[F] >= lo - margin * sp) & (X[F] <= hi + margin * sp)).all(axis=1)).mean()

    b40 = []
    for s, m in zip(S, T.to_dict("records")):
        if m["ambient_C"] != 24.0:
            continue
        c, clean = run_checks(s, P)
        if first_failure(c) is None:
            b40.append(extract(clean, P))
    b40 = pd.DataFrame(b40)
    nov = []
    for c in sorted(dev.cell.unique()):
        tr, te = dev[dev.cell != c], dev[dev.cell == c]
        nov.append({"cell": c, "role": "development cell, held out (model works: MAE 1.3-3.1 pts)",
                    "distance_median": np.median(maha(tr, te)),
                    "flagged_pct_margin_10": flagged(tr, te, 0.1), "flagged_pct_margin_0": flagged(tr, te, 0.0)})
    nov.append({"cell": "B0040", "role": "unsupported cell (estimate ~40 pts too high)",
                "distance_median": np.median(maha(dev, b40)),
                "flagged_pct_margin_10": flagged(dev, b40, 0.1), "flagged_pct_margin_0": flagged(dev, b40, 0.0)})
    nov = pd.DataFrame(nov).round(1)
    nov.to_csv(ROOT / "results/limitations_novelty.csv", index=False)

    # Demo files for the GUI (all from B0007 charge 287, which the GUI estimates at 80.1 %)
    DEMO.mkdir(exist_ok=True)
    src = pd.read_csv(ROOT / "data/examples/B0007_c287_cap1.611Ah.csv")
    demos = {"1_gap_20min.csv": gap(src, 20),
             "2_current_step_x1.3.csv": scale_current(src, 1.3, 0.4),
             "3_current_wrong_x0.7.csv": scale_current(src, 0.7),
             "4_bigger_cell_simulated.csv": stretch(src, 1.25)}
    for fname, d in demos.items():
        d.to_csv(DEMO / fname, index=False)
    s11 = [s for s, m in zip(S, T.to_dict("records")) if m["charge_cycle"] == 11][0]
    s11.to_csv(DEMO / "5_B0040_c011_label0.741Ah_at_4A.csv", index=False)

    pd.set_option("display.width", 200)
    print(out[out.source.str.contains("c287") | out.source.str.startswith("B0040")]
          [["group", "case", "status", "soh_pct", "change_vs_original_pts", "disagreement_above_band"]].to_string(index=False))
    print("\n", nov.to_string(index=False))


if __name__ == "__main__":
    main()
