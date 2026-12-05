"""Extended invalid-input test (R4) for both profiles, run against the frozen system.

Generates broken CSV files in data/broken_v2/ from real sessions (NASA examples, Oxford examples),
writes them to disk exactly as a user would upload them, and runs each through the same path as the
GUI: read the file -> pipeline.run(). Pass = status Rejected with a reason and no crash.
Also re-runs the original 20 files in data/broken/. Writes results/input_tests_extended.csv.
"""
import io, sys, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.pipeline import run  # noqa: E402

OUT = ROOT / "data/broken_v2"
OUT.mkdir(parents=True, exist_ok=True)
BUNDLES = {"nasa_18650_24C": joblib.load(ROOT / "models/demo_bundle.joblib"),
           "oxford_kokam_740mAh_40C": joblib.load(ROOT / "models/demo_bundle_oxford.joblib")}


def variants(s, rng):
    n = len(s)
    nan = s.copy(); nan.iloc[rng.choice(n, n // 10, replace=False), 1] = np.nan
    txt = s.astype(object).copy(); txt.iloc[n // 2, 1] = "error"
    dup = s.copy(); dup.loc[n // 3, "time_s"] = dup.loc[n // 3 - 1, "time_s"]
    return {
        "voltage_in_mV": s.assign(voltage_V=s.voltage_V * 1000),
        "temperature_in_K": s.assign(temperature_C=s.temperature_C + 273.15),
        "current_sign_flipped": s.assign(current_A=-s.current_A),
        "nan_10pct_rows": nan,
        "text_in_numeric_column": txt,
        "duplicate_timestamp": dup,
        "coarse_sampling_every_40th_row": s.iloc[::40],
        "only_50_rows": s.iloc[:50],
        "missing_voltage_column": s.drop(columns=["voltage_V"]),
    }


def write(name, df, how="csv"):
    p = OUT / f"{name}.csv"
    if how == "semicolon":
        df.to_csv(p, index=False, sep=";")
    elif how == "header_only":
        df.iloc[:0].to_csv(p, index=False)
    elif how == "empty":
        p.write_text("")
    elif how == "binary":
        p.write_bytes(bytes(np.random.default_rng(0).integers(0, 256, 2000, dtype=np.uint8)))
    else:
        df.to_csv(p, index=False)
    return p


from gui_io import read_upload  # noqa: E402  (same reader as the GUI)

# Files with a single unreadable value: the Numeric-values check tolerates <= 1 % bad rows by design
# (the row is dropped and reported in the check table), so these are expected to be accepted.
TOLERATED = "text_in_numeric_column"


def main():
    rng = np.random.default_rng(0)
    cases = []
    bases = {"nasa_18650_24C": sorted((ROOT / "data/examples").glob("*.csv"))[:2],
             "oxford_kokam_740mAh_40C": sorted((ROOT / "data/examples_oxford").glob("*.csv"))[:2]}
    for prof, files in bases.items():
        tag = "nasa" if prof.startswith("nasa") else "oxford"
        for k, f in enumerate(files):
            s = pd.read_csv(f)
            for name, df in variants(s, rng).items():
                cases.append((prof, write(f"{tag}{k}_{name}", df)))
        s = pd.read_csv(files[0])
        cases += [(prof, write(f"{tag}_semicolon_delimiter", s, "semicolon")),
                  (prof, write(f"{tag}_header_only", s, "header_only")),
                  (prof, write(f"{tag}_empty_file", s, "empty")),
                  (prof, write(f"{tag}_binary_garbage", s, "binary"))]
    cases += [("nasa_18650_24C", f) for f in sorted((ROOT / "data/broken").glob("*.csv"))]

    rows = []
    for prof, f in cases:
        try:
            raw, err = read_upload(f)
            if raw is None:
                status, reason = "Rejected", f"File: {err}"
            else:
                r = run(raw, prof, BUNDLES[prof])
                status, reason = r.status, r.reason
        except Exception as e:  # noqa: BLE001
            status, reason = "CRASH", f"{type(e).__name__}: {e}"[:120]
        expected = "accepted (<=1 % bad rows tolerated)" if TOLERATED in f.name else "Rejected"
        ok = (status == "Rejected") if expected == "Rejected" else (status in ("Estimated", "Out of range"))
        rows.append({"profile": prof, "file": f.name, "expected": expected, "status": status, "pass": ok, "reason": reason})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/input_tests_extended.csv", index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 80)
    print(df[~df["pass"]].to_string(index=False) if (~df["pass"]).any() else "all broken files rejected")
    must = df[df.expected == "Rejected"]
    print(f"\nFiles that must be rejected: {len(must)} | Rejected: {int((must.status == 'Rejected').sum())} | "
          f"crashes: {int((df.status == 'CRASH').sum())} | single-bad-value files accepted by design: "
          f"{int((df.expected != 'Rejected').sum())}")
    sys.exit(0 if df["pass"].all() else 1)


if __name__ == "__main__":
    main()
