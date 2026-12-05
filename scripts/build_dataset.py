"""Load NASA cells, run input checks + feature extraction on every charge session.

Writes
  data/features.csv          one row per labelled session (features, label, check result)
  data/examples/*.csv        prepared example records for the GUI (held-out cell)
  data/broken/*.csv          deliberately broken files for the input-check test (R4)
Usage: python scripts/build_dataset.py <folder with .mat files>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.checks import first_failure, run_checks  # noqa: E402
from soh.features import FEATURES, extract  # noqa: E402
from soh.nasa_loader import load_folder  # noqa: E402
from soh.profiles import PROFILES  # noqa: E402

P = PROFILES["nasa_18650_24C"]
EXAMPLE_CELL = "B0007"


def main(src):
    sessions, table = load_folder(src)
    if table.empty:
        sys.exit("no cells found")
    print(table.groupby("cell").agg(sessions=("session", "size"),
                                    cap_first=("capacity_Ah", "first"),
                                    cap_last=("capacity_Ah", "last")))
    rows = []
    for k, (df, meta) in enumerate(zip(sessions, table.to_dict("records"))):
        checks, clean = run_checks(df, P)
        fail = first_failure(checks)
        rec = {**meta, "check_ok": fail is None,
               "reject_reason": "" if fail is None else f"{fail.name}: {fail.message}"}
        if fail is None:
            try:
                rec.update(extract(clean, P))
            except ValueError as e:
                rec["check_ok"], rec["reject_reason"] = False, f"Features: {e}"
        rows.append(rec)
    out = pd.DataFrame(rows)
    (ROOT / "data").mkdir(exist_ok=True)
    out.to_csv(ROOT / "data/features.csv", index=False)

    print("\nSessions passing input checks per cell:")
    print(out.groupby("cell")["check_ok"].agg(["sum", "size"]))
    print("\nRejection reasons:")
    print(out.loc[~out.check_ok, "reject_reason"].str.split(":").str[0].value_counts())

    # ---- GUI example records from the held-out cell -------------------------
    ex_dir = ROOT / "data/examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    good = out[(out.cell == EXAMPLE_CELL) & out.check_ok]
    picks = good.iloc[np.linspace(0, len(good) - 1, 3).astype(int)] if len(good) else good
    for _, r in picks.iterrows():
        idx = int(out.index[(out.session_id == r.session_id)][0])
        sessions[idx].to_csv(ex_dir / f"{r.session_id}_cap{r.capacity_Ah:.3f}Ah.csv", index=False)

    # ---- broken files for the input-check test (R4) ---------------------------
    br = ROOT / "data/broken"
    br.mkdir(parents=True, exist_ok=True)
    base_ids = out[out.check_ok].sample(4, random_state=0).index
    n = 0
    for j, idx in enumerate(base_ids):
        s = sessions[idx].copy()
        top = int(np.argmax(s.voltage_V.to_numpy() >= P.v_max - 0.01))
        a = int(np.argmax(s.voltage_V.to_numpy() >= 4.0))
        variants = {
            "missing_column": s.drop(columns=["temperature_C"]),
            "stopped_before_cv": s.iloc[: max(top - 5, 10)],
            "started_partly_charged": s.iloc[a:],
            "wrong_current_1A": s.assign(current_A=s.current_A * (1.0 / 1.5)),
            "time_shuffled": s.sample(frac=1.0, random_state=j),
        }
        for name, v in variants.items():
            v.to_csv(br / f"broken_{n:02d}_{name}.csv", index=False)
            n += 1
    print(f"\nWrote {len(picks)} example files and {n} broken files.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "raw")
