"""Extract 1C characterisation charge sessions from the Oxford Battery Degradation Dataset 1.

Input : Oxford_Battery_Degradation_Dataset_1.mat (262 MB, from ora.ox.ac.uk)
Output: raw_oxford/oxford_c1_charge_sessions.csv.gz  (time_s, voltage_V, current_A, temperature_C, q_mAh)
        raw_oxford/oxford_labels.csv                (session_id, cell, cycle, capacity_Ah, ...)

The dataset logs charge q (mAh) but not current, so current = dq/dt (mAh/s * 3.6 = A).
Label = capacity of the 1C discharge at the same characterisation point (-q at its end, in Ah).
Usage: python scripts/extract_oxford.py "<path to Oxford_Battery_Degradation_Dataset_1.mat>"
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]


def main(mat_path):
    m = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    frames, labels = [], []
    for cell in [f"Cell{i}" for i in range(1, 9)]:
        c = m[cell]
        for cyc in c._fieldnames:
            x = getattr(c, cyc)
            try:
                ch, dc = x.C1ch, x.C1dc
            except AttributeError:
                continue
            t = np.atleast_1d(ch.t).astype(float)
            q = np.atleast_1d(ch.q).astype(float)
            if t.size < 10:
                continue
            ts = (t - t[0]) * 86400.0                      # MATLAB datenum (days) -> seconds
            monotonic = bool(np.all(np.diff(ts) > 0))
            cur = np.gradient(q, ts) * 3.6 if monotonic else np.full_like(q, np.nan)
            sid = f"OX{cell[4:]}_{cyc}"
            frames.append(pd.DataFrame({"session_id": sid, "time_s": ts, "voltage_V": np.atleast_1d(ch.v),
                                        "current_A": cur, "temperature_C": np.atleast_1d(ch.T), "q_mAh": q}))
            qd = np.atleast_1d(dc.q).astype(float)
            labels.append({"session_id": sid, "cell": "OX" + cell[4:], "cycle": int(cyc[3:]),
                           "capacity_Ah": float(-qd[-1] / 1000) if qd.size else np.nan,
                           "n_rows": t.size, "dt_monotonic": monotonic})
    out = ROOT / "raw_oxford"
    out.mkdir(exist_ok=True)
    pd.concat(frames).to_csv(out / "oxford_c1_charge_sessions.csv.gz", index=False, float_format="%.6g")
    L = pd.DataFrame(labels)
    L.to_csv(out / "oxford_labels.csv", index=False)
    print(f"{len(L)} sessions from {L.cell.nunique()} cells written to raw_oxford/")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
