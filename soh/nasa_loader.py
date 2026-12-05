"""Read NASA PCoE battery .mat files (B0005, B0006, B0007, B0018, ...).

Each charge cycle is paired with the capacity measured in the discharge that
follows it (the label). Output: one DataFrame per charge session with columns
time_s, voltage_V, current_A, temperature_C, plus a session table.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

COLUMNS = ["time_s", "voltage_V", "current_A", "temperature_C"]


def _cycles(mat_path: Path):
    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    key = [k for k in mat if not k.startswith("__")][0]
    return key, np.atleast_1d(mat[key].cycle)


def load_cell(mat_path: str | Path) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Return (sessions, table) for one cell.

    sessions[i] is the charge record; table row i holds its label and metadata.
    A charge is labelled with the capacity of the next discharge, provided no
    other charge comes in between (otherwise the earlier charge is dropped).
    """
    mat_path = Path(mat_path)
    cell, cycles = _cycles(mat_path)
    sessions, rows = [], []
    pending = None  # (cycle index, DataFrame, ambient T)
    for idx, c in enumerate(cycles):
        kind = str(c.type).strip().lower()
        if kind == "charge":
            d = c.data
            df = pd.DataFrame({
                "time_s": np.atleast_1d(d.Time).astype(float),
                "voltage_V": np.atleast_1d(d.Voltage_measured).astype(float),
                "current_A": np.atleast_1d(d.Current_measured).astype(float),
                "temperature_C": np.atleast_1d(d.Temperature_measured).astype(float),
            })
            pending = (idx, df, float(c.ambient_temperature))
        elif kind == "discharge" and pending is not None:
            cap = np.atleast_1d(c.data.Capacity).astype(float)
            if cap.size and np.isfinite(cap[0]):
                cidx, df, amb = pending
                rows.append({
                    "cell": cell,
                    "charge_cycle": cidx,
                    "discharge_cycle": idx,
                    "ambient_C": amb,
                    "capacity_Ah": float(cap[0]),
                    "n_rows": len(df),
                })
                sessions.append(df)
            pending = None
    table = pd.DataFrame(rows)
    table["session"] = np.arange(len(table))
    return sessions, table


def load_folder(folder: str | Path, cells=("B0005", "B0006", "B0007", "B0018")):
    """Load every listed cell found in folder (searched recursively)."""
    folder = Path(folder)
    all_sessions, tables = [], []
    for cell in cells:
        hits = sorted(folder.rglob(f"{cell}.mat"))
        if not hits:
            print(f"[loader] {cell}.mat not found under {folder}")
            continue
        s, t = load_cell(hits[0])
        t["session_id"] = [f"{cell}_c{int(x):03d}" for x in t["charge_cycle"]]
        all_sessions.extend(s)
        tables.append(t)
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return all_sessions, table
