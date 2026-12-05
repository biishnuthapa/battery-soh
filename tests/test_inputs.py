"""Input-validation test (requirement R4): every broken file must be Rejected
with a reason, no crashes; every prepared good example must not be Rejected.
Usage: python tests/test_inputs.py   (writes results/input_tests.csv)
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.pipeline import run  # noqa: E402

bundle = joblib.load(ROOT / "models/demo_bundle.joblib")
rows = []
for kind, folder in [("broken", "data/broken"), ("good", "data/examples")]:
    for f in sorted((ROOT / folder).glob("*.csv")):
        try:
            r = run(pd.read_csv(f), "nasa_18650_24C", bundle)
            status, reason = r.status, r.reason
        except Exception as e:  # a crash counts as a failure of R4
            status, reason = "CRASH", repr(e)
        ok = (status == "Rejected") if kind == "broken" else (status in ("Estimated", "Out of range"))
        rows.append({"file": f.name, "kind": kind, "status": status, "pass": ok, "reason": reason})
df = pd.DataFrame(rows)
(ROOT / "results").mkdir(exist_ok=True)
df.to_csv(ROOT / "results/input_tests.csv", index=False)
pd.set_option("display.width", 200, "display.max_colwidth", 70)
print(df[["file", "status", "pass", "reason"]].to_string(index=False))
b = df[df.kind == "broken"]
print(f"\nBroken files rejected: {int((b.status == 'Rejected').sum())}/{len(b)}; "
      f"crashes: {int((df.status == 'CRASH').sum())}; good examples accepted: "
      f"{int(df[df.kind == 'good']['pass'].sum())}/{int((df.kind == 'good').sum())}")
sys.exit(0 if df["pass"].all() else 1)
