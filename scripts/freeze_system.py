"""Freeze the system before final testing.

Writes frozen_system.json: every choice that affects an estimate (profiles, feature lists, model,
band rule, decision rules, training cells) plus SHA-256 fingerprints of the code in soh/ and the
training feature tables. `python scripts/freeze_system.py --verify` recomputes the fingerprints and
fails if anything changed after the freeze. All results produced before the freeze are
DEVELOPMENT results: they influenced the choices recorded here.
"""
import dataclasses, datetime, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh import calibration  # noqa: E402
from soh.profiles import PROFILES  # noqa: E402

OUT = ROOT / "frozen_system.json"
HASHED = sorted([p.relative_to(ROOT).as_posix() for p in (ROOT / "soh").glob("*.py")]) + [
    "data/features.csv", "results/oxford_features.csv"]


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def config():
    return {
        "profiles": {k: dataclasses.asdict(p) for k, p in PROFILES.items()},
        "model": {"policy": calibration.MODEL_POLICY, "family": "StandardScaler + LinearRegression"},
        "band": {"method": calibration.METHOD, "percentile": calibration.CALIBRATION_PERCENTILE,
                 "rule": "max over training cells of the 90th-percentile |error| of a model fitted without that cell"},
        "decision": {"range_margin": "10 % of training span per feature",
                     "label_margin_Ah": 0.05,
                     "uncertainty_check": {k: p.use_uncertainty_check for k, p in PROFILES.items()},
                     "uncertainty_threshold": "leave-one-cell-out sub-model spread > band half-width"},
        "training_cells": {"nasa_18650_24C": ["B0005", "B0006", "B0007", "B0018"],
                           "oxford_kokam_740mAh_40C": [f"OX{i}" for i in range(1, 9)]},
        "development_only_cells": ["B0005", "B0006", "B0007", "B0018", "B0036",
                                   "OX1", "OX2", "OX3", "OX4", "OX5", "OX6", "OX7", "OX8"],
    }


def main():
    if "--verify" in sys.argv:
        frozen = json.loads(OUT.read_text())
        bad = [f for f, h in frozen["sha256"].items() if sha(f) != h]
        if json.loads(json.dumps(config())) != frozen["config"]:
            bad.append("config")
        print("FROZEN SYSTEM UNCHANGED" if not bad else f"CHANGED SINCE FREEZE: {bad}")
        sys.exit(1 if bad else 0)
    OUT.write_text(json.dumps({"frozen_at": datetime.datetime.now().isoformat(timespec="seconds"),
                               "config": config(), "sha256": {f: sha(f) for f in HASHED}}, indent=2))
    print(f"wrote {OUT.name}: {len(HASHED)} files fingerprinted")


if __name__ == "__main__":
    main()
