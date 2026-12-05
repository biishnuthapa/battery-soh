"""Battery profiles: what the user selects in the GUI.

A profile fixes the rated capacity (for SOH = capacity / rated), the expected
charging protocol, and the voltage window used for features. Input checks
compare an uploaded session against the selected profile.
"""
from dataclasses import dataclass

from .features import FEATURES, FEATURES_NO_CV


@dataclass(frozen=True)
class BatteryProfile:
    key: str
    label: str
    rated_capacity_Ah: float
    cc_current_A: float          # expected constant-current charge level
    cc_current_tol: float        # allowed relative deviation (0.10 = 10 %)
    v_max: float                 # CV voltage
    v_window: tuple              # (low, high) voltage window for CC features
    cv_end_current_A: float      # CV phase considered done below this current
    temp_range_C: tuple          # plausible cell temperature during charge
    max_median_dt_s: float       # sampling must be at least this fine
    min_rows: int
    has_cv: bool = True          # profile includes a constant-voltage phase
    features: tuple = ()         # feature names used for this profile (set below)
    # Sub-model disagreement check (decision logic). Kept on only where the sessions it flags had
    # clearly higher error than those it kept (results/decision_rule_summary.csv): Oxford yes
    # (1.69 vs 0.34 SOH pts), NASA no (2.02 vs 2.03, flagged 60 %). Chosen after seeing those results.
    use_uncertainty_check: bool = False


PROFILES = {
    "nasa_18650_24C": BatteryProfile(
        key="nasa_18650_24C",
        label="NASA 18650 Li-ion, 2.0 Ah, CC 1.5 A to 4.2 V, CV to 20 mA, ~24 °C",
        rated_capacity_Ah=2.0,
        cc_current_A=1.5,
        cc_current_tol=0.10,
        v_max=4.2,
        v_window=(3.9, 4.15),
        cv_end_current_A=0.5,
        # Training sessions (B0005/6/7/18) span 21.8–36.2 °C; limit = that range ± 3 °C,
        # fixed before any unsupported-condition (R6) data was examined.
        temp_range_C=(18.0, 40.0),
        max_median_dt_s=30.0,
        min_rows=100,
        features=tuple(FEATURES),
    ),
    # Oxford Battery Degradation Dataset 1: Kokam SLPB533459H4 pouch, 740 mAh, 40 C chamber,
    # 1C characterisation charge: CC 0.74 A to 4.2 V, no CV phase. Window chosen around the main
    # dQ/dV peak (3.81-3.86 V) from curve shape only. Temperature limit = training range +/- 3 C.
    "oxford_kokam_740mAh_40C": BatteryProfile(
        key="oxford_kokam_740mAh_40C",
        label="Oxford Kokam pouch, 0.74 Ah, CC 0.74 A to 4.2 V (no CV), ~40 °C",
        rated_capacity_Ah=0.74,
        cc_current_A=0.74,
        cc_current_tol=0.10,
        v_max=4.2,
        v_window=(3.7, 4.0),
        cv_end_current_A=0.0,
        temp_range_C=(36.0, 45.0),
        max_median_dt_s=30.0,
        min_rows=100,
        has_cv=False,
        features=tuple(FEATURES_NO_CV),
        use_uncertainty_check=True,
    ),
}
