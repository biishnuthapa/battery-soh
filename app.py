"""Streamlit GUI: Battery Health Estimation from Charging Measurements.

Run:  streamlit run app.py
"""
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from gui_io import read_upload
from soh.features import ic_curve
from soh.pipeline import run
from soh.profiles import PROFILES

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Battery SOH Estimator", layout="wide")


BUNDLES = {"nasa_18650_24C": "models/demo_bundle.joblib",
           "oxford_kokam_740mAh_40C": "models/demo_bundle_oxford.joblib"}


@st.cache_resource
def load_bundle(key):
    return joblib.load(ROOT / BUNDLES[key])


st.title("Battery Health Estimation from Charging Measurements")

# ---------------- input ----------------
with st.sidebar:
    st.header("1 · Battery profile")
    pkey = st.selectbox("Battery type", list(PROFILES), format_func=lambda k: PROFILES[k].label)
    prof = PROFILES[pkey]
    bundle = load_bundle(pkey)
    st.write(f"Rated capacity **{prof.rated_capacity_Ah} Ah** · CC **{prof.cc_current_A} A** "
             f"to **{prof.v_max} V**")

    st.header("2 · Charging session")
    src = st.radio("Input", ["Prepared example", "Upload CSV"])
    raw, name, read_err = None, None, ""
    if src == "Prepared example":
        files = (sorted((ROOT / "data/examples").glob("*.csv")) + sorted((ROOT / "data/examples_oxford").glob("*.csv"))
                 + sorted((ROOT / "data/broken").glob("*.csv")))
        f = st.selectbox("Record", files, format_func=lambda p: p.name)
        if f is not None:
            raw, read_err = read_upload(f)
            name = f.name
    else:
        up = st.file_uploader("CSV: time, voltage, current, temperature", type="csv")
        if up is not None:
            raw, read_err = read_upload(up)
            name = up.name
    go = st.button("Estimate", type="primary", disabled=raw is None and not read_err)

st.caption(f"AI model: {bundle['model_name']} · trained on {', '.join(bundle['train_cells'])} · "
           f"{bundle['held_out']} held out (examples come from it)")
if read_err:
    st.markdown(f"### Status: :red[Rejected]  \n*{name}*")
    st.error(f"No estimate given. Reason — File: {read_err}")
    st.stop()
if raw is None:
    st.info("Select a battery profile and a charging session, then click **Estimate**.")
    st.stop()

if go or "res" not in st.session_state or st.session_state.get("name") != (name, pkey):
    with st.spinner("Checking input, extracting features, running model…"):
        st.session_state.res = run(raw, pkey, bundle)
        st.session_state.name = (name, pkey)
res = st.session_state.res

# ---------------- output ----------------
colour = {"Estimated": "green", "Out of range": "orange", "Rejected": "red"}[res.status]
st.markdown(f"### Status: :{colour}[{res.status}]  \n*{name}*")
if res.status == "Rejected":
    st.error(f"No estimate given. Reason — {res.reason}")
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("State of health", f"{res.soh_pct:.1f} % ± {res.band_pct:.1f} %")
    c2.metric("Estimated capacity (AI output)", f"{res.capacity_Ah:.3f} Ah")
    c3.metric("Response time", f"{res.seconds * 1000:.0f} ms")
    if res.status == "Out of range":
        st.warning(f"Shown for reference only — {res.reason}")
    truth = name.split("_cap")[-1].replace("Ah.csv", "") if "_cap" in name else None
    if truth:
        st.caption(f"Measured capacity for this held-out session: {float(truth):.3f} Ah "
                   f"(SOH {100 * float(truth) / prof.rated_capacity_Ah:.1f} %)")

left, right = st.columns([3, 2])
with right:
    st.subheader("Input checks")
    st.dataframe(pd.DataFrame([{"Check": c.name, "Result": "✅ pass" if c.passed else "❌ fail",
                                "Detail": c.message} for c in res.checks]),
                 hide_index=True, width="stretch")
    if res.features:
        st.subheader("Extracted features")
        st.dataframe(pd.DataFrame({"feature": list(res.features), "value": [f"{v:.4g}" for v in res.features.values()]}),
                     hide_index=True, width="stretch")
with left:
    df = res.clean if res.clean is not None else None
    if df is not None and {"time_s", "voltage_V", "current_A", "temperature_C"} <= set(df.columns):
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        t = df.time_s / 60
        ax[0].plot(t, df.voltage_V, color="#1d3557", lw=1.2)
        ax[0].set_ylabel("Voltage (V)", color="#1d3557")
        a2 = ax[0].twinx()
        a2.plot(t, df.current_A, color="#e76f51", lw=1.0)
        a2.set_ylabel("Current (A)", color="#e76f51")
        ax[0].set_xlabel("Time (min)")
        ax[0].set_title("Charging curve", fontsize=10)
        if res.status != "Rejected" or res.features:
            g, q = ic_curve(df, prof)
            ax[1].plot(g, q, color="#2a9d8f")
            ax[1].axvspan(*prof.v_window, color="grey", alpha=0.15, label="feature window")
            ax[1].set_xlabel("Voltage (V)")
            ax[1].set_ylabel("dQ/dV (Ah/V)")
            ax[1].set_title("Incremental capacity", fontsize=10)
            ax[1].legend(fontsize=8)
        else:
            ax[1].plot(t, df.temperature_C, color="#9d0208")
            ax[1].set_xlabel("Time (min)")
            ax[1].set_ylabel("Temperature (°C)")
            ax[1].set_title("Temperature", fontsize=10)
        fig.tight_layout()
        st.pyplot(fig)
    else:
        st.write("Input could not be plotted (required columns missing).")
