"""Rebuild the report figures from saved results (no model is re-trained).

  results/dev_investigation.png          band composition, B0006 error, temperature feature (Review 2, Fig. 1)
  results/thermal_dev_analysis.csv       start temperature vs temperature-rise feature (development cells)
  results/final_test_plot.png            frozen final test on B0033 / B0034 (Review 2, Fig. 2)
  docs/figures/model_comparison_nasa_oxford.png   all models, both datasets (Oxford table: Review 2 feedback)

Needs raw/ for the start-temperature analysis. Usage: python scripts/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from soh.nasa_loader import load_folder  # noqa: E402

R = ROOT / "results"
COLS = {"B0005": "#1f77b4", "B0006": "#ff7f0e", "B0007": "#2ca02c", "B0018": "#d62728"}


def thermal_table():
    S, _ = load_folder(ROOT / "raw")
    d = pd.read_csv(ROOT / "data/features.csv")
    d["T_start_C"] = [float(s.temperature_C.iloc[:5].median()) for s in S]
    d = d[d.check_ok]
    d[["cell", "session_id", "T_start_C", "dT_cc_C", "capacity_Ah"]].to_csv(R / "thermal_dev_analysis.csv", index=False)
    return d


def dev_investigation(t):
    a = pd.read_csv(R / "fixed_lr_calibration_audit.csv")
    p = pd.read_csv(R / "fixed_lr_predictions.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.7))
    outer, w = sorted(a.outer_test_cell.unique()), 0.25
    for i, o in enumerate(outer):
        g = a[a.outer_test_cell == o].reset_index(drop=True)
        for j, r in g.iterrows():
            ax[0].bar(i + (j - 1) * w, 50 * r.quantile_Ah, w, color=COLS[r.calibration_cell])
        ax[0].plot([i - 0.4, i + 0.4], [50 * g.quantile_Ah.max()] * 2, "k-", lw=1)
    ax[0].set_xticks(range(len(outer)))
    ax[0].set_xticklabels([f"test {o}" for o in outer], fontsize=7)
    ax[0].set_ylabel("90th-pct error of\ncalibration cell (SOH pts)", fontsize=7)
    ax[0].set_title("(a) Band = max over calibration cells (black line)", fontsize=8)
    for c, col in COLS.items():
        ax[0].bar(0, 0, color=col, label=f"calib. {c}")
    ax[0].legend(fontsize=6, ncol=2)
    s = p[p.cell == "B0006"].reset_index(drop=True)
    e, b = 50 * (s.pred_Ah - s.true_Ah), 50 * s.band_Ah.iloc[0]
    ax[1].fill_between(range(len(s)), -b, b, color="#f4a261", alpha=.3, lw=0, label=f"band ±{b:.1f}")
    ax[1].plot(e.values, "k-", lw=1, label="estimate − measured")
    ax[1].set_xlabel("labelled charge session", fontsize=7)
    ax[1].set_ylabel("error (SOH pts)", fontsize=7)
    ax[1].set_title("(b) B0006 held out: mid-life block outside band", fontsize=8)
    ax[1].legend(fontsize=6)
    r = t[["dT_cc_C", "T_start_C"]].corr().iloc[0, 1]
    for c, g in t.groupby("cell"):
        ax[2].scatter(g.T_start_C, g.dT_cc_C, s=4, color=COLS[c], label=c)
    ax[2].set_xlabel("cell temperature at charge start (°C)", fontsize=7)
    ax[2].set_ylabel("dT_cc feature (°C)", fontsize=7)
    ax[2].set_title(f"(c) dT tracks start temperature (r = {r:.2f})", fontsize=8)
    ax[2].legend(fontsize=6, markerscale=2)
    for x in ax:
        x.tick_params(labelsize=6)
        x.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(R / "dev_investigation.png", dpi=220)
    plt.close(fig)


def final_test_plot():
    r = pd.read_csv(R / "final_test_sessions.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.2))
    for a, c in zip(ax, ["B0033", "B0034"]):
        v = r[r.cell == c].reset_index(drop=True).dropna(subset=["est_Ah"])
        a.plot(v.index, 50 * v.label_4A_Ah, "k-", lw=1.1, label="measured (4 A label)")
        e, o = v[v.status == "Estimated"], v[v.status == "Out of range"]
        a.scatter(e.index, 50 * e.est_Ah, s=4, color="#e76f51", label="estimate shown (Estimated)")
        a.scatter(o.index, 50 * o.est_Ah, s=4, color="#999999", label="flagged (Out of range)")
        a.set_title(f"{c}: never used in development", fontsize=8)
        a.set_xlabel("charge session", fontsize=7)
        a.tick_params(labelsize=6)
        a.grid(alpha=.3)
    ax[0].set_ylabel("SOH (%)", fontsize=7)
    ax[0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(R / "final_test_plot.png", dpi=220)
    plt.close(fig)


def model_comparison():
    o = pd.read_csv(R / "oxford_model_comparison.csv")
    n = pd.read_csv(R / "fixed_lr_model_comparison.csv")
    short = {"Baseline: training mean": "Baseline:\nmean", "Baseline: line on q_window": "Baseline:\none feature",
             "Linear regression": "Linear reg.\n(deployed)", "Random forest": "Random\nforest",
             "Gradient boosting": "Gradient\nboosting", "Gaussian process": "Gaussian\nprocess"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.9))
    for a, (d, title) in zip(ax, [(n, "NASA (4 cells, development)"), (o, "Oxford (8 cells, development)")]):
        x = np.arange(len(d))
        a.bar(x, d.MAE_equal_cell, color=["#9e9e9e", "#9e9e9e", "#e76f51", "#4c78a8", "#4c78a8", "#4c78a8"])
        for xi, v, m in zip(x, d.MAE_equal_cell, d.max_err):
            a.text(xi, v, f"{v:.2f}\n(max {m:.1f})", ha="center", va="bottom", fontsize=6.5)
        a.set_xticks(x)
        a.set_xticklabels([short[m] for m in d.model], fontsize=7)
        a.set_ylabel("mean error, unseen cells\n(SOH points)", fontsize=7)
        a.set_title(title, fontsize=9)
        a.set_ylim(0, d.MAE_equal_cell.max() * 1.35)
        a.tick_params(axis="y", labelsize=7)
        a.grid(axis="y", alpha=.3)
    fig.tight_layout()
    (ROOT / "docs/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "docs/figures/model_comparison_nasa_oxford.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    dev_investigation(thermal_table())
    final_test_plot()
    model_comparison()
    print("figures written: results/dev_investigation.png, results/final_test_plot.png, "
          "docs/figures/model_comparison_nasa_oxford.png")
