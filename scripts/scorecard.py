"""R1-R7 scorecard from the saved result files (no model is re-run).
Development = results that influenced design choices; final test = frozen system on unused cells.
Usage: python scripts/scorecard.py   (writes results/scorecard.txt)
"""
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"


def main():
    nasa = pd.read_csv(R / "fixed_lr_summary.csv").iloc[0]
    nf = pd.read_csv(R / "fixed_lr_outer_folds.csv")
    ox = pd.read_csv(R / "oxford_summary.csv").iloc[0]
    of = pd.read_csv(R / "oxford_outer_folds.csv")
    inp = pd.read_csv(R / "input_tests_extended.csv")
    must = inp[inp.expected == "Rejected"]
    r6 = pd.read_csv(R / "r6_summary.csv", index_col=0).loc["all"]
    cross = pd.read_csv(R / "oxford_cross_profile.csv")
    ft = pd.read_csv(R / "final_test_summary.csv")
    lap = (R / "laptop_measurement.txt").read_text().splitlines() if (R / "laptop_measurement.txt").exists() else []
    ok = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    worst = lambda f: f.loc[f.coverage_pct.idxmin()]  # noqa: E731
    wn, wo = worst(nf), worst(of)
    lines = [
        "Req  Target                         NASA (dev, 4 cells)           Oxford (dev, 8 cells)",
        f"R1   MAE <= 3 SOH pts              {nasa.MAE_soh_pts:5.2f}  {ok(nasa.MAE_soh_pts <= 3)}                  {ox.MAE_equal_cell:5.2f}  {ok(ox.MAE_equal_cell <= 3)}",
        f"R2   >= 30 % below best baseline   {nasa.baseline_improvement_pct:5.1f} % {ok(nasa.baseline_improvement_pct >= 30)}                 {ox.improvement_pct:5.1f} % {ok(ox.improvement_pct >= 30)}",
        f"R3   >= 85 % in band, every cell   worst {wn.test_cell} {wn.coverage_pct:4.1f} % {ok(nf.coverage_pct.min() >= 85)}       worst {wo.test_cell} {wo.coverage_pct:4.1f} % {ok(of.coverage_pct.min() >= 85)}",
        f"R4   100 % of broken files reject  {int((must.status == 'Rejected').sum())}/{len(must)} rejected, {int((inp.status == 'CRASH').sum())} crashes  "
        f"{ok((must.status == 'Rejected').all() and not (inp.status == 'CRASH').any())}",
        f"R6   >= 95 % unsupported flagged   NASA 4/43/44 C: {r6.flagged_pct:.1f} % of {int(r6.n)}; "
        f"wrong type: {int((cross.status == 'Rejected').sum())}/{len(cross)}  {ok(r6.flagged_pct >= 95)}",
        "R5   GUI result <= 3 s (laptop)   " + (" ; ".join(l.split(" | max")[0] for l in lap if "median" in l and "first" not in l) or "PENDING"),
        "R7   < 2 GB, laptop CPU, no GPU   " + (" ; ".join(l.replace("Peak memory of the app process (incl. children)", "peak app memory") for l in lap if l.startswith(("Peak", "machdep", "RAM"))) or "PENDING"),
        "",
        "Final test (frozen system, unused cells B0033/34/38/39/40; labels at 4 A, so R1/R3 not testable):",
    ]
    for _, r in ft.iterrows():
        lines.append(f"  {r.cell}: {int(r.sessions)} sessions, {int(r.Estimated)} Estimated / {int(r.Out_of_range)} Out of range / "
                     f"{int(r.Rejected)} Rejected; trend r = {r.pearson_r:.2f}; offset {r.mean_offset_pts:+.1f} pts")
    text = "\n".join(lines)
    print(text)
    (R / "scorecard.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
