"""Build compact CSVs for the zero-discount and validation-matched analyses.

These tables are derived from the released experiment workbooks; they do not
retrain or modify models. The main five-policy performance table is produced
separately by actual replay in build_main_performance_summary.py.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKBOOKS = ROOT / "results" / "workbooks"
SUMMARIES = ROOT / "results" / "summaries"


def main():
    SUMMARIES.mkdir(parents=True, exist_ok=True)

    # Zero-discount comparison.
    zero = pd.ExcelFile(WORKBOOKS / "zero_discount_dqn_c_evaluation.xlsx")
    zero_all = pd.read_excel(zero, "All_Methods")
    zero_all = zero_all.rename(columns={
        "risk_exposure_x": "risk_exposure_original",
        "max_q_x": "max_q_original",
        "risk_exposure_y": "risk_exposure_gamma0",
        "max_q_y": "max_q_gamma0",
    })
    zero_all.to_csv(SUMMARIES / "zero_discount_dqn_c_comparison.csv", index=False)
    pd.read_excel(zero, "Seed_Results").to_csv(
        SUMMARIES / "zero_discount_dqn_c_seed_results.csv", index=False)

    # Validation-matched persistence comparison.
    val = pd.ExcelFile(WORKBOOKS / "validation_matched_persistence_evaluation.xlsx")
    pd.read_excel(val, "Selected_Params").to_csv(
        SUMMARIES / "validation_matched_selected_parameters.csv", index=False)
    pd.read_excel(val, "Aggregate").to_csv(
        SUMMARIES / "validation_matched_performance.csv", index=False)
    pd.read_excel(val, "Turbine_Counts").to_csv(
        SUMMARIES / "validation_matched_turbine_counts.csv", index=False)

    print("wrote supplementary summary CSVs", flush=True)


if __name__ == "__main__":
    main()
