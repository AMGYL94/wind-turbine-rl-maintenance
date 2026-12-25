# Reinforcement Learning for Wind Turbine Maintenance Decision Support

Reproducible research artifact for sequential wind turbine maintenance decision support using safety-constrained deep reinforcement learning and real SCADA-derived health trajectories.

## Software identity

- **Repository slug:** `wind-turbine-rl-maintenance`
- **Version:** `1.0.0`
- **Release tag:** `v1.0.0`
- **Release title:** Initial Research Artifact Release (v1.0.0)
- **Authors:** Ahmed Elgammal and Yasmin Ali
- **Code and model-weights license:** MIT
- **Derived-data license:** CC BY-SA 4.0
- **Aggregate-results license:** CC BY 4.0

The artifact contains the source code, processed trajectories, trained checkpoints, evaluation workbooks, and supplementary analyses.

## Scope

The artifact uses **Wind Farm C** of the public CAREtoCompare v6 dataset, *Wind Turbine SCADA Data For Early Fault Detection*:

- 21 episodes: **8 anomaly** and **13 same-turbine normal controls**
- 7 turbines: assets **12, 16, 23, 34, 35, 42, 53**
- 30 daily decision steps per episode, ending at the recorded event endpoint
- fixed leave-one-turbine-out (LOTO) folds
- three seeds for DQN experiments
- 147 retained checkpoints in total

The main evaluated policies are fixed threshold, persistence, myopic, DQN-U, and DQN-C. Supplementary results cover zero-discount DQN-C, validation-matched persistence, reward/risk sensitivity, myopic confirmation periods, trajectory diagnostics, and common-mode temperature analysis.

The source dataset is archived at DOI [10.5281/zenodo.15846963](https://doi.org/10.5281/zenodo.15846963) under CC BY-SA 4.0. See `data/README.md` for official dataset metadata and the archive checksum.

## Method at a glance

- **State:** `[h_t, dh_t, p_t, e_t, a_t]` — clipped health magnitude, causal health trend, persistence of the health alarm, one-time escalation flag, and day availability. All features are derived from SCADA data with a fixed, causal health pipeline.
- **Actions:** continue monitoring, escalate to enhanced monitoring (one-time transition), or intervene (terminal action).
- **Reward:** normalized monitoring, escalation, intervention, false-intervention, premature-intervention, and failure terms. Values are dimensionless decision quantities, not observed monetary costs.
- **Safety constraint:** in DQN-C, the continue action is masked when the causal risk proxy exceeds `tau_critical = 0.8`.
- **Evaluation:** one outer LOTO fold per turbine; threshold and persistence parameters are selected on inner LOTO folds; DQN hyperparameters are selected within the training folds only. The held-out turbine is never used for selection.

## Repository map

```text
src/                    implementation and analysis scripts
data/processed/          daily replay trajectories and LOTO folds
data/selected_episodes.csv
results/summaries/       machine-readable result tables
results/workbooks/       experimental workbooks
results/models/          trained checkpoints
results/manifests/       run manifests and checkpoint inventory
docs/REPRODUCE.md        detailed reproduction instructions
```

## Installation

Python **3.14** is recommended; the tested environment used Python 3.14.6 with PyTorch CPU, NumPy, pandas, scikit-learn, Gymnasium, and openpyxl. `requirements.txt` pins the tested versions.

The requirements file adds the official PyTorch CPU wheel index as a supplementary index so that `torch` resolves to the CPU build. PyPI remains the primary index for all other packages.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Default reproduction: checkpoint-based evaluation

This is the primary release pathway. It uses the included processed data, trained checkpoints, and released evaluation workbooks, does **not** retrain models, and does not require the raw archive.

```bash
python src/build_main_performance_summary.py
python src/build_supplementary_result_tables.py
python src/myopic_confirmation_periods.py
python src/risk_proxy_weight_sensitivity.py
python src/trajectory_diagnostics.py
```

The main five-policy table, including TP/FP/TN/FN, accuracy, precision, recall, and F1, is written to:

```text
results/summaries/main_performance_with_classification.csv
```

The supplementary comparisons are kept separate:

```text
results/summaries/zero_discount_dqn_c_comparison.csv
results/summaries/validation_matched_performance.csv
results/summaries/risk_proxy_weight_sensitivity.csv
results/summaries/myopic_confirmation_periods.csv
results/summaries/trajectory_diagnostics.csv
```

The common-mode temperature analysis requires the raw archive and is optional:

```bash
# Linux/macOS
export CARE_TO_COMPARE_ZIP=/path/to/CARE_To_Compare.zip
# Windows PowerShell
# $env:CARE_TO_COMPARE_ZIP='C:\path\to\CARE_To_Compare.zip'
python src/common_mode_temperature.py
```

Alternatively, extract the archive and set `CARE_TO_COMPARE_ROOT` to the `CARE_To_Compare` directory.

## Optional full reproduction

Full reproduction requires the external CAREtoCompare v6 archive. See `data/README.md` for provenance and licensing, and `docs/REPRODUCE.md` for complete commands and expected outputs.

The raw archive is **not** part of this repository. Do not commit it.

## Checkpoint-based vs full retraining

- **Checkpoint-based:** replay the included checkpoints over `data/processed/pitch_episodes_daily.csv` and regenerate the reported metrics.
- **Full retraining:** obtain the raw dataset, run `src/prepare_episodes.py`, then the training/evaluation scripts. This reproduces experiments from scratch and is substantially more expensive.

`results/workbooks/health_signal_validation.xlsx` and `representative_decision_trajectories.xlsx` are static supporting artifacts. Their scientific inputs are the processed trajectories and checkpoints included here; the release does not contain separate workbook-generation scripts for those two workbooks.

## Licensing

- **Original source code, configurations, documentation, software metadata, and original trained model weights:** MIT. Copyright (c) 2026 Ahmed Elgammal and Yasmin Ali. See `LICENSE`.
- **CAREtoCompare-derived data and corresponding derived content:** CC BY-SA 4.0. This includes the processed data files and row-level episode/day records derived from the source dataset. See `DATA_LICENSE.md`.
- **Original aggregate experimental results:** CC BY 4.0. This includes aggregate summaries and aggregate workbook sheets. See `DATA_LICENSE.md`.
- **Mixed-content workbooks:** row-level data-derived sheets remain CC BY-SA 4.0; aggregate sheets are CC BY 4.0.
- **Dependencies:** PyTorch (BSD-3-Clause), NumPy (BSD-3-Clause), pandas (BSD-3-Clause), scikit-learn (BSD-3-Clause), Gymnasium (MIT), and openpyxl (MIT). Retain their upstream notices.

## Citation

Suggested software citation:

> Elgammal, A., & Ali, Y. (2026). *Reinforcement Learning for Wind Turbine Maintenance Decision Support* (Version 1.0.0) [Computer software].

Machine-readable metadata are in `CITATION.cff`. If you use the data, cite the CAREtoCompare v6 record and its publication as listed in `data/README.md`.

## Limitations

The cohort is small: 21 episodes, 7 turbines, and 3 DQN seeds. Reported rewards are normalized decision-model quantities, not observed monetary maintenance costs. DQN counts are averages over the three seeds, while the baseline policies are deterministic. The dataset labels and anomaly start times carry the uncertainty documented by the dataset providers.
