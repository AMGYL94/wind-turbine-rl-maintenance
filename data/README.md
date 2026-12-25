# Data Provenance and Layout

## CAREtoCompare v6

- **Title:** Wind Turbine SCADA Data For Early Fault Detection
- **Creators:** Christian Gück; Cyriana Roelofs
- **Version:** 6
- **Publisher:** Zenodo
- **DOI:** [10.5281/zenodo.15846963](https://doi.org/10.5281/zenodo.15846963)
- **Record:** <https://zenodo.org/records/15846963>
- **License:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **Archive:** `CARE_To_Compare.zip`
- **Size:** 5,503,439,673 bytes
- **Official MD5:** `2547b58c21ac8c242d13232860cf500c`

The local archive used for this release matches the official MD5 checksum. The archive and raw SCADA records are not redistributed. Only the derived, lightweight files listed below are included.

**Associated publication:** Gück, C.; Roelofs, C. M. A.; Faulstich, S. “CARE to Compare: A Real-World Benchmark Dataset for Early Fault Detection in Wind Turbine Data.” *Data* **2024**, *9*(12), 138. DOI: [10.3390/data9120138](https://doi.org/10.3390/data9120138).

## Source population

Wind Farm C contains:

- 58 datasets
- 27 anomaly datasets
- 31 normal datasets
- 22 unique turbines

The study cohort is:

- 8 anomaly events: 4, 15, 30, 31, 66, 70, 76, 91
- 13 normal controls: 50, 46, 65, 48, 58, 37, 80, 1, 20, 60, 32, 56, 94
- 7 assets: 12, 16, 23, 34, 35, 42, 53
- 21 replay episodes

The normal controls are same-turbine records without an anomaly label and serve as label-negative episodes; they are not matched one-to-one to the anomaly events. Each replay episode is a fixed 30-day decision window ending at the recorded event endpoint. Health features use 10 preceding warm-up days; the warm-up days are not decision steps.

## Included files

```text
data/selected_episodes.csv
data/processed/pitch_episodes_daily.csv
data/processed/loto_folds.csv
```

`selected_episodes.csv` contains the event IDs, asset IDs, labels, recorded event start/end, anomaly descriptions (where applicable), replay start/end, and zero-based onset/end indices.

`pitch_episodes_daily.csv` contains 630 rows: 21 episodes × 30 daily decision records.

`loto_folds.csv` contains 147 rows: 21 episodes × 7 leave-one-turbine-out folds.

## Processing and transformations

The released files are adaptations of the Wind Farm C event files, not copies of the original SCADA records. The processing steps are:

1. Select the 21 event files and their 30-day replay windows.
2. Aggregate status-0 SCADA rows to daily records: selected channel means, battery-charge activity fractions, and operating-row counts.
3. Fit per-file ordinary-least-squares normal-behavior models for six condition variables using four context signals on the training-year status-0 data.
4. Derive residuals, causal EWMA series, axis-relative deviations, robust median/MAD standardized scores, and daily maximum absolute z-scores.
5. Construct daily health magnitude, three-day health trend, alarm persistence, and availability features.
6. Add episode metadata, replay boundaries, anomaly-onset indices, and leave-one-turbine-out fold assignments.

Full attribution and the licensing scopes for data and results are in `DATA_LICENSE.md`.

## Raw-data configuration

Full preprocessing expects the extracted tree:

```text
CARE_To_Compare/
└── Wind Farm C/
    ├── datasets/
    ├── event_info.csv
    └── feature_description.csv
```

Set:

```bash
# Linux/macOS
export CARE_TO_COMPARE_ROOT=/path/to/CARE_To_Compare
# Windows PowerShell
# $env:CARE_TO_COMPARE_ROOT='C:\path\to\CARE_To_Compare'
```

The default fallback is `data/raw/CARE_To_Compare`, which is ignored by Git.

## Version note

This artifact uses CAREtoCompare v6. Version 6 changed sensor units and event-description metadata in the source archive; the Wind Farm C cohort counts used here (58 datasets, 27 anomaly, 31 normal) are unchanged. The Event 51 reclassification occurred in version 5 and concerns Wind Farm A, not this cohort.
