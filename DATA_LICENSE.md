# CAREtoCompare Data and Results Licensing

## Source dataset

- **Title:** Wind Turbine SCADA Data For Early Fault Detection
- **Creators:** Christian Gück; Cyriana Roelofs
- **Affiliation:** Fraunhofer Institute for Energy Economics and Energy System Technology
- **Version:** 6
- **Publisher:** Zenodo
- **DOI:** [10.5281/zenodo.15846963](https://doi.org/10.5281/zenodo.15846963)
- **Record:** <https://zenodo.org/records/15846963>
- **License:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **Archive:** `CARE_To_Compare.zip`
- **Size:** 5,503,439,673 bytes
- **Official MD5:** `2547b58c21ac8c242d13232860cf500c`

The local archive used for this release matches the official MD5 checksum. The raw archive and source SCADA records are not redistributed.

## Dataset publication

Gück, C.; Roelofs, C. M. A.; Faulstich, S. “CARE to Compare: A Real-World Benchmark Dataset for Early Fault Detection in Wind Turbine Data.” *Data* **2024**, *9*(12), 138. DOI: [10.3390/data9120138](https://doi.org/10.3390/data9120138).

The dataset record is distributed under CC BY-SA 4.0. The associated journal article is distributed under CC BY 4.0.

## Released data adaptations

The following files are adaptations of the CAREtoCompare Wind Farm C data:

- `data/selected_episodes.csv`
- `data/processed/pitch_episodes_daily.csv`
- `data/processed/loto_folds.csv`

They are not the original dataset. Changes include:

1. Selection of 21 event files from Wind Farm C: eight labeled anomaly events and thirteen same-turbine normal controls across seven turbines.
2. Daily aggregation of status-0 SCADA rows, including means for selected context and condition channels, battery-charge activity fractions, and operating-row counts.
3. Per-file ordinary-least-squares normal-behavior models for six condition variables using four context signals, fitted on each file’s training-year status-0 data.
4. Derivation of residuals, causal EWMA series, axis-relative deviations, robust median/MAD standardization, and daily maximum absolute z-scores.
5. Construction of 30-day decision windows with a 10-day causal warm-up, including health magnitude, health trend, alarm persistence, and day-availability features.
6. Addition of episode metadata, replay boundaries, anomaly-onset indices, and leave-one-turbine-out fold assignments.

The derived data retain the attribution and ShareAlike terms of the source dataset. If you redistribute these files or adaptations based on them, retain this attribution, identify your changes, and distribute the result under CC BY-SA 4.0 or a compatible license.

## Original aggregate experimental results

Aggregate tables, summaries, and aggregate workbook sheets that report method-level, seed-level, or event-level outcomes are original experimental results. They are licensed under **CC BY 4.0**. They must not be represented as MIT-licensed software or as the original CAREtoCompare data.

Where a workbook contains both aggregate sheets and row-level episode/day records, the row-level sheets remain CC BY-SA 4.0 and the aggregate sheets are CC BY 4.0.

## License scope

- **MIT:** original source code, configurations, documentation, software metadata, and original trained model weights. This includes `src/`, `requirements.txt`, the documentation, release manifests, and `results/models/**/*.pt`. See `LICENSE`.
- **CC BY-SA 4.0:** CAREtoCompare-derived data and corresponding row-level derived content. This includes `data/selected_episodes.csv`, `data/processed/pitch_episodes_daily.csv`, `data/processed/loto_folds.csv`, and episode/day-level records in the released result workbooks and diagnostics.
- **CC BY 4.0:** original aggregate experimental results, including aggregate summary CSVs and aggregate workbook sheets.
- **Third-party material:** dependencies remain under their upstream licenses; CAREtoCompare attribution and ShareAlike terms remain in force for the source-derived content.

These categories reflect the project’s intended licensing. If a downstream use treats trained model weights or aggregate results as adaptations of the CC BY-SA data, ShareAlike obligations may apply to that derived content; jurisdiction-specific legal advice may be required.

This attribution does not imply endorsement by the CAREtoCompare authors or their institutions.
