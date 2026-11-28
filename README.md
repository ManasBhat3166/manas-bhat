Name: Manas Dhanraj Bhat  
Email: 1272250440@mitwpu.edu.in  
Video: https://drive.google.com/file/d/1ckdJbdOrBL3_V2Z8WbJZMZ1n6nBM3iU9/view?usp=sharing  
Run: python checker.py datasets/ridgeline_data_pack

# Ridgeline Weather Station Quality Checker

**Aeron Systems — AI Research Engineer Intern Assignment**

A Python-based quality checker for weather station observations, GPS logs and station metadata. It identifies unreliable measurements, recommends evidence-based actions and produces a concise report for the climate summary coordinator. The checker uses explainable rules and robust statistical comparisons rather than a trained machine learning model.

## Setup and execution

Python 3.11 or newer is recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
```

The checker requires NumPy and pandas; PDF generation requires ReportLab. Research scripts may have additional dependencies listed in `requirements.txt`.

Extract the supplied data pack locally so that the input folder contains `stations.csv`, `data/` (weather CSVs) and `gps/` (NMEA logs). Keep the supplied pack outside version control.

```bash
python checker.py datasets/ridgeline_data_pack
```

Any other folder with the same input format can be supplied as the argument. The checker writes `flags.csv` in the current working directory without modifying the input files. No intermediate research outputs or external APIs are required.

## Quality checks

| Check | Method |
|---|---|
| Timestamp integrity | Detect missing intervals, repeated observations, conflicting timestamps and sampling irregularities. |
| GPS clock validation | Compare valid GPS time with logger time; use sampling discontinuities to locate supported clock resets and check solar consistency. |
| GPS location validation | Compare checksum-valid RMC and GGA position estimates with registered coordinates; flag substantial disagreements for verification. |
| Physical screening | Apply broad plausible bounds to temperature, humidity, pressure, wind, rainfall and irradiance. |
| Spikes and flatlines | Identify isolated temperature spikes and sustained constant readings; use peer variability to support flatline flags. |
| Humidity anomalies | Compare persistent near-saturation readings against nearby stations during daylight. |
| Pressure calibration | Compare elevation-adjusted pressure residuals using nearby stations and detect persistent or temporary shifts. |
| Wind calibration | Detect changes in wind-speed ratios relative to nearby stations and estimate supported multiplicative corrections. |
| Rain gauge blockage | Look for consecutive rainfall deficits relative to peers followed by an isolated large release. |
| Solar consistency | Estimate solar elevation and identify sustained significant irradiance during nighttime. |

Peer comparisons use up to four nearby stations within 150 km, with at least two available observations. Calibration estimates are checked using alternating-day validation and an alternative peer selection. Detection is not tied to the supplied station IDs or maintenance dates.

## Output and findings

`flags.csv` follows the required schema:

```text
station_id,channel,start_utc,end_utc,issue,action,note
```

Timestamps use `YYYY-MM-DD HH:MM` in UTC. Each flag identifies an affected channel or interval and provides evidence for its recommended action. `exclude` means withholding affected data from the relevant analysis; `correct` specifies a supported correction or deduplication method. The checker does not export a fully corrected dataset. Unflagged observations are not guaranteed fault-free.

The supplied pack produced **13 flags: 9 exclude and 4 correct**.

| Station | Main finding | Recommendation |
|---|---|---|
| S02 | Pressure calibration shift | Estimated subtraction of 6.876 hPa |
| S03 | Temperature spikes and flatline | Exclude affected observations |
| S04 | Rain gauge blockage and release | Exclude affected rainfall interval |
| S05 | Location discrepancy and humidity anomaly | Withhold disputed metadata and affected humidity readings |
| S06 | Six-hour clock reset | Add 21,600 seconds to affected timestamps in original file order |
| S07 | Wind-speed calibration shift | Estimated multiplier of 3.490; physical verification recommended |
| S08 | Missing and duplicated observations | Leave gaps missing; retain first identical copies |

The strongest finding is the S06 clock reset: nighttime irradiance violations fell from 621 to zero after timestamp correction. The S07 wind correction remains uncertain because local terrain and wind exposure can differ between stations.

The coordinator-facing `report.pdf` recommends S05 for the technician visit. See `DECISIONS.md` for the independent reasoning and inspection priorities.

To regenerate the PDF after running the checker:

```bash
python generate_report.py
```

## Generalization testing

```bash
python tests/test_generalization.py
```

The synthetic regression suite generates temporary datasets with different station IDs and dates. The final development run passed all 11 scenarios: healthy data, temperature spike, flatline, invalid humidity, pressure shift, wind scaling, clock reset, missing observations, duplicates, insufficient peers and temporary pressure shift. The tests check expected flags, interval boundaries, correction estimates and unexpected flags. These results demonstrate behavior on controlled scenarios, not guaranteed real-world accuracy.

## Limitations and unfinished work

- Peer comparisons are affected by terrain, exposure, local weather and sparse station coverage. Calibration corrections are estimates, not instrument-certified values.
- Alternating-day validation is not a fully independent holdout because fault boundaries are estimated from the full series.
- Multiple clock resets, gradual clock drift, short or overlapping calibration faults and arbitrary malformed input packs are not comprehensively handled.
- Temperature radiation-shield bias, daytime irradiance calibration and wind-direction calibration were not implemented as dedicated final checks. Maintenance notes were used for interpretation, not automated fault detection.
- Missing observations are not interpolated; blocked rainfall is not redistributed; disputed station coordinates require physical verification.
- Further validation on independent real-world datasets and additional synthetic scenarios is needed before unattended production deployment.

## Repository contents

| Path | Purpose |
|---|---|
| `checker.py` | Standalone quality checker |
| `flags.csv` | Findings for the supplied pack |
| `report.pdf` | Coordinator-facing report |
| `generate_report.py` | PDF report generator |
| `DECISIONS.md` | Independent decisions and manual calculation |
| `requirements.txt` | Python dependencies |
| `tests/` | Synthetic regression tests |
| `research/`, `weather_qc/` | Development and exploratory validation code |
| `ai_logs/` | AI interaction exports |

The original data pack is not included in the repository. The supplied weather observations are based on ERA5 via Open-Meteo (CC BY 4.0); the station scenario is fictional and provided for this assignment.
