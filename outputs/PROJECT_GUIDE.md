# Assam rainfall onset · complete project guide

This guide covers how to run the current research prototype and how to develop and evaluate a verified cloudburst system. For the work already completed and the measured results, see [Project progress](PROJECT_PROGRESS.md).

## 1. Define the problem and the deliverables

**Current research question:** given the last six completed hours of rainfall at a district centroid, can we flag that the next hour will be the first hour of an extreme-rainfall episode?

**Current observation unit:** one Assam district and one hour ending in IST. The dataset covers May–October, 2018–2025. A model issues at most one alert for each district and target hour.

**Longer-term question:** can rainfall available at issuance, possibly combined with radar and forecast signals, detect or anticipate locally verified cloudbursts? Define the location at station or grid-cell resolution before combining it into a district view. Keep these targets and claims distinct:

| Task | Question | Evidence required |
|---|---|---|
| Retrospective extreme-rainfall proxy | Would the next archived district hour start a threshold exceedance? | Existing ERA5 archive and district thresholds. This is implemented. |
| Observed event detection | Did a high-quality station or reviewed report establish an event in the latest completed interval? | Station observations, with location and measurement quality documented. This is planned. |
| One-hour-ahead alert | At issuance, can we anticipate the first hour of a verified event? | Source measurements and any forecasts that were actually available at issuance, plus verified outcome labels. This is planned. |

Set the exact observed-event definition with the supervising meteorologist or project reviewer, including rainfall threshold, accumulation interval, spatial extent, and what to do when evidence conflicts. IMD’s forecasting SOP describes very localized cloudbursts and cites intensity above 100 mm/hour; the current district percentiles serve a different research purpose. [IMD forecasting and warning SOP](https://mausam.imd.gov.in/imd_latest/contents/pdf/forecasting_sop.pdf#page=112)

## 2. Repository structure

This tree describes the current workspace. The figures are prebuilt and the model can be rebuilt from the processed files.

```text
Assam CloudBurst/
├── README.md                             # Quick start and simulator controls
├── requirements.txt                      # Pinned Python packages for model runs
├── processed/
│   ├── assam_hourly_precipitation_2018_2025.csv.gz  # Hourly model input
│   ├── assam_training_dataset_2018_2025.csv       # Daily hourly maxima for thresholds
│   ├── assam_daily_rainfall_2018_2025.csv          # Next-day experiments
│   ├── assam_atmospheric_daily_2018_2025.csv.gz    # Atmosphere experiments
│   └── assam_districts.csv                         # District names and centroids
├── scripts/
│   ├── build_simulator.py                 # Validate, train, evaluate, and export
│   ├── hour_ahead_rainfall.py             # Hourly lag windows, labels, and metrics
│   ├── train_hourly_onset.py              # Onset logistic and optional variants
│   ├── tune_rainfall_cutoff.py            # Shared cutoff selection logic
│   ├── rainfall_baseline.py               # Threshold calibration and daily baseline
│   ├── compare_hourly_rainfall.py         # Daily model with past hourly peaks
│   ├── compare_atmosphere.py              # Daily model with lagged atmosphere
│   ├── compare_xgboost.py                 # Daily XGBoost comparison
│   ├── fetch_historical_atmosphere.py     # Download daily historical atmosphere
│   └── plot_rainfall_backtests.py         # Rebuild the presentation figures
├── simulator/
│   └── template.html                      # Simulator HTML, styling, and scoring
└── outputs/
    ├── PROJECT_PROGRESS.md
    ├── PROJECT_GUIDE.md
    ├── assam_rainfall_simulator.html       # Generated, offline, self-contained app
    ├── onset_model.json                   # Generated coefficients and cutoffs
    ├── pipeline_report.json               # Generated split counts and metrics
    ├── *.json                             # Experiment reports
    └── *.png                              # Statistical figures
```

Add the following directories when the observation-based phase begins. They are **proposed** and do not exist in the current implementation.

```text
data/raw/<source>/<snapshot>/              # Immutable input snapshots and manifests
data/interim/                              # Standardized station/radar observations
data/labels/                               # Reviewed event catalog and coverage masks
data/features/                             # Versioned, issuance-aligned feature tables
configs/                                   # Target definitions and explicit split settings
tests/                                     # Data contracts, timing, and scorer parity
reports/                                   # Data audits, model cards, and final evaluation
```

Keep private or restricted data out of public version control. Record file hashes, source versions, acquisition dates, terms, and data lineage in a manifest so another person can rebuild an authorized dataset.

## 3. Reproduce the current project

Run from the project root. The primary build needs the hourly archive and the district-day training CSV shown above. It uses the files already in this workspace and performs no network fetch.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/build_simulator.py
```

Open [the generated simulator](assam_rainfall_simulator.html) in a browser. Use **Historical replay** to step through a hit, missed onset, false alarm, or quiet hour. Use **Custom readings** to select a district and enter six completed rainfall values in mm, oldest first. The logistic method exposes the signed contributions to its score. An alert fires when the score reaches its alert cutoff; the district rainfall threshold is a separate number used to classify the observed outcome. No alert is sent externally.

The build writes [the model](onset_model.json), [the evaluation report](pipeline_report.json), and a self-contained HTML file. Edit `simulator/template.html` for simulator changes and rebuild; editing the generated HTML directly will be overwritten. To verify a normal build, check that the report has 80 test episode starts and that the rule and logistic model each catch 6 starts, with 84 and 81 false-alarm hours respectively.

Re-run individual experiments as needed:

```sh
# Hourly rule and logistic regression trained on all extreme hours
.venv/bin/python scripts/hour_ahead_rainfall.py \
  --false-alarm-budget 144 --output outputs/hourly_onset_cutoff_comparison.json

# Fit episode-start models and compare calendar, district, and boosted variants
.venv/bin/python scripts/train_hourly_onset.py --calendar --district --xgboost \
  --false-alarm-budget 144 --output outputs/onset_all_variants_rebuilt.json

# Rebuild diagrams from the named experiment reports already in outputs/
.venv/bin/python -m pip install matplotlib==3.11.2
.venv/bin/python scripts/plot_rainfall_backtests.py
```

For the earlier weather experiments, see [the progress log](PROJECT_PROGRESS.md#2-next-day-experiments). Recreating the atmospheric archive requires internet access:

```sh
.venv/bin/python scripts/fetch_historical_atmosphere.py \
  --cache-dir work/era5-cache \
  --output processed/assam_atmospheric_daily_2018_2025.csv.gz
```

Keep the existing archive or fetch into a separate output path if you need to preserve the exact snapshot used in a report.

## 4. Preprocess the data, then define the labels

### Current implementation

1. **Read and validate.** Parse the hourly file by district and timestamp. Ensure numeric, finite, non-negative millimetres and exactly one observation at every hour within each included district-season. The current importer fails on duplicates or gaps instead of treating missing rainfall as zero.
2. **Align the hours.** The model uses the trailing six completed hours. At 02:00 IST, it can use the hour ending at 02:00 and earlier hours. The target is the hour ending at 03:00. The first six observations in each district-season are reserved for history and excluded from scoring.
3. **Calibrate the proxy.** For each district, take the nearest-rank 99.5th percentile of the **2018–2022 daily maximum hourly rainfall**. Freeze those values for later years. This percentile is computed from daily peaks, rather than from a pool of all hourly readings.
4. **Build the target.** Set `extreme = 1` when target-hour rainfall meets or exceeds its district threshold. Set `onset = 1` only at the first hour of a consecutive extreme run. Rainfall in the target hour is used only to create and evaluate the label.
5. **Build features.** Use trailing completed totals over 1, 3 and 6 hours. Apply `log(1 + total)` and scaling fitted only on training rows for logistic regression. Optional calendar and district variants use target-local time and a training-fitted categorical encoder. The baseline rule uses the latest completed rainfall in mm.
6. **Apply year splits.** Fit on 2018–2022, choose cutoffs using 2023, and apply them unchanged to 2024–2025. Those test years are now a historical benchmark because they have already been inspected during development.

### Observation-based upgrade

1. Acquire historical station rainfall and document station IDs, coordinates, district mapping, reporting intervals, time zone, instrument changes, and coverage. Start with [Assam telemetry on the National Water Data Portal](https://nwdp.nwic.gov.in/dataset/?organization=assam) and the [IMD Data Service Portal](https://dsp.imdpune.gov.in/). Check access, coverage, and redistribution terms before choosing an input.
2. Keep raw snapshots. Standardize to a table with `station_id`, `source`, `latitude`, `longitude`, `district_id`, `interval_start_utc`, `interval_end_utc`, `available_at_utc`, `rain_mm`, and `quality_flag`. Use UTC for storage and IST for display. Retain the original reading and time zone for audit. Convert cumulative readings to interval increments only after checking resets and provider conventions.
3. Build coverage masks. Distinguish a recorded zero, a missing reading, an instrument failure, and a late arrival. Mark targets unscorable when verification is missing. In the model, either skip incomplete lag windows or explicitly represent missingness with a method fitted on training data; compare coverage as well as scores.
4. Make an independent event catalog with `event_id`, time window and precision, location or footprint, observed amount and accumulation duration, source, review status, and reviewer notes. Use explicit states such as **verified**, **candidate**, and **insufficient evidence**. Link reports to timestamps and location instead of inferring a cloudburst from a flood or landslide alone. Preserve valid, well-observed non-event periods.
5. Evaluate radar or satellite coverage where gauges are sparse. Radar can provide spatial context when accessible; NASA IMERG supplies gridded half-hourly estimates that can help characterize storms. Check time alignment, product latency and spatial resolution, and treat these as supporting observations unless verified for the chosen target. [IMD API services](https://api.imd.gov.in/public/) · [NASA IMERG](https://gpm.nasa.gov/data/imerg)
6. Estimate time availability. Exclude records with `available_at_utc` later than issuance. For a forecast feature, retain model run time and release/ingest time, and select a run that was available at issuance. ERA5 archive values arrive later and support retrospective analysis. [Open-Meteo archive documentation](https://open-meteo.com/en/docs/historical-weather-api?models=era5)

## 5. Train, tune, and evaluate fairly

1. **Freeze the unit, horizon, label, forecast time, and event-matching tolerance before a run.** Station-start and district-start forecasts are separate tasks. If multiple stations report the same storm, document how an event group is formed and keep related windows together through validation and testing.
2. **Compare with simple rules first.** Use previous-hour rainfall and the frozen rainfall-only logistic model as benchmarks. Start new model comparisons with identical rows, label definitions, and data availability checks.
3. **Add one feature family at a time.** Candidate families include verified real-time station rainfall, nearby-station trends, radar cell intensity and motion, and run-time-valid atmospheric forecasts. Keep calendar, district, or terrain as separate additions so their effect can be measured. Compare class-weighted logistic regression and shallow tree boosting before using more complex spatiotemporal models.
4. **Select cutoffs before final testing.** The current benchmark scans the distinct 2023 scores, keeps thresholds with at most 144 alerts in non-extreme hours, maximizes first-hour hits, and breaks ties by fewer false alarms. For a new observational study, agree on a meaningful alert rate for its coverage and apply the same budget to each candidate. The number 144 belongs to the current 2023 comparison window.
5. **Report metrics at the fixed cutoff.** Count exact first-hour hits, misses, alerts in non-extreme hours, and alerts during ongoing extreme hours separately. Report first-hour recall, first-hour precision over all issued alerts, onset average precision, and false alarms per 10,000 scored hours. Show denominators, coverage, and year/station counts. Use ranges or uncertainty estimates grouped by storm or time block when enough independent events exist.
6. **Use a fresh evaluation.** Keep the current 2024–2025 comparisons as exploratory evidence. Before the new test is opened, freeze features, transformations, hyperparameters, event labels, matching rules, and cutoffs. Use a new chronological period with verified events or collect a prospective season. If tuning continues, use blocked validation within the development period rather than the reserved test. Add a geographic holdout if you want to claim transfer to unobserved districts or stations.

### Example of the model decision

At issuance, suppose the six completed Baksa readings are `1.4, 5.6, 12.0, 17.3, 19.4, 23.9` mm, oldest first. The 1-, 3-, and 6-hour inputs are `23.9, 60.6, 79.6` mm. The rule alerts because the latest hour exceeds its 22.2 mm alert cutoff. The exported logistic model also alerts because its score of about 5.76 exceeds its cutoff of about 5.67. A first-hour hit is recorded only afterward, when the observed next hour meets Baksa’s separate **30.0 mm** proxy threshold and the prior hour was below it. The logistic score is a decision score, not a calibrated probability. [Worked example](02_baksa_alert_example.png)

## 6. Milestones and acceptance criteria

| Milestone | Deliverable | Ready when |
|---|---|---|
| A. Reproducible proxy prototype | Current repo, model export, simulator, and charts | A clean run rebuilds the same split counts, cutoffs and reported benchmark metrics. Python and simulator scoring agree. |
| B. Observation audit | Source manifest, station inventory, quality and availability report | You can identify which measurements existed at each issuance time and where data gaps prevent verification. |
| C. Reviewed event truth | Versioned event catalog and labeled hourly examples | Each verified positive has time, location and supporting evidence. Ambiguous and unobserved cases are kept separate. |
| D. Stronger research baseline | Fixed validation comparisons and error analysis | Features are compared on the same eligible hours and alert budget. Any increase in first-hour hits is presented with its false-alarm cost. |
| E. Independent evaluation | Frozen model card and fresh-period report | First-hour hits, false alarms, uncertainty and data coverage are reported on a fresh period that did not influence decisions. |
| F. Research pilot | Shadow scoring, monitoring, and workflow review | The system logs what was available and predicted in real time. Outcomes and alert burden are reviewed before any operational use. |

For milestone F, keep alerts internal during shadow evaluation. Log model version, issuance/target time, station or district, feature availability, score, cutoff, and data freshness. Monitor missing inputs and alert rates by district, count outages separately, and define when to suppress a score for stale data. Public warning use would need a separate review with the relevant meteorological and emergency-management teams.

**Immediate next action:** request station rainfall and reporting metadata, make a small independently reviewed event catalog, and reserve a fresh test period. Keep the current simulator as the demonstration while building the observation-based evidence.
