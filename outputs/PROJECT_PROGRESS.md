# Assam extreme-rainfall project · progress to date

We built a reproducible **one-hour-ahead extreme-rainfall onset prototype** for Assam and an offline simulator. The prototype predicts the first hour of a district-level extreme-rainfall episode in archived weather data. Its labels come from a district-specific ERA5 rainfall threshold. Verification against independently documented cloudbursts is a future stage.

For the full repo map, commands, and research roadmap, see [Complete project guide](PROJECT_GUIDE.md).

## 1. Data assembly and inspection

We inspected the [Assam hydroclimatic datasets repository](https://github.com/shovan04/assam-hydroclimatic-datasets) and checked its file schemas, label generation, temporal coverage, and missing fields. The dataset includes 35 Assam districts.

| Local file under `processed/` | Rows | Coverage and role |
|---|---:|---|
| `assam_hourly_precipitation_2018_2025.csv.gz` | 1,236,480 | May–October, 2018–2025. District-centroid hourly rainfall used for the current model. |
| `assam_daily_rainfall_2018_2025.csv` | 102,270 | Full calendar years, 2018–2025. Daily totals used in the earlier next-day model. |
| `assam_training_dataset_2018_2025.csv` | 51,520 | May–October district-days. The daily maximum hourly rainfall column is used to derive the hourly prototype’s thresholds. |
| `assam_atmospheric_daily_2018_2025.csv.gz` | 102,270 | Full calendar years, 2018–2025. We fetched historical ERA5 pressure, temperature, wind, humidity, dew point, and precipitation through Open-Meteo. |
| `assam_districts.csv` | 35 | District names and centroid coordinates. |

Three findings shaped the work:

- The upstream strict cloudburst column was positive in **zero** rows. We used an explicit extreme-rainfall proxy so the prototype had enough examples to evaluate.
- The original atmospheric files covered 2026, so we fetched overlapping historical data for 2018–2025.
- The upstream percentile labels were built across all years. We recalculated the percentile using **2018–2022 only** and excluded all target-hour or target-day rainfall from predictors.

The hourly rainfall represents reanalysis at district centroids. It does not establish the exact location or intensity of a storm across a district. [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api?models=era5)

## 2. Next-day experiments

The first question was whether tomorrow would be an extreme-rainfall day in a district. The initial logistic regression used rainfall totals from the previous 1, 3, 7, and 30 days. We also tried a different alert cutoff, previous-day hourly peaks, lagged atmosphere, and XGBoost.

| 2024–2025 district-day test | Hits out of 78 | False-alarm days |
|---|---:|---:|
| Rainfall-only logistic, original cutoff | 4 | 57 |
| Rainfall-only logistic, tuned cutoff | 4 | 53 |
| Logistic with previous-day hourly peak and three-hour maximum | 3 | 52 |
| Logistic with previous-day atmospheric features | 3 | 118 |
| XGBoost with previous-day atmospheric features | 2 | 87 |

Each cutoff was chosen on 2023, but these experiments used different cutoff rules. In a separate comparison using inputs at least seven days old, the two logistic models caught zero events at their selected cutoffs. The next-day runs established a benchmark and led us to test a shorter forecast horizon. [Daily cutoff results](rainfall_cutoff_comparison.json) · [Hourly-feature results](hourly_rainfall_comparison.json) · [Atmosphere and XGBoost results](xgboost_comparison.json)

## 3. One-hour-ahead onset experiments

We switched to one prediction per district-hour. An hour is extreme if its rainfall meets that district’s training-only p99.5 threshold, computed from daily maximum hourly rainfall values. An **episode start** is the first extreme hour in a consecutive run. The predictors are totals from the **previous 1, 3, and 6 completed hours**. The target hour is excluded.

| Split | Years | Scored district-hours | Extreme hours | Episode starts |
|---|---|---:|---:|---:|
| Model fitting | 2018–2022 | 771,750 | 208 | 178 |
| Cutoff tuning | 2023 | 154,350 | 65 | 57 |
| Historical test | 2024–2025 | 308,700 | 102 | 80 |

We first trained on all extreme hours, then trained a separate logistic model directly on starts. We also tried XGBoost, local hour and month, and one indicator per district. The runs below tuned each cutoff on 2023, maximizing first-hour hits under a common cap of **144 alerts during non-extreme hours** and favoring fewer false alarms when hit counts tied. The cap applies to validation; the frozen cutoff can yield more or fewer alerts on test data.

| 2024–2025 model | First-hour hits out of 80 | False-alarm hours |
|---|---:|---:|
| Previous-hour rainfall rule | 6 | 84 |
| Onset logistic · 1-, 3-, 6-hour rainfall | 6 | 81 |
| Onset XGBoost · 1-, 3-, 6-hour rainfall | 6 | 168 |
| Onset logistic · rainfall + hour and month | 6 | 171 |
| Onset logistic · rainfall + district | 8 | 223 |
| Onset logistic · rainfall + calendar + district | 5 | 144 |

The rainfall-plus-district variant caught two extra starts but added 139 false-alarm hours compared with the rule. We kept the previous-hour rule as the transparent benchmark and the rainfall-only onset logistic model as its simulator comparison. The six true starts are **7.5% first-hour recall** for each model. These are retrospective results on the same years, which we have already inspected across multiple experiments. [Onset logistic](onset_trained_logistic_comparison.json) · [XGBoost](onset_xgboost_comparison.json) · [Calendar and district](onset_district_comparison.json)

## 4. Deliverables that work now

| Deliverable | What it does |
|---|---|
| [Build script](../scripts/build_simulator.py) | Loads and validates the processed inputs, builds lagged features, trains the logistic model, calibrates both alert cutoffs, and rebuilds the artifacts. |
| [Model export](onset_model.json) | Stores feature windows, scaler values, logistic coefficients, district thresholds, and alert cutoffs. |
| [Pipeline report](pipeline_report.json) | Records split sizes and validation/test metrics, including first-hour hits, non-extreme alerts, and alerts during ongoing extremes. |
| [Offline simulator](assam_rainfall_simulator.html) | Replays archived examples and lets you choose between the rule and logistic model before revealing the next hour. |
| **Custom readings** in the simulator | Choose a district, enter six completed hourly totals oldest first, and score the next hour. The view shows the lagged totals, score contributions, and the local threshold. District changes the event definition here; the exported models score rainfall alone. |
| [Workflow chart](01_hourly_workflow.png) · [Worked alert](02_baksa_alert_example.png) · [Hourly results](03_hourly_model_comparison.png) · [Daily results](04_daily_model_comparison.png) | Presentation figures. The hourly chart shows the four variants available when that figure was made; the later district runs are listed above. |

We checked that lag windows exclude the target, year splits and benchmark results remain unchanged, and JavaScript scores agree with Python. The archived scenarios illustrate a hit, false alarm, missed episode start, and quiet hour. Browser renders were checked at desktop and phone widths separately; the automated layout suite did not complete its local server checks.

## 5. Where the project stands

The current version can be rebuilt, demonstrated, and compared with a simple baseline. It is useful as a research prototype and as a clear record of experiments that did and did not improve the tradeoff between first-hour hits and false alarms.

The next priority is **better evidence and a fresh test**: obtain timestamped station rainfall available at issuance, compile an independent event catalog, and freeze the evaluation protocol before examining a new season. The [project guide](PROJECT_GUIDE.md) details how to do that.
