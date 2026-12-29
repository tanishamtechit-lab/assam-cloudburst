"""Backtest next-day extremes using earlier daily rainfall in Assam."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = (1, 3, 7, 30)


def load_panel(path, column):
    panel = {}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = row["district"], date.fromisoformat(row["date"])
            if key in panel:
                raise ValueError(f"Duplicate district-date in {path.name}: {key}")
            value = float(row[column])
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid rainfall in {path.name}: {key}")
            panel[key] = value
    return panel


def calibrate_district_thresholds(peaks):
    train_peaks = defaultdict(list)
    for (district, day), peak in peaks.items():
        if 2018 <= day.year <= 2022:
            train_peaks[district].append(peak)
    # Match the repository's nearest-rank percentile, using training years only.
    return {
        district: float(np.quantile(values, 0.995, method="inverted_cdf"))
        for district, values in train_peaks.items()
    }


def build_splits(data_dir, atmosphere=None, *, lag_days=1, hourly_history=None):
    if lag_days < 1:
        raise ValueError("Features must precede the target day")
    peaks = load_panel(
        data_dir / "assam_training_dataset_2018_2025.csv", "max_hourly_mm"
    )
    totals = load_panel(data_dir / "assam_daily_rainfall_2018_2025.csv", "daily_sum_mm")
    thresholds = calibrate_district_thresholds(peaks)

    splits = {"train": [], "validation": [], "test": []}
    for (district, day), peak in sorted(peaks.items()):
        if not 2018 <= day.year <= 2025:
            continue
        prior_days = [
            day - timedelta(days=i) for i in range(lag_days, lag_days + max(WINDOWS))
        ]
        try:
            prior_totals = [totals[district, prior] for prior in prior_days]
        except KeyError as error:
            raise ValueError(f"Missing lagged daily rainfall for {district}, {day}") from error
        features = [sum(prior_totals[:length]) for length in WINDOWS]
        if hourly_history is not None:
            features.extend(hourly_history.get((district, prior_days[0]), (np.nan, np.nan)))
        if atmosphere is not None:
            prior_key = district, prior_days[0]
            try:
                features.extend(atmosphere[prior_key])
            except KeyError as error:
                raise ValueError(f"Missing atmosphere for {prior_key}, target {day}") from error
        split = "train" if day.year <= 2022 else "validation" if day.year == 2023 else "test"
        splits[split].append((features, int(peak >= thresholds[district]), day.year))
    return splits, thresholds


def evaluate(labels, scores, cutoff):
    alerts = scores >= cutoff
    hits = int(np.sum(alerts & (labels == 1)))
    positives = int(labels.sum())
    alert_count = int(alerts.sum())
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "alerts": alert_count,
        "hits": hits,
        "false_alarms": alert_count - hits,
        "missed": positives - hits,
        "precision": hits / alert_count if alert_count else None,
        "recall": hits / positives,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "processed")
    parser.add_argument("--output", type=Path, help="Optional path for JSON results.")
    args = parser.parse_args()
    splits, thresholds = build_splits(args.data_dir)
    features, labels = {}, {}
    report = {"district_thresholds_mm": thresholds, "splits": {}, "models": {}}
    for name, rows in splits.items():
        x, y, years = zip(*rows)
        features[name] = np.asarray(x)
        labels[name] = np.asarray(y)
        report["splits"][name] = {
            "years": dict(sorted(Counter(years).items())),
            "rows": len(rows),
            "positives": int(labels[name].sum()),
            "prevalence": float(labels[name].mean()),
        }

    model = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    )
    model.fit(np.log1p(features["train"]), labels["train"])
    for name, score in (
        ("previous_day_rainfall", lambda x: x[:, 0]),
        ("logistic_regression", lambda x: model.decision_function(np.log1p(x))),
    ):
        validation_scores = score(features["validation"])
        # Choose a cutoff from 2023 scores for roughly 1% alerts. Ties can
        # cause small deviations. Reuse the same cutoff on both test years.
        cutoff = float(np.quantile(validation_scores, 0.99, method="higher"))
        report["models"][name] = {
            "alert_cutoff": cutoff,
            "validation": evaluate(labels["validation"], validation_scores, cutoff),
            "test": evaluate(labels["test"], score(features["test"]), cutoff),
        }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
