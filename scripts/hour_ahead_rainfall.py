"""Backtest an hourly extreme-rainfall proxy from completed rainfall hours."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rainfall_baseline import ROOT, calibrate_district_thresholds, evaluate, load_panel
from tune_rainfall_cutoff import select_cutoff

WINDOWS = (1, 3, 6)
ONE_HOUR = timedelta(hours=1)
ALERT_FRACTIONS = (0.01, 0.001)


def load_hourly_series(path):
    series = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            stamp = datetime.fromisoformat(row["timestamp_ist"])
            amount = float(row["precipitation_mm"])
            if (stamp.tzinfo is not None or stamp.minute or stamp.second
                    or stamp.microsecond or not np.isfinite(amount) or amount < 0):
                raise ValueError(f"Invalid hourly observation: {row}")
            series[row["district"], stamp.year].append((stamp, amount))
    return series


def lagged_features(rainfall):
    """At target index t, all windows stop before index t."""
    target_indices = np.arange(max(WINDOWS), len(rainfall))
    prefix = np.r_[0.0, np.cumsum(rainfall)]
    totals = np.column_stack([
        rainfall[target_indices - 1] if window == 1
        else prefix[target_indices] - prefix[target_indices - window]
        for window in WINDOWS
    ])
    return np.maximum(totals, 0)


def calendar_features(target_times):
    hours = np.asarray([stamp.hour for stamp in target_times])
    months = np.asarray([stamp.month - 1 for stamp in target_times])
    hour_phase = hours * (2 * np.pi / 24)
    month_phase = months * (2 * np.pi / 12)
    return np.column_stack((
        np.sin(hour_phase), np.cos(hour_phase), np.sin(month_phase), np.cos(month_phase)
    ))


def build_hourly_splits(series, thresholds, *, include_calendar=False, district_codes=None):
    splits = {"train": [], "validation": [], "test": []}
    for (district, year), observations in sorted(series.items()):
        if not 2018 <= year <= 2025:
            continue
        times, rainfall = zip(*sorted(observations))
        if len(times) <= max(WINDOWS) or any(
            current - previous != ONE_HOUR for previous, current in zip(times, times[1:])
        ):
            raise ValueError(f"Expected one complete, contiguous hourly series for {district}, {year}")
        rainfall = np.asarray(rainfall)
        features = lagged_features(rainfall)
        if include_calendar:
            features = np.column_stack((features, calendar_features(times[max(WINDOWS):])))
        if district_codes is not None:
            features = np.column_stack((features, np.full(len(features), district_codes[district])))
        labels = (rainfall[max(WINDOWS):] >= thresholds[district]).astype(int)
        split = "train" if year <= 2022 else "validation" if year == 2023 else "test"
        splits[split].append((features, labels, len(times)))
    return splits


def evaluate_hourly(groups, labels, scores, cutoff):
    result = evaluate(labels, scores, cutoff)
    detected_episodes = 0
    detected_at_onset = 0
    total_episodes = 0
    offset = 0
    for _, group_labels, _ in groups:
        alerts = scores[offset:offset + len(group_labels)] >= cutoff
        offset += len(group_labels)
        transitions = np.diff(np.r_[0, group_labels, 0])
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1)
        total_episodes += len(starts)
        detected_episodes += sum(bool(alerts[start:end].any()) for start, end in zip(starts, ends))
        detected_at_onset += int(alerts[starts].sum())
    result["extreme_episodes"] = total_episodes
    result["episodes_hit"] = detected_episodes
    result["episodes_missed"] = total_episodes - detected_episodes
    result["episodes_hit_on_first_hour"] = detected_at_onset
    return result


def episode_onset_labels(groups):
    return np.concatenate([
        (group_labels == 1) & (np.r_[0, group_labels[:-1]] == 0)
        for _, group_labels, _ in groups
    ])


def select_onset_cutoff(groups, labels, scores, budget):
    return select_cutoff(scores, labels, budget, hit_labels=episode_onset_labels(groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "processed")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--false-alarm-budget", type=int,
                        help="Maximum validation false-alarm hours when tuning for episode onsets.")
    args = parser.parse_args()
    if args.false_alarm_budget is not None and args.false_alarm_budget < 0:
        parser.error("--false-alarm-budget must be nonnegative")

    peaks = load_panel(args.data_dir / "assam_training_dataset_2018_2025.csv", "max_hourly_mm")
    thresholds = calibrate_district_thresholds(peaks)
    hourly = load_hourly_series(args.data_dir / "assam_hourly_precipitation_2018_2025.csv.gz")
    splits = build_hourly_splits(hourly, thresholds)
    features, labels = {}, {}
    report = {
        "windows_hours": WINDOWS,
        "target": "Hourly rainfall at or above district p99.5 of 2018–2022 daily hourly maxima.",
        "district_thresholds_mm": thresholds,
        "episode": "Consecutive positive target hours within a district; a hit needs an alert during that episode.",
        "split_years": {"train": [2018, 2019, 2020, 2021, 2022], "validation": [2023], "test": [2024, 2025]},
        "splits": {},
        "operating_points": {},
    }
    for name, groups in splits.items():
        features[name] = np.vstack([x for x, _, _ in groups])
        labels[name] = np.concatenate([y for _, y, _ in groups])
        report["splits"][name] = {
            "rows": len(labels[name]),
            "positive_hours": int(labels[name].sum()),
            "hours_without_six_hour_history": sum(n for _, _, n in groups) - len(labels[name]),
        }

    model = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    )
    model.fit(np.log1p(features["train"]), labels["train"])

    scores = {
        "logistic_1_3_6h": {
            split: model.decision_function(np.log1p(features[split]))
            for split in ("validation", "test")
        },
        "previous_hour_rainfall": {
            split: features[split][:, 0] for split in ("validation", "test")
        },
    }
    for fraction in ALERT_FRACTIONS:
        point = {}
        for name, model_scores in scores.items():
            cutoff = float(np.quantile(model_scores["validation"], 1 - fraction, method="higher"))
            point[name] = {
                "cutoff": cutoff,
                **{
                    split: evaluate_hourly(splits[split], labels[split], values, cutoff)
                    for split, values in model_scores.items()
                },
            }
        report["operating_points"][str(fraction)] = point

    if args.false_alarm_budget is not None:
        comparison = {}
        for name, model_scores in scores.items():
            cutoff = select_onset_cutoff(
                splits["validation"], labels["validation"], model_scores["validation"],
                args.false_alarm_budget,
            )
            comparison[name] = {
                "cutoff": cutoff,
                **{
                    split: evaluate_hourly(splits[split], labels[split], values, cutoff)
                    for split, values in model_scores.items()
                },
            }
        report["onset_tuning"] = {
            "validation_false_alarm_budget": args.false_alarm_budget,
            "objective": "Maximize first-hour episode hits, breaking ties by fewer false-alarm hours.",
            "models": comparison,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.get("onset_tuning", report["operating_points"]), indent=2))


if __name__ == "__main__":
    main()
