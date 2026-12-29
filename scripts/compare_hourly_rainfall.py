"""Backtest a logistic model with the prior day's hourly rainfall peaks."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime
from math import isfinite
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rainfall_baseline import ROOT, WINDOWS, build_splits, evaluate
from tune_rainfall_cutoff import select_cutoff


def load_hourly_peaks(path):
    by_day = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            stamp = datetime.fromisoformat(row["timestamp_ist"])
            amount = float(row["precipitation_mm"])
            key = row["district"], stamp.date()
            hours = by_day[key]
            if (stamp.tzinfo is not None or stamp.minute or stamp.second or stamp.microsecond
                    or stamp.hour in hours or not isfinite(amount) or amount < 0):
                raise ValueError(f"Invalid or duplicate hourly value: {key}, {stamp}")
            hours[stamp.hour] = amount

    peaks = {}
    for key, hours in by_day.items():
        if len(hours) == 24:
            values = [hours[hour] for hour in range(24)]
            # Use only contiguous three-hour windows within this IST date.
            peaks[key] = max(values), max(sum(values[i:i + 3]) for i in range(22))
    return peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "processed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    hourly_path = args.data_dir / "assam_hourly_precipitation_2018_2025.csv.gz"
    peaks = load_hourly_peaks(hourly_path)
    splits, _ = build_splits(args.data_dir, hourly_history=peaks)
    features, labels = {}, {}
    report = {"hourly_features": ["previous_day_hourly_peak_mm", "previous_day_3h_max_mm"],
              "complete_hourly_days": len(peaks), "splits": {}, "models": {}}
    for name, rows in splits.items():
        values, targets, years = zip(*rows)
        features[name] = np.log1p(values)
        labels[name] = np.asarray(targets)
        report["splits"][name] = {
            "years": sorted(set(years)), "rows": len(rows), "positives": sum(targets),
            "missing_previous_day_hourly": int(np.isnan(features[name][:, -1]).sum()),
        }

    scores = {}
    for name, columns in (
        ("daily_totals_only", slice(0, len(WINDOWS))),
        ("daily_totals_and_hourly_peaks", slice(None)),
    ):
        model = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000)
        )
        model.fit(features["train"][:, columns], labels["train"])
        scores[name] = {
            split: model.decision_function(features[split][:, columns])
            for split in ("validation", "test")
        }
        if name == "daily_totals_and_hourly_peaks":
            # The imputer is fit after log1p. Report its fill values in mm.
            report["hourly_fill_values_mm"] = np.expm1(
                model.named_steps["simpleimputer"].statistics_[-2:]
            ).tolist()

    daily_validation = scores["daily_totals_only"]["validation"]
    original = float(np.quantile(daily_validation, 0.99, method="higher"))
    original_metrics = evaluate(labels["validation"], daily_validation, original)
    budget = original_metrics["false_alarms"] * 11 // 10
    report["validation_false_alarm_budget"] = budget
    report["models"]["daily_totals_original_cutoff"] = {
        "cutoff": original,
        "validation": original_metrics,
        "test": evaluate(labels["test"], scores["daily_totals_only"]["test"], original),
    }
    for name, split_scores in scores.items():
        cutoff = select_cutoff(split_scores["validation"], labels["validation"], budget)
        report["models"][name] = {
            "cutoff": cutoff,
            **{
                split: evaluate(labels[split], values, cutoff)
                for split, values in split_scores.items()
            },
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
