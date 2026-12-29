"""Compare rainfall-only and rainfall-plus-atmosphere logistic regression."""
import argparse
import csv
import gzip
import json
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fetch_historical_atmosphere import VARIABLES
from rainfall_baseline import ROOT, WINDOWS, build_splits, evaluate


def load_atmosphere(path):
    panel = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = row["district"], date.fromisoformat(row["date"])
            if key in panel:
                raise ValueError(f"Duplicate atmospheric district-date: {key}")
            values = tuple(float(row[column]) for column in VARIABLES[:-1])
            if not all(np.isfinite(values)):
                raise ValueError(f"Invalid atmospheric value: {key}")
            panel[key] = values
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "processed")
    parser.add_argument("--atmosphere", type=Path, required=True)
    parser.add_argument("--lag-days", type=int, default=1, help="Newest input age in calendar days.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    atmosphere = load_atmosphere(args.atmosphere)
    splits, thresholds = build_splits(args.data_dir, atmosphere, lag_days=args.lag_days)
    rainfall, combined, labels = {}, {}, {}
    report = {
        "atmospheric_rows": len(atmosphere),
        "atmospheric_features": list(VARIABLES[:-1]),
        "latest_input_lag_days": args.lag_days,
        "rainfall_lag_windows": list(WINDOWS),
        "district_thresholds_mm": thresholds,
        "splits": {},
        "models": {},
    }
    for name, rows in splits.items():
        features, targets, years = zip(*rows)
        matrix = np.asarray(features)
        rainfall[name] = np.log1p(matrix[:, :len(WINDOWS)])
        combined[name] = np.column_stack((rainfall[name], matrix[:, len(WINDOWS):]))
        labels[name] = np.asarray(targets)
        report["splits"][name] = {
            "years": sorted(set(years)), "rows": len(rows), "positives": sum(targets)
        }

    for name, features in (("rainfall_only", rainfall), ("rainfall_and_atmosphere", combined)):
        model = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        )
        model.fit(features["train"], labels["train"])
        validation_scores = model.decision_function(features["validation"])
        cutoff = float(np.quantile(validation_scores, 0.99, method="higher"))
        report["models"][name] = {
            "alert_cutoff": cutoff,
            "validation": evaluate(labels["validation"], validation_scores, cutoff),
            "test": evaluate(labels["test"], model.decision_function(features["test"]), cutoff),
        }

    rendered = json.dumps(report, indent=2)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps(report["models"], indent=2))


if __name__ == "__main__":
    main()
