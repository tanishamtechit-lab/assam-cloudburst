"""Compare near-miss weighting using earlier seasons for model selection."""
import argparse
import json
from datetime import timedelta
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from hour_ahead_rainfall import lagged_features, load_hourly_series
from precision_onset import BUDGET, choose_cutoff, features, performance
from rainfall_baseline import ROOT, calibrate_district_thresholds, load_panel

STRATEGIES = (
    ("reference_training", "rainfall_windows", 1),
    ("near_miss_weighting", "rainfall_windows", 8),
    ("near_miss_weighting_with_proximity", "rainfall_and_district_proximity", 8),
)


def prepare(series, limits, years):
    totals, thresholds, labels = [], [], []
    for (district, year), items in sorted(series.items()):
        if year not in years:
            continue
        limit = limits[district]
        times, readings = zip(*sorted(items))
        if len(times) <= 6 or any(b-a != timedelta(hours=1) for a, b in zip(times, times[1:])):
            raise ValueError(f"Expected a complete hourly series for {district}, {year}")
        rain = np.asarray(readings)
        totals.append(lagged_features(rain))
        thresholds.append(np.full(len(rain)-6, limit))
        labels.append((rain[6:] >= limit) & (rain[5:-1] < limit))
    x, limits, starts = np.vstack(totals), np.concatenate(thresholds), np.concatenate(labels)
    return x, limits, starts, x[:, 0] < limits


def learn(training, strategy):
    totals, limits, starts, eligible = training
    _, variant, near_miss_weight = strategy
    totals, limits, starts = totals[eligible], limits[eligible], starts[eligible]
    values = features(totals, limits, variant)
    scaler = StandardScaler().fit(values)
    model = SGDClassifier(loss="log_loss", alpha=0.0001, learning_rate="constant",
                          eta0=0.001, max_iter=100, tol=1e-5, random_state=42)
    positive_weight = float(np.sqrt(np.count_nonzero(~starts) / starts.sum()))
    # Training only: concentrate some penalty on wet hours where an alert is plausible.
    near_miss = (~starts) & ((totals[:, 0] >= .45*limits) | (totals[:, 1] >= 1.1*limits))
    weights = np.where(starts, positive_weight, np.where(near_miss, near_miss_weight, 1))
    model.fit(scaler.transform(values), starts, sample_weight=weights)
    return model, scaler


def assess(fitted, dataset, variant, cutoff=None, *, tune=False):
    model, scaler = fitted
    totals, limits, starts, eligible = dataset
    values = features(totals, limits, variant)
    scores = model.decision_function(scaler.transform(values))
    if tune:
        cutoff = choose_cutoff(scores, starts, eligible, BUDGET)
    return cutoff, performance(scores, starts, eligible, cutoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "processed")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/precision_v2_report.json")
    args = parser.parse_args()
    daily = load_panel(args.data_dir / "assam_training_dataset_2018_2025.csv", "max_hourly_mm")
    hourly = load_hourly_series(args.data_dir / "assam_hourly_precipitation_2018_2025.csv.gz")
    trials = defaultdict(list)
    for year in (2021, 2022):
        limits = calibrate_district_thresholds({key: value for key, value in daily.items() if key[1].year < year})
        training = prepare(hourly, limits, set(range(2018, year)))
        development = prepare(hourly, limits, {year})
        for strategy in STRATEGIES:
            _, result = assess(learn(training, strategy), development, strategy[1], tune=True)
            trials[strategy[0]].append({"year": year, **result})

    def rank(strategy):
        folds = trials[strategy[0]]
        return (sum(f["first_hours_caught"] for f in folds),
                -sum(f["false_positives"] for f in folds),
                sum(f["eligible_average_precision"] for f in folds))

    winner = max(STRATEGIES, key=rank)
    limits = calibrate_district_thresholds(daily)
    training = prepare(hourly, limits, set(range(2018, 2023)))
    validation = prepare(hourly, limits, {2023})
    test = prepare(hourly, limits, {2024, 2025})
    fitted = learn(training, winner)
    cutoff, validation_result = assess(fitted, validation, winner[1], tune=True)
    _, test_result = assess(fitted, test, winner[1], cutoff)
    prior = joblib.load(ROOT / "outputs/precision_onset_model.joblib")
    prior_fit = prior["classifier"], prior["scaler"]
    _, original_val = assess(prior_fit, validation, prior["variant"], prior["cutoff"])
    _, original_test = assess(prior_fit, test, prior["variant"], prior["cutoff"])
    report = {
        "budget_in_each_validation_period": BUDGET,
        "selection": "Choose training strategy on rolling 2021 and 2022 development years. Fit final model on 2018–2022, then calibrate cutoff on 2023.",
        "development_trials": trials,
        "selected_strategy": winner[0],
        "selected": {"cutoff": cutoff, "validation_2023": validation_result, "historical_test_2024_2025": test_result},
        "current": {"cutoff": prior["cutoff"], "validation_2023": original_val, "historical_test_2024_2025": original_test},
        "note": "The historical test has already been inspected in earlier work; a fresh test is still required.",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
