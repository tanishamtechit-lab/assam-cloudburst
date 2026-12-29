"""Train a next-hour episode-onset model and compare with prior-hour rainfall."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hour_ahead_rainfall import (
    WINDOWS, build_hourly_splits, episode_onset_labels, evaluate_hourly, load_hourly_series,
)
from rainfall_baseline import ROOT, calibrate_district_thresholds, load_panel
from tune_rainfall_cutoff import select_cutoff


def onset_metrics(groups, labels, onsets, scores, cutoff):
    metrics = evaluate_hourly(groups, labels, scores, cutoff)
    alerts = scores >= cutoff
    onset_hits = metrics["episodes_hit_on_first_hour"]
    metrics.update(
        ongoing_extreme_alert_hours=int(np.count_nonzero(alerts & (labels == 1) & ~onsets)),
        alerts_outside_first_hour=int(np.count_nonzero(alerts & ~onsets)),
        onset_average_precision=float(average_precision_score(onsets, scores)),
        onset_precision=onset_hits / metrics["alerts"] if metrics["alerts"] else None,
        onset_recall=onset_hits / int(onsets.sum()),
    )
    return metrics


def fit_onset_xgboost(features, onsets, validation_extremes, budget):
    from xgboost import XGBClassifier

    train_onsets = onsets["train"]
    positives = int(train_onsets.sum())
    validation_onsets = onsets["validation"]
    candidates = []
    for depth in (2, 3, 4):
        for trees in (100, 250):
            model = XGBClassifier(
                max_depth=depth, n_estimators=trees, learning_rate=0.05,
                min_child_weight=10, reg_lambda=5,
                scale_pos_weight=(len(train_onsets) - positives) / positives,
                tree_method="hist", n_jobs=2, random_state=42, eval_metric="logloss",
            )
            model.fit(features["train"], train_onsets)
            scores = model.predict_proba(features["validation"])[:, 1]
            cutoff = select_cutoff(scores, validation_extremes, budget, hit_labels=validation_onsets)
            alerts = scores >= cutoff
            trial = {
                "max_depth": depth,
                "n_estimators": trees,
                "cutoff": cutoff,
                "first_hour_hits": int(np.count_nonzero(alerts & validation_onsets)),
                "false_alarms": int(np.count_nonzero(alerts & (validation_extremes == 0))),
                "onset_average_precision": float(average_precision_score(validation_onsets, scores)),
            }
            rank = (trial["first_hour_hits"], -trial["false_alarms"], trial["onset_average_precision"])
            candidates.append((rank, trial, model, scores))
    _, winner, model, validation_scores = max(candidates, key=lambda item: item[0])
    return model, validation_scores, winner, [trial for _, trial, _, _ in candidates]


def score_onset_logistic(rainfall_features, train_onsets, *, calendar=None, district=None):
    transformed = {split: np.log1p(values) for split, values in rainfall_features.items()}
    if calendar is not None:
        transformed = {
            split: np.column_stack((values, calendar[split])) for split, values in transformed.items()
        }
    preprocessor = StandardScaler()
    if district is not None:
        numeric_count = transformed["train"].shape[1]
        transformed = {
            split: np.column_stack((values, district[split])) for split, values in transformed.items()
        }
        preprocessor = ColumnTransformer([
            ("numeric", StandardScaler(), list(range(numeric_count))),
            ("district", OneHotEncoder(handle_unknown="ignore"), [numeric_count]),
        ])
    model = make_pipeline(preprocessor, LogisticRegression(class_weight="balanced", max_iter=1000))
    model.fit(transformed["train"], train_onsets)
    return {split: model.decision_function(transformed[split]) for split in ("validation", "test")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "processed")
    parser.add_argument("--false-alarm-budget", type=int, default=144)
    parser.add_argument("--xgboost", action="store_true", help="Also compare XGBoost trained on onset labels.")
    parser.add_argument("--calendar", action="store_true",
                        help="Also compare logistic regression with target-hour and month features.")
    parser.add_argument("--district", action="store_true",
                        help="Also compare logistic regression with categorical district identity.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.false_alarm_budget < 0:
        parser.error("--false-alarm-budget must be nonnegative")

    peaks = load_panel(args.data_dir / "assam_training_dataset_2018_2025.csv", "max_hourly_mm")
    thresholds = calibrate_district_thresholds(peaks)
    hourly = load_hourly_series(args.data_dir / "assam_hourly_precipitation_2018_2025.csv.gz")
    # Confirm that trimming incomplete feature windows does not turn an ongoing
    # episode into a first-hour target in the scored period.
    for (district, year), observations in hourly.items():
        if 2018 <= year <= 2025:
            prior, first = sorted(observations)[max(WINDOWS) - 1:max(WINDOWS) + 1]
            if min(prior[1], first[1]) >= thresholds[district]:
                raise ValueError(f"An episode crosses the scoring boundary: {district}, {year}")
    district_codes = {name: i for i, name in enumerate(sorted(thresholds))} if args.district else None
    splits = build_hourly_splits(
        hourly, thresholds, include_calendar=args.calendar, district_codes=district_codes
    )
    features, calendar, district, labels, onsets = {}, {}, {}, {}, {}
    report = {
        "target": "First hour of consecutive district hours meeting the existing extreme-rainfall threshold.",
        "windows_hours": WINDOWS,
        "validation_false_alarm_budget": args.false_alarm_budget,
        "budget_counts": "Alerts in below-threshold hours. Alerts during ongoing extremes are reported separately.",
        "cutoff_objective": "Maximize first-hour hits in 2023, then minimize false alarms.",
        "split_years": {"train": [2018, 2019, 2020, 2021, 2022], "validation": [2023],
                        "test": [2024, 2025]},
        "splits": {},
        "models": {},
    }
    for name, groups in splits.items():
        matrix = np.vstack([x for x, _, _ in groups])
        features[name] = matrix[:, :len(WINDOWS)]
        if args.district:
            district[name] = matrix[:, -1]
        if args.calendar:
            calendar[name] = matrix[:, len(WINDOWS): -1 if args.district else None]
        labels[name] = np.concatenate([y for _, y, _ in groups])
        onsets[name] = episode_onset_labels(groups)
        report["splits"][name] = {
            "rows": len(labels[name]),
            "extreme_hours": int(labels[name].sum()),
            "episode_starts": int(onsets[name].sum()),
        }

    scores = {
        "onset_logistic_1_3_6h": score_onset_logistic(features, onsets["train"]),
        "previous_hour_rainfall": {
            split: features[split][:, 0] for split in ("validation", "test")
        },
    }
    if args.calendar:
        scores["onset_logistic_rainfall_and_calendar"] = score_onset_logistic(
            features, onsets["train"], calendar=calendar
        )
        report["calendar_features"] = "Sine and cosine of the target hour (IST) and calendar month."

    if args.district:
        scores["onset_logistic_rainfall_and_district"] = score_onset_logistic(
            features, onsets["train"], district=district
        )
        report["district_features"] = {
            "encoding": "One indicator per district learned from the training rows.",
            "training_districts": len(np.unique(district["train"])),
        }
        if args.calendar:
            scores["onset_logistic_rainfall_calendar_and_district"] = score_onset_logistic(
                features, onsets["train"], calendar=calendar, district=district
            )

    fixed_cutoffs = {}
    if args.xgboost:
        boosted, validation_scores, winner, trials = fit_onset_xgboost(
            features, onsets, labels["validation"], args.false_alarm_budget
        )
        scores["onset_xgboost_1_3_6h"] = {
            "validation": validation_scores,
            "test": boosted.predict_proba(features["test"])[:, 1],
        }
        fixed_cutoffs["onset_xgboost_1_3_6h"] = winner["cutoff"]
        report["xgboost_selection"] = {
            "rule": "Rank using 2023 first-hour hits, then fewer false alarms, then onset average precision.",
            "selected_trial": winner,
            "validation_trials": trials,
        }

    for name, model_scores in scores.items():
        cutoff = fixed_cutoffs.get(name)
        if cutoff is None:
            cutoff = select_cutoff(
                model_scores["validation"], labels["validation"], args.false_alarm_budget,
                hit_labels=onsets["validation"],
            )
        report["models"][name] = {
            "cutoff": cutoff,
            **{
                split: onset_metrics(splits[split], labels[split], onsets[split], values, cutoff)
                for split, values in model_scores.items()
            },
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
