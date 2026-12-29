"""Compare tree boosting and logistic regression on the same Assam backtest."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from compare_atmosphere import load_atmosphere
from rainfall_baseline import ROOT, WINDOWS, build_splits, evaluate

ALERT_FRACTION = 0.01


def fit_boosted(train_x, train_y, validation_x, validation_y):
    positives = int(train_y.sum())
    candidates = []
    for depth in (2, 3, 4):
        for trees in (100, 250):
            model = XGBClassifier(
                max_depth=depth,
                n_estimators=trees,
                learning_rate=0.05,
                min_child_weight=10,
                reg_lambda=5,
                scale_pos_weight=(len(train_y) - positives) / positives,
                tree_method="hist",
                n_jobs=2,
                random_state=42,
                eval_metric="logloss",
            )
            model.fit(train_x, train_y)
            scores = model.predict_proba(validation_x)[:, 1]
            average_precision = float(average_precision_score(validation_y, scores))
            candidates.append((average_precision, depth, trees, model))
    best = max(candidates, key=lambda item: item[0])
    trials = [
        {"max_depth": depth, "n_estimators": trees, "validation_ap": ap}
        for ap, depth, trees, _ in candidates
    ]
    return best[3], {"max_depth": best[1], "n_estimators": best[2]}, trials


def compare(data_dir, atmosphere, lag_days):
    splits, _ = build_splits(data_dir, atmosphere, lag_days=lag_days)
    matrices, labels = {}, {}
    report = {"latest_input_lag_days": lag_days, "splits": {}, "models": {}}
    for name, rows in splits.items():
        values, targets, years = zip(*rows)
        matrices[name] = np.asarray(values)
        labels[name] = np.asarray(targets)
        report["splits"][name] = {
            "years": sorted(set(years)), "rows": len(rows), "positives": sum(targets)
        }

    for feature_set, columns in (
        ("rainfall_only", slice(0, len(WINDOWS))),
        ("rainfall_and_atmosphere", slice(None)),
    ):
        features = {name: values[:, columns] for name, values in matrices.items()}
        logistic_features = {name: values.copy() for name, values in features.items()}
        for values in logistic_features.values():
            values[:, :len(WINDOWS)] = np.log1p(values[:, :len(WINDOWS)])
        logistic = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        )
        logistic.fit(logistic_features["train"], labels["train"])
        boosted, params, trials = fit_boosted(
            features["train"], labels["train"], features["validation"], labels["validation"]
        )
        for method, validation_scores, score_test, details in (
            ("logistic", logistic.decision_function(logistic_features["validation"]),
             lambda: logistic.decision_function(logistic_features["test"]), {}),
            ("xgboost", boosted.predict_proba(features["validation"])[:, 1],
             lambda: boosted.predict_proba(features["test"])[:, 1],
             {"chosen_parameters": params, "trials": trials}),
        ):
            cutoff = float(np.quantile(validation_scores, 1 - ALERT_FRACTION, method="higher"))
            report["models"][f"{method}_{feature_set}"] = {
                **details,
                "alert_cutoff": cutoff,
                "validation": evaluate(labels["validation"], validation_scores, cutoff),
                "test": evaluate(labels["test"], score_test(), cutoff),
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "processed")
    parser.add_argument("--atmosphere", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.atmosphere or args.data_dir / "assam_atmospheric_daily_2018_2025.csv.gz"
    atmosphere = load_atmosphere(path)
    results = {str(lag): compare(args.data_dir, atmosphere, lag) for lag in (1, 7)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for lag, result in results.items():
        print(f"Lag {lag} days")
        for name, details in result["models"].items():
            test = details["test"]
            print(f"  {name}: AP {test['average_precision']:.4f}, "
                  f"{test['hits']} hits, {test['false_alarms']} false alarms")


if __name__ == "__main__":
    main()
