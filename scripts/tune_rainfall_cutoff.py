"""Select a rainfall-only alert cutoff on 2023 under a false-alarm budget."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rainfall_baseline import ROOT, build_splits, evaluate


def select_cutoff(scores, labels, false_alarm_budget, *, hit_labels=None):
    """Maximize hits, then minimize false alarms, treating tied scores together."""
    order = np.argsort(-scores)
    ordered_scores = scores[order]
    positives = np.cumsum(labels[order])
    hits = positives if hit_labels is None else np.cumsum(hit_labels[order])
    false_alarms = np.arange(1, len(scores) + 1) - positives
    group_ends = np.r_[ordered_scores[:-1] != ordered_scores[1:], True]
    eligible = np.flatnonzero(group_ends & (false_alarms <= false_alarm_budget))
    if not len(eligible):
        return float(np.nextafter(ordered_scores[0], np.inf))
    best = max(eligible, key=lambda i: (hits[i], -false_alarms[i], ordered_scores[i]))
    return float(ordered_scores[best])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "processed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    splits, _ = build_splits(args.data_dir)
    x, y, years = {}, {}, {}
    for split, rows in splits.items():
        features, labels, target_years = zip(*rows)
        x[split] = np.log1p(features)
        y[split] = np.asarray(labels)
        years[split] = np.asarray(target_years)

    model = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    )
    model.fit(x["train"], y["train"])
    validation_scores = model.decision_function(x["validation"])
    original = float(np.quantile(validation_scores, 0.99, method="higher"))
    original_validation = evaluate(y["validation"], validation_scores, original)
    # Allow up to 10% more false alarms than the original cutoff in 2023.
    budget = original_validation["false_alarms"] * 11 // 10
    tuned = select_cutoff(validation_scores, y["validation"], budget)

    test_scores = model.decision_function(x["test"])
    report = {
        "selection_year": 2023,
        "test_years": [2024, 2025],
        "validation_false_alarm_budget": budget,
        "rule": "Maximize 2023 hits within 110% of baseline false alarms, rounded down. Break ties by fewer false alarms.",
        "cutoffs": {},
    }
    for name, cutoff in (("original", original), ("tuned", tuned)):
        report["cutoffs"][name] = {
            "decision_score": cutoff,
            "validation": evaluate(y["validation"], validation_scores, cutoff),
            "test": evaluate(y["test"], test_scores, cutoff),
            "test_by_year": {
                year: evaluate(y["test"][mask], test_scores[mask], cutoff)
                for year in (2024, 2025)
                for mask in (years["test"] == year,)
            },
        }
    rendered = json.dumps(report, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
