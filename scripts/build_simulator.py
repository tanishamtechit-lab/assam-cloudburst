"""Clean hourly data, train and evaluate onset models, and build an offline replay."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hour_ahead_rainfall import (
    WINDOWS, build_hourly_splits, episode_onset_labels, lagged_features, load_hourly_series,
)
from rainfall_baseline import ROOT, calibrate_district_thresholds, load_panel
from train_hourly_onset import onset_metrics
from tune_rainfall_cutoff import select_cutoff

TEMPLATE = ROOT / "simulator" / "template.html"
BUDGET = 144


def make_replays(hourly, thresholds, logistic, cutoffs):
    """Pick one example of each possible outcome for the reference rule."""
    cases = {}
    for (district, year), observations in sorted(hourly.items()):
        if year not in (2024, 2025):
            continue
        stamps, rain = zip(*sorted(observations))
        rain = np.asarray(rain)
        lagged = lagged_features(rain)
        scores = logistic.decision_function(np.log1p(lagged))
        extreme = rain >= thresholds[district]
        # Give each focus hour twelve preceding chart hours and twelve subsequent hours.
        for index in range(12, len(rain) - 12):
            previous_extreme, target_extreme = extreme[index - 1:index + 1]
            if previous_extreme:
                continue
            alert = rain[index - 1] >= cutoffs["rule"]
            key = ("hit" if target_extreme else "false_alarm") if alert else (
                "miss" if target_extreme else "quiet"
            )
            if key in cases:
                continue
            lo, hi = index - 12, index + 13
            cases[key] = {
                "id": key, "district": district, "focus": 12, "threshold": thresholds[district],
                "times": [stamp.isoformat(timespec="minutes") for stamp in stamps[lo:hi]],
                "rain": rain[lo:hi].tolist(),
                "referenceLogits": scores[lo + 6 - max(WINDOWS):hi - max(WINDOWS)].tolist(),
            }
        if len(cases) == 4:
            break
    if len(cases) != 4:
        raise ValueError("The archive did not provide all four replay outcomes.")
    return [cases[key] for key in ("hit", "false_alarm", "miss", "quiet")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    peaks = load_panel(args.data_dir / "assam_training_dataset_2018_2025.csv", "max_hourly_mm")
    thresholds = calibrate_district_thresholds(peaks)
    hourly = load_hourly_series(args.data_dir / "assam_hourly_precipitation_2018_2025.csv.gz")
    splits = build_hourly_splits(hourly, thresholds)
    features, extreme_labels, onset_labels = {}, {}, {}
    report = {"budget": BUDGET, "windows": WINDOWS, "splits": {}, "models": {}}
    for name, groups in splits.items():
        features[name] = np.vstack([x for x, _, _ in groups])
        extreme_labels[name] = np.concatenate([y for _, y, _ in groups])
        onset_labels[name] = episode_onset_labels(groups)
        report["splits"][name] = {
            "rows": len(onset_labels[name]),
            "episode_starts": int(onset_labels[name].sum()),
            "extreme_hours": int(extreme_labels[name].sum()),
            "excluded_warmup_hours": sum(n for _, _, n in groups) - len(onset_labels[name]),
        }

    logistic = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    )
    logistic.fit(np.log1p(features["train"]), onset_labels["train"])
    predictions = {
        "rule": {split: features[split][:, 0] for split in ("validation", "test")},
        "logistic": {split: logistic.decision_function(np.log1p(features[split]))
                     for split in ("validation", "test")},
    }
    cutoffs = {}
    for key, scores in predictions.items():
        cutoff = select_cutoff(scores["validation"], extreme_labels["validation"], BUDGET,
                               hit_labels=onset_labels["validation"])
        cutoffs[key] = cutoff
        report["models"][key] = {
            "cutoff": cutoff,
            **{split: onset_metrics(splits[split], extreme_labels[split], onset_labels[split],
                                    values, cutoff) for split, values in scores.items()},
        }

    scaler = logistic.named_steps["standardscaler"]
    weights = logistic.named_steps["logisticregression"]
    artifact = {
        "schema_version": 1,
        "window_hours": WINDOWS,
        "district_extreme_threshold_mm": thresholds,
        "year_splits": {"train": [2018, 2019, 2020, 2021, 2022], "validation": [2023],
                        "test": [2024, 2025]},
        "cutoffs": cutoffs,
        "logistic": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                     "weights": weights.coef_[0].tolist(), "intercept": float(weights.intercept_[0])},
    }
    cases = make_replays(hourly, thresholds, logistic, cutoffs)
    payload = json.dumps({"model": artifact, "report": report, "cases": cases}, separators=(",", ":"))
    # Keep embedded JSON inert even if a district name contains markup.
    html = TEMPLATE.read_text(encoding="utf-8").replace("__REPLAY_DATA__", payload.replace("<", "\\u003c"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in {
        "onset_model.json": json.dumps(artifact, indent=2) + "\n",
        "pipeline_report.json": json.dumps(report, indent=2) + "\n",
        "assam_rainfall_simulator.html": html,
    }.items():
        (args.output_dir / name).write_text(content, encoding="utf-8")
    for key, model in report["models"].items():
        test = model["test"]
        print(f"{key}: {test['episodes_hit_on_first_hour']} of {test['extreme_episodes']} "
              f"first hours caught, {test['false_alarms']} false-alarm hours")


if __name__ == "__main__":
    main()
