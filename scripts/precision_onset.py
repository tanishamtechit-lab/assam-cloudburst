"""Train, score, and update a conservative hourly rainfall-onset candidate."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from hour_ahead_rainfall import build_hourly_splits, episode_onset_labels, load_hourly_series
from rainfall_baseline import ROOT, calibrate_district_thresholds, load_panel

RAIN = [f"rain_h{i}_mm" for i in range(6, 0, -1)]
EVALUATED_THROUGH = datetime(2025, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
BUDGET = 2
MAX_FEEDBACK_DELTA = 0.10
MAX_FEEDBACK_POSITIVE_WEIGHT = 4.0
VARIANTS = ("rainfall_windows", "rainfall_and_district_proximity")


def features(totals, thresholds, variant):
    values = np.log1p(totals)
    if variant == "rainfall_windows":
        return values
    latest, last_three = totals[:, 0], totals[:, 1]
    prior_two_mean = (last_three - latest) / 2
    growth = latest - prior_two_mean
    return np.column_stack((
        values,
        latest / thresholds,
        np.sign(growth) * np.log1p(np.abs(growth)),
    ))


def choose_cutoff(scores, starts, eligible, budget):
    """Alert on tied scores together; abstain if every affordable cutoff misses all starts."""
    scores, starts = scores[eligible], starts[eligible]
    order = np.argsort(-scores)
    hits = np.cumsum(starts[order])
    false = np.arange(1, len(order) + 1) - hits
    candidates = np.flatnonzero(
        (false <= budget) & (hits > 0)
        & np.r_[scores[order][:-1] != scores[order][1:], True]
    ) if len(order) else []
    if not len(candidates):
        return None
    best = max(candidates, key=lambda i: (hits[i], -false[i], scores[order[i]]))
    return float(scores[order[best]])


def performance(scores, starts, eligible, cutoff):
    alerts = eligible & (scores >= cutoff) if cutoff is not None else np.zeros(len(starts), bool)
    hits = int(np.count_nonzero(alerts & starts))
    false = int(np.count_nonzero(alerts & ~starts))
    positives = int(starts.sum())
    return {
        "rows": len(starts), "eligible_hours": int(eligible.sum()),
        "episode_starts": positives, "first_hours_caught": hits, "false_positives": false,
        "missed": positives - hits, "precision": hits / (hits + false) if hits + false else None,
        "recall": hits / positives if positives else None,
        "eligible_average_precision": float(average_precision_score(starts[eligible], scores[eligible])),
    }


def train(args):
    daily_peaks = load_panel(args.data_dir / "assam_training_dataset_2018_2025.csv", "max_hourly_mm")
    thresholds = calibrate_district_thresholds(daily_peaks)
    codes = {district: i for i, district in enumerate(sorted(thresholds))}
    by_code = np.asarray([thresholds[district] for district in sorted(codes)])
    hourly = load_hourly_series(args.data_dir / "assam_hourly_precipitation_2018_2025.csv.gz")
    groups = build_hourly_splits(hourly, thresholds, district_codes=codes)
    totals, limits, starts, eligible = {}, {}, {}, {}
    for split, items in groups.items():
        matrix = np.vstack([x for x, _, _ in items])
        totals[split], limits[split] = matrix[:, :3], by_code[matrix[:, 3].astype(int)]
        starts[split] = episode_onset_labels(items)
        eligible[split] = totals[split][:, 0] < limits[split]
        if np.any(starts[split] & ~eligible[split]):
            raise ValueError(f"Episode onset crosses a scored boundary in {split}")
    use = eligible["train"]
    positives = int(starts["train"][use].sum())
    positive_weight = float(np.sqrt((int(use.sum()) - positives) / positives))

    trials = []
    for variant in VARIANTS:
        x = features(totals["train"], limits["train"], variant)[use]
        scaler = StandardScaler().fit(x)
        classifier = SGDClassifier(loss="log_loss", alpha=0.0001, learning_rate="constant",
                                   eta0=0.001, max_iter=100, tol=1e-5, random_state=42)
        classifier.fit(scaler.transform(x), starts["train"][use],
                       sample_weight=np.where(starts["train"][use], positive_weight, 1.0))
        validation_x = features(totals["validation"], limits["validation"], variant)
        scores = classifier.decision_function(scaler.transform(validation_x))
        cutoff = choose_cutoff(scores, starts["validation"], eligible["validation"], BUDGET)
        metrics = performance(scores, starts["validation"], eligible["validation"], cutoff)
        trials.append((variant, scaler, classifier, cutoff, metrics))
    winner = max(trials, key=lambda t: (t[4]["first_hours_caught"], -t[4]["false_positives"],
                                        t[4]["eligible_average_precision"]))
    variant, scaler, classifier, cutoff, validation = winner
    test_x = features(totals["test"], limits["test"], variant)
    test_scores = classifier.decision_function(scaler.transform(test_x))
    rule_scores = {split: totals[split][:, 0] / limits[split] for split in ("validation", "test")}
    rule_cutoff = choose_cutoff(rule_scores["validation"], starts["validation"],
                                eligible["validation"], BUDGET)
    model = {"classifier": classifier, "scaler": scaler, "variant": variant, "cutoff": cutoff,
             "thresholds": thresholds, "positive_weight": positive_weight, "version": 1,
             "verified_updates": 0, "status": "retrospective", "new_data_after": EVALUATED_THROUGH}
    validation_x = features(totals["validation"], limits["validation"], variant)
    validation_scores = classifier.decision_function(scaler.transform(validation_x))
    diagnostics = []
    for budget in (5, 10, 25):
        alternative = choose_cutoff(validation_scores, starts["validation"], eligible["validation"], budget)
        diagnostics.append({
            "validation_budget": budget, "cutoff": alternative,
            "validation": performance(validation_scores, starts["validation"], eligible["validation"], alternative),
            "test": performance(test_scores, starts["test"], eligible["test"], alternative),
        })
    report = {
        "budget_validation_false_positives": BUDGET,
        "false_positive_definition": "Any alert outside an episode's first hour.",
        "splits": {"train": "2018–2022", "validation": "2023", "test": "2024–2025 (reused historical years)"},
        "validation_trials": [
            {"features": t[0], "cutoff": t[3], "metrics": t[4]} for t in trials
        ],
        "model": {"features": variant, "cutoff": cutoff, "validation": validation,
                  "test": performance(test_scores, starts["test"], eligible["test"], cutoff)},
        "budget_diagnostic": diagnostics,
        "same_budget_rule": {"score": "Previous hourly rainfall divided by district threshold",
                             "cutoff": rule_cutoff,
                             **{split: performance(values, starts[split], eligible[split], rule_cutoff)
                                for split, values in rule_scores.items()}},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "precision_onset_model.joblib")
    (args.output_dir / "precision_onset_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def load_rows(path, model, required=()):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = ["district", *RAIN, *required]
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError("required columns: " + ", ".join(fields))
        rows = list(reader)
    if not rows:
        raise ValueError("CSV contains no data")
    totals, limits = [], []
    for line, row in enumerate(rows, 2):
        try:
            rain = [float(row[key]) for key in RAIN]
            if any(not np.isfinite(v) or v < 0 for v in rain) or not np.isfinite(sum(rain)):
                raise ValueError("rainfall must be finite and non-negative")
            limits.append(model["thresholds"][row["district"]])
            totals.append([sum(rain[-hours:]) for hours in (1, 3, 6)])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"CSV row {line}: {exc}") from exc
    return rows, np.asarray(totals), np.asarray(limits)


def score(args):
    # Load only artifacts generated by this pipeline from a trusted local path.
    model = joblib.load(args.model)
    rows, totals, limits = load_rows(args.input, model)
    x = features(totals, limits, model["variant"])
    scores = model["classifier"].decision_function(model["scaler"].transform(x))
    cutoff = model["cutoff"]
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("district", *RAIN, "score", "decision", "cutoff", "district_threshold_mm"))
        for row, total, limit, value in zip(rows, totals, limits, scores, strict=True):
            if model["status"] == "unvalidated_candidate":
                decision = "uncalibrated"
            elif total[0] >= limit:
                decision = "ongoing_extreme"
            elif cutoff is None:
                decision = "abstain"
            else:
                decision = "alert" if value >= cutoff else "no_alert"
            writer.writerow((row["district"], *(row[key] for key in RAIN), value, decision, cutoff, limit))
    print(f"Wrote {len(rows)} predictions to {args.output}")


def instant(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("timestamps need an explicit offset, e.g. Z")
    return stamp.astimezone(timezone.utc)


def verified_rows(path, model, *, require_alert):
    required = ["target_end", "verified_at", "source", "observed_target_mm"]
    if require_alert:
        required.append("issued_alert")
    rows, totals, limits = load_rows(path, model, required)
    pending = []
    seen = set(model.get("seen_feedback_keys", ())) if require_alert else set()
    floor = model.get("feedback_floor", model["new_data_after"]) if require_alert else model["new_data_after"]
    now = datetime.now(timezone.utc)
    for line, (row, total, limit) in enumerate(zip(rows, totals, limits, strict=True), 2):
        try:
            end, checked = instant(row["target_end"]), instant(row["verified_at"])
            obs = float(row["observed_target_mm"])
            if not floor < end <= checked <= now:
                raise ValueError("use new targets with an already completed verification at or after target end")
            key = (row["district"], end.isoformat())
            if key in seen:
                raise ValueError("duplicate district and target time")
            seen.add(key)
            if not row["source"].strip() or not np.isfinite(obs) or obs < 0:
                raise ValueError("a source and finite, non-negative observation are required")
            label = bool(total[0] < limit <= obs)
            correct = None
            if require_alert:
                issued = row["issued_alert"].strip().lower()
                if issued not in {"true", "false"}:
                    raise ValueError("issued_alert must be true or false")
                correct = (issued == "true") == label
            pending.append((end, total, limit, label, correct, key))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"CSV row {line}: {exc}") from exc
    return sorted(pending, key=lambda item: item[0])


def update(args):
    model = joblib.load(args.model)
    verified = verified_rows(args.feedback, model, require_alert=True)
    pending = [row for row in verified if row[1][0] < row[2]]
    if not pending:
        raise ValueError("no new eligible hour to train on")
    _, totals, limits, labels, correct, _ = zip(*pending)
    labels, correct = np.asarray(labels), np.asarray(correct)
    x = features(np.asarray(totals), np.asarray(limits), model["variant"])
    classifier = model["classifier"]
    old_coef, old_intercept = classifier.coef_.copy(), classifier.intercept_.copy()
    weight = min(model["positive_weight"], MAX_FEEDBACK_POSITIVE_WEIGHT)
    classifier.partial_fit(model["scaler"].transform(x), labels,
                           sample_weight=np.where(labels, weight, 1.0) / max(1, len(labels)/32))
    coef_change = classifier.coef_ - old_coef
    intercept_change = classifier.intercept_ - old_intercept
    attempted_shift = float(np.linalg.norm(np.r_[coef_change.ravel(), intercept_change]))
    if not np.isfinite(attempted_shift):
        raise ValueError("The update exceeded the finite model range.")
    if attempted_shift > MAX_FEEDBACK_DELTA:
        ratio = MAX_FEEDBACK_DELTA / attempted_shift
        classifier.coef_ = np.ascontiguousarray(old_coef + ratio*coef_change)
        classifier.intercept_ = old_intercept + ratio*intercept_change
    model.setdefault("feedback_floor", model["new_data_after"])
    model["seen_feedback_keys"] = sorted(set(model.get("seen_feedback_keys", ())) |
                                          {record[-1] for record in verified})
    model["new_data_after"] = max(model["new_data_after"], verified[-1][0])
    model["verified_updates"] += len(labels)
    model["version"] += 1
    model["cutoff"] = None
    model["status"] = "unvalidated_candidate"
    with args.output.open("xb") as stream:
        joblib.dump(model, stream)
    print(json.dumps({
        "candidate": str(args.output), "verified_rows_used": len(labels),
        "correct_predictions_included": int(correct.sum()),
        "incorrect_predictions_included": int((~correct).sum()),
        "verified_episode_starts": int(labels.sum()),
        "excluded_ongoing_hours": len(verified)-len(labels),
        "outcomes": {
            "true_positives": int(np.count_nonzero(labels & correct)),
            "false_negatives": int(np.count_nonzero(labels & ~correct)),
            "false_positives": int(np.count_nonzero(~labels & ~correct)),
            "true_negatives": int(np.count_nonzero(~labels & correct)),
        },
        "parameter_shift": min(attempted_shift, MAX_FEEDBACK_DELTA),
        "shift_was_limited": attempted_shift > MAX_FEEDBACK_DELTA,
        "status": model["status"],
    }, indent=2))


def calibrate(args):
    model = joblib.load(args.model)
    if model["status"] != "unvalidated_candidate":
        raise ValueError("calibration expects a newly updated candidate")
    verified = verified_rows(args.validation, model, require_alert=False)
    _, totals, limits, labels, _, _ = zip(*verified)
    totals, limits, labels = np.asarray(totals), np.asarray(limits), np.asarray(labels)
    eligible = totals[:, 0] < limits
    if not labels.any() or not np.any(eligible & ~labels):
        raise ValueError("calibration needs verified starts and eligible non-starts")
    x = features(totals, limits, model["variant"])
    scores = model["classifier"].decision_function(model["scaler"].transform(x))
    model["cutoff"] = choose_cutoff(scores, labels, eligible, BUDGET)
    model["new_data_after"] = verified[-1][0]
    model["feedback_floor"] = verified[-1][0]
    model["status"] = "calibrated_research_candidate"
    with args.output.open("xb") as stream:
        joblib.dump(model, stream)
    print(json.dumps({
        "candidate": str(args.output), "cutoff": model["cutoff"], "budget": BUDGET,
        "calibration": performance(scores, labels, eligible, model["cutoff"]),
        "status": model["status"], "needs_independent_test": True,
    }, indent=2))


def evaluate_forward(args):
    model = joblib.load(args.model)
    if model["status"] == "unvalidated_candidate":
        raise ValueError("calibrate the candidate before evaluating its alerts")
    verified = verified_rows(args.test, model, require_alert=False)
    _, totals, limits, labels, _, _ = zip(*verified)
    totals, limits, labels = np.asarray(totals), np.asarray(limits), np.asarray(labels)
    eligible = totals[:, 0] < limits
    if not labels.any() or not np.any(eligible & ~labels):
        raise ValueError("test needs verified starts and eligible non-starts")
    x = features(totals, limits, model["variant"])
    scores = model["classifier"].decision_function(model["scaler"].transform(x))
    print(json.dumps(performance(scores, labels, eligible, model["cutoff"]), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    training = commands.add_parser("train")
    training.add_argument("--data-dir", type=Path, default=ROOT / "processed")
    training.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    training.set_defaults(run=train)
    prediction = commands.add_parser("score")
    prediction.add_argument("--model", type=Path, required=True)
    prediction.add_argument("--input", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.set_defaults(run=score)
    feedback = commands.add_parser("update")
    feedback.add_argument("--model", type=Path, required=True)
    feedback.add_argument("--feedback", type=Path, required=True)
    feedback.add_argument("--output", type=Path, required=True)
    feedback.set_defaults(run=update)
    calibration = commands.add_parser("calibrate")
    calibration.add_argument("--model", type=Path, required=True)
    calibration.add_argument("--validation", type=Path, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    calibration.set_defaults(run=calibrate)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--model", type=Path, required=True)
    evaluation.add_argument("--test", type=Path, required=True)
    evaluation.set_defaults(run=evaluate_forward)
    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
