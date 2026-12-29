"""Score one forecast per CSV row with the exported rainfall baseline."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAIN_COLUMNS = tuple(f"rain_h{h}_mm" for h in range(6, 0, -1))
PREDICTION_COLUMNS = (
    "past_1h_mm", "past_3h_mm", "past_6h_mm", "score",
    "alert_cutoff", "alert", "district_extreme_threshold_mm",
)


def predict(model, district, rain):
    if len(rain) != 6 or any(not math.isfinite(v) or v < 0 for v in rain):
        raise ValueError("enter six finite, non-negative rainfall amounts")
    totals = [sum(rain[-n:]) for n in model["window_hours"]]
    if not all(math.isfinite(v) for v in totals):
        raise ValueError("rainfall totals must be finite")
    spec = model["logistic"]
    score = spec["intercept"] + sum(
        (math.log1p(v) - mean) / scale * weight
        for v, mean, scale, weight in zip(
            totals, spec["mean"], spec["scale"], spec["weights"], strict=True
        )
    )
    cutoff = model["cutoffs"]["logistic"]
    return (*totals, score, cutoff, str(score >= cutoff).lower(),
            model["district_extreme_threshold_mm"][district])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "outputs/onset_model.json")
    args = parser.parse_args()
    if args.output.resolve() in {args.input.resolve(), args.model.resolve()}:
        parser.error("--output must differ from the input CSV and model JSON")
    model = json.loads(args.model.read_text())
    columns = ("district", *RAIN_COLUMNS)
    scored = []
    with args.input.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not set(columns).issubset(reader.fieldnames or []):
            parser.error("required columns: " + ", ".join(columns))
        for row in reader:
            district = row["district"]
            if district not in model["district_extreme_threshold_mm"]:
                parser.error(f"row {reader.line_num}: unknown district {district!r}")
            try:
                amounts = tuple(float(row[name]) for name in RAIN_COLUMNS)
                scored.append((district, *amounts, *predict(model, district, amounts)))
            except (TypeError, ValueError) as error:
                parser.error(f"row {reader.line_num}: {error}")
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow((*columns, *PREDICTION_COLUMNS))
        writer.writerows(scored)
    print(f"Wrote {len(scored):,} predictions to {args.output}")


if __name__ == "__main__":
    main()
