"""Generate figures for the Assam rainfall backtests and one observed alert."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import StrMethodFormatter

from hour_ahead_rainfall import load_hourly_series
from rainfall_baseline import ROOT

INK = "#102d3a"
MUTED = "#47616b"
TEAL = "#007e78"
ORANGE = "#bd542a"
BLUE = "#3386a4"
SLATE = "#607d8b"
GRID = "#d9e4e7"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def read(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def heading(fig, title, subtitle):
    fig.text(0.075, 0.925, title, fontsize=24, fontweight="bold", va="top")
    fig.text(0.075, 0.853, subtitle, fontsize=12, color=MUTED, va="top")


def footer(fig, line):
    fig.text(0.075, 0.065, line, fontsize=10.5, color=MUTED, va="bottom")


def save(fig, output, name):
    fig.savefig(output / name, dpi=170)
    plt.close(fig)


def workflow(output, onset):
    fig = plt.figure(figsize=(12, 6.0))
    heading(fig, "How the hourly backtest works",
            "One prediction per Assam district-hour during May–October. All three steps use the same event definition.")
    colors = [TEAL, BLUE, SLATE]
    for index, (key, task) in enumerate((("train", "Fit model"), ("validation", "Set alert cutoff"),
                                          ("test", "Check outcomes"))):
        row = onset["splits"][key]
        years = onset["split_years"][key]
        year_label = str(years[0]) if len(years) == 1 else f"{years[0]}–{years[-1]}"
        left = 0.075 + index * 0.307
        fig.add_artist(plt.Rectangle((left, 0.34), 0.264, 0.381,
                                     transform=fig.transFigure, color="#eef5f6", linewidth=0))
        fig.add_artist(plt.Rectangle((left, 0.717), 0.264, 0.005,
                                     transform=fig.transFigure, color=colors[index], linewidth=0))
        fig.text(left + 0.019, 0.667, year_label, fontsize=23, fontweight="bold")
        fig.text(left + 0.019, 0.602, task, fontsize=15, color=colors[index], fontweight="bold")
        fig.text(left + 0.019, 0.512, f"{row['rows']:,} scored district-hours", fontsize=13)
        rate = 10_000 * row["episode_starts"] / row["rows"]
        fig.text(left + 0.019, 0.41, f"{row['episode_starts']} starts  ·  {rate:.1f} per 10,000",
                 fontsize=11.5, color=MUTED)
        if index < 2:
            fig.text(left + 0.272, 0.54, "→", fontsize=18, color=MUTED)
    fig.text(0.075, 0.232, "Inputs: rainfall in the previous 1, 3 and 6 completed hours.",
             fontsize=13, fontweight="bold")
    fig.text(0.075, 0.165, "Target: first hour of a run at or above that district’s historical extreme-rainfall threshold.",
             fontsize=12, color=MUTED)
    footer(fig, "The rainfall threshold is estimated from 2018–2022. The test years play no part in fitting or cutoff selection.")
    save(fig, output, "01_hourly_workflow.png")


def worked_example(output, data_dir, rule_cutoff, threshold):
    series = load_hourly_series(data_dir / "assam_hourly_precipitation_2018_2025.csv.gz")
    readings = sorted(series["Baksa", 2024])
    start = datetime(2024, 7, 1, 3)
    index = next(i for i, (stamp, _) in enumerate(readings) if stamp == start)
    rows = readings[index - 6:index + 5]
    rain = np.asarray([value for _, value in rows])
    if not rule_cutoff <= rain[5] < threshold <= rain[6]:
        raise ValueError("The worked example must be a first-hour hit under the fitted rule.")
    fig, ax = plt.subplots(figsize=(12, 6.8))
    fig.subplots_adjust(left=0.09, right=0.94, bottom=0.25, top=0.76)
    heading(fig, "An alert for the next hour",
            "Baksa district · 1 July 2024 · A first-hour hit from the previous-hour rainfall rule")
    steps = np.arange(-6, 5)
    ax.axvspan(-6.5, -0.5, color="#eaf5f3", zorder=0)
    ax.bar(steps, rain, color=[TEAL] * 6 + [ORANGE] + ["#beced3"] * 4, width=0.68, zorder=3)
    ax.axvline(-0.5, color=INK, linewidth=1.1, zorder=4)
    ax.axhline(threshold, color=ORANGE, linestyle="--", linewidth=1.5)
    ax.text(0.98, threshold + 0.65, f"Baksa extreme threshold: {threshold:g} mm",
            color=ORANGE, fontsize=10.5, ha="right", transform=ax.get_yaxis_transform())
    ax.annotate(f"Alert issued\n02:00 IST", xy=(-1, rain[5]), xytext=(-3, 40),
                color=TEAL, ha="center", fontsize=11, fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": TEAL})
    ax.text(0, rain[6] + 2.4, f"{rain[6]:.1f} mm", ha="center", fontsize=11,
            fontweight="bold", color=ORANGE)
    ax.text(1.25, 43, "03:00 IST\nFirst extreme hour ends", ha="left", fontsize=11,
            fontweight="bold", color=ORANGE)
    ax.text(-6.2, 45, "AVAILABLE BEFORE ALERT", fontsize=10, color=TEAL, fontweight="bold")
    ax.set(ylim=(0, 50), xlim=(-6.5, 4.5), ylabel="Rainfall (mm)")
    ax.set_xticks(steps, [stamp.strftime("%H:%M") for stamp, _ in rows], fontsize=10)
    ax.set_xlabel("Hour ending (IST)", labelpad=8)
    ax.grid(axis="y", color=GRID, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    totals = [sum(rain[6 - window:6]) for window in (1, 3, 6)]
    fig.text(0.09, 0.144,
             f"Rainfall available at 02:00   ·   1 h: {totals[0]:.1f} mm   ·   3 h: {totals[1]:.1f} mm   ·   6 h: {totals[2]:.1f} mm",
             fontsize=12, fontweight="bold")
    footer(fig, f"The rule alerts at {rule_cutoff:g} mm in the previous hour. This example uses archived rainfall and the ERA5 proxy.")
    save(fig, output, "02_baksa_alert_example.png")


def model_comparison(output, heading_text, subtitle, labels, metrics, total, footnote):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(left=0.29, right=0.935, bottom=0.22, top=0.71, wspace=0.4)
    heading(fig, heading_text, subtitle)
    pos = np.arange(len(labels))
    colors = [TEAL] + [SLATE] * (len(labels) - 1)
    for ax, values, title in zip(axes, metrics, (f"Hits out of {total}", "False-alarm hours" if total == 80 else "False-alarm days")):
        bars = ax.barh(pos, values, color=colors, height=0.48, zorder=3)
        ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=7, fontsize=12, fontweight="bold")
        ax.set_xlim(0, max(values) * 1.28)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=14)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="x", color=GRID, alpha=0.8, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(pos, labels, fontsize=11)
    axes[1].set_yticks(pos, [])
    footer(fig, footnote)
    save(fig, output, "03_hourly_model_comparison.png" if total == 80 else "04_daily_model_comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "processed")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    onset = read(args.results_dir, "onset_calendar_comparison.json")
    boosted = read(args.results_dir, "onset_xgboost_comparison.json")
    hourly = read(args.results_dir, "hour_ahead_rainfall.json")
    rule = onset["models"]["previous_hour_rainfall"]
    workflow(out, onset)
    worked_example(out, args.data_dir, rule["cutoff"], hourly["district_thresholds_mm"]["Baksa"])
    hourly_models = [rule, onset["models"]["onset_logistic_1_3_6h"],
                     onset["models"]["onset_logistic_rainfall_and_calendar"],
                     boosted["models"]["onset_xgboost_1_3_6h"]]
    model_comparison(
        out, "More hourly features, same first-hour hits",
        "2024–2025 test set · Cutoffs tuned on 2023 under a shared cap of 144 false-alarm hours",
        ["Previous-hour rule", "Logistic · rainfall", "Logistic · rainfall + calendar", "XGBoost · rainfall"],
        [[model["test"][metric] for model in hourly_models]
         for metric in ("episodes_hit_on_first_hour", "false_alarms")],
        onset["splits"]["test"]["episode_starts"],
        "A false alarm is an alert in a non-extreme district-hour. Alerts during ongoing extremes are counted separately.",
    )
    cutoff = read(args.results_dir, "rainfall_cutoff_comparison.json")
    daily_peaks = read(args.results_dir, "hourly_rainfall_comparison.json")
    daily_weather = read(args.results_dir, "xgboost_comparison.json")["1"]
    daily_models = [cutoff["cutoffs"]["original"], cutoff["cutoffs"]["tuned"],
                    daily_peaks["models"]["daily_totals_and_hourly_peaks"],
                    daily_weather["models"]["logistic_rainfall_and_atmosphere"]]
    model_comparison(
        out, "The earlier next-day experiments",
        "2024–2025 test set · Each prediction concerns a whole district-day",
        ["Rainfall totals · original", "Rainfall totals · tuned", "Totals + hourly peaks", "Totals + atmosphere"],
        [[model["test"][metric] for model in daily_models] for metric in ("hits", "false_alarms")],
        daily_peaks["splits"]["test"]["positives"],
        "These runs used different cutoff rules. The daily target and sample unit differ from the hourly episode-start backtest.",
    )


if __name__ == "__main__":
    main()
