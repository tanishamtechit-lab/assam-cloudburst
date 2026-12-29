# Assam rainfall onset simulator

See [Project progress](outputs/PROJECT_PROGRESS.md) for completed experiments and [the full project guide](outputs/PROJECT_GUIDE.md) for the repository structure, reproducibility steps, and observation-based roadmap.

Run from this project directory with Python 3.12:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/build_simulator.py
```

Open `outputs/assam_rainfall_simulator.html` in a browser. It works offline and needs no server. Pick an archived case and alert method. The chart shows rainfall known at issuance. Use **Reveal next hour** to check the alert against the target observation. **Previous**, **Next**, and the time slider move between target hours. The selected replays illustrate a hit, false alarm, missed start, and quiet hour. The table reports the full test-set results.

In **Custom readings**, select a district and enter six completed hourly totals in mm, oldest first. Select **Score next hour** to see the alert decision, the 1-, 3-, and 6-hour totals, and how each term contributes to the logistic score. **Use replay readings** copies the six inputs from the currently selected replay hour. The district changes the extreme threshold used to define an event. The two exported alert methods score rainfall alone, so changing the district does not change their scores for identical readings.

The pipeline reads the hourly archive and daily hourly peaks from the processed dataset. It checks rainfall values and timestamps, validates consecutive observations for each district and year, and skips hours without six hours of history. It derives each district’s threshold from the 99.5th percentile of its 2018–2022 daily hourly peaks. A positive label marks the first hour of consecutive threshold exceedances in one district.

The logistic model fits standardized, log-transformed rainfall totals for the previous 1, 3 and 6 hours on 2018–2022. The reference rule scores the previous hour’s rainfall directly. Both cutoffs use 2023 only, maximizing episode-start hits under a cap of 144 alerts in non-extreme hours, with ties going to fewer false alarms. The final evaluation applies each cutoff unchanged to 2024–2025 and counts ongoing-extreme alerts separately.

The build exports `outputs/onset_model.json` with coefficients, scaling parameters, district thresholds and alert cutoffs. It also writes `outputs/pipeline_report.json` with split sizes and validation and test metrics. Dataset provenance is documented in the [Assam hydroclimatic datasets repository](https://github.com/shovan04/assam-hydroclimatic-datasets).

This is a retrospective demonstration of an ERA5 extreme-rainfall proxy. The sample replays are illustrative. For a live evaluation, use timestamped rainfall available at the time the alert would be issued, and evaluate on new events with independently verified labels.
