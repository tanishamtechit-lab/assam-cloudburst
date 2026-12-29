# Assam rainfall onset simulator

See [Project progress](outputs/PROJECT_PROGRESS.md) for completed experiments and [the full project guide](outputs/PROJECT_GUIDE.md) for the repository structure, reproducibility steps, and observation-based roadmap.

Run from this project directory with Python 3.12:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/build_simulator.py
```

Open [the offline simulator](outputs/assam_rainfall_simulator.html) in your browser. No server is required.

- **Historical replay** shows a real archived case. Use **Reveal next hour** to check the alert against the observation. **Previous** and **Next** step through target hours.
- **Custom readings** lets you choose a district and set the past six completed hourly amounts with sliders or exact input. **Load Baksa example** fills in the six archived readings. The trained logistic score updates live.
- **Rain collector** illustrates how much rain would accumulate if the latest rate held. **Flood demo** lets you vary rain and drainage, then play or scrub forward to see water spread toward the houses. Select **Compare drainage** for two villages with separate drainage sliders and one shared rain rate and clock. **Play Baksa comparison** loads the Baksa rate, sets drainage to 0 and 25 mm/h, and plays from dry ground to two hours. This is a simplified illustration, separate from the trained rainfall alert, and does not estimate real flood timing.
- **Download prediction CSV** saves the inputs and score. Reveal the next hour in Historical replay before downloading to include the observation. See the [exact Baksa export](outputs/baksa_2024-07-01_0300_prediction.csv).

For multiple sets of readings, use [the input template](example_readings.csv):

```sh
.venv/bin/python scripts/predict_csv.py --input example_readings.csv --output outputs/predictions.csv
```

The pipeline reads the hourly archive and daily hourly peaks from the processed dataset. It checks rainfall values and timestamps, validates consecutive observations for each district and year, and skips hours without six hours of history. It derives each district’s threshold from the 99.5th percentile of its 2018–2022 daily hourly peaks. A positive label marks the first hour of consecutive threshold exceedances in one district.

The logistic model fits standardized, log-transformed rainfall totals for the previous 1, 3 and 6 hours on 2018–2022. The reference rule scores the previous hour’s rainfall directly. Both cutoffs use 2023 only, maximizing episode-start hits under a cap of 144 alerts in non-extreme hours, with ties going to fewer false alarms. The final evaluation applies each cutoff unchanged to 2024–2025 and counts ongoing-extreme alerts separately.

The build exports `outputs/onset_model.json` with coefficients, scaling parameters, district thresholds and alert cutoffs. It also writes `outputs/pipeline_report.json` with split sizes and validation and test metrics. Dataset provenance is documented in the [Assam hydroclimatic datasets repository](https://github.com/shovan04/assam-hydroclimatic-datasets).

Open the [Precision model workbench](outputs/precision_model_workbench.html) to score the separate low-false-alarm candidate and download predictions or verified feedback. For training from the browser, run `.venv/bin/python scripts/precision_workbench.py --serve` and open [the local workbench](http://127.0.0.1:8765/). Verified updates create a candidate under `work/precision_feedback/` and leave the simulator baseline and active research model unchanged.

See the [precision progress and tradeoff tracker](outputs/PRECISION_TRACKER.md) for the latest model comparison and feedback safeguards.

See [the low false-alarm experiment](outputs/PRECISION_MODEL.md) for the Scikit-learn candidate, its results, and instructions for updating it with verified outcomes.

This is a retrospective demonstration of an ERA5 extreme-rainfall proxy. The sample replays are illustrative. For a live evaluation, use timestamped rainfall available at the time the alert would be issued, and evaluate on new events with independently verified labels.
