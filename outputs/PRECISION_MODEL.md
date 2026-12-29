# Low false-alarm onset experiment

See the [progress and tradeoff tracker](PRECISION_TRACKER.md) for the newer near-miss weighting experiment and feedback safeguards.

This is a Scikit-learn research candidate for the same one-hour extreme-rainfall proxy as the simulator. It uses a class-weighted logistic SGD classifier over the prior 1-, 3-, and 6-hour rainfall totals. It can update incrementally from new observations. It skips a next-hour **start** alert if the previous hour is already above the district threshold.

## What the backtest showed

The model was trained on 2018–2022. For each model tried, 2023 alone selected the cutoff that maximized first-hour hits under a budget of two false positives, with ties broken by fewer false positives. An alert outside an episode’s first hour counts as a false positive. The test results below come from the previously used 2024–2025 seasons. They are retrospective and should not be treated as a new independent validation.

| 2023 budget | 2023 first-hour hits | 2023 false positives | 2024–2025 first-hour hits | 2024–2025 false positives |
|---|---:|---:|---:|---:|
| 2 | 1 / 57 | 0 | 0 / 80 | 0 |
| 5 | 2 / 57 | 4 | 2 / 80 | 7 |
| 10 | 2 / 57 | 4 | 2 / 80 | 7 |
| 25 | 4 / 57 | 23 | 4 / 80 | 33 |

The strict setting issued zero alerts in the test set. That eliminates false positives for this run and also eliminates detections. Even at the looser cutoffs, most episode starts were missed. The simulator remains on its existing baseline. A cutoff can limit false positives on a validation set, but cannot guarantee that count on future data.

A correctly forecast episode start is a true positive only once the next-hour observation verifies it. A false positive stays a false positive when the observation says the episode did not start. The label here uses the existing district rainfall proxy and does not verify a cloudburst.

## Open the model in the simulator

Select **Precision model** at the top of the simulator or open [the workbench](precision_model_workbench.html) directly. Offline, you can score readings and download predictions or verified feedback. To train in the workbench, run:

~~~sh
.venv/bin/python scripts/precision_workbench.py --serve
~~~

Open [the local workbench](http://127.0.0.1:8765/), score the original six readings, then enter a completed target timestamp in IST, its observed rainfall, and the independent source. The button saves the evidence and trains a new candidate under work/precision_feedback/. The active score stays fixed while the candidate awaits calibration and independent testing.

## Train and score

Run these commands from the project directory with the existing virtual environment:

\`\`\`sh
.venv/bin/python scripts/precision_onset.py train
.venv/bin/python scripts/precision_onset.py score \
  --model outputs/precision_onset_model.joblib \
  --input example_readings.csv \
  --output outputs/precision_predictions.csv
\`\`\`

Training produces [the backtest report](precision_onset_report.json) and a model artifact. Load model artifacts made by this project or a trusted source. The scorer writes the decision, model score, cutoff and district threshold. Use a new output filename when you run a command again. The model score is not a probability.

## Update using verified feedback

1. Record the initial decision and the six consecutive completed hourly rainfall amounts available at issuance. Keep timestamps with explicit time-zone offsets. Record **all eligible hours**, including cases with no alert; reviewing only alerts biases the next training data.
2. When the target hour has finished, attach an independently measured next-hour rainfall total and a source identifier (for example, an authorized gauge observation ID). The update uses the observation to calculate the label. It uses the previously issued alert only to report how many correct and incorrect decisions the batch contained.
3. Use verified observations after 2025. Newly created candidates reject duplicate district/target pairs and protect the latest calibration period. They accept delayed verified observations after that boundary, and distinct districts can share an hour. Each batch has a bounded effect on candidate parameters. It includes verified correct decisions, false positives and missed starts for eligible hours, then writes a new uncalibrated candidate. It does not modify the existing artifact or simulator.
4. Recalibrate on a separate later period with both starts and non-starts. Test the frozen candidate on a third, later set of verified observations before deciding whether to adopt it. A newly updated candidate returns **uncalibrated** when scored until it has a fresh cutoff.

Feedback CSV header (millimeters, oldest reading first):

\`\`\`csv
district,rain_h6_mm,rain_h5_mm,rain_h4_mm,rain_h3_mm,rain_h2_mm,rain_h1_mm,target_end,verified_at,source,observed_target_mm,issued_alert
\`\`\`

Use ISO 8601 timestamps such as \`2026-06-01T03:00:00+05:30\`, with verification at or after target end. Enter \`true\` or \`false\` for the recorded alert. Validation and test CSVs use the same header except that \`issued_alert\` is optional.

\`\`\`sh
.venv/bin/python scripts/precision_onset.py update \
  --model outputs/precision_onset_model.joblib --feedback verified_feedback.csv \
  --output outputs/precision_onset_candidate.joblib
.venv/bin/python scripts/precision_onset.py calibrate \
  --model outputs/precision_onset_candidate.joblib --validation later_validation.csv \
  --output outputs/precision_onset_calibrated.joblib
.venv/bin/python scripts/precision_onset.py evaluate \
  --model outputs/precision_onset_calibrated.joblib --test fresh_test.csv
\`\`\`

The feedback workflow was exercised with synthetic rows only. Adding genuine station observations, availability timestamps, and independently verified events is the next data step. Treat any changed model as a candidate until it beats a simple benchmark on fresh verified data while meeting the agreed false-alarm and detection targets.
