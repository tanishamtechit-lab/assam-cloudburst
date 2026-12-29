# Precision model and verified feedback tracker

## Starting point

- [x] Built a Scikit-learn onset classifier and the Precision model workbench in this project.
- [x] Trained on 2018–2022, tuned on 2023, and evaluated on the already inspected 2024–2025 seasons.
- [x] Tested incremental training on a synthetic Baksa observation in an isolated demo folder. The original precision model and the simulator baseline stayed unchanged.
- [x] Tested near-miss weighting under the same two-false-positive validation cap.
- [x] Improved the feedback update and tested its safeguards using isolated synthetic inputs.
- [x] Kept the active model and added the safer feedback workflow. No new real observations were used.

The current precision cutoff was selected under a cap of two false positives in 2023. It caught **1 of 57** starts in 2023 with zero false positives. It caught **0 of 80** starts in 2024–2025 with zero false positives. Zero false positives is unhelpful when the model issues zero alerts. The older simulator baseline still serves its demonstration purpose and uses a much looser cutoff.

## Planned approach and tradeoffs

1. **Train for ranking difficult cases.** Test focusing part of the learning on heavy-but-non-extreme hours that look like episode starts. Compare with the current precision model at the same alert budget. Keep the 2024–2025 outcomes out of cutoff and feature selection. A model that better separates near misses may alert usefully at a strict cutoff, but the small number of rare events makes results uncertain.
2. **Preserve an honest feedback loop.** Learn from independently observed next-hour rainfall, including no-alert hours and both correct and incorrect decisions. Add safeguards against a single feedback batch causing a large model shift. Store candidates separately and require calibration and a later test before promotion.
3. **Keep claims aligned with the data.** These are results on an archived extreme-rainfall proxy. Neither the validation cap nor zero observed false positives guarantees one or two false alarms in a future season. A fresh evaluation with verified observations is still needed.

## Results and decisions

### Precision experiment

Each earlier-season fold fit district thresholds and model parameters using only earlier years, then selected an alert cutoff with at most two false positives in that fold. Strategy selection ranked first-hour hits first, then fewer false positives, then average precision as a tie-breaker. After choosing a strategy we fit it on 2018–2022, selected the cutoff in 2023, and reproduced the 2024–2025 historical result.

| Training strategy | 2021 starts caught / false positives | 2022 starts caught / false positives |
|---|---:|---:|
| Current rainfall-window training | 0 / 0 | 2 / 1 |
| Extra weight on high-rain non-starts | 0 / 0 | 1 / 1 |
| Extra weight plus district proximity and rainfall growth | 0 / 0 | 1 / 0 |

**Decision:** retain the original scorer. The proximity variant reduced false alarms by one in 2022 and lost one of the two starts. The original stayed within the same cap and caught more starts. On the final historical comparison, both the selected strategy and the current artifact caught **1 of 57** starts in 2023 with **zero** false positives and **0 of 80** starts in 2024–2025 with **zero** false positives. No successful prediction gain was demonstrated. [Detailed experiment report](precision_v2_report.json)

The weighting experiment makes the cost explicit: penalizing wet non-starts can reduce spurious alerts, but it can also suppress real starts that look similar in rainfall alone. We kept the chronological splits and did not use the already inspected 2024–2025 years to choose a strategy.

### Feedback changes

- **Bounded update.** Feedback uses the independently observed rainfall for the label. It caps the training weight of a single positive, normalizes large batches, and limits the combined movement of coefficients and intercept in each batch. This lets a new verified outcome influence a candidate without letting one unusual report dominate. The tradeoff is slower adaptation when real conditions change.
- **Exact duplicate detection.** The candidate records district and target timestamp together, so two districts at the same hour are valid. A delayed observation can be used if it has not already been consumed and is newer than the protected evaluation or calibration floor. The calibration boundary still moves forward; a delayed record cannot move it back.
- **Clearer outcome.** The workbench labels feedback as a correct alert, correct no-alert decision, missed start, or false alarm. The audit includes counts and reports whether a model update hit the cap. The candidate stays uncalibrated and never replaces the active artifact automatically.

Isolated checks covered a missed start, a correct no-alert decision, two districts at one time, out-of-order feedback, a duplicate, the parameter cap, and rejection of reused training rows for calibration. The active model artifact was unchanged. These checks used synthetic observations.

### What remains

Collect independently verified station observations, including quiet and no-alert hours, and reserve a fresh chronological evaluation period. After enough representative samples arrive, calibrate a candidate separately and judge it on the new period for first-hour hits and false alarms. A single feedback record demonstrates learning mechanics but cannot demonstrate a precision gain.
