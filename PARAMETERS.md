# DAJC on RCAEval RE2

This guide documents the **single-threshold, delay-aware configuration** (`C_single`) used in the paper. Each system has its own fitted models and calibration results. Each active detector uses one threshold. Calibration can disable either detector.

**Start here:** [Run the experiment](README.md) · [Find a parameter](#parameter-map) · [Check the seed-23 results](#reference-results) · [Diagnose a mismatch](#troubleshooting)

## Parameter map

| Question | Where to look | Implementation |
|---|---|---|
| Which runs fit the models, select thresholds and measure performance? | [Data and timing](#data-and-timing) | [cases.json](cases.json), `run` in [run.py](run.py) |
| Why are some channels excluded? | [Channel eligibility](#channel-eligibility) | `fit`, `metric_parameters`, `metric_features` in [detectors.py](detectors.py) and `fit_training` in [run.py](run.py) |
| How do the two detectors normalize their inputs? | [Scale definitions](#scale-definitions) | `fit`, `signals`, `metric_parameters` and `prepare` |
| What produces the residual score H(t)? | [Residual detector](#residual-detector) · paper §3.2, Eqs. (1)–(3) | `features`, `signals`, `system_scores` in [detectors.py](detectors.py) |
| What produces the temporal score L(t)? | [Temporal detector](#temporal-detector) · §3.3, Eq. (4) | `prepare`, `windows`, `checkpoints`, `predict` in [run.py](run.py) |
| How are thresholds selected? | [Calibration](#calibration) · §3.4, Eqs. (5)–(8) | `screen`, `profiles`, `calibrate` in [calibration.py](calibration.py) |
| How do alerts become counts and delays? | [Test evaluation](#test-evaluation) · §4.1 | `crossings`, `replay` in [calibration.py](calibration.py) and [verify.py](verify.py) |

**Fixed settings** below are implemented in Python. The command line selects the dataset directory, system, seed and output directory. **Fitted quantities** include regression coefficients, channel statistics and network weights. **Calibration outputs** include the checkpoint, smoothing width and two threshold choices. [thresholds.csv](thresholds.csv) records these choices for comparison. The training script never reads this file.

## Data and timing

[The manifest](cases.json) gives the ordered case IDs, injection timestamps and file checksums for Train Ticket (`tt`), Online Boutique (`ob`) and Sock Shop (`ss`). Each system has 90 single-injection runs sampled at 1 Hz. Apply the following slices **within each system**.

| Stage | Python slice | Runs per system | Observations used |
|---|---|---:|---|
| Training | `[:18]` | 18 | Fit regression and normalization statistics on pre-injection data. Train the supervised LSTM on labeled windows from both sides of the injection. |
| Calibration | `[18:30]` | 12 | Use all available scores after each detector's warm-up to select the checkpoint, smoothing width and thresholds. |
| Testing | `[30:]` | 60 | Apply the frozen configuration to the full stream, then restrict alert times to the evaluation windows. |

There are two time origins. **Sample index** starts at zero at the beginning of each run. **Relative time** is measured in seconds from the injection, with negative times before it. Reference selection and warm-up use sample indices. Labels, alert windows and delays use relative time. The injection time never resets the detector.

| Quantity | Residual branch | LSTM branch |
|---|---|---|
| Reference length r | 120 samples | 120 samples |
| Initial observations used | First 120 samples | First M = 300 samples, assumed healthy |
| Reference start index | 0 | Selected from 0, 120, 180 |
| Initialization delay τ | 2 samples | 2 samples |
| First eligible zero-based score index | 122 | 302 |

These indices are relative to run start. They are not detection delays. At 1 Hz, 120 samples occupy a 120 s half-open interval. A deployment that starts during a fault can violate the healthy-reference assumption.

## Channel eligibility

A channel is one service–metric pair. The same number appears in several checks, but the observations being counted differ.

| Check | Exact criterion | Consequence |
|---|---|---|
| Residual regression | Use columns common to the healthy training runs. Require a corresponding workload channel, at least 60 pooled rows with finite predictors and target, and target standard deviation of at least 1e-8. | Fit one least-squares model per eligible target. The released runner calls `fit(cases)` with its default `coverage=False`. |
| Residual channel scaling | Pool healthy samples from index 122 onward within each training run. Require at least 60 finite smoothed deviations **and** 60 finite changes in mean residuals across the pooled data. | Retain the channel for residual scoring. The two counts are checked separately. |
| LSTM training | Start from the union of channel names. At least four healthy training runs must **each** contain at least 60 finite values for this channel. | Include the channel in the training pool and in its metric type's coverage denominator. |
| Within-run reference | Require at least 45 finite observations in the applicable 120-sample reference. | A residual channel needs valid regression residuals. An LSTM channel needs valid scaled measurements. The LSTM checks this again when it recomputes features for the selected reference. |

For example, 240 observations in **one** training run cannot qualify an LSTM channel. Four runs with 60 valid observations each meet that training condition. A channel may still fail the reference check in a particular test run.

## Scale definitions

Let Q denote the empirical quantile with linear interpolation. Standard deviations use NumPy's population convention (`ddof=0`). Compute all scales separately per channel.

| Paper symbol | Value | Role |
|---|---:|---|
| ν | 0.95 | Quantile of absolute errors for the initial scale and absolute centered residuals for the within-run scale |
| ξ | 0.01 | Fraction of the healthy training standard deviation used as a lower bound |
| ε₀ | 1e-8 | Positive lower bound for the initial scale |
| χ | 0.99 | Quantile of absolute smoothed deviations for the residual channel scale |
| ε₁ | 0.05 | Lower bound for both within-run and final residual scales |

Both branches start from the same rule. Here x denotes the healthy training measurements used by the branch.

```text
initial scale = max(Q(abs(error), 0.95), 0.01 × std(x), 1e-8)
```

- **Residual branch:** error is the observed metric minus its workload-based prediction. The initial scale is sⱼ in Eq. (1).
- **LSTM branch:** error is the observed metric minus its healthy training median. Use this initial scale to select the reference. For final features, take the maximum of the initial scale, 0.20 times the absolute training median and a minimum of 1 for socket counts (1e-8 otherwise).

The two additional residual scales below serve different purposes. The first adjusts for the current run. The second makes sustained deviations comparable across channels.

## Residual detector

1. **Estimate the expected metric.** Fit an intercept, the current service request rate, a hinge at the median healthy training load and a trailing mean over q = 30 samples including the current sample. The hinge is `max(workload − median_load, 0)`. Workload is a predictor. The other seven metric types are regression targets.
2. **Adjust for the current run.** Divide each prediction error by sⱼ. From valid scaled residuals in the first 120 samples, compute the median mⱼ and the scale dⱼ below. Form a trailing mean only when all λ = 10 samples are finite.
3. **Estimate a channel scale.** Use absolute smoothed deviations from healthy training runs after warm-up to compute gⱼ. For the eligibility check, also subtract the mean of the preceding 80 residuals from the mean of the latest 10. The adjacent windows do not overlap. The difference affects eligibility only.
4. **Require persistence.** Take the minimum scaled magnitude over c = 3 consecutive samples on each channel, then the maximum across channels. A missing magnitude contributes negative infinity. Spikes on three different channels cannot collectively satisfy this rule.

```text
dⱼ    = max(Q(abs(reference residuals − mⱼ), 0.95), 0.05)
aⱼ(t) = (mean of the latest 10 scaled residuals − mⱼ) / dⱼ
gⱼ    = max(Q(abs(healthy training aⱼ), 0.99), 0.05)
H(t)  = max over channels j of min over k = 0, 1, 2 of abs(aⱼ(t−k)) / gⱼ
```

The runner takes the third score sequence returned by `system_scores`. The other two intermediate sequences do not generate DAJC alerts.

## Temporal detector

### Reference selection and features

Compute provisional features for the first 300 samples using the first 120 samples as the reference and the initial LSTM scales. Compare the following candidate intervals. All endpoints are zero-based and the right endpoint is excluded.

| Candidate | First half | Second half |
|---|---|---|
| [0, 120) | [0, 60) | [60, 120) |
| [120, 240) | [120, 180) | [180, 240) |
| [180, 300) | [180, 240) | [240, 300) |

For each feature, take the absolute difference between its two half-interval medians. Sum across all 32 features. Choose the smallest sum, preferring the **latest start** on ties. All candidates use the same provisional feature sequence. Only after selection does the runner recompute features using the chosen interval and final scale floors.

The metric order is CPU, memory, disk I/O, socket count, error, P50 latency, P90 latency and workload. For each retained channel, subtract its healthy training median, divide by its scale and subtract the median of those scaled values in the reference. Fill missing values with zero **after** centering. Then pool across services within each metric type.

| Feature within each type | Calculation |
|---|---|
| 1. Maximum | Largest centered value across retained channels |
| 2. Minimum | Smallest centered value across retained channels |
| 3. Mean absolute value | Mean of the absolute centered values, including zero-filled gaps |
| 4. Coverage | Number of retained channels observed at the current sample divided by all training-eligible channels of that type |

Apply `sign(y) × ln(1 + abs(y))` to each of the first three pooled statistics. Leave coverage unchanged. An empty group gives four zeros. For example, if ten channels qualified during training, eight pass the current reference check and six of those eight are observed now, coverage is **6/10 = 0.6**.

### Model and optimization

| Setting | Value and interpretation |
|---|---|
| Input shape per window | 8 positions × 32 features, with 4 features for each of 8 metric types |
| Offsets from prediction time | −35, −30, −25, −20, −15, −10, −5, 0 s. Eight positions span seven intervals. Both encoding directions see only observations available at prediction time. |
| Window stride | 5 s during training, 1 s during calibration and testing |
| Encoder | Two bidirectional LSTM layers, 16 hidden units per direction, 32 outputs per position |
| Decoder | One 16-unit LSTM cell with additive attention. Start hidden and cell states at zero. At each of eight updates, use the previous hidden state to weight all encoder positions and pass the weighted sum to the cell. |
| Classification | A linear layer maps the final hidden state to two logits. Class 1 softmax probability is p(t). A training window is positive if its end time is at or after injection. |
| Objective | Weighted cross-entropy. Each class receives weight `total training windows / (2 × windows in that class)`. |
| Optimization | Adam, learning rate 0.002, batch size 128, eight epochs, shuffled windows each epoch, gradient norm clipped to 2 before each update |
| Inference | CPU, two PyTorch threads in the runner, batches of up to 256 windows. Retain checkpoints at epochs 2, 4, 6 and 8. |
| Temporal score L(t) | Mean of available probabilities in (t − ω, t]. A width of 1 s leaves the probability unchanged. At startup use the available suffix without padding. |

The **5 s input spacing**, **window stride** and **smoothing width ω** control different operations. For example, with ω = 30 s, inference still produces a probability every second from eight observations spanning 35 s. The detector then averages up to 30 consecutive probabilities.

## Calibration

Calibration uses **all available post-warm-up scores** from 12 runs per system. Do not crop these streams to the test windows. For a score S and threshold u, an alert occurs when `S(t−1) ≤ u < S(t)`. Equality at the current sample does not trigger an alert. The previous state is initially below threshold.

### What counts toward the objective?

| Symbol | Meaning for one candidate configuration |
|---|---|
| N = 12 | Calibration runs for one system |
| P | Runs with at least one new alert at or after injection |
| F | Runs with at least one pre-injection alert from either active detector |
| T | Sum of the earliest nonnegative alert times over detected runs, in seconds |
| K | Enabled detectors, from zero to two |

A run may contribute to both P and F. An undetected run contributes nothing to T. DAJC therefore compares P before T. With equal positive P, a smaller T also means a smaller mean delay among detections, even when the detected cases differ.

### Stage 1. Select the LSTM checkpoint and width

1. Begin with epoch 8 and ω = 1 s. Pool finite LSTM scores across calibration runs. Compute thresholds at 201 quantile levels from 0 to 1 in steps of 0.005, deduplicate equal values and include positive infinity to disable the detector.
2. For each checkpoint and width evaluated, keep thresholds with F ≤ 3. Rank them by more detections, fewer false-alarm runs and then a higher threshold.
3. If the initial configuration detects at least **9 of 12** faults (ρ = 0.75), stop screening. Otherwise evaluate the remaining combinations of epochs D = {2, 4, 6, 8} and widths W = {1, 30, 60, 90} s.
4. Select the configuration with the most detections, then the fewest false-alarm runs, then a shorter width and finally a later epoch. Only the checkpoint and width carry over. Stage 2 selects the final thresholds.

### Stage 2. Select both thresholds jointly

For each detector, calculate the same uniform grid from its own finite scores. Add the π = 0.999 quantile of its finite **pre-injection** scores and the disable option. The uniform grid has U = 200 intervals and 201 endpoints. NumPy uses linear interpolation. Duplicate values collapse, so the final number of distinct candidates can vary.

For a threshold pair, take the **union** of the two sets of false-alarm runs. With α = 0.25 and N = 12, reject pairs affecting more than three runs. For example, sets {1, 2} and {2, 3} give three affected runs and satisfy the budget. Sets {1, 2} and {3, 4} give four and fail, even though each detector alone satisfies the budget.

Rank feasible pairs in this order. Each step breaks ties left by the preceding steps.

1. Maximize P.
2. Minimize F.
3. Minimize T, taking the earlier branch alert in each detected run.
4. Minimize K.
5. Prefer the higher residual threshold, then the higher LSTM threshold. A disabled branch ranks below any finite threshold for these last two comparisons.

The selected pair can use one detector alone. Positive infinity denotes a disabled candidate during search. The saved JSON uses `null` and the reference CSV uses `disabled`. The budget constrains calibration only. It does not guarantee a test false-positive rate.

## Test evaluation

Compute branch crossings on the full sequence **before** filtering alert times. Preserve state at the window boundary and at injection. A branch already above threshold cannot retrigger until it returns to or below threshold and crosses again. Merge simultaneous crossings into one system event while retaining both source lists.

| Relative time | Per-run decision |
|---|---|
| [−300, 0) s | At least one new alert gives one FP, otherwise one TN. |
| [0, 300) s | At least one new alert gives one TP, otherwise one FN. The earliest such event gives detection delay. |

Use available observations without padding. An event at 0 s is a valid detection with zero delay. An event at 300 s is outside the test window.

### Worked example from the archive

In [reference-events.json](reference-events.json), the seed-23 case `re2tt_ts-order-service_disk_3` has the following event times in seconds.

| JSON key | Alert times | Interpretation |
|---|---|---|
| `history` | [24] | Residual branch detects the fault at 24 s. |
| `lstm` | [−260, 6] | Temporal branch raises a healthy-window alert and later detects the fault at 6 s. |
| `fusion` | [−260, 6, 24] | The merged stream contains three distinct events. |

This case contributes **one FP, one TP and a delay of 6 s**. The alert at 24 s remains in the event log but does not add a second detection. In this case the temporal branch advances the first warning by 18 s relative to the residual branch.

## Reference results

### Calibration outputs for seed 23

All three systems selected epoch 8 and width 1 s. Thresholds below are rounded for readability. Use [thresholds.csv](thresholds.csv) for full precision across all five seeds. The last two columns count **calibration runs out of 12**.

| System | Residual u | LSTM v | P | F |
|---|---:|---:|---:|---:|
| Train Ticket | 32.047127 | 0.998065 | 12 | 1 |
| Online Boutique | disabled | 0.796019 | 12 | 0 |
| Sock Shop | 3.444971 | disabled | 11 | 3 |

### Test outcomes for seed 23

These counts come from the merged event lists in [reference-events.json](reference-events.json). Each test run supplies one healthy window and one fault window.

| System | Runs | TP | FP windows | Healthy alert events | Detected by 30 s | Median delay among detections |
|---|---:|---:|---:|---:|---:|---:|
| Train Ticket | 60 | 56 | 14 | 43 | 26 | 31.5 s |
| Online Boutique | 60 | 60 | 3 | 5 | 46 | 17 s |
| Sock Shop | 60 | 56 | 8 | 13 | 47 | 20 s |
| **Pooled** | **180** | **172** | **25** | **61** | **119** | **21 s** |

The pooled counts give FN = 8 and TN = 155. Recall is 172/180 = 95.6%, precision is 172/197 = 87.3%, FPR is 25/180 = 13.9% and F1 is 344/377 = 0.912. The 61 healthy alert events occurred in 25 distinct windows. Use 25 for FP when computing these metrics.

Two delay summaries happen to equal **21 s** here. The median uses all 172 observed first-alert delays. The time to detect half of all faults is the 90th earliest detection among 180 test faults, counting misses in the denominator. The pooled median is computed from individual delays, not by averaging system medians.

Seeds 24–27 repeat training and calibration on the same split. Five seeds still represent 180 distinct test faults. Earlier exploratory comparisons on RE2 informed the design, so these results do not establish independent validation on a new dataset.

## Troubleshooting

After following the [setup instructions](README.md), run these checks from the repository root.

```sh
python -m unittest -v
python run.py --data data --system tt --seed 23
python verify.py --system tt
```

| Symptom | First check |
|---|---|
| File missing or hash mismatch | Compare the file against [cases.json](cases.json). The runner expects paths such as `data/re2tt/<case-id>.parquet`. Use the snapshot in [download.py](download.py). |
| Different checkpoint or thresholds | Compare `outputs/tt-23/config.json` with the matching system and seed in [thresholds.csv](thresholds.csv). Check whether screening used full calibration streams, the correct initial width and the same CPU environment. |
| Correct counts but different event times | Compare `history` and `lstm` separately in `outputs/tt-23/events.json`. Check reference selection, initial indices, strict upward crossings and state continuity before looking at `fusion`. |
| Different result after changing seeds | [verify.py](verify.py) checks seed 23 only. For other seeds, compare calibration outputs with their own CSV rows. |
| Unexpected output location | By default, output paths are relative to the working directory. Use the same `--output` directory for both the runner and verifier. |

**Changing the protocol.** The values above describe the released RE2 experiment. Changing the calibration size requires coordinated changes to the split in [run.py](run.py), the 12-run checks, the false-alarm limit and the screening cutoff in [calibration.py](calibration.py). Changing sampling frequency also changes the duration represented by sample counts. Refit and recalibrate after changing the protocol, and keep new outputs separate from the seed-23 reference.
