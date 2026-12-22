# DAJC | RE2 experiment settings

This companion records the settings for the C_single configuration. It contains no raw telemetry, trained models. The thresholds in [thresholds.csv](thresholds.csv) are calibration outputs, not inputs for fitting another system.

## Protocol

For each system (tt = Train Ticket, ob = Online Boutique, ss = Sock Shop), use the chronological split of 18 training, 12 calibration and 60 test runs at 1 Hz. Fit separately per system. Seed 23 is the main run. Seeds 24–27 repeat training and calibration on the same cases. Earlier exploratory comparisons informed the design, so this split does not constitute a fresh independent validation.

## Channel selection and scaling

| Step | Rule |
|---|---|
| Residual model | Fit least squares on healthy training samples. Use current workload, its trailing 30-sample mean including the current sample, an intercept and a hinge at the healthy training median workload. |
| Residual channel selection | After warm-up, pool healthy training observations across runs. Require at least 60 valid values **separately** for the smoothed deviation and the difference of adjacent residual means (latest 10 samples minus preceding 80). The latter is an eligibility check. Only the smoothed deviation enters the residual score. |
| LSTM channel selection | For a channel to qualify for pooling, at least four healthy training runs must each contain at least 60 finite observations. |
| Within-run reference | Require at least 45 valid observations per channel in the 120-sample reference. The residual detector uses the first 120 samples. |
| Initial scales | Take the maximum of the 95th percentile of absolute errors, 0.01 times the healthy training standard deviation of the metric and 1e-8. Use regression errors for the residual branch and deviations from the training median for the LSTM branch. |
| Residual reference and channel scales | Use the 95th percentile of absolute deviations from the reference residual median and the 99th percentile of absolute smoothed deviations on healthy training data after warm-up, respectively. Floor both at 0.05. Average complete 10-sample windows. Require three consecutive deviations on the same channel. |

## Temporal detector

The 32 inputs comprise four features per metric type, in order: CPU, memory, disk I/O, socket count, error, P50 latency, P90 latency and workload. The shared initial scale uses ν = 0.95, ξ = 0.01 and ε₀ = 10⁻⁸. The residual detector additionally uses χ = 0.99 and ε₁ = 0.05. The initialization delay τ is two samples.

1. Build provisional features using the first 120 samples and the initial scales. Assume the first 300 samples are healthy. Compare feature-wise medians of the two 60-sample halves of each candidate starting at 0, 120 or 180 s. Minimize the sum of absolute differences, choosing the latest start on ties.
2. Recompute features using the chosen reference. Floor each initial scale at 20% of the absolute training median and additionally at 1 for socket counts. Reference-center and scale each retained channel before filling gaps with zero. Per metric type, apply sign(y) × ln(1 + |y|) to the maximum, minimum and mean absolute value. Coverage divides the number of retained, currently observed channels by the number eligible in training. Empty groups produce four zeros.
3. Use 32 features at offsets −35, −30, −25, −20, −15, −10, −5 and 0 s. Use a two-layer bidirectional LSTM with 16 units per direction and a 16-unit decoder with additive attention. Initialize decoder states to zero and perform eight updates.
4. Train for eight epochs with Adam, learning rate 0.002, batch size 128 and gradient norm clipping at 2. Use a 5 s training stride and a 1 s inference stride. Label windows by their end time. Class weights are the total training window count divided by twice the respective class count.
5. With a two-sample initialization delay, the first eligible zero-based indices are 122 for residual scoring and 302 for LSTM scoring. Average only available probabilities in the trailing window.

## Calibration and evaluation

Screen epoch 8 without smoothing (width 1 s). If fewer than nine calibration faults are detected, examine remaining combinations of epochs {2, 4, 6, 8} and widths {1, 30, 60, 90} s. For screening, use 201 equally spaced quantile levels including both endpoints plus a disable option. Select the checkpoint and width by maximizing (P, −F, −width, epoch).

For joint calibration, add the 99.9th percentile of finite pre-injection scores per branch. Use linear quantile interpolation, remove duplicate thresholds and allow at most one active threshold per detector. Replay all available post-warm-up calibration records. Accept at most three runs with false alarms out of 12. Maximize detections, minimize false-alarm runs, then minimize total first-alert delay. Resolve remaining ties by fewer enabled branches, then higher residual and LSTM thresholds in that order, ranking disabled thresholds last.

Detect upward crossings on each full score stream before restricting test events to [−300, 0) and [0, 300) s. Do not reset at injection. Count each window once, merge simultaneous crossings and use available observations only. For seed 23, the archived records give 172 detected faults, 25 flagged healthy windows and a median delay of 21 s among detections.

## Implementation

- [Detector features and neural network](detectors.py)
- [Training and chronological replay](run.py)
- [Threshold selection and event generation](calibration.py)

The archived thresholds come from C_single. A disabled branch never raises an alert. The calibration budget does not guarantee a test false-positive rate.
