# DAJC

Delay-Aware Joint Calibration for microservice fault detection. This repository contains the residual and attention-based LSTM detectors, the single-threshold joint calibration procedure and the evaluation used for RCAEval RE2. [Full experimental settings](PARAMETERS.md) · [Calibration outputs](thresholds.csv) · [Reference alert times](reference-events.json)

## Reproduce the main experiment

Use Python 3.13 in a new virtual environment. The reference environment used Python 3.13.4, NumPy 2.3.0, DuckDB 1.4.3 and PyTorch 2.7.1 on CPU. PyTorch builds and numerical libraries can affect fitted thresholds.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python download.py --data data
python run.py --data data --seed 23
python verify.py
```

The downloader retrieves only metric Parquet files from [RCAEval on Hugging Face](https://huggingface.co/datasets/phamquiluan/RCAEval/tree/8b6c06a7a15bcecdbf70b611a13b789c5925dc17). Check the dataset terms and cite its authors. The manifest lists chronological case IDs, injection times and expected file hashes. A rerun checks existing files before downloading missing ones. Raw data are not bundled.

For a smaller run, pass `--system ss` to download.py, run.py and verify.py. The other system keys are ob and tt. To use existing data, point `--data` to the directory containing re2ss, re2ob and re2tt, with files named after the case IDs, e.g. `re2ss/re2ss_carts_cpu_1.parquet`.

## Outputs

For each system, run.py trains from scratch, chooses a checkpoint, freezes the thresholds in `outputs/<system>-<seed>/config.json` and evaluates the held-out runs. Repeating a run in the same directory replaces its outputs. Use `--output` to select another directory. No local experimental cache or archived thresholds are needed for fitting. The reference files are for comparison only.

Each events.json contains times relative to fault injection in seconds. The history field is the workload-aware residual detector. The lstm field gives temporal alerts. The fusion field deduplicates simultaneous alerts. The verification script compares all three lists with the archived seed-23 run. The pooled reference has 172 detected faults out of 180, 25 flagged healthy windows out of 180 and a median first-alert delay of 21 s among detections. The other 8 faults are misses.

## Scope

The method assumes an initial healthy reference. Calibration uses labeled runs. During test replay, the injection timestamp aligns the evaluation windows and does not reset detector state. Earlier exploratory work used this benchmark, so these results do not establish independent validation. This repository covers DAJC only. It does not reproduce the six external baselines.
