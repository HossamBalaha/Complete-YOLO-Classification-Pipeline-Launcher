# Step 12 — Model Calibration

> **TL;DR** — This page is the extended reference for `Step_12` (`Step_12_ModelCalibration.py`): what it does, when to
> run it, the command, all 6 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-12.md`; the full pipeline map lives in the repository README.

## What the step does

Fits and applies the calibration transforms — temperature scaling, Platt scaling, isotonic regression, histogram
binning, beta calibration, or the identity baseline (none) — to the predictions CSV, and writes the reliability diagrams
and the before/after calibration metrics (ECE among them).

## When to run it

When the downstream decision consumes the probability, not the argmax — thresholds, risk scoring, and selective
prediction all need calibrated probabilities.

## How to run it

```bash
python Step_12_ModelCalibration.py --project Experiments --predictions Experiments/Step1-Training/Run1/Predictions.csv --method temperature --valFraction 0.2 --maxSamples 20000
```

Or through the launcher: set `RUN_STEP_12=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                                                                                                                     | Content                                                                                                                                              |
|------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Experiments/Step12/ProvidedCurrent/` (explicit `--predictions`) or `Experiments/Step12-ModelCalibration/<run>/` (discovery) | Per `Calibration_<stem>_<method>/` folder: the calibrated predictions, the fitted calibrator, the reliability diagrams, and the before/after metrics |

## Flags

| Flag            | Default        | Meaning                                                                                                                                                                                                                             |
|-----------------|----------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--project`     | 'Experiments'  | Project folder to store calibrated outputs and visualizations                                                                                                                                                                       |
| `--predictions` | None           | Path to a predictions CSV with per-sample probabilities and true labels (produced by Step_1/Step_4). This CSV is used to fit calibrators (temperature, isotonic) and to evaluate calibration performance                            |
| `--method`      | None (all six) | Calibration method to apply: temperature, platt, isotonic, histogram, beta, or none. Omit the flag or pass 'all' to run every method; 'temperature' fits a single scalar temperature; 'isotonic' fits per-class isotonic regressors |
| `--valFraction` | 0.2            | Fraction of the provided predictions CSV to hold out for fitting the calibrator when labels are not provided separately. Used to prevent overfitting the calibration transform                                                      |
| `--maxSamples`  | 20000          | Maximum number of samples to use when fitting calibration transforms (limits memory/time)                                                                                                                                           |
| `--dpi`         | 720            | DPI for calibration plots (reliability diagrams, calibration curves)                                                                                                                                                                |

## Notes and limits

`--method` selects temperature/platt/isotonic/histogram/beta/none (a comma-separated list applies each; omitting the
flag or passing 'all' runs every method); `--valFraction` is the fitting fraction; `--maxSamples` bounds the fit. Beta
calibration requires the betacal package (pinned in requirements.txt).

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_12_ModelCalibration.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_12_ModelCalibration.py).
