# Step 11 — Production Drift Monitoring

> **TL;DR** — This page is the extended reference for `Step_11` (`Step_11_DriftDetection.py`): what it does, when to run
> it, the command, all 7 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-11.md`; the full pipeline map lives in the repository README.

## What the step does

Compares a baseline predictions CSV against a current one per class: PSI (Population Stability Index), JSD
(Jensen-Shannon divergence), or KL divergence per the `--metric` flag, flags the classes above `--threshold`, and writes
the drift report with the per-class metric table.

## When to run it

In production monitoring — after deployment, on a schedule, comparing the live prediction distribution against the
training-day baseline.

## How to run it

```bash
python Step_11_DriftDetection.py --baseline Experiments/Step1-Training/Run1/Predictions.csv --current Experiments/live_predictions.csv --project Experiments --metric psi --threshold 0.2 --maxSamples 1000
```

Or through the launcher: set `RUN_STEP_11=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                                                                                                               | Content                                                                                                                                                                                                                                           |
|------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Experiments/Step11/ProvidedCurrent/` (explicit `--current`) or `Experiments/Step11-DriftDetection/<run>/` (discovery) | The drift reports (per-class metrics, flagged classes) and figures, one `Drift_<stem>_<metric>_<threshold>/` folder per metric-and-threshold pair holding DriftReport_*.json, PerClassDrift_*.csv, DriftInterpretation_*.txt, and DriftPlot_*.png |

## Flags

| Flag           | Default       | Meaning                                                                                                                                           |
|----------------|---------------|---------------------------------------------------------------------------------------------------------------------------------------------------|
| `--baseline`   | None          | Path to a baseline predictions CSV (optional). If omitted a synthetic baseline may be derived. Use the same CSV format as --current               |
| `--current`    | None          | Path to the current predictions CSV to analyze for drift (optional). If omitted the script will search the project for prediction CSVs to process |
| `--project`    | 'Experiments' | Project folder to store drift reports and figures                                                                                                 |
| `--metric`     | None          | Drift metric to compute: psi (Population Stability Index), jsd (Jensen-Shannon divergence), or kl (Kullback–Leibler)                              |
| `--threshold`  | None          | Action threshold for per-class drift metric; values above this will be flagged (watch = half unless defaults are used)                            |
| `--maxSamples` | 1000          | Maximum number of rows to load from CSV (helps limit memory/time for very large files)                                                            |
| `--dpi`        | 720           | DPI for any saved figures                                                                                                                         |

## Notes and limits

`--metric` selects psi/jsd/kl; `--threshold` is the action line (values above it are flagged); `--maxSamples` bounds the
CSV load. The report names the drifted classes and their magnitudes.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_11_DriftDetection.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_11_DriftDetection.py).
