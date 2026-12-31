# Step 12 — Model Calibration

> Script: [
>
> `Step_12_ModelCalibration.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_12_ModelCalibration.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_12`, `STEP12_*`) · Prerequisites: a
> predictions CSV with per-sample probabilities and true labels.

## What it does

Step 12 fits and compares calibration transforms so the confidence a deployed model reports matches its
observed accuracy. It works purely on a predictions CSV — no weights are loaded — which makes it a post-hoc
pass over the exported probability vectors of any run.

Six methods are supported, selected through `--method`: `temperature` (a single scalar fitted by minimizing
negative log-likelihood over a grid), `platt` (multinomial logistic regression over the probability
vectors), `isotonic` (a per-class one-vs-rest isotonic regressor), `histogram` (10-bin empirical binning),
`beta` (beta calibration over the top-label confidence, via the pinned `betacal` 1.1.0 package), and `none`
(the identity baseline). Omitting the flag — or passing `all` — runs every method. The CSV is loaded through
the shared predictions loader; when it carries no explicit probability vectors, they are synthesized from
the predicted index and confidence, so a predictions export without probabilities still calibrates (with the
caveat that synthesized one-hot-like vectors carry no real uncertainty structure).

Each method holds out `--valFraction` of the rows (stratified) to fit against, applies the transform to the
whole file, and reports log loss and the Expected Calibration Error (15 bins) before and after. A judgment
follows from fixed heuristics: Accept when the relative log-loss improvement reaches 1% or the absolute ECE
improvement reaches 0.002, Reject when neither moves, ManualReview otherwise. Every method folder receives
the fitted calibrator as a pickle, the calibrated CSV (new `probs_calibrated` and
`predictedClassIndex_calibrated` columns), the reliability diagram with the ECE annotation, before/after
confusion matrices, the correct/incorrect per-class figure, the metrics comparison CSV, and the
interpretation text.

With `--predictions` supplied the outputs land under `Step12/ProvidedCurrent`; otherwise the step discovers
runs under `Step4-MultiTrial/` and processes every CSV with "prediction" in the filename under
`Step12-ModelCalibration/<run>`.

## When to run it

After {doc}`Step 2 <step-02>`'s prediction exports — calibration belongs on the final configuration,
whenever the downstream decision consumes the probability rather than the argmax (thresholds, risk scoring,
selective prediction).

## How to run it

```bash
# Calibrate one predictions CSV with temperature scaling.
python Step_12_ModelCalibration.py --predictions Experiments/Step1-Training/Run1/Predictions.csv --method temperature

# Compare every method on the same file (the full battery).
python Step_12_ModelCalibration.py --predictions Experiments/Step1-Training/Run1/Predictions.csv --method all

# A comma-separated selection with an explicit hold-out fraction and row cap.
python Step_12_ModelCalibration.py --predictions Experiments/Step1-Training/Run1/Predictions.csv \
  --method temperature,isotonic --valFraction 0.2 --maxSamples 20000

# Through the launcher (RUN_STEP_12=1; STEP12_* variables shape the command).
```

## Inputs

| Input              | Source                                                                                                                                                                             |
|--------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Predictions CSV    | `--predictions` — per-sample probabilities and true labels (Step 1's `--savePredictions`, Step 2, or Step 4 exports), or discovered prediction CSVs under `Step4-MultiTrial/` runs |
| Fit/hold-out split | `--valFraction` — the stratified fraction held out for fitting                                                                                                                     |

## Outputs

```text
Experiments/Step12/ProvidedCurrent/                  # With --predictions
 └── Calibration_<stem>_<method>/                    # One folder per file x method
     ├── Calibrator_<Method>.pkl                     # The fitted calibrator (pickle)
     ├── Calibrated_<Method>.csv                     # The CSV plus probs_calibrated / predictedClassIndex_calibrated
     ├── CalibrationPlot_<Method>.png                # The reliability diagram (before vs after, ECE annotated)
     ├── CorrectIncorrectPerClass_<Method>.png       # Correct/incorrect counts per class, before and after
     ├── CMs/CM_Before_<Method>.pdf                  # Confusion matrix before calibration
     ├── CMs/CM_After_<Method>.pdf                   # Confusion matrix after calibration
     ├── MetricsComparison_<Method>.csv              # Every metric, before and after
     ├── CalibrationReport.json                      # The machine-readable summary and judgment
     └── CalibrationInterpretation.txt               # The method guide and the judgment reading

Experiments/Step12-ModelCalibration/<run>/…          # Discovered-run mode: the same layout per run
```

## Configuration keys

| Flag            | Default                             | Meaning                                                                                            |
|-----------------|-------------------------------------|----------------------------------------------------------------------------------------------------|
| `--project`     | `Experiments`                       | Project folder receiving the calibration outputs                                                   |
| `--predictions` | discovery under `Step4-MultiTrial/` | Predictions CSV with probabilities and true labels                                                 |
| `--method`      | all six methods                     | One of `temperature`, `platt`, `isotonic`, `histogram`, `beta`, `none` — or a comma-separated list |
| `--valFraction` | `0.2`                               | Stratified fraction held out for fitting the calibrator                                            |
| `--maxSamples`  | `20000`                             | Maximum samples used when fitting                                                                  |
| `--dpi`         | `720`                               | Resolution of the reliability and calibration figures                                              |

```{note} Beta calibration needs the pinned package
The `beta` method imports `betacal`, pinned to 1.1.0 in `requirements.txt`. When the package is missing the method
records the error in its report and falls back to the uncalibrated probabilities — check the method folder's
report before trusting a beta result on a fresh environment.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
