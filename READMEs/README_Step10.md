# Step 10 — Fairness and Subgroup Bias Analysis

> **TL;DR** — This page is the extended reference for `Step_10` (`Step_10.py`): what it does, when to run it, the
> command, all 3 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-10.md`; the full pipeline map lives in the repository README.

## What the step does

Takes the predictions CSV (with the subgroup column), computes the per-subgroup metric table (accuracy, precision,
recall per group), the disparity ratios between the best and worst group, and writes the disparity figure and the
fairness report.

## When to run it

Whenever the dataset carries identifiable subgroups and the model's per-group behavior matters — before any deployment
that touches people.

## How to run it

```bash
python Step_10_FairnessX.py --predictions Experiments/Step2/EvaluationResults_with_groups.csv --project Experiments --dpi 720
```

Or through the launcher: set `RUN_STEP_10=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the exact command first.

## Outputs

| Artifact              | Content                                                                       |
|-----------------------|-------------------------------------------------------------------------------|
| `Experiments/Step10/` | The per-subgroup metrics table, the disparity figure, and the fairness report |

## Flags

| Flag            | Default       | Meaning                                                                                                                                                                                                                                                                                                                                                                                                |
|-----------------|---------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--predictions` | None          | Path to a per-image predictions CSV produced by Step_1_Train (when --savePredictions) or Step_4/Step_2. If omitted the script will attempt to discover per-run predictions CSVs under Step9. Expected columns include image, trueClassIndex/trueClassName, predictedClassIndex/predictedClassName and a 'probabilities' JSON column. This CSV is the primary input for subgroup and disparity analysis |
| `--project`     | 'Experiments' | Project directory used to store fairness reports and visualizations                                                                                                                                                                                                                                                                                                                                    |
| `--dpi`         | 720           | DPI for output figures                                                                                                                                                                                                                                                                                                                                                                                 |

## Notes and limits

The predictions CSV needs the subgroup column; `--dpi` controls the figure resolution. The disparity report names the
worst-served group explicitly so the next action is unambiguous. The script is Step_10_FairnessX.py — the launcher and
this README reference that exact name.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_10.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_10.py).
