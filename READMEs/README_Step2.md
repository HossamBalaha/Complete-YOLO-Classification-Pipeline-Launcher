# Step 2 — Evaluation and Metrics Aggregation

> **TL;DR** — This page is the extended reference for `Step_2` (`Step_2_Evaluate.py`): what it does, when to run it, the
> command, all 9 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-02.md`; the full pipeline map lives in the repository README.

## What the step does

Walks the run directories produced by Step 1 (or the tuning sweep), evaluates each model, and aggregates the per-run
metrics into one CSV. With `--ece` the pass also computes the expected calibration error; with `--exportFailures` it
exports the misclassified images for review; with `--heavy` it enables the extended metrics set.

## When to run it

After every training or tuning round, and before any step that ranks or consumes run metrics (Steps 3 and 4; the
prediction-consumer steps 10-12 read the run artifacts it scores).

## How to run it

```bash
python Step_2_Evaluate.py --project Experiments --subset tuning --split test --outputFileName EvaluationResults.csv
```

Or through the launcher: set `RUN_STEP_2=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                                             | Content                                               |
|------------------------------------------------------|-------------------------------------------------------|
| `Experiments/Step2-Evaluation/EvaluationResults.csv` | The per-run metrics table every ranking step consumes |
| `EvaluationSummary.json`                             | The machine-readable evaluation summary               |
| `EvaluationFigures/`                                 | The per-run figures (confusion matrices, curves)      |

## Flags

| Flag               | Default                 | Meaning                                                                                                                                                                                              |
|--------------------|-------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--project`        | 'Experiments'           | Project directory containing experiment runs. Step_2_Evaluate.py will scan run subfolders (and Tuning) to find weights and args.yaml. Use this to target a specific project when aggregating metrics |
| `--subset`         | 'tuning'                | Which runs to evaluate: 'tuning' inspects Tuning/*, 'runs' inspects top-level run folders, 'all' searches both. Controls the search scope used by utils.DiscoverRunDirs                              |
| `--split`          | 'test'                  | Dataset split to evaluate on (test or val). The evaluation code will look under the dataset root for the chosen split folder                                                                         |
| `--outputFileName` | 'EvaluationResults.csv' | Filename for the aggregated evaluation CSV written under the project folder. Contains per-run metrics (Weighted Average, Top-1, etc.) used by Step_3 visualization                                   |
| `--failFast`       | off by default          | Stop the evaluation run on the first error encountered. Useful during debugging, but for production runs leave unset to collect all available results                                                |
| `--figuresDir`     | 'EvaluationFigures'     | Directory name (under each run folder) to save confusion matrix, ROC and PRC figures. If omitted the default 'EvaluationFigures' is used                                                             |
| `--heavy`          | off by default          | Enable heavy evaluation: compute per-class metrics, calibration curves and additional figures. This increases runtime but provides richer diagnostic outputs                                         |
| `--exportFailures` | off by default          | Export misclassified samples for inspection into Failures_<split>.csv under each run. Useful for qualitative error analysis                                                                          |
| `--ece`            | off by default          | Compute Expected Calibration Error (ECE) when probability vectors are available in predictions. Requires the model to emit per-class probabilities (Ultralytics classification)                      |

## Notes and limits

`--subset` selects which run family to walk (single runs or the tuning sweep); `--split` selects the evaluation split;
`--failFast` stops at the first failing run so a broken run does not poison the aggregate.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_2_Evaluate.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_2_Evaluate.py).
