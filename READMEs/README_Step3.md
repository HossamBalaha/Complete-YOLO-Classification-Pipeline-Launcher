# Step 3 — Scale-vs-Metric Bubble Plot

> **TL;DR** — This page is the extended reference for `Step_3` (`Step_3_Visualize.py`): what it does, when to run it,
> the command, all 4 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-03.md`; the full pipeline map lives in the repository README.

## What the step does

Reads the evaluation CSV produced by Step 2 and renders the scale-versus-metric bubble plot: each run's test
weighted-average metric against its model scale tier (Nano to XLarge), bubble-sized by top-1 accuracy and colored by
hyperparameter config, so the accuracy/size trade-off is visible in one figure.

## When to run it

After Step 2, when the catalog sweep has produced a table of models to compare.

## How to run it

```bash
python Step_3_Visualize.py --csv Experiments/Step2-Evaluation/EvaluationResults.csv --output Experiments/ScaleVsMetric.png --figsize 12x6 --dpi 720
```

Or through the launcher: set `RUN_STEP_3=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                                  | Content                                                                                                                             |
|-------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|
| `Experiments/Step3-Bubble/BubblePlot.png` | Written to --output; by default a `Step3-Bubble/` folder beside the CSV (a sibling of `Step2-Evaluation/` when the CSV lives there) |

## Flags

| Flag        | Default  | Meaning                                                                                                    |
|-------------|----------|------------------------------------------------------------------------------------------------------------|
| `--csv`     | required | Path to the evaluation results CSV file produced by Step 2 (EvaluationResults.csv)                         |
| `--output`  | None     | Optional output path for the generated figure. If omitted the script writes BubblePlot.png next to the CSV |
| `--figsize` | '12x6'   | Figure size as WIDTHxHEIGHT in inches (e.g., 14x10). Controls the output image aspect ratio and detail     |
| `--dpi`     | 720      | DPI (dots per inch) for the saved figure (higher = larger file and better quality)                         |

## Notes and limits

`--figsize` is WIDTHxHEIGHT; `--dpi` controls the saved resolution. The target metric column is the test weighted
average; the plot reads the CSV columns directly, so it stays correct when Step 2 adds columns.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_3_Visualize.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_3_Visualize.py).
