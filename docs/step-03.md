# Step 3 — Result Visualization

> Script: [
>
> `Step_3_Visualize.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_3_Visualize.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_3`, `STEP3_VIZ_*`) · Prerequisites:
> the aggregated evaluation CSV of {doc}`Step 2 <step-02>`.

## What it does

Step 3 renders the scale-versus-metric bubble plot from the Step 2 CSV: every run becomes one bubble,
positioned by its `TestWeighted Average` metric on the x-axis and its model scale tier on the y-axis, sized
by top-1 accuracy, and colored by hyperparameter config. The plot carries the performance-tier zones (low/medium/high
bands across the metric range) and the concentration-peak band marking the densest metric
cluster, so a fleet of tuning runs collapses into one readable accuracy-versus-size picture.

The scale tier comes from `ExtractClassificationScale`, which strips the file extension and the `-cls` task
suffix and then matches the trailing scale letter of the stem (`yolo11m` → `m` → Medium). The token match
matters: a substring scan over the full filename — the approach of the generic HMB helper — misclassifies
`-cls` names because the suffix itself contains the letters `s` and `l`. The config name comes from
`ExtractConfigName`, the run-name part after the first underscore, which is exactly the hyperparameter-set
label Step 1 baked into tuning run names.

Plotting is delegated to `GenerateGenericBubblePlot` with `performanceZones` and `concentrationPeak`
enabled; the target metric column is fixed to `TestWeighted Average`, the prefixed weighted-average column
the Step 2 CSV carries. When the CSV lives in a `Step2-Evaluation` folder, the figure lands in a sibling
`Step3-Bubble` folder; otherwise it lands in a `Step3-Bubble` folder beside the CSV.

## When to run it

After {doc}`Step 2 <step-02>`, once the evaluation CSV exists — typically after a tuning sweep or a batch of
training runs worth comparing.

## How to run it

```bash
# Plot Step 2's default output (the figure lands in Experiments/Step3-Bubble/).
python Step_3_Visualize.py --csv Experiments/Step2-Evaluation/EvaluationResults.csv

# Explicit output path, figure size, and resolution.
python Step_3_Visualize.py --csv Experiments/Step2-Evaluation/EvaluationResults.csv \
  --output Experiments/ScaleVsMetric.png --figsize 14x10 --dpi 720

# Through the launcher (RUN_STEP_3=1; STEP3_VIZ_CSV/FIGSIZE/DPI shape the command).
```

## Inputs

| Input              | Source                                                             |
|--------------------|--------------------------------------------------------------------|
| Aggregated metrics | `--csv` (required) — the `EvaluationResults.csv` written by Step 2 |

## Outputs

```text
Experiments/Step3-Bubble/
 └── BubblePlot.png   # Scale vs weighted-average metric, bubble size = top-1 accuracy, color = config
```

When `--output` is omitted, the `Step3-Bubble` folder is created beside the CSV's parent (or as its sibling
when the CSV sits in `Step2-Evaluation`), and the figure is written as `BubblePlot.png`.

## Configuration keys

| Flag        | Default                         | Meaning                                               |
|-------------|---------------------------------|-------------------------------------------------------|
| `--csv`     | required                        | Path to the evaluation results CSV produced by Step 2 |
| `--output`  | `BubblePlot.png` beside the CSV | Output path for the generated figure                  |
| `--figsize` | `12x6`                          | Figure size as `WIDTHxHEIGHT` in inches               |
| `--dpi`     | `720`                           | Resolution of the saved figure                        |

```{note} The x-axis metric is fixed
The plot always reads the `TestWeighted Average` column; there is no flag to switch metrics. Evaluate Step 2 on the
test split (its default) when you intend to plot — a val-split or renamed CSV without that column makes the script
exit with the list of the columns it did find.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
