# Step 3 — Result Visualization

> Script: [
>
> `Step_3_Visualize.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_3_Visualize.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 3 renders the scale-vs-metric bubble plot: each run's model scale (extracted precisely from the identifier —
Nano/Small/Medium/Large/XLarge) against the weighted average metric, sized by top-1 accuracy and colored by
hyperparameter config, with performance-tier zones. The scale extraction uses `ExtractClassificationScale`, which
isolates the stem's scale letter — the HMB substring scan misclassifies `-cls` names because the suffix itself contains
`s` and `l`.

## When to run it

After Step 2 — it plots that step's aggregated CSV.

## How to run it

```bash
python Step_3_Visualize.py --project Experiments
```

## Inputs

| Input              | Source                                        |
|--------------------|-----------------------------------------------|
| Aggregated metrics | `Experiments/Step2-Evaluation/Evaluation.csv` |

## Outputs

`Experiments/Step3-Bubble/BubblePlot.png`.

## Configuration keys

| Key          | Default — meaning     |
|--------------|-----------------------|
| --project    | `Experiments default` |
| --figureSize | `(12, 12) default`    |
| --dpi        | `300 default`         |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
