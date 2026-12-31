# Step 10 — Fairness & Subgroup Analysis

> Script: [
>
> `Step_10_FairnessX.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_10_FairnessX.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 10 computes per-subgroup performance (the `group` column of the predictions CSV — demographic or any partition of
the test set) and the disparity between the best and worst group. The guarded contract returns `None` cleanly when no
predictions path is supplied; group accuracy and counts come from `Step10DeterministicGroupMetrics`.

## When to run it

After Step 2's prediction exports exist — bias verification belongs at the end of every modeling change.

## How to run it

```bash
python Step_10_FairnessX.py --project Experiments
```

## Inputs

| Input           | Source                                                        |
|-----------------|---------------------------------------------------------------|
| Predictions CSV | `Experiments/Step2-Evaluation/` exports with a `group` column |

## Outputs

The group-metrics report (accuracy, counts, disparity) under `Experiments/Step10-Fairness/`.

## Configuration keys

| Key      | Default — meaning              |
|----------|--------------------------------|
| --groups | `auto from the CSV by default` |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
