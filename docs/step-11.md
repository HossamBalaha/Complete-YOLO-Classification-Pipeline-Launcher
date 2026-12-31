# Step 11 — Drift Detection

> Script: [
>
> `Step_11_DriftDetection.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_11_DriftDetection.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 11 compares a baseline predictions distribution against a current one through three statistics — PSI (population
stability), JSD (Jensen-Shannon), and KL divergence — at the global level and per class, flagging thresholds per the
validated `--metric`/`--threshold` surface. It is the production monitoring companion to a deployed classifier.

## When to run it

With two prediction snapshots (baseline vs. current) from the same model pipeline.

## How to run it

```bash
python Step_11_DriftDetection.py --baseline Experiments/Step2-Evaluation/base.csv --current Experiments/Step2-Evaluation/curr.csv
```

## Inputs

| Input        | Source                          |
|--------------|---------------------------------|
| Baseline CSV | `--baseline` predictions export |
| Current CSV  | `--current` predictions export  |

## Outputs

The drift report (global + per-class statistics and the threshold verdicts) under `Experiments/Step11-Drift/`.

## Configuration keys

| Key         | Default — meaning |
|-------------|-------------------|
| --threshold | `metric default`  |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
