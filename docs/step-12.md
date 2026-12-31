# Step 12 — Model Calibration

> Script: [
>
> `Step_12_ModelCalibration.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_12_ModelCalibration.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 12 fits and compares calibration methods — temperature scaling, isotonic regression, and beta calibration (betacal
1.1.0) — reporting ECE before and after so the confidence a deployed model reports matches its observed accuracy.
Reliability diagrams accompany the numbers.

## When to run it

After Step 2's prediction exports — calibration belongs on the final configuration.

## How to run it

```bash
python Step_12_ModelCalibration.py --model Experiments/Step1-Training/Run1/weights/best.pt --method temperature
```

## Inputs

| Input            | Source                            |
|------------------|-----------------------------------|
| Predictions      | Step 2 CSV exports                |
| Model (optional) | `--model` for temperature scaling |

## Outputs

Per-method calibration reports and reliability curves under `Experiments/Step12-Calibration/`.

## Configuration keys

| Key | Default — meaning |
|-----|-------------------|

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
