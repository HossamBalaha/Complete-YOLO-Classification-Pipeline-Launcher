# Step 6 — Robustness & Corruption Sweeps

> Script: [
>
> `Step_6_Robustness.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_6_Robustness.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 6 evaluates the model under controlled input perturbations — gaussian noise, brightness, JPEG compression, and the
rest of the validated list — at several severity levels, delegating to HMB's `EvaluateModelOnPerturbations`. Accuracy
and calibration are reported per perturbation and level, so the robustness profile is explicit rather than assumed.

## When to run it

After a trained model exists (Step 4's trial weights are the usual input).

## How to run it

```bash
python Step_6_Robustness.py --dataset ./data --model Experiments/Step4/Trial_001/training/weights/best.pt
```

## Inputs

| Input   | Source                             |
|---------|------------------------------------|
| Weights | `--model` path                     |
| Dataset | `--dataset` root (test split used) |

## Outputs

Per-perturbation CSVs, curves, and the interpretation report under `Experiments/Step6-Robustness/`.

## Configuration keys

| Key             | Default — meaning                  |
|-----------------|------------------------------------|
| --perturbations | `gaussian,brightness,jpeg default` |
| --levels        | `per-method`                       |
| --maxSamples    | `200 default`                      |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
