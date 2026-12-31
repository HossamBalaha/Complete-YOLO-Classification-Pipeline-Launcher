# Step 6 — Robustness & Corruption Sweeps

> Script: [
>
> `Step_6_Robustness.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_6_Robustness.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_6`, `STEP6_*`) · Prerequisites: a
> trained model and a prepared dataset root with a test split.

## What it does

Step 6 evaluates the model under controlled input perturbations — gaussian noise, brightness shifts, JPEG
compression, and the rest of the validated list — at several severity levels, so the degradation profile is
explicit rather than assumed. For each discovered run the checkpoint is loaded as a YOLO classification
model and handed to HMB Helpers' `EvaluateModelOnPerturbations`, which applies every requested perturbation
at every requested level to the dataset's test images (bounded by `--maxSamples`), scores the model on the
corrupted copies, and writes the per-perturbation, per-level report into the run's storage folder. The
evaluation also computes a proper unperturbed baseline, so each degradation is measured against the model's
own clean accuracy.

The perturbation list is validated against the 19 built-in types: `gaussian`, `brightness`, `jpeg`,
`speckle`, `saltPepper`, `contrast`, `shotNoise`, `motionBlur`, `downscale`, `occlusion`, `colorJitter`,
`fog`, `snow`, `spatter`, `glassBlur`, `pixelate`, `saturate`, `zoomBlur`, and `shadow`. Unrecognized names
are dropped with an error line, and `all` selects the full list. The severity ladder comes from `--levels`:
the default `5,10,20` reads as gaussian sigma or JPEG quality depending on the type, and `all` runs the
built-in ladder (0.1, 0.2, 0.3, 10, 20, 30, 40, 50).

Discovery defaults to the `Step4-MultiTrial` tree — the multi-trial checkpoints are the usual subjects — and
a `--model` path containing `Step1` switches discovery to the Step 1 runs instead. Each run gets its own
folder under `Step6-Robustness`, so a fleet of checkpoints yields a comparable set of degradation reports.

## When to run it

After a trained model exists ({doc}`Step 4 <step-04>`'s trial weights are the usual input) and the accuracy
target is met — degradation under corruption is what survives deployment. Also before {doc}`Step 7 <step-07>`,
so compression candidates are compared at a known operating point.

## How to run it

```bash
# The default sweep: gaussian, brightness, and jpeg at three levels over 200 test images.
python Step_6_Robustness.py --dataset ./data --model Experiments/Step4-MultiTrial/Trial_001/Training/weights/best.pt

# The full built-in perturbation list at the built-in severity ladder.
python Step_6_Robustness.py --dataset ./data --model Experiments/Step4-MultiTrial/Trial_001/Training/weights/best.pt \
  --perturbations all --levels all

# A targeted pass: salt-and-pepper and contrast at explicit severities, larger sample and batch.
python Step_6_Robustness.py --dataset ./data --model Experiments/Step4-MultiTrial/Trial_001/Training/weights/best.pt \
  --perturbations "saltPepper,contrast" --levels "0.1,0.3,10" --batch 8 --maxSamples 500

# Through the launcher (RUN_STEP_6=1; STEP6_* variables shape the command).
```

## Inputs

| Input       | Source                                                                                                     |
|-------------|------------------------------------------------------------------------------------------------------------|
| Weights     | `--model` checkpoint path, or discovered runs under `Step4-MultiTrial` (a `Step1` path switches discovery) |
| Dataset     | `--dataset` (required) — prepared root; the test split supplies the images                                 |
| Sweep shape | `--perturbations`, `--levels`, `--batch`, `--maxSamples`                                                   |

## Outputs

```text
Experiments/Step6-Robustness/<run>/
 └── …   # The per-perturbation, per-level degradation report, curves, and figures written by
         # EvaluateModelOnPerturbations (accuracy and calibration per corruption and severity)
```

## Configuration keys

| Flag              | Default                            | Meaning                                                                               |
|-------------------|------------------------------------|---------------------------------------------------------------------------------------|
| `--dataset`       | required                           | Prepared dataset root; perturbations hit its test split                               |
| `--model`         | discovery under `Step4-MultiTrial` | Trained weights to evaluate                                                           |
| `--project`       | `Experiments`                      | Project directory receiving the `Step6-Robustness` reports                            |
| `--perturbations` | `gaussian,brightness,jpeg`         | Comma-separated types from the 19 built-ins, or `all`                                 |
| `--levels`        | `5,10,20`                          | Comma-separated severities (type-dependent reading), or `all` for the built-in ladder |
| `--batch`         | `8`                                | Batch size of the batched inference under perturbation                                |
| `--maxSamples`    | `200`                              | Upper bound on test images used                                                       |
| `--dpi`           | `720`                              | Resolution of the saved figures                                                       |

```{note} Level semantics depend on the perturbation
The numeric ladder is interpreted per type — sigma-like for gaussian noise, quality-like for JPEG, fraction-like
for contrast — so one ladder does not mean one severity across types. The built-in `all` ladder mixes small
fractions (0.1-0.3) with integers (10-50) precisely because different types read the numbers differently; check a
type's convention before comparing degradations across types.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
