# Step 5 — Explainability (Grad-CAM Family)

> Script: [
>
> `Step_5_Explainability.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_5_Explainability.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 5 produces saliency maps over a balanced, class-representative image sample using the `CAMExplainerPyTorch` from
HMB Helpers — the supported CAM list (gradcam, gradcampp, xgradcam, eigencam, layercam, scorecam, ablationcam) is
validated at the CLI. Balanced class sampling comes from `GroupImagesByClass` and `SelectBalancedImages` (HMB 0.8.0's
`HMB.ImagesHelper`).

## When to run it

After Step 4 (or Step 1) — it explains the best checkpoint's decisions.

## How to run it

```bash
python Step_5_Explainability.py --project Experiments --techniques gradcam,eigencam
```

## Inputs

| Input   | Source                                      |
|---------|---------------------------------------------|
| Weights | discovered run weights or `--model`         |
| Images  | dataset root — balanced per-class selection |

## Outputs

Per-technique saliency overlays under `Experiments/Step5-Explainability/` plus the top-N summary JSON.

## Configuration keys

| Key          | Default — meaning |
|--------------|-------------------|
| --techniques | `gradcam default` |
| --maxSamples | `20 default`      |
| --topN       | `5 default`       |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
