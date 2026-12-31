# Step 2 — Evaluation & Metrics Aggregation

> Script: [
>
> `Step_2_Evaluate.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_2_Evaluate.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 2 walks every discovered run (tuning experiments, training runs, or both per `--subset`) and evaluates each:
per-class precision/recall/F1, weighted metrics, the confusion matrix, top-1/top-5 accuracy, and the Expected
Calibration Error. The results aggregate into a single CSV consumed by Step 3's visualization and the later analysis
steps. Run discovery covers the Tuning tree, the step-root runs, and the Step* subfolders through
`DiscoverRunDirs(subset=...)` — the same discovery surface Steps 4-14 rely on.

## When to run it

After Step 1 (and after any re-training). Everything downstream reads its outputs.

## How to run it

```bash
python Step_2_Evaluate.py --project Experiments --subset all
```

## Inputs

| Input           | Source                                                     |
|-----------------|------------------------------------------------------------|
| Run directories | `Experiments/Step1-Training/**` — discovered by `--subset` |
| Weights         | each run's `weights/best.pt` (fallback `last.pt`)          |

## Outputs

Per-run metrics rows aggregate into `Experiments/Step2-Evaluation/Evaluation.csv` plus per-run confusion-matrix figures
and the misclassified-sample exports.

## Configuration keys

| Key       | Default — meaning     |
|-----------|-----------------------|
| --project | `Experiments default` |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
