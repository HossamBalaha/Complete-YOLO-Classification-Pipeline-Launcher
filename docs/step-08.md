# Step 8 — Active Learning Simulation

> Script: [
>
> `Step_8_ActiveLearning.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_8_ActiveLearning.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 8 simulates the human-in-the-loop selection workflow: starting from a labeled seed set, it scores the unlabeled
pool by model entropy (the most-uncertain samples first — the shipped selection is descending-entropy), optionally
diversifies the batch through embedding clustering, and steps the budget forward. The fallback (no model) is a
deterministic hash-based selection so the simulation is reproducible without weights.

## When to run it

Anytime after a first model exists; useful before labeling budgets are spent for real.

## How to run it

```bash
python Step_8_ActiveLearning.py --dataset ./data --budget 100
```

## Inputs

| Input            | Source                          |
|------------------|---------------------------------|
| Pool             | dataset root, unlabeled portion |
| Model (optional) | discovered weights or `--model` |

## Outputs

The selection history and per-round reports under `Experiments/Step8-ActiveLearning/`.

## Configuration keys

| Key               | Default — meaning |
|-------------------|-------------------|
| --budget          | `100 default`     |
| --rounds          | `5 default`       |
| --selectBatchSize | `8 default`       |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
