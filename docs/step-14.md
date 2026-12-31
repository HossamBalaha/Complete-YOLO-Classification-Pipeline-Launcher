# Step 14 — Continual Learning

> Script: [
>
> `Step_14_ContinualLearning.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_14_ContinualLearning.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 14 extends a trained classifier with new classes incrementally — replay-buffered training against catastrophic
forgetting — and reports the accuracy trajectory over the old classes, the new classes, and the joint set, so the cost
of incremental growth is measured rather than assumed.

## When to run it

After a base model exists and additional class data arrives.

## How to run it

```bash
python Step_14_ContinualLearning.py --dataset ./data --newClassesDir ./extra
```

## Inputs

| Input       | Source                 |
|-------------|------------------------|
| Base model  | discovered run weights |
| New classes | `--newClassesDir`      |

## Outputs

The incremental checkpoints and the forgetting-trajectory report under `Experiments/Step14-Continual/`.

## Configuration keys

| Key      | Default — meaning |
|----------|-------------------|
| --epochs | `20 default`      |
| --replay | `on default`      |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
