# Step 9 — Domain Adaptation

> Script: [
>
> `Step_9_DomainAdaptation.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_9_DomainAdaptation.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 9 fine-tunes a trained source model onto a target dataset (the same preparation contract, new domain) and reports
the transfer: the deterministic source baseline, the fine-tuned accuracy, and the delta. Use it to quantify exactly how
much a domain shift costs and how far fine-tuning recovers it.

## When to run it

After a source model exists and a target dataset is at hand.

## How to run it

```bash
python Step_9_DomainAdaptation.py --sourceModel Experiments/Step1-Training/Run1/weights/best.pt --targetData ./target
```

## Inputs

| Input          | Source              |
|----------------|---------------------|
| Source weights | `--sourceModel`     |
| Target dataset | `--targetData` root |

## Outputs

The fine-tuned checkpoint and the transfer report under `Experiments/Step9-DomainAdaptation/`.

## Configuration keys

| Key      | Default — meaning           |
|----------|-----------------------------|
| --epochs | `25 default`                |
| --lr     | `reduced fine-tune default` |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
