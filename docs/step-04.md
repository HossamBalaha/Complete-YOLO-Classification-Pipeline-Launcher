# Step 4 — Multi-Trial Statistical Validation

> Script: [
>
> `Step_4_MultiTrial.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_4_MultiTrial.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 4 repeats the full training N times (`--numTrials`) with independent dataset re-preparation and seeds, then
aggregates mean metrics with confidence intervals and writes the weighted-metrics CSV. The multi-trial protocol is what
separates a trustworthy reported number from a single lucky seed.

## When to run it

After Step 1 converges on a configuration worth validating.

## How to run it

```bash
python Step_4_MultiTrial.py --dataset ./data --numTrials 5
```

## Inputs

| Input   | Source                                       |
|---------|----------------------------------------------|
| Dataset | `--dataset` raw root (re-prepared per trial) |
| Model   | `--model` seed identifier (resolver applies) |

## Outputs

Each trial writes `Experiments/Step4/Trial_NNN/` (training weights + args); the aggregate lands in `WeightedMetrics.csv`
beside them.

## Configuration keys

| Key         | Default — meaning |
|-------------|-------------------|
| --numTrials | `5 default`       |
| --epochs    | `50 default`      |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
