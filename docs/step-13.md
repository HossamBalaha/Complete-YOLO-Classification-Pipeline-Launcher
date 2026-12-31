# Step 13 — Federated Learning & Privacy

> Script: [
>
> `Step_13_FederatedLearning_and_Privacy.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_13_FederatedLearning_and_Privacy.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 13 simulates federated training: client-partitioned training rounds with federated averaging, plus the
privacy-preserving option (differentially private training in the DP-SGD style) to quantify the utility/privacy
trade-off of the same architecture.

## When to run it

When the data cannot be centralized — the simulation quantifies what federation costs before real deployment.

## How to run it

```bash
python Step_13_FederatedLearning_and_Privacy.py --dataset ./data
```

## Inputs

| Input   | Source                                              |
|---------|-----------------------------------------------------|
| Dataset | `--dataset` root (client partitions derive from it) |

## Outputs

Per-round federated metrics and the privacy-variant comparison under `Experiments/Step13-Federated/`.

## Configuration keys

| Key       | Default — meaning |
|-----------|-------------------|
| --clients | `4 default`       |
| --rounds  | `10 default`      |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
