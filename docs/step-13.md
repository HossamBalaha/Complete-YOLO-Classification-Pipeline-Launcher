# Step 13 — Federated Learning & Privacy

> Script: [
>
> `Step_13_FederatedLearning_and_Privacy.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_13_FederatedLearning_and_Privacy.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_13`, `STEP13_*`) · Prerequisites:
> per-client labeled dataset folders and a resolvable base model.

## What it does

Step 13 is the federated evaluation and privacy-accounting scaffold: it measures how a shared base model
serves each client silo before any real cross-site protocol is built. For every client folder under
`--clientsDir` it computes the top-1 accuracy of the base model over that client's labeled images (class
subfolders, capped at `--maxSamples` per client; a flat, unlabeled folder is counted but flagged as not
evaluable), and the per-client results roll up into a sample-weighted global accuracy. No local training
rounds or weight averaging are executed — `GlobalAccPerRound` reports the initial weighted average across
the requested `--rounds`, with `--rounds` and `--localEpochs` recorded as the simulation shape the report
describes.

The base model resolves through a fallback chain: an existing `--model` path first; otherwise the top run of
{doc}`Step 2 <step-02>`'s summary (`Step2-Evaluation/EvaluationSummary.json`, its `topByTop1` list) matched
against the project's discovered runs; otherwise the first run under `Step1-Training`. The step exits with a
clear error when nothing resolves — it does not silently fabricate a model.

With `--dp`, the report gains the differential-privacy accounting block: the per-round `--epsilon`, the
`--delta`, and the composed epsilon (the per-round value times the rounds, under simple additive
composition — the report itself notes that a tight accountant should be used for real deployments). The
run lands under `Step13/Federated_Eval_<UTC timestamp>/` (or `--output`), carrying `FederatedReport.json`
and a human-readable `Interpretation.txt` with the per-client table and the per-round global line.

## When to run it

When the data cannot be centralized — the scaffold answers what a shared model currently achieves per silo,
and what privacy budget a federated schedule would spend, before any real federation is built.

## How to run it

```bash
# Evaluate the best model (from Step 2's summary) across four client folders.
python Step_13_FederatedLearning_and_Privacy.py --project Experiments --clientsDir ./clients --maxSamples 500

# An explicit base model with the privacy accounting enabled.
python Step_13_FederatedLearning_and_Privacy.py --project Experiments --clientsDir ./clients \
  --model Experiments/Step4-MultiTrial/Trial_001/Training/weights/best.pt \
  --rounds 5 --localEpochs 1 --dp --epsilon 1.0 --delta 1e-5

# Through the launcher (RUN_STEP_13=1; STEP13_* variables shape the command).
```

## Inputs

| Input             | Source                                                                                   |
|-------------------|------------------------------------------------------------------------------------------|
| Client datasets   | `--clientsDir` — one folder per client, each holding class subfolders of labeled images  |
| Base model        | `--model` checkpoint, or the top of Step 2's evaluation summary, or the first Step 1 run |
| Evaluation budget | `--maxSamples` — per-client cap on evaluated images                                      |

## Outputs

```text
Experiments/Step13/Federated_Eval_<YYYYmmddTHHMMSSZ>/
 ├── FederatedReport.json   # Run, BaseModel (+ size), Clients[] (Id, NumSamples, BaselineAcc),
 │                          #   Rounds, LocalEpochs, GlobalAccPerRound, and the Privacy block with --dp
 └── Interpretation.txt     # The per-client summary, the per-round global line, and the privacy accounting
```

## Configuration keys

| Flag            | Default                  | Meaning                                           |
|-----------------|--------------------------|---------------------------------------------------|
| `--project`     | `Experiments`            | Project folder receiving the `Step13` reports     |
| `--clientsDir`  | required for evaluation  | Directory of per-client labeled dataset folders   |
| `--rounds`      | `5`                      | Federated rounds reported in the simulation shape |
| `--localEpochs` | `1`                      | Local epochs per client per round (informational) |
| `--model`       | discovered               | Base model weights evaluated per client           |
| `--dp`          | off                      | Enable the differential-privacy accounting block  |
| `--epsilon`     | `1.0`                    | Per-round epsilon reported when `--dp` is set     |
| `--delta`       | `1e-5`                   | Delta reported when `--dp` is set                 |
| `--maxSamples`  | `500`                    | Per-client evaluation cap                         |
| `--output`      | `<project>/Step13/<run>` | Output folder override                            |

```{note} This is an evaluation scaffold, not a training loop
The script evaluates the shared base model on each client and reports the weighted global accuracy — it does not
run local training or federated averaging. Use the per-client baseline table to see how far a single centralized
model already travels across silos, and the DP block to budget the privacy cost of a planned federated schedule;
the real cross-site training is out of this step's scope.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
