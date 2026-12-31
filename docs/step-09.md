# Step 9 — Domain Adaptation

> Script: [
>
> `Step_9_DomainAdaptation.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_9_DomainAdaptation.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_9`, `STEP9_*`) · Prerequisites: a
> source checkpoint and a target dataset (with a `test` split for the before/after measurement).

## What it does

Step 9 quantifies exactly what a domain shift costs and how far fine-tuning recovers it. For each source
model it measures the top-1 accuracy on the target dataset's `test` split before adaptation, fine-tunes on
the target data through Ultralytics (a fine-tuning run of `--epochs` epochs at `--imgsz`/`--batch`, written
under the run's `DomainAdapt/` folder), and measures the same split again — so the report carries the
before, the after, and the delta as one verified story.

The source comes from `--sourceModel` (a `.pt` path or a run directory; its weights are located via the
standard `best.pt`-first selection) or, when omitted, from every run discovered under
`<project>/Step1-Training` —
each is adapted in turn. The before/after evaluation walks the target's `test/<class>` folders, predicts
each image, and computes top-1 accuracy (bounded at 500 images). When Ultralytics is unavailable or training
fails, the step falls back to deterministic estimates — a base accuracy derived from the SHA-1 of the target
path (mapped into 0.55-0.85) plus a logarithmic gain capped at 0.2 — and marks the report accordingly.

The written interpretation turns the delta into a decision: at or above +0.02 the judgment is "strong
improvement — integrate after validation"; +0.005 to +0.02 asks for multi-trial validation; within ±0.005
the recommendation is more target data; at or below −0.005 the guidance is do-not-deploy with concrete
checks (label quality, class mapping, lower learning rate, freezing layers). When several runs were adapted,
existing reports are ranked by delta in a comparison table.

## When to run it

After a source model exists ({doc}`Step 1 <step-01>` runs or a named checkpoint) and a target dataset is at
hand — a different scanner, sensor, site, or season. The suggested follow-ups in the report itself are
{doc}`Step 6 <step-06>` and {doc}`Step 2 <step-02>` on the adapted model.

## How to run it

```bash
# Adapt one checkpoint onto a target dataset (5 epochs, batch 8, 224 px by default).
python Step_9_DomainAdaptation.py --sourceModel Experiments/Step1-Training/Run1/weights/best.pt \
  --sourceData ./source --targetData ./target

# Adapt every Step 1 run onto the target domain.
python Step_9_DomainAdaptation.py --sourceData ./source --targetData ./target --project Experiments

# A longer, larger fine-tune.
python Step_9_DomainAdaptation.py --sourceModel Experiments/Step1-Training/Run1/weights/best.pt \
  --sourceData ./source --targetData ./target --epochs 25 --batch 16 --imgsz 224

# Through the launcher (RUN_STEP_9=1; STEP9_* variables shape the command).
```

## Inputs

| Input          | Source                                                                                    |
|----------------|-------------------------------------------------------------------------------------------|
| Source weights | `--sourceModel`, or all runs discovered under `<project>/Step1-Training`                  |
| Source dataset | `--sourceData` (required) — recorded in the report                                        |
| Target dataset | `--targetData` (required) — the fine-tuning data; its `test` split is the measuring stick |

## Outputs

```text
Experiments/Step9/<run>/
 ├── AdaptationReport.json   # sourceModel, targetData, epochs/imgsz/batch, beforeACC, afterACC
 ├── DomainAdapt/            # The Ultralytics fine-tuning run (weights/, args.yaml, curves)
 ├── Interpretation.txt      # The delta analysis, decision thresholds, and actionable checklist
 ├── Interpretation.json     # The machine-readable judgment and recommended actions
 └── Interpretation.png      # Before-vs-after accuracy bars
```

## Configuration keys

| Flag            | Default                           | Meaning                                         |
|-----------------|-----------------------------------|-------------------------------------------------|
| `--sourceModel` | discovery under `Step1-Training/` | Source weights to adapt (file or run directory) |
| `--sourceData`  | required                          | Source dataset path (recorded in the report)    |
| `--targetData`  | required                          | Target dataset to fine-tune on                  |
| `--epochs`      | `5`                               | Fine-tuning epochs                              |
| `--project`     | `Experiments`                     | Project directory receiving the `Step9` outputs |
| `--batch`       | `8`                               | Fine-tuning batch size                          |
| `--imgsz`       | `224`                             | Fine-tuning input size                          |
| `--dpi`         | `720`                             | Resolution of the interpretation figure         |

```{tip} Read the confidence field before acting
`Interpretation.json` carries a `confidence` indicator reflecting whether real training and evaluation ran. When
the deterministic fallback produced the numbers (Ultralytics unavailable), the before/after values are synthetic
estimates — treat them as a scaffold for the workflow, not as measured transfer, and re-run where the stack is
installed.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
