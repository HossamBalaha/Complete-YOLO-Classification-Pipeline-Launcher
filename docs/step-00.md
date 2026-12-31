# Step 0 — Dataset Config Generation

> Script: [
>
> `Step_0_GenerateConfig.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_0_GenerateConfig.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 0 scans a raw dataset folder and emits a portable `DatasetConfig.json` describing its layout: the class list,
per-class counts, and a proposed train/val/test split. The emitted config is the explicit-layout contract Step 1
consumes when `--datasetConfig` is supplied, so a dataset prepared once can be re-prepared identically on any machine
without re-scanning.

## When to run it

Before Step 1 whenever the dataset layout is unusual (nested classes, flat single-folder, or a custom mapping) — or
whenever the split must be pinned and reproducible across re-preparations.

## How to run it

```bash
python Step_0_GenerateConfig.py --dataset ./data --output ./data/DatasetConfig.json --splits "train=0.8,val=0.1,test=0.1"
```

## Inputs

| Input            | Source                                         |
|------------------|------------------------------------------------|
| Raw dataset root | `--dataset` — class subfolders, nested or flat |

## Outputs

The script writes `DatasetConfig.json` at the `--output` path (default: inside the dataset root), containing the class
inventory, the file lists, and the resolved split assignments. Worked examples of the format ship at the repository
root — `dataset_config_template.json` (the fill-in template) plus two completed medical examples,
`dataset_config_ct_scan.json` and `dataset_config_iq_othnccd.json` — and `python scripts/VerifyConfig.py` checks all
three against this contract on every run.

## Configuration keys

| Key       | Default — meaning                       |
|-----------|-----------------------------------------|
| --dataset | `raw dataset root to scan`              |
| --output  | `dataset/DatasetConfig.json by default` |
| --splits  | `train=0.8,val=0.1,test=0.1 by default` |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
