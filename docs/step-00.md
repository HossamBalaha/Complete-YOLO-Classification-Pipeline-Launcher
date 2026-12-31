# Step 0 — Dataset Config Generation

> Script: [
>
> `Step_0_GenerateConfig.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_0_GenerateConfig.py)
> · Configuration: the CLI flags below (launcher variable `RUN_STEP_0`) · Prerequisites: a raw dataset
> folder — class subfolders, nested classes, or a pre-split `train`/`val`/`test` layout.

## What it does

Step 0 scans a raw dataset folder and emits a portable `DatasetConfig.json` describing its layout: the class
list, the per-class file lists and counts, and a proposed train/val/test split. The scan itself is delegated
to the `GenericImagesDatasetHandler` from HMB Helpers 0.8.0, which auto-detects the folder structure and
class mapping — nested class folders, a flat single-folder layout, and a pre-split layout are all accepted.

The handler first probes for a pre-split structure using the names from `--preSplitNames` (default
`train,val,test`). When a pre-split layout is detected, the script applies no splitting at all — the config
simply records the files where they already live. Otherwise the split ratios come from `--splits` (parsed
from the `train=0.8,val=0.1,test=0.1` form and validated to sum to 1.0), or, when omitted, from the built-in
default strategy of 70% train, 15% val, 15% test. Classes below the `--minSamples` floor are dropped from
the config, so an extreme imbalance surfaces at configuration time instead of mid-training.

The emitted config is the explicit-layout contract Step 1 consumes when `--datasetConfig` is supplied — and
Step 1 also auto-discovers a `DatasetConfig.json` sitting inside the dataset root. A dataset prepared once
can therefore be re-prepared identically on any machine without re-scanning.

## When to run it

Before {doc}`Step 1 <step-01>` whenever the dataset layout is unusual (nested classes, flat single-folder,
or a custom mapping) — or whenever the split must be pinned and reproducible across re-preparations. Re-run
it whenever the folder contents change.

## How to run it

```bash
# Scan a dataset and write DatasetConfig.json beside it.
python Step_0_GenerateConfig.py --dataset ./data

# Pin an explicit split and output location.
python Step_0_GenerateConfig.py --dataset ./data --output ./data/DatasetConfig.json --splits "train=0.8,val=0.1,test=0.1"

# Drop tiny classes and label the dataset inside the config.
python Step_0_GenerateConfig.py --dataset ./data --minSamples 20 --description "IQ-OTHNCCD lung CT slices"

# A dataset that already ships train/val/test folders (no splits are applied).
python Step_0_GenerateConfig.py --dataset ./data --preSplitNames "train,val,test"

# Through the launcher (RUN_STEP_0=1 in RunPipeline.sh / RunPipeline.bat; DRY_RUN=1 prints the command).
```

## Inputs

| Input                  | Source                                                                           |
|------------------------|----------------------------------------------------------------------------------|
| Raw dataset root       | `--dataset` (required) — class subfolders, nested or flat, or a pre-split layout |
| Split specification    | `--splits` — `train=<f>,val=<f>,test=<f>`, ratios must sum to 1.0                |
| Pre-split folder names | `--preSplitNames` — names of existing split folders to probe for                 |

## Outputs

Everything is written beside the config file (the dataset root by default, `--output` otherwise):

```text
<dataset>/
 ├── DatasetConfig.json     # The class inventory, per-class file lists, and resolved split assignments
 ├── Interpretation.txt     # The human-readable summary of the scan (every config key, flattened)
 └── ClassDistribution.png  # The per-class sample-count figure (rendered at --dpi)
```

Worked examples of the format ship at the repository root — `dataset_config_template.json` (the fill-in
template) plus two completed medical examples, `dataset_config_ct_scan.json` and
`dataset_config_iq_othnccd.json` — and `python scripts/VerifyConfig.py` checks all three against this
contract on every run.

## Configuration keys

| Flag              | Default                        | Meaning                                                                   |
|-------------------|--------------------------------|---------------------------------------------------------------------------|
| `--dataset`       | required                       | Path to the raw dataset root to scan                                      |
| `--output`        | `<dataset>/DatasetConfig.json` | Where the generated config JSON is written                                |
| `--splits`        | 70/15/15 built-in default      | Comma-separated `train=…,val=…,test=…` split ratios (must sum to 1.0)     |
| `--preSplitNames` | `train,val,test`               | Names of pre-existing split folders; when detected, no splits are applied |
| `--minSamples`    | no floor                       | Minimum samples per class; smaller classes are excluded from the config   |
| `--description`   | none                           | Short dataset description stored in the JSON for traceability             |
| `--dpi`           | `720`                          | Resolution of the saved class-distribution figure                         |

```{note} The default split strategy is 70/15/15
When `--splits` is omitted and no pre-split structure is detected, the script falls back to its built-in strategy
of `{"train": 0.70, "val": 0.15, "test": 0.15}` — not the 80/10/10 shown in the flag's example. Pass
`--splits "train=0.8,val=0.1,test=0.1"` explicitly when those ratios are what you want.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
