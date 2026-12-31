# Step 0 — Dataset Configuration Generation

> **TL;DR** — This page is the extended reference for `Step_0` (`Step_0_GenerateConfig.py`): what it does, when to run
> it, the command, all 7 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-00.md`; the full pipeline map lives in the repository README.

## What the step does

Scans an image dataset on disk and writes the portable `DatasetConfig.json` the pipeline (and any custom dataset
handler) reads. The handler walks the folder tree, derives the class list and per-class sample counts, and writes an
interpretation summary beside the config.

## When to run it

Before the first training run on a new dataset, and whenever the folder contents change. The generated config also
carries the class distribution figure used by later audits.

## How to run it

```bash
python Step_0_GenerateConfig.py --dataset ./data --splits "train=0.8,val=0.1,test=0.1"
```

Or through the launcher: set `RUN_STEP_0=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                | Content                                                                                           |
|-------------------------|---------------------------------------------------------------------------------------------------|
| `DatasetConfig.json`    | The dataset mapping (classes, counts, split layout) written beside the dataset (or to `--output`) |
| `Interpretation.txt`    | The human-readable summary of the scan                                                            |
| `ClassDistribution.png` | The per-class sample-count figure                                                                 |

## Flags

| Flag              | Default                        | Meaning                                                                                                                                                                                                                      |
|-------------------|--------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--dataset`       | required                       | Path to the raw dataset root directory. Expected to contain class subfolders (or a flat list); used by Step_0_GenerateConfig.py to discover files and create a portable DatasetConfig.json. Example: ./raw_data/cats_vs_dogs |
| `--output`        | `<dataset>/DatasetConfig.json` | Output file path for the generated dataset config (JSON). If omitted, defaults to <dataset>/DatasetConfig.json. This file is consumed by later steps (Step_1_Train.py and evaluation scripts)                                |
| `--splits`        | 70/15/15 built-in default      | Optional comma-separated split specification (train=0.8,val=0.1,test=0.1). If omitted the built-in default split is 70/15/15. Use this when you need exact control over split ratios                                         |
| `--preSplitNames` | 'train,val,test'               | Comma-separated names of pre-existing split folders inside the dataset (default: train,val,test).                                                                                                                            |
| `--minSamples`    | no floor                       | Integer minimum number of samples per class to include in the produced config. Use to filter out extremely small classes before downstream training/evaluation                                                               |
| `--description`   | none                           | Optional short description or name for the dataset. Stored inside the generated JSON and shown in pipeline logs for traceability                                                                                             |
| `--dpi`           | 720                            | DPI (dots per inch) for the saved figure (higher = larger file and better quality)                                                                                                                                           |

## Notes and limits

The split ratios take the `train=0.8,val=0.1,test=0.1` form and must sum to 1. When `--splits` is omitted the built-in
default split is 70/15/15 — not 80/10/10 — so pass the flag explicitly when those ratios are what you want.
`--preSplitNames` names the existing subfolders when the dataset is already split (no splits are applied then);
`--minSamples` rejects classes below the floor so an imbalanced dataset fails at configuration time instead of
mid-training.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_0_GenerateConfig.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_0_GenerateConfig.py).
