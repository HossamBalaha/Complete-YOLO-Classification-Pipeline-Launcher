# Step 1 — Training & Hyperparameter Tuning

> Script: [
>
> `Step_1_Train.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_1_Train.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_1`, `STEP1_*`) · Prerequisites: a raw
> dataset folder — or an already-prepared one — and a model identifier the classification catalog can seed.

## What it does

Step 1 is the heart of the pipeline: dataset preparation followed by YOLO classifier training, or — with
`--tune` — a resumable sweep of every catalog model against every active hyperparameter set. Every later
step consumes the weights, run directories, and prediction artifacts this one produces.

With `--dataset` supplied, the `GenericImagesDatasetHandler` (HMB Helpers 0.8.0) prepares an
Ultralytics-format dataset under `--outputDatasetDir` (default: `<dataset-name>-DB` beside the source
folder). If that output directory already exists, preparation is skipped and the existing `Dataset.yaml` is
reused — delete the folder or pass `--clean` to force a re-preparation. A `DatasetConfig.json` from
{doc}`Step 0 <step-00>` is honored when passed through `--datasetConfig` or found inside the dataset root,
and optional class balancing (by duplication or augmentation, targeting the largest class or an explicit
count) can be enabled before training. The val/test ratios of the prepared dataset come from
`--valSplit`/`--testSplit` and are ignored when the dataset already contains split folders.

Before any Ultralytics call, the model identifier is resolved through the catalog contract
(`ResolveClassificationModel` + `ValidateClassificationModel`): bare stems map onto the `-cls.pt` naming (`yolo26n`
becomes `yolo26n-cls.pt`), YOLO12 scratch configs (`yolo12n-cls.yaml` … `yolo12x-cls.yaml`) pass
through, local `.pt` paths and torchvision backbone names pass through untouched, and unknown generations or
non-classification suffixes exit with a clear error before an opaque download failure. Training then runs
through Ultralytics with the shipped `Default` hyperparameter set (AdamW, `lr0` 0.01, `lrf` 0.2, momentum
0.937, weight decay 0.0005, 3 warmup epochs, batch 16, cosine LR, patience 20, `cache="ram"`), writing the
run under `<project>/Step1-Training/<name>/`.

In tuning mode the engine sweeps the models from `--modelsFile` (the shipped `ModelsToTest.json` lists all
20 catalog identifiers: 15 pretrained checkpoints plus the 5 YOLO12 scratch configs) against the
hyperparameter sets in `--hparamsFile` (30 sets ship; only the `Default` set is active by default). Each
experiment trains for `--tuneEpochs` epochs and is checkpointed in `TuningProgress.json`, so `--resume`
skips completed experiments after an interruption and `--maxExperiments` runs a random subset of the grid.
The sweep ends with `TuningResults.csv` and `BestConfiguration.json` (the top-1-accuracy winner). With
`--savePredictions`, per-image predictions and probabilities are exported to CSV — the input contract of
Steps 10, 11, and 12.

## When to run it

Always first — every other step consumes the weights, run directories, and prediction artifacts this one
produces.

## How to run it

```bash
# Single training run with the defaults (yolo26n-cls.pt, 50 epochs, 224 px, batch 16).
python Step_1_Train.py --dataset ./data --model yolo26n-cls.pt --epochs 50 --imgsz 224 --batch 16 \
  --project Experiments --name Run1

# Train a YOLO12 classifier from its scratch config (no pretrained classification weights exist).
python Step_1_Train.py --dataset ./data --model yolo12n-cls.yaml

# Sweep the model catalog against the hyperparameter sets (resumable).
python Step_1_Train.py --dataset ./data --tune --modelsFile ModelsToTest.json --hparamsFile hyperparameters-yolo.json --resume

# Export per-image predictions for Steps 10/11/12.
python Step_1_Train.py --dataset ./data --savePredictions

# Inspection modes (also used by CI) — print the parsed lists and exit.
python Step_1_Train.py --listModels
python Step_1_Train.py --listHparams

# Through the launcher (RUN_STEP_1=1, then STEP1_* variables shape the command; DRY_RUN=1 prints it).
```

## Inputs

| Input                        | Source                                                                                       |
|------------------------------|----------------------------------------------------------------------------------------------|
| Dataset                      | `--dataset` raw root (class folders or a pre-split layout)                                   |
| Dataset config (optional)    | `--datasetConfig` — a `DatasetConfig.json` from Step 0 (auto-discovered in the dataset root) |
| Model seed                   | `--model` — catalog identifier, scratch YAML, local `.pt` path, or torchvision backbone name |
| Hyperparameter sets (tuning) | `--hparamsFile` (default: the shipped `hyperparameters-yolo.json`)                           |
| Model list (tuning)          | `--modelsFile` (default: the shipped `ModelsToTest.json`)                                    |

## Outputs

```text
Experiments/Step1-Training/
 ├── <name>/                       # A single training run
 │   ├── weights/best.pt           # The best checkpoint of the run
 │   ├── weights/last.pt           # The final-epoch checkpoint
 │   ├── args.yaml                 # The Ultralytics run record (the exact reproducible command)
 │   └── …                         # Ultralytics training curves, and the per-image predictions CSV
 │                                #   with figures when --savePredictions is set
 ├── Tuning/<model>_<hparams>/     # One folder per tuning experiment (TestFigures/, TrainFigures/, ValFigures/)
 ├── TuningProgress.json           # The resumable sweep state (rewritten after every experiment)
 ├── TuningResults.csv             # One row per experiment (metrics, duration, status)
 └── BestConfiguration.json        # The winning model + hyperparameters (tuning mode)
```

The prepared dataset itself lands under `<dataset-name>-DB/` (or `--outputDatasetDir`) with its
`Dataset.yaml`.

## Configuration keys

The full flag surface is the 27-flag `Step1Args` parser; the most-used ones:

| Flag                             | Default                                     | Meaning                                                                                      |
|----------------------------------|---------------------------------------------|----------------------------------------------------------------------------------------------|
| `--dataset`                      | none (exits without it)                     | Path to the raw dataset root to prepare                                                      |
| `--outputDatasetDir`             | `<dataset-name>-DB`                         | Where the prepared dataset is written (reused when it exists)                                |
| `--datasetConfig`                | auto-discovered                             | Path to a `DatasetConfig.json` from Step 0                                                   |
| `--model`                        | `yolo26n-cls.pt`                            | Model identifier resolved through the classification catalog                                 |
| `--epochs`                       | `50`                                        | Training epochs (single-run mode)                                                            |
| `--imgsz`                        | `224`                                       | Square input size in pixels                                                                  |
| `--batch`                        | `16`                                        | Training batch size                                                                          |
| `--project` / `--name`           | `Experiments` / `Classification-Experiment` | Output root and run folder name                                                              |
| `--valSplit` / `--testSplit`     | `0.2` / `0.1`                               | Prepared-dataset split ratios (ignored when split folders exist)                             |
| `--balanceDataset`               | off                                         | Balance the training set (with `--balanceMethod`, `--minSamplesPerClass`, `--balanceTarget`) |
| `--tune`                         | off                                         | Tuning mode: sweep models × hyperparameter sets                                              |
| `--tuneEpochs`                   | `30`                                        | Epochs per tuning experiment                                                                 |
| `--hparamsFile`                  | shipped `hyperparameters-yolo.json`         | Hyperparameter sets for the sweep                                                            |
| `--modelsFile`                   | shipped `ModelsToTest.json`                 | Candidate models for the sweep                                                               |
| `--resume`                       | off                                         | Resume tuning from `TuningProgress.json`, skipping completed experiments                     |
| `--maxExperiments`               | all combinations                            | Run only a random subset of the grid                                                         |
| `--includeInactive`              | off                                         | Include hyperparameter sets marked `active: false`                                           |
| `--savePredictions`              | off                                         | Export per-image predictions/probabilities to CSV (feeds Steps 10/11/12)                     |
| `--clean`                        | off                                         | Delete the existing project and prepared-dataset directories first                           |
| `--listModels` / `--listHparams` | off                                         | Inspection modes: print the parsed lists and exit                                            |

See `READMEs/README_Step1.md` for the complete table and the interpretation guidance.

```{note} YOLO12 classifies from scratch
No pretrained classification weights exist for YOLO12 — the generation ships detection checkpoints only. Its five
catalog entries are scratch configs (`yolo12n-cls.yaml` … `yolo12x-cls.yaml`): the classifier is built from the
YAML and trained from random initialization. Expect longer convergence than the pretrained YOLO26/YOLO11/YOLOv8
checkpoints on small datasets.
```

```{note} Identifier resolution happens before Ultralytics
`ResolveClassificationModel` maps bare stems onto the `-cls.pt` contract (`yolo26n` → `yolo26n-cls.pt`) and passes
full paths, scratch `.yaml` configs, and torchvision backbone names through untouched.
`ValidateClassificationModel` then checks the resolved name against the four-generation registry (YOLO26, YOLO11,
YOLOv8 pretrained; YOLO12 scratch) — an unknown generation such as `yolo13n-cls.pt` or a non-classification
suffix (`-seg`, `-pose`) exits with a clear error instead of dying inside Ultralytics with an opaque download
failure. The console line `Resolved model identifier: '...' -> '...'` echoes the mapping.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
