# Step 1 — Training and Hyperparameter Tuning

> **TL;DR** — This page is the extended reference for `Step_1` (`Step_1_Train.py`): what it does, when to run it, the
> command, all 27 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-01.md`; the full pipeline map lives in the repository README.

## What the step does

The training engine. With `--dataset` supplied, the `GenericImagesDatasetHandler` prepares an Ultralytics-format dataset
with the requested splits (optional class balancing by duplication or augmentation); the model identifier is resolved
through the catalog contract before any Ultralytics call. With `--tune`, the engine sweeps every model from the catalog
file against the active hyperparameter sets, resumably through `TuningProgress.json`.

## When to run it

First, always — every other step consumes the weights, run directories, and prediction artifacts this step produces.

## How to run it

```bash
python Step_1_Train.py --dataset ./data --model yolo26n-cls.pt --epochs 50 --imgsz 224 --batch 16 --project Experiments --name Run1
```

Or through the launcher: set `RUN_STEP_1=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                                           | Content                                                                                                                             |
|----------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|
| `Experiments/Step1-Training/<run>/weights/best.pt` | The best checkpoint of the run                                                                                                      |
| `args.yaml`                                        | The Ultralytics run record (reproducible command)                                                                                   |
| `TuningProgress.json`                              | The resumable sweep state (tuning mode), written under `Step1-Training/` alongside `TuningResults.csv` and `BestConfiguration.json` |
| `predictions CSV`                                  | Per-image validation predictions when --savePredictions is set                                                                      |

## Flags

| Flag                   | Default                                 | Meaning                                                                                                                                                                                                                                                                                                                                                           |
|------------------------|-----------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--dataset`            | None                                    | Path to the prepared YOLO-format dataset root (train/val/test directories). When omitted the launcher may set this automatically from Step 0/Run configuration. Accepted by Step_1_Train.py and should match the 'data' argument Ultralytics expects                                                                                                              |
| `--outputDatasetDir`   | None                                    | Directory where a prepared dataset (train/val/test) will be written. If omitted Step_1 may create a local prepared copy. Use this to persist the dataset used for training                                                                                                                                                                                        |
| `--balanceDataset`     | off by default                          | Enable simple balancing of the training set (oversampling). When set the script will duplicate or augment minority class images so each class has similar sample counts. Used before training/tuning to reduce class imbalance effects                                                                                                                            |
| `--balanceMethod`      | 'duplication'                           | Method used when --balanceDataset is enabled. 'duplication' copies existing images; 'augmentation' applies lightweight transforms. Choose 'augmentation' when you prefer synthetic variety over exact copies                                                                                                                                                      |
| `--minSamplesPerClass` | None                                    | When balancing, enforce at least this many samples per class in the resampled training set. Use to avoid extremely small classes being ignored                                                                                                                                                                                                                    |
| `--balanceTarget`      | 'max'                                   | Target per-class sample count when balancing. 'max' matches the largest class; otherwise provide an integer value (e.g., 500). Controls how many samples each class will have after balancing                                                                                                                                                                     |
| `--datasetConfig`      | None                                    | Path to a DatasetConfig.json created by Step_0_GenerateConfig.py. When provided Step_1 will use the explicit dataset layout and splits declared in that file                                                                                                                                                                                                      |
| `--model`              | 'yolo26n-cls.pt'                        | Classification model identifier (filename or full path to .pt). Supported: pretrained YOLO26/YOLO11/YOLOv8 weights ('yolo26n-cls.pt' ... 'yolov8x-cls.pt'), YOLO12 scratch configs ('yolo12n-cls.yaml' ... 'yolo12x-cls.yaml'), bare stems auto-resolved to -cls.pt, local .pt paths, or torchvision backbone names. Used as the seed weights for training/tuning |
| `--epochs`             | 50                                      | Number of training epochs for normal training runs. Larger values improve convergence but increase runtime. When using --tune this value controls main training runs unless --tuneEpochs is provided                                                                                                                                                              |
| `--imgsz`              | 224                                     | Input image size in pixels (single integer). Ultralytics expects square input (imgsz x imgsz). Choose 224, 320, or 640 to match typical model variants and speed/memory trade-offs                                                                                                                                                                                |
| `--batch`              | 16                                      | Training batch size. Tune according to available GPU memory; larger batches increase throughput. This value is forwarded to Ultralytics' train API as 'batch' unless hyperparameters override it                                                                                                                                                                  |
| `--project`            | 'Experiments'                           | Project folder where experiment outputs are saved (relative to repo root). Training will create directories under <project>/<name>/ where weights, args.yaml and outputs are stored                                                                                                                                                                               |
| `--name`               | 'Classification-Experiment'             | Experiment run name used when creating the project subfolder (keeps multiple experiments organized). Resulting run folder is <project>/<name> unless tuning creates nested folders                                                                                                                                                                                |
| `--valSplit`           | 0.2                                     | Validation split ratio used when preparing the dataset (float between 0.0 and 1.0). If dataset already contains val/test folders this flag is ignored                                                                                                                                                                                                             |
| `--testSplit`          | 0.1                                     | Test split ratio used when preparing the dataset (float between 0.0 and 1.0). If dataset already contains a test folder this flag is ignored                                                                                                                                                                                                                      |
| `--clean`              | off by default                          | If set, remove the existing project/name directory before training (dangerous: deletes previous runs). Useful for reproducible clean runs but use with caution                                                                                                                                                                                                    |
| `--cuda`               | off by default                          | Request use of CUDA/GPU if available. The training script will still fall back to CPU when CUDA is not present. Equivalent to passing device='cuda' to Ultralytics when available                                                                                                                                                                                 |
| `--tune`               | off by default                          | Enable hyperparameter tuning mode. When set Step_1 will read --hparamsFile and run experiments for each hparam set. See hyperparameters-yolo.json for expected structure; tuning behavior implemented in utils.PerformComprehensiveTuning                                                                                                                         |
| `--tuneEpochs`         | 30                                      | Number of epochs to use for each tuning sub-experiment (only used when --tune is set). Shorter values speed up tuning but may reduce accuracy of comparisons                                                                                                                                                                                                      |
| `--resume`             | off by default                          | When tuning, resume from previous progress file (TuningProgress.json) and skip completed experiments. Useful when tuning was interrupted and you want to continue without repeating work                                                                                                                                                                          |
| `--hparamsFile`        | the shipped `hyperparameters-yolo.json` | Path to a JSON/YAML file containing hyperparameter sets for tuning. Each entry should include keys like lr0, lrf, batch, etc. (See hyperparameters-yolo.json for examples)                                                                                                                                                                                        |
| `--includeInactive`    | off by default                          | Include hyperparameter sets marked inactive in the hparams file when running tuning. By default only active sets are considered; use this to force testing all sets                                                                                                                                                                                               |
| `--maxExperiments`     | None                                    | Limit the total number of tuning experiments (random subset). When omitted the script runs all model x hyperparameter combinations                                                                                                                                                                                                                                |
| `--savePredictions`    | off by default                          | Save per-image predictions and probabilities to a Predictions.csv in the run folder. This output is consumed by Steps 10/11/12 (fairness, drift, calibration)                                                                                                                                                                                                     |
| `--modelsFile`         | the shipped `ModelsToTest.json`         | Optional path to a JSON/YAML file listing candidate models to use during the tuning sweep. Each entry can be a string or an object with keys 'model'/'name'                                                                                                                                                                                                       |
| `--listHparams`        | off by default                          | Print hyperparameter set names and their active state from the hparams file and exit. Useful to quickly inspect available tuning configurations                                                                                                                                                                                                                   |
| `--listModels`         | off by default                          | Print the parsed models from the models file and exit. Helps verify ModelsToTest.json formatting                                                                                                                                                                                                                                                                  |

## Notes and limits

Bare model stems resolve to the `-cls.pt` naming contract (`yolo26n` becomes `yolo26n-cls.pt`); local `.pt` paths and
torchvision backbone names pass through; detection-only families (RT-DETR, YOLO-World, YOLOE, SAM) and
non-classification suffixes exit with a clear error before training starts. YOLO12 classification trains from scratch
(`-cls.yaml`) because no pretrained classification weights exist for it.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_1_Train.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_1_Train.py).
