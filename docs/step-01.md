# Step 1 — Training & Hyperparameter Tuning

> Script: [
>
> `Step_1_Train.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_1_Train.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 1 is the heart of the pipeline: dataset preparation followed by YOLO classifier training. When `--dataset` is
supplied, the `GenericImagesDatasetHandler` (from HMB Helpers 0.8.0) prepares an Ultralytics-format dataset with the
requested splits; when `--tune` is set, the tuning engine sweeps every model from the catalog file against the
hyperparameter sets in the hparams file, resumably through `Tuning_Progress.json`. The model identifier is resolved
through the catalog contract before any Ultralytics call: bare stems map onto the `-cls.pt` naming (`yolo26n` becomes
`yolo26n-cls.pt`), YOLO12 scratch configs (`yolo12n-cls.yaml`) pass through, local `.pt` paths and torchvision backbone
names pass through, and unknown generations or non-classification suffixes exit with a clear error before an opaque
download failure.

## When to run it

Always first — every other step consumes the weights, run directories, and prediction artifacts this one produces.

## How to run it

```bash
python Step_1_Train.py --dataset ./data --model yolo26n-cls.pt --epochs 50 --imgsz 224 --batch 16 --project Experiments --name Run1

# Train a YOLO12 classifier from its scratch config (no pretrained classification weights exist).
python Step_1_Train.py --dataset ./data --model yolo12n-cls.yaml

# Sweep the model catalog against the hyperparameter sets.
python Step_1_Train.py --dataset ./data --tune --modelsFile ModelsToTest.json --hparamsFile hyperparameters-yolo.json

# Inspection modes (also used by CI).
python Step_1_Train.py --listModels
python Step_1_Train.py --listHparams
```

## Inputs

| Input               | Source                                                           |
|---------------------|------------------------------------------------------------------|
| Dataset             | `--dataset` root, or the prepared dataset when it already exists |
| Model seed          | `--model` — catalog identifier, scratch YAML, or local path      |
| Hyperparameter sets | `--hparamsFile` (default hyperparameters-yolo.json)              |
| Model list (tuning) | `--modelsFile` (default ModelsToTest.json)                       |

## Outputs

Training runs land under `Experiments/Step1-Training/<run>/`: `weights/best.pt`, `weights/last.pt`, `args.yaml`, and the
Ultralytics training curves. Tuning sweeps additionally maintain `Tuning_Progress.json` (resumable) and a per-experiment
folder under `Tuning/`. When `--savePredictions` is set, per-image validation predictions are exported to CSV for the
downstream analysis steps.

## Configuration keys

| Key                      | Default — meaning |
|--------------------------|-------------------|
| --model                  | `yolo26n-cls.pt`  |
| --epochs                 | `50`              |
| --imgsz                  | `224`             |
| --batch                  | `16`              |
| --tune                   | `off`             |
| --tuneEpochs             | `30`              |
| --maxExperiments         | `all`             |
| --resume                 | `off`             |
| --valSplit`/`--testSplit | `0.2/0.1`         |
| --clean                  | `off`             |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
