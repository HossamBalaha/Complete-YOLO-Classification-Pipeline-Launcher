# Getting Started

```{admonition} TL;DR
Install the requirements, point the launcher at a dataset folder of class subfolders, and run `RunPipeline.sh` (or `RunPipeline.bat`). Five minutes from clone to first training run.
```

## Prerequisites, honestly

| Requirement | Floor | Reality                                                   |
|-------------|-------|-----------------------------------------------------------|
| Python      | 3.10  | Set by hmb-helpers 0.8.0 and the current Ultralytics line |
| PyTorch     | 2.7.1 | CPU works; a GPU cuts Step 1/4/9 runtimes by 5-10x        |
| Disk        | ~6 GB | Weights, exports, and per-trial artifacts                 |
| RAM         | 8 GB+ | Step 4 multi-trial copies per-trial dataset copies        |

## The first five minutes

| Minute | Action                                                                                |
|--------|---------------------------------------------------------------------------------------|
| 1      | `pip install -r requirements.txt`                                                     |
| 2      | Set `DATASET_PATH` in RunPipeline.sh (or RunPipeline.bat) to your dataset root        |
| 3      | `RUN_STEP_0=1 RUN_STEP_1=1` and everything else `0`                                   |
| 4      | `./RunPipeline.sh` — Step 0 writes DatasetConfig.json, Step 1 trains `yolo26n-cls.pt` |
| 5      | `RUN_STEP_2=1` — evaluation aggregates every run into a single CSV                    |

## Three ways to run

| Way                    | Command                                                                         | When                                |
|------------------------|---------------------------------------------------------------------------------|-------------------------------------|
| Launcher (recommended) | `./RunPipeline.sh`                                                              | Full workflow with per-step toggles |
| Direct script          | `python Step_1_Train.py --dataset ./data --model yolo26n-cls.pt`                | One step, custom arguments          |
| Tuning sweep           | `python Step_1_Train.py --dataset ./data --tune --modelsFile ModelsToTest.json` | Model x hyperparameter search       |

## Verify before the first run

```bash
python scripts/VerifyConfig.py    # validates the model catalog and hyperparameter sets
python .github/scripts/CheckRepo.py  # validates the governance surface
python Step_1_Train.py --listModels   # prints the 20-entry model sweep
```
