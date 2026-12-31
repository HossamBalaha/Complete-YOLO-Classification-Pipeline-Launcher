# Configuration Reference

```{admonition} TL;DR
Every knob the launcher and the step scripts expose: the model catalog files, the hyperparameter file shape, and the per-step launcher variables.
```

## The model catalog — ModelsToTest.json

| Shape                    | Accepted                                                       |
|--------------------------|----------------------------------------------------------------|
| Flat list of strings     | `["yolo26n-cls.pt", "yolo12n-cls.yaml"]`                       |
| Dict with a `models` key | `{"models": [...]}`                                            |
| List of dicts            | `[{"model": "..."}]`, `[{"name": "..."}]`, `[{"path": "..."}]` |

Every entry is resolved through `ResolveClassificationModel` (bare stems gain `-cls.pt`) and validated through
`ValidateClassificationModel`; invalid entries print a warning at load time so a typo never reaches mid-training.

## The hyperparameter file — hyperparameters-yolo.json

| Key                         | Default            | Meaning                                                       |
|-----------------------------|--------------------|---------------------------------------------------------------|
| `name`                      | —                  | Set label used in run folder names                            |
| `active`                    | `false`            | Only active sets join the default tuning sweep                |
| `optimizer`                 | `AdamW`            | Ultralytics optimizer name                                    |
| `lr0` / `lrf`               | `0.01` / `0.2`     | Initial and final learning rate factors                       |
| `momentum` / `weight_decay` | `0.937` / `0.0005` | Optimization moments                                          |
| `warmup_epochs`             | `3.0`              | LR warmup length                                              |
| `batch`                     | `16`               | Batch size                                                    |
| `degrees` ... `mixup`       | `0..0.7`           | Augmentation magnitudes (geometry, HSV, flips, mosaic, mixup) |

Thirty sets ship: the `Default` (active) plus LR, augmentation, batch, and warmup variations, all inactive by default.
`--includeInactive` pulls them all into a tuning sweep.

## Launcher variables (RunPipeline.sh / RunPipeline.bat)

| Variable                                               | Default                  | Controls                               |
|--------------------------------------------------------|--------------------------|----------------------------------------|
| `RUN_STEP_0..14`                                       | `RUN_STEP_0=1`, rest `0` | Per-step enable flags                  |
| `DATASET_PATH`                                         | `path/to/your/dataset`   | Raw dataset root (required for Step 1) |
| `PROJECT_DIR`                                          | `Experiments`            | Output root for every step             |
| `STEP1_MODEL`                                          | `yolo26n-cls.pt`         | Seed model for the non-tuning run      |
| `STEP1_MODELS_FILE`                                    | `ModelsToTest.json`      | Model list for `--tune`                |
| `STEP1_EPOCHS` / `STEP1_IMG_SIZE` / `STEP1_BATCH_SIZE` | `50` / `224` / `16`      | Training shape                         |
| `STEP1_VAL_SPLIT` / `STEP1_TEST_SPLIT`                 | `0.2` / `0.1`            | Prepared-dataset splits                |
| `DRY_RUN=1`                                            | —                        | Print commands without executing       |
| `LIST_MODELS=1` / `LIST_HPARAMS=1`                     | —                        | Inspection modes (useful in CI)        |
