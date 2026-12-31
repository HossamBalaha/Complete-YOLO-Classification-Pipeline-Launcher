# Configuration Reference

```{admonition} TL;DR
Every knob the pipeline exposes: the three JSON contracts (the model catalog, the hyperparameter sets,
the dataset config), every `RunPipeline.sh` / `RunPipeline.bat` variable, and every per-step command-line
flag from `Args.py`.
```

There is no single configuration file. Each step reads its own command-line flags — one `argparse` parser
per step in `Args.py` (`Step0Args` … `Step14Args`) — and the launchers assemble those flags from their
edit-in-file variables. Three JSON files carry the data-driven contracts: `ModelsToTest.json` (the tuning
model catalog), `hyperparameters-yolo.json` (the tuning hyperparameter sets), and `DatasetConfig.json`
(the dataset layout, emitted by Step 0 and consumed by Step 1).

How a step resolves its configuration at startup:

```mermaid
flowchart LR
    LAUNCH["RunPipeline.sh / RunPipeline.bat<br>RUN_STEP_N toggles + STEP N_* variables"] -->|"assembles the command line"| STEP["Step_N_*.py"]
    DIRECT["Direct invocation<br>python Step_N_*.py --flag value"] --> STEP
    STEP --> PARSER["Args.py: StepNArgs<br>flags + parser defaults,<br>echoed by PrintArgs"]
    PARSER --> LOGIC["Step logic + utils/ helpers"]
    CATALOG["ModelsToTest.json<br>the model catalog"] --> LOGIC
    HPARAMS["hyperparameters-yolo.json<br>the hyperparameter sets"] --> LOGIC
    DSCONFIG["DatasetConfig.json<br>the dataset contract"] --> LOGIC
```

```{contents} Sections
:depth: 1
:local:
```

## The model catalog — ModelsToTest.json

`ModelsToTest.json` is the list of candidate models the Step 1 tuning sweep trains. The loader (`LoadModelsList`)
accepts three shapes:

| Shape                    | Accepted                                                       |
|--------------------------|----------------------------------------------------------------|
| Flat list of strings     | `["yolo26n-cls.pt", "yolo12n-cls.yaml"]`                       |
| Dict with a `models` key | `{"models": [...]}`                                            |
| List of dicts            | `[{"model": "..."}]`, `[{"name": "..."}]`, `[{"path": "..."}]` |

The shipped file is a flat list of the 20 catalog identifiers: the 15 pretrained ImageNet checkpoints
(`yolo26n/s/m/l/x-cls.pt`, `yolo11n/s/m/l/x-cls.pt`, `yolov8n/s/m/l/x-cls.pt`) plus the 5 YOLO12 scratch
configs (`yolo12n/s/m/l/x-cls.yaml` — no pretrained YOLO12 classification weights exist). Entries are
deduplicated in order, and every bare stem is resolved through `ResolveClassificationModel` (it appends
`-cls.pt`, so `yolo26n` becomes `yolo26n-cls.pt`; full paths and torchvision backbone names pass through
untouched). `ValidateClassificationModel` then checks the resolved name against the four-generation
registry in `utils/SimpleUtils.py`: an unknown generation (for example `yolo13n-cls.pt`), a
non-classification task suffix (`-seg`, `-pose`), or a detection-only family (RT-DETR, YOLO-World,
YOLOE, SAM) is rejected with a clear error before Ultralytics raises an opaque download failure, and
invalid entries in the models file print a warning at load time so a typo never reaches mid-training.

## The hyperparameter file — hyperparameters-yolo.json

The file is a top-level JSON array of hyperparameter set objects — no wrapper key. Every entry must carry
the 19 required keys below (enforced identically by the loader in `utils/SimpleUtils.py` and by
`scripts/VerifyConfig.py`); each entry also carries `optimizer`, which is forwarded to Ultralytics but is
not part of the required-key check. The shipped `Default` set — the only one with `"active": true` —
carries these values:

| Key             | Default value | Meaning (Ultralytics `train()` semantics)              |
|-----------------|---------------|--------------------------------------------------------|
| `name`          | `Default`     | Set label, used in run folder names (`<model>_<name>`) |
| `active`        | `true`        | Only active sets join the default tuning sweep         |
| `optimizer`     | `AdamW`       | Optimizer name passed to Ultralytics                   |
| `lr0`           | `0.01`        | Initial learning rate                                  |
| `lrf`           | `0.2`         | Final LR factor (final LR = `lr0` x `lrf`)             |
| `momentum`      | `0.937`       | Momentum / beta1                                       |
| `weight_decay`  | `0.0005`      | L2 regularization                                      |
| `warmup_epochs` | `3.0`         | Learning-rate warmup epochs                            |
| `batch`         | `16`          | Batch size                                             |
| `degrees`       | `5.0`         | Rotation augmentation range (plus/minus degrees)       |
| `translate`     | `0.1`         | Translation fraction                                   |
| `scale`         | `0.1`         | Scale gain                                             |
| `shear`         | `0.0`         | Shear degrees                                          |
| `hsv_h`         | `0.015`       | HSV hue augmentation                                   |
| `hsv_s`         | `0.7`         | HSV saturation augmentation                            |
| `hsv_v`         | `0.4`         | HSV value augmentation                                 |
| `flipud`        | `0.0`         | Up-down flip probability                               |
| `fliplr`        | `0.5`         | Left-right flip probability                            |
| `mosaic`        | `0.0`         | Mosaic augmentation probability                        |
| `mixup`         | `0.0`         | MixUp augmentation probability                         |

Thirty sets ship — `Default` (active) plus LR, augmentation, batch, and warmup variations (`HighLR`,
`LowLR`, `VeryLowLR`, `VeryHighLR`, `HighMomentum`, `LowWeightDecay`, `LargeBatch`, `SmallBatch`,
`Batch12`, `Batch20`, `Batch24`, `ExtendedWarmup`, `WarmupZero`, `WarmupLong`, `AggressiveAug`,
`LightAug`, `NoAugBaseline`, `RegStrong`, `RegLight`, `HeavyRegAdamW`, `ColorHeavy`, `GeometryHeavy`,
`AugColorOnly`, `AugGeometryOnly`, `CosineSlow`, `NoMixup`, `FlipLess`, `FlipStrong`, `MixupHeavy`), all
inactive by default. The tuning sweep trains models x active sets unless `--includeInactive` pulls in the
inactive ones too; when no set is active the loader falls back to all sets with a warning. A missing
required key fails the whole load with `ERROR: Hyperparameters entry #N missing required keys: [...]`.
`python Step_1_Train.py --listHparams` prints every set name with its active flag.

## The dataset config — the DatasetConfig.json contract

Step 0 scans a raw dataset and emits a portable `DatasetConfig.json`; Step 1 honors it through
`--datasetConfig` (or auto-discovers one inside the dataset root). The contract — enforced on the three
shipped fixtures by `scripts/VerifyConfig.py` — requires six keys:

| Key             | Type            | Meaning                                                                  |
|-----------------|-----------------|--------------------------------------------------------------------------|
| `name`          | string          | Dataset name shown in logs and reports                                   |
| `description`   | string          | Short human-readable description                                         |
| `datasetFormat` | string          | Layout descriptor (`"nested"` in all three fixtures)                     |
| `classes`       | list of strings | The declared class names (non-empty)                                     |
| `classMappings` | dict            | Raw folder name to declared class; every target must be a declared class |
| `splits`        | dict            | `train` / `val` / `test` numeric shares summing to 1.0                   |

Optional keys the fixtures also carry: `imageExtensions`, `minSamplesPerClass`, and a free-form
`metadata` block. The three fixtures double as worked examples:

| Fixture                          | Classes                   | Demonstrates                                                   |
|----------------------------------|---------------------------|----------------------------------------------------------------|
| `dataset_config_template.json`   | class1, class2, class3    | The generic template with metadata and a class distribution    |
| `dataset_config_ct_scan.json`    | 5 CT-scan classes         | Mapping raw folder names that contain spaces                   |
| `dataset_config_iq_othnccd.json` | Benign, Malignant, Normal | Mapping the source dataset's "Bengin cases" typo onto "Benign" |

Step 0's `--splits` flag sets the shares in the `train=0.8,val=0.1,test=0.1` format (parsed by
`ParseSplits`, which splits on commas and `=`). Omitted on a non-pre-split dataset, the shares default to
0.70/0.15/0.15 — note this differs from the 0.8/0.1/0.1 every shipped fixture carries. A pre-split
dataset (detected through `--preSplitNames`, default `train,val,test`) skips splitting entirely.

## Launcher variables — RunPipeline.sh / RunPipeline.bat

The launchers are edit-in-file: open `RunPipeline.sh` (Linux/macOS) or `RunPipeline.bat` (Windows), edit
the CONFIGURATION section, and run. The two mirror each other across all 15 steps — including the Step
13/14 toggles and their `STEP13_*` / `STEP14_*` blocks — with a few default-value differences: the `.bat`
ships `DATASET_PATH` / `OUTPUT_DIR` / `PROJECT_DIR` as `path/to/your/...` values (`Experiments` and
`PreparedDataset-YOLO` in the `.sh`) and `STEP6_LEVELS` as `0.1,0.25,0.5,0.75,1.0` (`all` in the `.sh`).
The defaults below are the `RunPipeline.sh` values.

### Pipeline execution control

| Variable                     | Default | Controls                                                                                    |
|------------------------------|---------|---------------------------------------------------------------------------------------------|
| `RUN_STEP_0`                 | `1`     | Enable Step 0 (generate dataset config)                                                     |
| `RUN_STEP_1` … `RUN_STEP_14` | `0`     | Enable each step: 1 = yes, 0 = no                                                           |
| `DRY_RUN`                    | `0`     | 1 = print the pre-flight summary and exit before any step runs                              |
| `LIST_MODELS`                | `0`     | 1 = print the parsed model list (via `Step_1_Train.py --listModels`) and exit               |
| `LIST_HPARAMS`               | `0`     | 1 = print the hyperparameter sets with their active flags and exit                          |
| `PAUSE_ON_ERROR`             | `1`     | 1 = pause interactively before exiting on a step error; 0 exits immediately (CI/unattended) |

### Common configuration

| Variable                | Default                           | Controls                                                                                                  |
|-------------------------|-----------------------------------|-----------------------------------------------------------------------------------------------------------|
| `DATASET_PATH`          | `path/to/your/dataset`            | Raw dataset root (required for Step 1)                                                                    |
| `DATASET_CONFIG`        | `path/to/your/DatasetConfig.json` | A `DatasetConfig.json` (template or sample); clear it to let Step 1 auto-discover one in the dataset root |
| `OUTPUT_DIR`            | `PreparedDataset-YOLO`            | Output directory for the prepared YOLO-format dataset                                                     |
| `STEP0_OUTPUT`          | `""`                              | Step 0 `--output`; empty = `<dataset>/DatasetConfig.json`                                                 |
| `STEP0_SPLITS`          | `""`                              | Step 0 `--splits`, for example `train=0.8,val=0.1,test=0.1`                                               |
| `STEP0_MIN_SAMPLES`     | `""`                              | Step 0 `--minSamples` (integer or empty)                                                                  |
| `STEP0_DESCRIPTION`     | `""`                              | Step 0 `--description`                                                                                    |
| `STEP0_PRE_SPLIT_NAMES` | `""`                              | Step 0 `--preSplitNames` (default `train,val,test`)                                                       |
| `STEP0_DPI`             | `720`                             | Step 0 `--dpi`                                                                                            |
| `TIMESTAMP_POSTFIX`     | `0`                               | 1 = append `YYYYMMDD_HHMMSS` to the project directory                                                     |
| `PROJECT_DIR`           | `Experiments`                     | Project directory where all results are saved                                                             |

### Step 1 — training and tuning

| Variable                      | Default                     | Controls                                                                  |
|-------------------------------|-----------------------------|---------------------------------------------------------------------------|
| `STEP1_MODEL`                 | `yolo26n-cls.pt`            | Seed model for the non-tuning run (any classification-capable identifier) |
| `STEP1_EPOCHS`                | `5`                         | Training epochs (single-run mode)                                         |
| `STEP1_IMG_SIZE`              | `640`                       | Square input size in pixels                                               |
| `STEP1_BATCH_SIZE`            | `16`                        | Training batch size                                                       |
| `STEP1_EXPERIMENT_NAME`       | `Classification-Experiment` | Run name under the project folder                                         |
| `STEP1_VAL_SPLIT`             | `0.1`                       | Validation split fraction of the prepared dataset                         |
| `STEP1_TEST_SPLIT`            | `0.1`                       | Test split fraction (train = 1 - val - test)                              |
| `STEP1_BALANCE_DATASET`       | `0`                         | 1 = enable class balancing                                                |
| `STEP1_BALANCE_METHOD`        | `duplication`               | Balancing method (`duplication` or `augmentation`)                        |
| `STEP1_MIN_SAMPLES_PER_CLASS` | `""`                        | Minimum samples per class when balancing                                  |
| `STEP1_BALANCE_TARGET`        | `max`                       | Balancing target (`max` or an explicit count)                             |
| `STEP1_ENABLE_TUNING`         | `1`                         | 1 = tuning sweep (multiple experiments), 0 = single-run training          |
| `STEP1_TUNE_EPOCHS`           | `5`                         | Epochs per tuning experiment                                              |
| `STEP1_HYPERPARAMS_FILE`      | `hyperparameters-yolo.json` | The hyperparameter sets file                                              |
| `STEP1_INCLUDE_INACTIVE`      | `0`                         | 1 = also tune the inactive hyperparameter sets                            |
| `STEP1_MAX_EXPERIMENTS`       | `3`                         | Cap on tuning experiments (empty = the full grid)                         |
| `STEP1_RESUME_TUNING`         | `0`                         | 1 = resume from `TuningProgress.json`                                     |
| `STEP1_CLEAN_START`           | `0`                         | 1 = remove existing project outputs first (deletes files)                 |
| `STEP1_CUDA`                  | `0`                         | 1 = request CUDA/GPU (falls back to CPU)                                  |
| `STEP1_SAVE_PREDICTIONS`      | `0`                         | 1 = save the per-image predictions CSV (feeds Steps 10/11/12)             |
| `STEP1_MODELS_FILE`           | `ModelsToTest.json`         | The model list for the sweep                                              |

### Steps 2-3 — evaluation and visualization

| Variable                       | Default                 | Controls                                                                                       |
|--------------------------------|-------------------------|------------------------------------------------------------------------------------------------|
| `STEP2_EVAL_SUBSET`            | `tuning`                | Which experiments to evaluate: `tuning`, `runs`, or `all`                                      |
| `STEP2_EVAL_SPLIT`             | `test`                  | Split to evaluate on (`test` or `val`)                                                         |
| `STEP2_EVAL_OUTPUT`            | `EvaluationResults.csv` | Aggregated evaluation results filename                                                         |
| `STEP2_EVAL_FAIL_FAST`         | `0`                     | 1 = stop on the first evaluation failure                                                       |
| `STEP2_EVAL_FIGURES_DIR`       | `EvaluationFigures`     | Per-run evaluation figures directory                                                           |
| `STEP2_EVAL_HEAVY`             | `0`                     | 1 = add `--heavy` (per-class metrics, extra figures)                                           |
| `STEP2_EVAL_EXPORT_FAILURES`   | `0`                     | 1 = add `--exportFailures` (`Failures_<split>.csv` per run)                                    |
| `STEP2_EVAL_ECE`               | `0`                     | 1 = add `--ece` (Expected Calibration Error)                                                   |
| `STEP2_MULTITRIAL_REEVAL_ONLY` | `0`                     | 1 = add `--reevalOnly` to Step 4                                                               |
| `STEP3_VIZ_CSV`                | `""`                    | Evaluation CSV for the bubble plot; empty = `<project>/Step2-Evaluation/EvaluationResults.csv` |
| `STEP3_VIZ_OUTPUT`             | `""`                    | Optional output path for the bubble plot                                                       |
| `STEP3_VIZ_FIGSIZE`            | `14x10`                 | Figure size (width x height, inches)                                                           |
| `STEP3_VIZ_DPI`                | `720`                   | Figure DPI                                                                                     |

### Step 4 — multi-trial

| Variable            | Default       | Controls                                                                                                                   |
|---------------------|---------------|----------------------------------------------------------------------------------------------------------------------------|
| `STEP4_DATASET`     | `$OUTPUT_DIR` | Prepared dataset for the trials                                                                                            |
| `STEP4_EVALCSV`     | `""`          | Evaluation CSV override; empty = `<project>/Step2-Evaluation/EvaluationResults.csv`                                        |
| `STEP4_NUM_TRIALS`  | `3`           | Number of independent trials                                                                                               |
| `STEP4_TRAIN_SPLIT` | `0.8`         | Train split ratio per trial                                                                                                |
| `STEP4_EPOCHS`      | `4`           | Epochs per trial                                                                                                           |
| `STEP4_BATCH_SIZE`  | `16`          | Batch size for trial training                                                                                              |
| `STEP4_OUTPUT`      | `""`          | Output directory (empty = the project dir; Step 4 then writes `Step4-MultiTrial` when the CSV lives in `Step2-Evaluation`) |

### Step 5 — explainability

| Variable                | Default   | Controls                                                                    |
|-------------------------|-----------|-----------------------------------------------------------------------------|
| `STEP5_EXPL_RUN`        | `""`      | Run name to explain; empty = auto-discover runs                             |
| `STEP5_EXPL_WEIGHTS`    | `""`      | Direct weights file (overrides the run when set)                            |
| `STEP5_EXPL_DEVICE`     | `cpu`     | `cpu` or `cuda`                                                             |
| `STEP5_EXPL_MAX_IMAGES` | `5`       | Maximum images to process                                                   |
| `STEP5_EXPL_IMG_SIZE`   | `640`     | Image size for the CAM pass                                                 |
| `STEP5_EXPL_BALANCED`   | `1`       | 1 = class-balanced image selection                                          |
| `STEP5_EXPL_OUTPUT`     | `""`      | Optional output directory (default under `Step5-Explainability/<run>`)      |
| `STEP5_EXPL_INPUT_DIR`  | `""`      | Input directory with class subfolders; empty = the run dataset's test split |
| `STEP5_EXPL_CAM_TYPE`   | `gradcam` | CAM variant (`all` runs every supported variant)                            |
| `STEP5_EXPL_FIGSIZE`    | `14x12`   | Figure size (width x height, inches)                                        |
| `STEP5_EXPL_DPI`        | `720`     | Figure DPI                                                                  |
| `STEP5_EXPL_FONTSIZE`   | `16`      | Base font size for overlays                                                 |
| `STEP5_EXPL_ALPHA`      | `0.45`    | Overlay transparency (0.0-1.0)                                              |
| `STEP5_EXPL_TOPN`       | `20`      | Top-N uncertain/confident images in the summary                             |
| `STEP5_EXPL_CONTRAST`   | `0`       | 1 = class-contrast CAM                                                      |

### Steps 6-7 — Robustness and compression

| Variable              | Default       | Controls                                                               |
|-----------------------|---------------|------------------------------------------------------------------------|
| `STEP6_DATASET`       | `$OUTPUT_DIR` | Prepared dataset for the perturbation sweeps                           |
| `STEP6_MODEL`         | `""`          | Model to evaluate; empty = auto-discover runs under `Step4-MultiTrial` |
| `STEP6_PERTURBATIONS` | `all`         | Comma-separated perturbations (or `all` = the 19 built-in)             |
| `STEP6_LEVELS`        | `all`         | Comma-separated levels (or `all` = the built-in level grid)            |
| `STEP6_BATCH`         | `32`          | Batch size during evaluation                                           |
| `STEP6_MAXSAMPLES`    | `500`         | Maximum samples to evaluate                                            |
| `STEP6_DPI`           | `720`         | Figure DPI                                                             |
| `STEP7_MODEL`         | `""`          | Model to compress; empty = auto-discover runs under `Step4-MultiTrial` |
| `STEP7_METHOD`        | `all`         | Compression method (`all` runs every supported method)                 |
| `STEP7_LEVELS`        | `all`         | Compression levels or ratios (or `all`)                                |
| `STEP7_RUNS`          | `25`          | Latency benchmark repeats                                              |
| `STEP7_DPI`           | `720`         | Figure DPI                                                             |

### Step 8 — active learning

| Variable                       | Default                 | Controls                                                                             |
|--------------------------------|-------------------------|--------------------------------------------------------------------------------------|
| `STEP8_UNLABELED`              | `""`                    | Unlabeled pool path — the launcher exits with an error when empty and `RUN_STEP_8=1` |
| `STEP8_MODEL`                  | `""`                    | Model used to score candidates (empty = deterministic heuristics)                    |
| `STEP8_ITERATIONS`             | `3`                     | Selection iterations                                                                 |
| `STEP8_BATCH`                  | `10`                    | Samples to select per iteration                                                      |
| `STEP8_SELECTBATCH`            | `8`                     | Samples per selection step                                                           |
| `STEP8_NUMCLASSES`             | `3`                     | Class count for the selection heuristics                                             |
| `STEP8_DPI`                    | `720`                   | Figure DPI                                                                           |
| `STEP8_CANDIDATE_MULTIPLIER`   | `5`                     | Candidate pool multiplier (pool = batch x multiplier)                                |
| `STEP8_DIVERSITY_SAMPLING`     | `0`                     | 1 = embedding-based diversity selection                                              |
| `STEP8_CLUSTER_COUNT`          | `10`                    | Clusters for diversity selection                                                     |
| `STEP8_AUTO_INGEST`            | `0`                     | 1 = wait for labeled results after each selection                                    |
| `STEP8_INGEST_SIGNAL_PATH`     | `$(pwd)/ingest.signal`  | Signal file triggering ingestion                                                     |
| `STEP8_INGEST_LABELED_FOLDER`  | `$(pwd)/IngestedLabels` | Folder for ingested labeled samples                                                  |
| `STEP8_INGEST_TIMEOUT`         | `86400`                 | Seconds to wait for ingestion signals (24 h)                                         |
| `STEP8_CONTINUE_ON_PARTIAL`    | `0`                     | 1 = continue on partial ingestion                                                    |
| `STEP8_BENEFIT_THRESHOLD`      | `0.4`                   | Benefit-calculation threshold                                                        |
| `STEP8_BENEFIT_WEIGHT_CLUSTER` | `0.4`                   | Benefit-calculation cluster weight                                                   |

### Step 9 — domain adaptation

| Variable             | Default | Controls                                                                             |
|----------------------|---------|--------------------------------------------------------------------------------------|
| `STEP9_SOURCE_MODEL` | `""`    | Source model path (empty = discover runs under `Step1-Training`)                     |
| `STEP9_SOURCE_DATA`  | `""`    | Source dataset path — the launcher exits with an error when empty and `RUN_STEP_9=1` |
| `STEP9_TARGET_DATA`  | `""`    | Target dataset path (required)                                                       |
| `STEP9_EPOCHS`       | `5`     | Fine-tune epochs                                                                     |
| `STEP9_BATCH`        | `8`     | Fine-tune batch size                                                                 |
| `STEP9_IMGSZ`        | `224`   | Fine-tune image size                                                                 |
| `STEP9_DPI`          | `720`   | Figure DPI                                                                           |

### Steps 10-12 — fairness, drift, calibration

| Variable             | Default       | Controls                                                                                                                        |
|----------------------|---------------|---------------------------------------------------------------------------------------------------------------------------------|
| `STEP10_PREDICTIONS` | `""`          | Predictions CSV with a `group` column; empty = the flag is omitted and Step 10 discovers prediction CSVs under the project runs |
| `STEP10_DPI`         | `720`         | Figure DPI                                                                                                                      |
| `STEP11_PREDICTIONS` | `""`          | Current predictions CSV; empty = the flag is omitted and Step 11 discovers prediction CSVs under the project runs               |
| `STEP11_BASELINE`    | `""`          | Baseline CSV (empty = synthesized from current)                                                                                 |
| `STEP11_METRIC`      | `psi`         | Drift metric: `psi`, `jsd`, or `kl`                                                                                             |
| `STEP11_THRESHOLD`   | `0.1`         | Action threshold (watch = half, unless the metric defaults apply)                                                               |
| `STEP11_MAXSAMPLES`  | `1000`        | Maximum samples for the drift metrics                                                                                           |
| `STEP11_DPI`         | `720`         | Figure DPI                                                                                                                      |
| `STEP12_PREDICTIONS` | `""`          | Calibration predictions CSV; empty = discovery under the project runs                                                           |
| `STEP12_METHOD`      | `temperature` | Calibration method; empty = all methods                                                                                         |
| `STEP12_VALFRACTION` | `0.2`         | Hold-out fraction for fitting the calibrators                                                                                   |
| `STEP12_MAXSAMPLES`  | `20000`       | Maximum prediction samples                                                                                                      |
| `STEP12_DPI`         | `720`         | Figure DPI                                                                                                                      |

### Steps 13-14 — federated and continual (RunPipeline.sh only)

| Variable                | Default  | Controls                                                                 |
|-------------------------|----------|--------------------------------------------------------------------------|
| `STEP13_CLIENTS_DIR`    | `""`     | Per-client dataset folders (required for real evaluation)                |
| `STEP13_ROUNDS`         | `5`      | Federated rounds to report                                               |
| `STEP13_LOCAL_EPOCHS`   | `1`      | Local epochs per client per round (informational)                        |
| `STEP13_MODEL`          | `""`     | Base model weights (empty = discover the best model from Step 2 outputs) |
| `STEP13_DP`             | `0`      | 1 = differential-privacy accounting (`--dp` with epsilon/delta)          |
| `STEP13_EPSILON`        | `1.0`    | Per-round epsilon to report                                              |
| `STEP13_DELTA`          | `1e-5`   | Delta for the accounting block                                           |
| `STEP13_MAX_SAMPLES`    | `500`    | Maximum samples per client                                               |
| `STEP13_OUTPUT`         | `""`     | Output folder override (empty = `<project>/Step13/<run>`)                |
| `STEP14_MODEL`          | `""`     | Base model weights (empty = simulation mode)                             |
| `STEP14_STREAM_DIR`     | `""`     | Stream folder of sequential batch subfolders (empty = simulated stream)  |
| `STEP14_STRATEGY`       | `replay` | Strategy: `fineTune`, `replay`, or `ewc`                                 |
| `STEP14_REPLAY_SIZE`    | `200`    | Replay buffer size (strategy `replay`)                                   |
| `STEP14_UPDATES`        | `10`     | Maximum incremental updates from the stream                              |
| `STEP14_STREAM_BATCHES` | `10`     | Synthetic stream batches (simulation)                                    |
| `STEP14_BATCH_SIZE`     | `32`     | Samples per synthetic stream batch (simulation)                          |
| `STEP14_SIMULATE`       | `1`      | 1 = add `--simulate` (simulation instead of model updates)               |
| `STEP14_OUTPUT`         | `""`     | Output folder override (empty = `<project>/Step14/<run>`)                |

```{note} Launcher defaults differ from the per-step parser defaults
The launchers always pass their own values, which deliberately differ from the `Args.py` parser defaults
you meet when running a step script directly. Step 1's parser defaults to 50 epochs, 224 px, and a 0.2
validation split; the launcher overrides those with 5 / 640 / 0.1. Step 3's parser default figure size is
`12x6` (the launcher passes `14x10`), and Step 4's parser defaults to 10 trials of 50 epochs (the
launcher passes 3 trials of 4). The per-step flag tables below document the parser defaults — the values
that apply when you run the script yourself without the flag.
```

## Per-step command-line flags

Every step's flags are defined in `Args.py` and printed at startup by `PrintArgs`. The tables below list
the parser defaults for each step (see the note above for how the launcher values relate).

### Step 0 — `Step0Args`

| Flag              | Default          | Meaning                                                    |
|-------------------|------------------|------------------------------------------------------------|
| `--dataset`       | required         | Raw dataset root (class subfolders or a flat list)         |
| `--output`        | none             | Output config path; default `<dataset>/DatasetConfig.json` |
| `--splits`        | none             | Comma-separated `train=0.8,val=0.1,test=0.1`               |
| `--preSplitNames` | `train,val,test` | Names of pre-existing split folders                        |
| `--minSamples`    | none             | Minimum samples per class to include                       |
| `--description`   | none             | Short description stored in the JSON                       |
| `--dpi`           | `720`            | DPI for the saved class-distribution figure                |

### Step 1 — `Step1Args`

| Flag                   | Default                                 | Meaning                                                                                    |
|------------------------|-----------------------------------------|--------------------------------------------------------------------------------------------|
| `--dataset`            | none                                    | Raw dataset root to prepare (the script exits without it)                                  |
| `--outputDatasetDir`   | none                                    | Where the prepared dataset is written (default `<dataset-name>-DB`; reused when it exists) |
| `--balanceDataset`     | off                                     | Balance the training set before training                                                   |
| `--balanceMethod`      | `duplication`                           | Balancing method: `duplication` or `augmentation`                                          |
| `--minSamplesPerClass` | none                                    | Minimum samples per class when balancing                                                   |
| `--balanceTarget`      | `max`                                   | Per-class target: `max` or an explicit integer                                             |
| `--datasetConfig`      | auto-discovered                         | A `DatasetConfig.json` from Step 0                                                         |
| `--model`              | `yolo26n-cls.pt`                        | Model identifier resolved through the classification catalog                               |
| `--epochs`             | `50`                                    | Training epochs (single-run mode)                                                          |
| `--imgsz`              | `224`                                   | Square input size in pixels                                                                |
| `--batch`              | `16`                                    | Training batch size                                                                        |
| `--project`            | `Experiments`                           | Output root (the script writes under `<project>/Step1-Training`)                           |
| `--name`               | `Classification-Experiment`             | Run folder name                                                                            |
| `--valSplit`           | `0.2`                                   | Validation split of the prepared dataset (ignored when split folders exist)                |
| `--testSplit`          | `0.1`                                   | Test split of the prepared dataset (ignored when split folders exist)                      |
| `--clean`              | off                                     | Delete the project and prepared-dataset directories first                                  |
| `--cuda`               | off                                     | Request CUDA/GPU (falls back to CPU)                                                       |
| `--tune`               | off                                     | Tuning mode: sweep models x hyperparameter sets                                            |
| `--tuneEpochs`         | `30`                                    | Epochs per tuning experiment                                                               |
| `--resume`             | off                                     | Resume tuning from `TuningProgress.json`                                                   |
| `--hparamsFile`        | the shipped `hyperparameters-yolo.json` | Hyperparameter sets for the sweep                                                          |
| `--includeInactive`    | off                                     | Also tune the sets marked `active: false`                                                  |
| `--maxExperiments`     | all combinations                        | Run only a random subset of the grid                                                       |
| `--savePredictions`    | off                                     | Export the per-image predictions CSV (feeds Steps 10/11/12)                                |
| `--modelsFile`         | the shipped `ModelsToTest.json`         | Candidate models for the sweep                                                             |
| `--listHparams`        | off                                     | Print the hyperparameter sets and exit                                                     |
| `--listModels`         | off                                     | Print the parsed models and exit                                                           |

### Step 2 — `Step2Args`

| Flag               | Default                 | Meaning                                                       |
|--------------------|-------------------------|---------------------------------------------------------------|
| `--project`        | `Experiments`           | Project directory to scan for runs                            |
| `--subset`         | `tuning`                | Search scope: `tuning` (the `Tuning/` tree), `runs`, or `all` |
| `--split`          | `test`                  | Split to evaluate on: `test` or `val`                         |
| `--outputFileName` | `EvaluationResults.csv` | Aggregated evaluation CSV filename                            |
| `--failFast`       | off                     | Stop on the first evaluation error                            |
| `--figuresDir`     | `EvaluationFigures`     | Per-run figures directory                                     |
| `--heavy`          | off                     | Per-class metrics and extra figures                           |
| `--exportFailures` | off                     | Write `Failures_<split>.csv` under each run                   |
| `--ece`            | off                     | Compute the Expected Calibration Error                        |

### Step 3 — `Step3Args`

| Flag        | Default  | Meaning                                                   |
|-------------|----------|-----------------------------------------------------------|
| `--csv`     | required | The evaluation CSV from Step 2                            |
| `--output`  | none     | Output path (default `BubblePlot.png` in `Step3-Bubble/`) |
| `--figsize` | `12x6`   | Figure size (width x height, inches)                      |
| `--dpi`     | `720`    | Figure DPI                                                |

### Step 4 — `Step4Args`

| Flag           | Default                             | Meaning                                                            |
|----------------|-------------------------------------|--------------------------------------------------------------------|
| `--evalCsv`    | `Experiments/EvaluationResults.csv` | The evaluation CSV used to find the top model                      |
| `--dataset`    | `IQ-OTHNCCD-YOLO`                   | Prepared dataset root, re-split per trial                          |
| `--numTrials`  | `10`                                | Number of independent trials                                       |
| `--output`     | auto                                | Output directory (auto path near the model/dataset when omitted)   |
| `--trainSplit` | `0.8`                               | Train+validation fraction per trial (test = 1 - trainSplit)        |
| `--epochs`     | `50`                                | Epochs per trial                                                   |
| `--batchSize`  | inferred                            | Batch size (inferred from the best evaluation record when omitted) |
| `--reevalOnly` | off                                 | Skip retraining; re-evaluate the existing best weights             |

### Step 5 — `Step5Args`

| Flag          | Default       | Meaning                                                                                                                                                       |
|---------------|---------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--project`   | `Experiments` | Project folder containing the runs                                                                                                                            |
| `--model`     | none          | Run directory with `weights/` + `args.yaml`                                                                                                                   |
| `--weights`   | none          | Direct `.pt` path (overrides `--model`)                                                                                                                       |
| `--inputDir`  | none          | Images directory; default the run dataset's split                                                                                                             |
| `--split`     | `test`        | Split to use when `--inputDir` is omitted: `train`, `val`, or `test`                                                                                          |
| `--device`    | `cpu`         | `cpu` or `cuda`                                                                                                                                               |
| `--maxImages` | `200`         | Maximum images to process                                                                                                                                     |
| `--imgSize`   | `640`         | Image size for the CAM pass                                                                                                                                   |
| `--outputDir` | none          | Output directory (default under `Step5-Explainability/<run>`)                                                                                                 |
| `--alpha`     | `0.45`        | Overlay transparency (0.0-1.0)                                                                                                                                |
| `--balanced`  | off           | Class-balanced image selection                                                                                                                                |
| `--camType`   | `gradcam`     | CAM technique: `gradcam`, `gradcampp`, `xgradcam`, `eigencam`, `layercam`, `scorecam`, `ablationcam`; comma lists run several; `all` runs every supported one |
| `--figsize`   | `14x12`       | Figure size (width x height, inches)                                                                                                                          |
| `--dpi`       | `720`         | Figure DPI                                                                                                                                                    |
| `--fontSize`  | `14`          | Base font size for overlays                                                                                                                                   |
| `--topN`      | `20`          | Top-N uncertain/confident images in the summary                                                                                                               |
| `--contrast`  | off           | Class-contrast CAM                                                                                                                                            |

### Step 6 — `Step6Args`

| Flag              | Default                    | Meaning                                                                                                                                                                                                                                            |
|-------------------|----------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--dataset`       | required                   | Prepared dataset root (perturbations hit its test images)                                                                                                                                                                                          |
| `--model`         | none                       | Trained weights to evaluate                                                                                                                                                                                                                        |
| `--project`       | `Experiments`              | Project directory for the reports                                                                                                                                                                                                                  |
| `--perturbations` | `gaussian,brightness,jpeg` | Comma-separated perturbations or `all` (the 19 built-in: gaussian, brightness, jpeg, speckle, saltPepper, contrast, shotNoise, motionBlur, downscale, occlusion, colorJitter, fog, snow, spatter, glassBlur, pixelate, saturate, zoomBlur, shadow) |
| `--levels`        | `5,10,20`                  | Comma-separated numeric levels or `all` (the built-in grid 0.1, 0.2, 0.3, 10, 20, 30, 40, 50)                                                                                                                                                      |
| `--batch`         | `8`                        | Batch size for the perturbed inference                                                                                                                                                                                                             |
| `--maxSamples`    | `200`                      | Maximum test images                                                                                                                                                                                                                                |
| `--dpi`           | `720`                      | Figure DPI                                                                                                                                                                                                                                         |

### Step 7 — `Step7Args`

| Flag        | Default         | Meaning                                                                                            |
|-------------|-----------------|----------------------------------------------------------------------------------------------------|
| `--model`   | none            | Trained weights to compress and benchmark                                                          |
| `--project` | `Experiments`   | Project directory for the reports                                                                  |
| `--method`  | `quantize`      | Method: `quantize` (dynamic quantization), `dynamic`, `jit`, `onnx`, `pruneUnstructured`, or `all` |
| `--levels`  | `0.25,0.5,0.75` | Comma-separated levels or `all` (0.0-1.0 in 0.1 steps)                                             |
| `--runs`    | `20`            | Latency measurement repeats                                                                        |
| `--dpi`     | `720`           | Figure DPI                                                                                         |

### Step 8 — `Step8Args`

| Flag                     | Default                 | Meaning                                                              |
|--------------------------|-------------------------|----------------------------------------------------------------------|
| `--unlabeled`            | required                | Unlabeled images folder                                              |
| `--model`                | none                    | Model used to score candidates (deterministic heuristics without it) |
| `--project`              | `Experiments`           | Project folder for the artifacts                                     |
| `--iterations`           | `3`                     | AL iterations (each selects `--batch` samples)                       |
| `--batch`                | `10`                    | Samples selected per iteration                                       |
| `--selectBatchSize`      | `8`                     | Batch size for the scoring predictions                               |
| `--numClasses`           | `3`                     | Class count for the fallback labeling heuristics                     |
| `--dpi`                  | `720`                   | Figure DPI                                                           |
| `--candidateMultiplier`  | `5`                     | Candidate pool = batch x multiplier                                  |
| `--diversitySampling`    | off                     | Embedding-based clustering for diversity                             |
| `--clusterCount`         | `10`                    | Clusters for the diversity selection                                 |
| `--autoIngest`           | off                     | Wait for a signal file or labeled folder each iteration              |
| `--ingestSignalPath`     | `<repo>/ingest.signal`  | The ingestion signal file                                            |
| `--ingestLabeledFolder`  | `<repo>/IngestedLabels` | The ingested labeled samples folder                                  |
| `--ingestTimeout`        | `86400`                 | Seconds to wait for the signal (24 h)                                |
| `--continueOnPartial`    | off                     | Continue on partial ingestion                                        |
| `--benefitThreshold`     | `0.4`                   | Benefit-score categorization threshold                               |
| `--benefitWeightCluster` | `0.4`                   | Cluster-coverage weight in the benefit score                         |

### Step 9 — `Step9Args`

| Flag            | Default       | Meaning                                                                       |
|-----------------|---------------|-------------------------------------------------------------------------------|
| `--sourceModel` | none          | Source weights (empty = search `<project>/Step1-Training` for candidate runs) |
| `--sourceData`  | required      | Source dataset path                                                           |
| `--targetData`  | required      | Target dataset path (must contain a `test/` split for the accuracy checks)    |
| `--epochs`      | `5`           | Fine-tune epochs                                                              |
| `--project`     | `Experiments` | Project directory for the outputs                                             |
| `--batch`       | `8`           | Fine-tune batch size                                                          |
| `--imgsz`       | `224`         | Fine-tune image size                                                          |
| `--dpi`         | `720`         | Figure DPI                                                                    |

### Step 10 — `Step10Args`

| Flag            | Default       | Meaning                                                                                                             |
|-----------------|---------------|---------------------------------------------------------------------------------------------------------------------|
| `--predictions` | none          | Per-image predictions CSV (with a `group` column for subgroup analysis); omitted = discover per-run prediction CSVs |
| `--project`     | `Experiments` | Project directory for the reports                                                                                   |
| `--dpi`         | `720`         | Figure DPI                                                                                                          |

### Step 11 — `Step11Args`

| Flag           | Default       | Meaning                                                                        |
|----------------|---------------|--------------------------------------------------------------------------------|
| `--baseline`   | none          | Baseline predictions CSV (synthesized when omitted)                            |
| `--current`    | none          | Current predictions CSV (discovered under the project runs when omitted)       |
| `--project`    | `Experiments` | Project folder for the reports                                                 |
| `--metric`     | none          | Drift metric: `psi`, `jsd`, or `kl`; omitted = all three                       |
| `--threshold`  | none          | Action threshold; omitted = the built-in grid (0.05, 0.1, 0.2, 0.25, 0.3, 0.5) |
| `--maxSamples` | `1000`        | Maximum rows to load                                                           |
| `--dpi`        | `720`         | Figure DPI                                                                     |

### Step 12 — `Step12Args`

| Flag            | Default       | Meaning                                                                                                               |
|-----------------|---------------|-----------------------------------------------------------------------------------------------------------------------|
| `--project`     | `Experiments` | Project folder for the outputs                                                                                        |
| `--predictions` | none          | Predictions CSV with probabilities and true labels                                                                    |
| `--method`      | none          | Calibration method: `temperature`, `platt`, `isotonic`, `histogram`, `beta`, `none`, or `all`; omitted = every method |
| `--valFraction` | `0.2`         | Hold-out fraction for fitting the calibrator                                                                          |
| `--maxSamples`  | `20000`       | Maximum samples for fitting                                                                                           |
| `--dpi`         | `720`         | Figure DPI                                                                                                            |

### Step 13 — `Step13Args`

| Flag            | Default       | Meaning                                                                  |
|-----------------|---------------|--------------------------------------------------------------------------|
| `--project`     | `Experiments` | Project folder for the reports                                           |
| `--clientsDir`  | none          | Per-client dataset folders (required for real evaluation)                |
| `--rounds`      | `5`           | Federated rounds to report                                               |
| `--localEpochs` | `1`           | Local epochs per client per round (informational)                        |
| `--model`       | none          | Base model weights (empty = discover the best model from Step 2 outputs) |
| `--dp`          | off           | Differential-privacy accounting                                          |
| `--epsilon`     | `1.0`         | Per-round epsilon to report (with `--dp`)                                |
| `--delta`       | `1e-5`        | Delta for the accounting block                                           |
| `--maxSamples`  | `500`         | Maximum samples per client                                               |
| `--output`      | none          | Output folder override (default `<project>/Step13/<run>`)                |

### Step 14 — `Step14Args`

| Flag              | Default       | Meaning                                                            |
|-------------------|---------------|--------------------------------------------------------------------|
| `--project`       | `Experiments` | Project folder for the artifacts                                   |
| `--model`         | none          | Base model weights (omitted = simulation mode)                     |
| `--streamDir`     | none          | Folder of sequential batch subfolders (omitted = simulated stream) |
| `--strategy`      | `replay`      | Strategy: `fineTune`, `replay`, or `ewc`                           |
| `--replaySize`    | `200`         | Replay buffer size (strategy `replay`)                             |
| `--updates`       | `10`          | Maximum incremental updates from the stream                        |
| `--streamBatches` | `10`          | Synthetic stream batches (simulation)                              |
| `--batchSize`     | `32`          | Samples per synthetic batch (simulation)                           |
| `--simulate`      | off           | Run the simulation instead of model updates                        |
| `--output`        | none          | Output folder override (default `<project>/Step14/<run>`)          |

## Verifying your configuration

```{tip} Run the pre-flight validator
`scripts/VerifyConfig.py` validates the shipped configuration files without importing the training
stack: every `ModelsToTest.json` entry against the classification catalog, every hyperparameter set
against the 19 required keys (with at least one set active), and the three dataset-config fixtures
against the Step 0 contract — the same checks CI runs on every push:

```bash
python scripts/VerifyConfig.py
```

```
