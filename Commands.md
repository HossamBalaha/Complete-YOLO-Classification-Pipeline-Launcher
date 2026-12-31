# Commands

The copy-pasteable, step-by-step terminal sequence covering the full project lifecycle. Every command runs
from the repository root. The pipeline is driven two ways: the launcher (`RunPipeline.sh` on Linux/macOS,
`RunPipeline.bat` on Windows) with its edit-in-file CONFIGURATION section, and the fifteen step scripts
invoked directly with the flags defined in `Args.py`. The authoritative per-flag reference is
`docs/configuration.md`; this file is the walk-through.

## 1. Environment Setup

```bash
# Create and activate a virtual environment (Python 3.10+ is the dependency floor).
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install the pinned dependencies: torch, torchvision, ultralytics, the HMB Helpers
# Package (0.8.0 module layout), captum, OpenCV, scikit-learn, and betacal.
pip install -r requirements.txt

# GPU users: the command above installs the default PyTorch build. For CUDA builds,
# follow the Ultralytics installation guide (https://docs.ultralytics.com/install/),
# which links the PyTorch CUDA install commands for each platform.

# Verify the environment: syntax over every script, then the unit suite.
python -m compileall -q .
python -m pytest tests/
```

The launcher automatically prefers a `venv/` beside itself when one exists, so creating the environment with
exactly the name `venv` in the repository root means `./RunPipeline.sh` and `RunPipeline.bat` use it without
any activation.

## 2. Dataset Preparation

```bash
# Place any folder-based image dataset on disk. Three layouts are accepted:
#
# Option A (nested class folders - the default): the pipeline splits it.
#   <dataset>/<ClassName>/*.png
#   Step 0 flags control the ratios:  --splits "train=0.8,val=0.1,test=0.1"
#   (omitted, Step 0 falls back to 70/15/15; Step 1 uses --valSplit/--testSplit.)
#
# Option B (pre-split layout): Step 0 detects it and applies no further splits.
#   <dataset>/train/<ClassName>/*.png
#   <dataset>/val/<ClassName>/*.png
#   <dataset>/test/<ClassName>/*.png
#   (The split folder names default to train,val,test; override with
#    Step 0's --preSplitNames.)
#
# Option C (custom mapping): describe the layout in a DatasetConfig.json and let
#   Step 0 generate it, or hand-edit the shipped template. The six required keys
#   are name, description, datasetFormat, classes, classMappings, splits; the
#   classMappings section maps your real folder names onto the declared classes.
python Step_0_GenerateConfig.py --dataset ./data --output ./data/DatasetConfig.json \
  --splits "train=0.8,val=0.1,test=0.1" --description "My dataset"
```

The repository ships three worked examples of the dataset config contract: `dataset_config_template.json`
(blank), `dataset_config_ct_scan.json` (five classes, folder names mapped onto CamelCase class names), and
`dataset_config_iq_othnccd.json` (three classes; the mapping even repairs the source dataset's "Bengin
cases" typo). Step 1 also auto-discovers a `DatasetConfig.json` placed inside the dataset root.

## 3. Configure the Launcher

Edit the CONFIGURATION section of `RunPipeline.sh` (or `RunPipeline.bat`, which mirrors it). The core
variables:

| Variable                                               | Default (`.sh`)                   | Controls                                                                                                               |
|--------------------------------------------------------|-----------------------------------|------------------------------------------------------------------------------------------------------------------------|
| `RUN_STEP_0` … `RUN_STEP_14`                           | 1 for Step 0, 0 for the rest      | Enable (1) or disable (0) each of the fifteen steps                                                                    |
| `DRY_RUN`                                              | 0                                 | 1 = print the pre-flight summary and exit without executing (edit it in the file or pass `DRY_RUN=1 ./RunPipeline.sh`) |
| `LIST_MODELS`                                          | 0                                 | 1 = print the parsed `ModelsToTest.json` entries and exit (works as an env var or via `./RunPipeline.sh --listModels`) |
| `LIST_HPARAMS`                                         | 0                                 | 1 = print the hyperparameter sets with their active flags and exit (also `./RunPipeline.sh --listHparams`)             |
| `PAUSE_ON_ERROR`                                       | 1                                 | Pause interactively when a step fails (set 0 for unattended/CI runs)                                                   |
| `DATASET_PATH`                                         | `path/to/your/dataset`            | The raw dataset root (Steps 0 and 1)                                                                                   |
| `DATASET_CONFIG`                                       | `path/to/your/DatasetConfig.json` | Passed to Step 1 as `--datasetConfig`                                                                                  |
| `OUTPUT_DIR`                                           | `PreparedDataset-YOLO`            | Where the prepared YOLO-format dataset is written                                                                      |
| `PROJECT_DIR`                                          | `Experiments`                     | Where every step writes its outputs                                                                                    |
| `TIMESTAMP_POSTFIX`                                    | 0                                 | 1 = append `YYYYMMDD_HHMMSS` to the project directory per run                                                          |
| `STEP1_MODEL`                                          | `yolo26n-cls.pt`                  | The model identifier for single-run training                                                                           |
| `STEP1_EPOCHS` / `STEP1_IMG_SIZE` / `STEP1_BATCH_SIZE` | 5 / 640 / 16                      | The training shape                                                                                                     |
| `STEP1_EXPERIMENT_NAME`                                | `Classification-Experiment`       | The run name under `Step1-Training/`                                                                                   |
| `STEP1_VAL_SPLIT` / `STEP1_TEST_SPLIT`                 | 0.1 / 0.1                         | Split ratios when Step 1 prepares the dataset                                                                          |
| `STEP1_ENABLE_TUNING`                                  | 1                                 | 1 = run the model x hyperparameter sweep instead of a single run                                                       |
| `STEP1_TUNE_EPOCHS`                                    | 5                                 | Epochs per tuning experiment                                                                                           |
| `STEP1_HYPERPARAMS_FILE`                               | `hyperparameters-yolo.json`       | The hyperparameter sets file                                                                                           |
| `STEP1_MODELS_FILE`                                    | `ModelsToTest.json`               | The tuning model list                                                                                                  |
| `STEP1_INCLUDE_INACTIVE`                               | 0                                 | 1 = add `--includeInactive` (the `.sh` also honors `INCLUDE_INACTIVE=1` in the environment)                            |
| `STEP1_MAX_EXPERIMENTS`                                | 3                                 | Cap the sweep at a random subset (empty = the full grid)                                                               |
| `STEP1_RESUME_TUNING` / `STEP1_CLEAN_START`            | 0 / 0                             | Add `--resume` (continue from `TuningProgress.json`) / `--clean` (delete the project and prepared dataset first)       |
| `STEP1_CUDA` / `STEP1_SAVE_PREDICTIONS`                | 0 / 0                             | Add `--cuda` / `--savePredictions`                                                                                     |

Every remaining launcher variable is a per-step `STEPN_*` group mapping one-to-one onto that step's flags:
`STEP0_*` (output, splits, min samples, description, pre-split names, DPI), the Step 1 balancing knobs
(`STEP1_BALANCE_DATASET`, `STEP1_BALANCE_METHOD`, `STEP1_MIN_SAMPLES_PER_CLASS`, `STEP1_BALANCE_TARGET`),
`STEP2_EVAL_*` (subset, split, output, figures dir, fail fast, heavy, export failures, ECE, reeval-only),
`STEP3_VIZ_*` (CSV, output, figsize, DPI), `STEP4_*` (dataset, eval CSV, trials, train split, epochs, batch,
output), `STEP5_EXPL_*` (run, weights, device, images, input dir, CAM type, and the figure knobs),
`STEP6_*` / `STEP7_*` (dataset, model, perturbations/method, levels, batch/runs, max samples, DPI), the
`STEP8_*` group (unlabeled, model, iterations, batches, diversity and clustering, auto-ingest, benefit
weights), `STEP9_*` (source model/data, target data, epochs, batch, imgsz, DPI), and the `STEP10_*` /
`STEP11_*` / `STEP12_*` prediction, metric, threshold, and sample-cap groups. The `.bat` mirrors all of them
with Windows path conventions (its `OUTPUT_DIR` / `PROJECT_DIR` defaults are `path/to/your/...` placeholders
and its `STEP6_LEVELS` default is `0.1,0.25,0.5,0.75,1.0` instead of `all`).

The model- and predictions-pointing variables ship empty so every step discovers its inputs itself:
`STEP5_EXPL_RUN`, `STEP5_EXPL_INPUT_DIR`, `STEP6_MODEL`, `STEP7_MODEL`, `STEP10_PREDICTIONS`,
`STEP11_PREDICTIONS`, and `STEP12_PREDICTIONS` default to auto-discovery over the project's runs (Steps 5-7
over `Step4-MultiTrial`, Steps 10-12 over the prediction CSVs). Point any of them at an explicit file — for
example `STEP6_MODEL=$PROJECT_DIR/Step4-MultiTrial/Trial_001/Training/weights/best.pt` — to override the
discovery. The `STEP13_*` and `STEP14_*` groups carry the federated and continual-learning settings
(`STEP13_CLIENTS_DIR`, `STEP13_ROUNDS`, `STEP13_DP`/`STEP13_EPSILON`/`STEP13_DELTA`;
`STEP14_STRATEGY`, `STEP14_REPLAY_SIZE`, `STEP14_STREAM_DIR`, `STEP14_SIMULATE`).

## 4. Run the Pipeline

```bash
# Run every step whose RUN_STEP_*=1 is set, in order, with the configured arguments.
./RunPipeline.sh                       # Linux/macOS
RunPipeline.bat                        # Windows (double-click works too)

# Inspect before executing: print the parsed model catalog and exit.
LIST_MODELS=1 ./RunPipeline.sh         # equivalent: ./RunPipeline.sh --listModels

# Print the hyperparameter sets with their active flags and exit.
LIST_HPARAMS=1 ./RunPipeline.sh        # equivalent: ./RunPipeline.sh --listHparams

# Pull inactive hyperparameter sets into the tuning sweep without editing the file.
INCLUDE_INACTIVE=1 ./RunPipeline.sh

# The built-in help.
./RunPipeline.sh --help
```

Notes on the launcher's behavior, verified against the scripts:

- `DRY_RUN=1` prints the pre-flight summary (dataset path, config, output dir, project dir, enabled steps,
  the Python/PyTorch/Ultralytics environment check) and exits before any step runs; it works both as an
  edit-in-file switch and as the `DRY_RUN=1 ./RunPipeline.sh` environment form, like `LIST_MODELS`,
  `LIST_HPARAMS`, and `INCLUDE_INACTIVE`.
- The launcher warns with an interactive cancel prompt when `DATASET_PATH` does not exist, refuses to start
  Step 8 without `STEP8_UNLABELED`, and refuses Step 9 without `STEP9_SOURCE_DATA` and `STEP9_TARGET_DATA`.
- Steps 13 and 14 have launcher toggles (`RUN_STEP_13`, `RUN_STEP_14`) and `STEP13_*` / `STEP14_*` groups; they can also
  be run directly (see the next section).
- On an SLURM cluster, `RunPipeline.sh` doubles as a submission script (`sbatch RunPipeline.sh`); its header
  requests one GPU, 48 CPUs, 250 GB of memory, and a 48-hour wall time.

## 5. Run Individual Steps

Every step is a standalone script; the flags below are the ones defined in `Args.py`. `<predictions.csv>`
stands for a per-image predictions CSV produced with `--savePredictions` (Step 1) or by the evaluation
helpers.

| Step                 | Command                                                                                                                                                                                               |
|----------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 0                    | `python Step_0_GenerateConfig.py --dataset ./data --output ./data/DatasetConfig.json --splits "train=0.8,val=0.1,test=0.1" --minSamples 10`                                                           |
| 1 (train)            | `python Step_1_Train.py --dataset ./data --outputDatasetDir PreparedDataset-YOLO --model yolo26n-cls.pt --epochs 50 --imgsz 224 --batch 16 --project Experiments --name Run1`                         |
| 1 (bare stem)        | `python Step_1_Train.py --dataset ./data --model yolo26n` (resolves to `yolo26n-cls.pt` automatically)                                                                                                |
| 1 (scratch YOLO12)   | `python Step_1_Train.py --dataset ./data --model yolo12n-cls.yaml`                                                                                                                                    |
| 1 (tuning sweep)     | `python Step_1_Train.py --dataset ./data --outputDatasetDir PreparedDataset-YOLO --tune --tuneEpochs 30 --modelsFile ModelsToTest.json --hparamsFile hyperparameters-yolo.json --project Experiments` |
| 1 (resume a sweep)   | add `--resume` to the tuning command; completed experiments are skipped via `TuningProgress.json`                                                                                                     |
| 1 (inspect)          | `python Step_1_Train.py --listModels` and `python Step_1_Train.py --listHparams`                                                                                                                      |
| 2                    | `python Step_2_Evaluate.py --project Experiments --subset all --split test --heavy --ece --exportFailures`                                                                                            |
| 3                    | `python Step_3_Visualize.py --csv Experiments/Step2-Evaluation/EvaluationResults.csv --figsize 14x10 --dpi 720`                                                                                       |
| 4                    | `python Step_4_MultiTrial.py --evalCsv Experiments/Step2-Evaluation/EvaluationResults.csv --dataset PreparedDataset-YOLO --numTrials 5 --epochs 50 --trainSplit 0.8`                                  |
| 4 (re-evaluate only) | add `--reevalOnly` to skip retraining and re-evaluate the top-1 weights                                                                                                                               |
| 5                    | `python Step_5_Explainability.py --project Experiments --weights Experiments/Step1-Training/Run1/weights/best.pt --camType gradcam --maxImages 20 --balanced`                                         |
| 6                    | `python Step_6_Robustness.py --dataset PreparedDataset-YOLO --model Experiments/Step4-MultiTrial/Trial_001/Training/weights/best.pt --perturbations all --levels all --maxSamples 500`                |
| 7                    | `python Step_7_Compression.py --project Experiments --model Experiments/Step4-MultiTrial/Trial_001/Training/weights/best.pt --method all --runs 25`                                                   |
| 8                    | `python Step_8_ActiveLearning.py --unlabeled ./unlabeled --project Experiments --iterations 3 --batch 10 --diversitySampling --clusterCount 10`                                                       |
| 9                    | `python Step_9_DomainAdaptation.py --project Experiments --sourceModel Experiments/Step1-Training/Run1/weights/best.pt --sourceData ./source --targetData ./target --epochs 5 --batch 8 --imgsz 224`  |
| 10                   | `python Step_10_FairnessX.py --project Experiments --predictions <predictions.csv>`                                                                                                                   |
| 11                   | `python Step_11_DriftDetection.py --project Experiments --current <predictions.csv> --baseline <baseline.csv> --metric psi --threshold 0.1`                                                           |
| 12                   | `python Step_12_ModelCalibration.py --project Experiments --predictions <predictions.csv> --method temperature --valFraction 0.2`                                                                     |
| 13                   | `python Step_13_FederatedLearning_and_Privacy.py --project Experiments --clientsDir ./clients --rounds 5 --dp --epsilon 1.0 --delta 1e-5`                                                             |
| 14 (simulate)        | `python Step_14_ContinualLearning.py --project Experiments --simulate --strategy replay --replaySize 200 --updates 10`                                                                                |
| 14 (stream scaffold) | `python Step_14_ContinualLearning.py --project Experiments --streamDir ./stream_batches --strategy ewc --updates 10`                                                                                  |

Step-specific notes, verified against the scripts:

- Step 1 trains from `DEFAULT_YOLO_HPARAMS` in single-run mode; the tuning sweep reads the active sets from
  `hyperparameters-yolo.json` (thirty sets ship, one active) over the models in `ModelsToTest.json` (twenty
  identifiers). Outputs land under `Experiments/Step1-Training/` — single runs in `Step1-Training/<name>/`,
  sweep runs in `Step1-Training/Tuning/<model>_<hparams>/`, with `TuningProgress.json`, `TuningResults.csv`,
  and `BestConfiguration.json` at the step root.
- Step 5's `--camType` accepts `gradcam`, `gradcampp`, `xgradcam`, `eigencam`, `layercam`, `scorecam`,
  `ablationcam`, a comma-separated list of them, or `all`.
- Step 7's `--method` accepts `jit`, `onnx`, `pruneUnstructured`, `dynamic`, or `all` (the launcher
  default).
- Steps 10-12 also run in discovery mode: omit `--predictions` / `--current` and they search the project's
  runs for prediction CSVs themselves.
- Step 13 resolves its base model from `--model` or from the Step 2 evaluation outputs; `--clientsDir` (one
  class-folder dataset per client) is required for the real evaluation.

## 6. Validate and Verify

```bash
# Gate 1 - syntax: byte-compile every script (the CI matrix runs this on 3.10 and 3.12).
python -m compileall -q .

# Gate 2 - tests: the unit suite over the catalog, resolution, loaders, and helpers
# (pytest.ini declares the Test_*.py collection pattern).
python -m pytest tests/

# Gate 3 - configuration: ModelsToTest.json and DEFAULT_YOLO_MODELS_SWEEP against the
# registry in utils/SimpleUtils.py (parsed with ast, no heavy imports), the required
# hyperparameter keys, and the three dataset_config_*.json fixtures against the
# Step 0 contract (six required keys, mapping targets inside the class list, splits
# summing to 1.0).
python scripts/VerifyConfig.py

# Gate 4 - governance: the required files exist, CITATION.cff and every workflow parse
# as YAML, no bytecode is tracked, and no placeholder text survives in the governance
# markdown files.
python .github/scripts/CheckRepo.py

# Gate 5 - lint: the warning-count ratchet against .lint-warning-budget (errors always
# fail; warnings may never exceed the budget).
python tools/RunLintBudget.py

# Catalog inspection: print the twenty parsed models and exit.
python Step_1_Train.py --listModels

# End-to-end smoke run on generated data (MNIST, CIFAR-10, or synthetic images):
python tests/TestPipeline.py --dataset synthetic --epochs 2 --projectDir Test-Experiments
python tests/TestPipeline.py --dataset mnist --runSteps 0,1,2   # only the listed steps
```

CI (`.github/workflows/ci.yml`) runs gates 1, 3, and 4 on every push and pull request; the training steps
are deliberately not executed there (they download pretrained weights and need GPUs — see
`KNOWN-ISSUES.md`).

## 7. Package a Release

```bash
# Build the deterministic release archive locally. The tool takes no arguments: it
# reads the version from CITATION.cff (the single source of truth), excludes
# version-control and CI internals, and writes a byte-stable ZIP with a fixed
# timestamp into ReleaseArtifacts/.
python tools/PackageRelease.py
# -> ReleaseArtifacts/Complete-YOLO-Classification-Pipeline-Launcher_2027-01-01.zip

# Tagging a release (maintainer): bump the version and date-released in CITATION.cff,
# add the CHANGELOG.md entry, then tag and push.
git tag -a v2027-01-01 -m "Pipeline release 2027-01-01"
git push origin v2027-01-01
```

The release workflow (`.github/workflows/release.yml`) triggers on `v*` tags: it verifies the tag matches
the `CITATION.cff` version (a mismatch fails the release — bump the file and re-tag instead of forcing it),
builds the same archive through `tools/PackageRelease.py`, attaches it to a GitHub Release with a SHA-256
checksum sidecar, and — when the Zenodo integration is enabled — archives the release and mints the DOI
automatically.
