# YOLO11 Universal Image Classification Pipeline

[![Repo Size](https://img.shields.io/github/repo-size/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher?style=flat-square)](https://github.com/HossamBalaha)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue?style=flat-square)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.7-orange.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO11](https://img.shields.io/badge/Model-YOLO11-brightgreen.svg)](https://docs.ultralytics.com/models/yolov11/)
[![Status](https://img.shields.io/badge/status-Active-brightgreen?style=flat-square)](README.md)
[![Dependencies](https://img.shields.io/badge/Dependencies-numpy%20%7C%20torch%20%7C%20pandas-lightgrey.svg)](requirements.txt)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-blue?style=flat-square)](LICENCE)
[![Support Me](https://img.shields.io/badge/Support-☕%20Buy%20Me%20a%20Coffee-yellow?style=flat-square)](https://coff.ee/hossambalaha)

Complete end-to-end pipeline for training, evaluating, and validating YOLO11 classification models on **any image
classification dataset** with comprehensive model and hyperparameter tuning, experiment limiting, and robust multi-trial
validation.

**Works with:**

- ✅ Any image classification dataset (nested folders, flat naming, or pre-split)
- ✅ CIFAR-style datasets
- ✅ Medical imaging datasets and other domain-specific datasets
- ✅ Any custom image classification dataset via a small JSON mapping file when needed

> Note: The code in this repository was tested during development on several datasets (for example, the IQ-OTHNCCD and a
> CT-scan lung dataset). Sample dataset configuration files for those tests are included (e.g.
`dataset_config_iq_othnccd.json`, `dataset_config_ct_scan.json`) and can be used as templates.

**Author:** Hossam Magdy Balaha  
**GitHub:** [https://github.com/HossamBalaha](https://github.com/HossamBalaha)  
**CV:** [hossambalaha.github.io](https://hossambalaha.github.io/)  
**Support:** [☕ Buy Me a Coffee](https://coff.ee/hossambalaha)  
**Status:** Active Development

---

## 📋 Table of Contents

1. [Quick Start](#-quick-start)
2. [Installation](#-installation)
3. [Key Features](#-key-features)
4. [Dataset Support](#-dataset-support)
5. [Step 0: Generate Config](#-step-0-generate-config)
6. [Step 1: Training](#-step-1-training)
7. [Step 2: Evaluation](#-step-2-evaluation)
8. [Step 3: Visualization](#-step-3-visualization)
9. [Step 4: Multi-Trial Validation](#-step-4-multi-trial-validation)
10. [Step 5: Explainability](#-step-5-explainability)
11. [Configuration Files](#-configuration-files)
12. [Script Outputs & Examples](#-script-outputs--examples)
13. [Testing the Pipeline](#-testing-the-pipeline)
14. [Troubleshooting](#-troubleshooting)
15. [Project Structure](#-project-structure)
16. [References](#-references)
17. [License](#-license)

---

## 🚀 Quick Start

### 1-Minute Setup

```bash
# Preferred: install from the pinned requirements file (recommended for reproducibility).
pip install -r requirements.txt

# Alternatively install core packages individually (some packages like torch/ultralytics
# may require platform-specific installation instructions; see notes below).
pip install ultralytics scikit-learn numpy torch torchvision pandas matplotlib pyyaml HMB

# Run complete pipeline (all 5 steps).
./RunPipeline.sh          # Linux/Mac
# or
RunPipeline.bat           # Windows
```

Important notes about hardware:

- Step 0: Generate Config can run on CPU and will create a `DatasetConfig.json` file for your dataset automatically.
- Training (Step 1 and multi-trial retraining) requires a CUDA-enabled GPU. The training script checks for CUDA
  and will exit with an error if CUDA isn't available. Use a machine with CUDA-compatible GPU (6GB+ VRAM recommended).
- `TestPipeline.py` may attempt to run Step 1 (training). On CPU-only systems run `python TestPipeline.py --skipSteps 1`
  or
  choose `--skipSteps` to avoid training steps that require CUDA.

### Generating a dataset config (Step 0).

If you don't have a `DatasetConfig.json` for your dataset, generate one with the included helper script:

```bash
# Generate DatasetConfig.json at the dataset root.
python Step_0_GenerateConfig.py --dataset "path/to/your/dataset"

# Optionally override splits and description:
python Step_0_GenerateConfig.py --dataset "path/to/your/dataset" --splits train=0.75,val=0.15,test=0.10 --description "MyDataset"
```

Notes about the generated config file and naming conventions:

- The generator writes a CamelCase file named `DatasetConfig.json` by default in the dataset root.
- The dataset preparation step writes `Dataset.yaml` and a provenance file `DatasetManifest.json` into the prepared
  YOLO dataset folder (`PreparedDataset-YOLO` by default).
- On case-sensitive filesystems (Linux/macOS) the CamelCase filenames matter. If you prefer lower-case filenames change
  the handler or rename files accordingly.
- To include Step 0 in the launcher, set `RUN_STEP_0=1` in `RunPipeline.sh` or `RunPipeline.bat` (this will run
  `Step_0_GenerateConfig.py` before Step 1).

---

## 📥 Installation

### Requirements

- **Python:** 3.8+
- **GPU:** CUDA-enabled (required for training; 6GB+ VRAM recommended)
    - The training script (`Step_1_Train.py`) requires CUDA and will exit if `torch.cuda.is_available()` is False.
    - Evaluation, visualization and explainability can run on CPU but may be slower.
- **OS:** Windows, Linux, or macOS

### Dependencies

```bash
# Core packages.
pip install ultralytics scikit-learn numpy torch torchvision pandas matplotlib pyyaml

# Optional (advanced metrics and HMB utilities).
pip install HMB

# CUDA 11.8 support (recommended).
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Verify Installation

```bash
# Check Python.
python --version

# Check GPU.
nvidia-smi

# Check PyTorch.
python -c "import torch; print(torch.cuda.is_available())"
```

---

## ✨ Key Features

### ✅ Universal Dataset Support

- Auto-detects dataset structure (nested, flat, pre-split).
- Works with ANY image classification dataset.
- Custom class mapping via `dataset_config.json`.
- Automatic class name fixing (e.g., "Benign" spelled correctly from common typos).

### ✅ Comprehensive Tuning

- Tests 5 YOLO models (Nano to XLarge).
- Customizable hyperparameter search space.
- Random sampling with `--maxExperiments` limit (if specified, a random subset of all model/config combinations is
  used).
- Resume capability - continue interrupted tuning sessions using `--resume` (progress saved to `Tuning_Progress.json`).
- Hyperparameters file passed with `--hparamsFile` supports JSON or YAML lists of parameter sets.
- Reproducible results with seed control.
- Auto-detection of model architecture and batch size in multi-trial mode.

### ✅ Robust Evaluation

- Confusion matrix computation.
- 6 key metrics: Precision, Recall, F1, Accuracy, Specificity, BAC.
- Weighted Average (comprehensive score).
- Per-run and aggregate analysis.
- Top-1 and Top-5 accuracy metrics.
- New evaluation options (`--heavy`, `--exportFailures`, `--ece`) for per-class metrics, exporting misclassified
  samples, and Expected Calibration Error.

### ✅ Rich Visualization

- Bubble plots (model size vs performance).
- Color-coded by configuration type.
- Performance zones highlighted (Low/Medium/High).
- Customizable resolution (72-1200 DPI).
- PDF and PNG output formats.
- `Step_3_Visualize.py` gained `--calibration`, `--perclass` and `--fast` flags for publication-ready plots and optional
  per-class figures.

### ✅ Multi-Trial Validation

- Independent training for each trial with different data splits.
- 95% confidence intervals and statistical analysis (reports generated).
- Per-trial weighted metrics (CSV export).
- ROC-AUC and Precision-Recall curves with confidence bands when probabilities are available.
- `Step_4_MultiTrial.py` can automatically pick the top model from evaluation (`EvaluationResults.csv`), promote the
  `best.pt` to project root for convenience, and supports a fast `--reevalOnly` mode (skip retraining).

### ✅ Explainability

- Grad-CAM-based saliency utilities (currently Grad-CAM is implemented). The explainability step supports class-balanced
  sampling, top-N uncertainty/confidence summaries, and class-contrast mode that targets the strongest non-predicted
  class.
- Outputs per-image Overlays, Annotated panels, raw heatmaps, and CSV/JSON summaries (including `TopN_Summary.json` and
  `Params.json`).

### ✅ Full Automation

- Complete pipeline scripts (BAT and SH).
- Configurable parameters in launcher scripts.
- Real-time output flushing (no buffering).
- Clear progress messages and error handling.

---

## 📊 Dataset Support

### Supported Formats

#### 1. **Nested Folders** (Most Common)

```
dataset/
├── class1/
│   ├── image1.jpg
│   └── image2.jpg
├── class2/
│   └── image3.jpg
└── class3/
    └── image4.jpg
```

✅ Auto-detected. No config needed.

#### 2. **Flat Structure**

```
dataset/
├── class1_image1.jpg
├── class1_image2.jpg
├── class2_image1.jpg
└── class3_image1.jpg
```

✅ Auto-detected. Class extracted from filename prefix.

#### 3. **Pre-Split Dataset**

```
dataset/
├── train/
│   ├── class1/
│   └── class2/
├── val/
│   ├── class1/
│   └── class2/
└── test/
    ├── class1/
    └── class2/
```

✅ Auto-detected. Existing splits used.

#### 4. **Domain-specific / Medical Datasets (Example mappings)**

Some datasets use non-standard folder names or typos. Use a `dataset_config.json` mapping file to normalize class names
and folder labels. Sample mapping files are included in the repo and can be adapted to your dataset.

#### 5. **Custom Structures**

Use `dataset_config.json` for custom class mappings:

```json
{
  "datasetFormat": "nested",
  "classes": [
    "class1",
    "class2"
  ],
  "classMappings": {
    "folder_class1": "class1",
    "folder_class2": "class2"
  }
}
```

### YOLO Format Output

All datasets are converted to YOLO classification format:

```
PreparedDataset-YOLO/
├── Dataset.yaml
├── train/
│   ├── class1/
│   ├── class2/
│   └── class3/
├── val/
│   ├── class1/
│   ├── class2/
│   └── class3/
└── test/
    ├── class1/
    ├── class2/
    └── class3/
```

---

## 🎯 Step 1: Training

### Command-Line Arguments

| Argument           | Type  | Default                     | Description                                                                    |
|--------------------|-------|-----------------------------|--------------------------------------------------------------------------------|
| `--dataset`        | str   | **Required**                | Path to dataset directory (auto-detects class structure)                       |
| `--datasetConfig`  | str   | None                        | Optional custom config file for dataset class mapping                          |
| `--outputDir`      | str   | Auto-generated              | Prepared dataset output directory (YOLO format)                                |
| `--model`          | str   | `yolo11n-cls.pt`            | YOLO classification model (n/s/m/l/x)                                          |
| `--epochs`         | int   | `50`                        | Training epochs for single training run                                        |
| `--imgsz`          | int   | `640`                       | Input image size                                                               |
| `--batch`          | int   | `16`                        | Batch size                                                                     |
| `--project`        | str   | `Experiments`               | Project output directory                                                       |
| `--name`           | str   | `Classification-Experiment` | Experiment name prefix                                                         |
| `--valSplit`       | float | `0.2`                       | Validation split ratio                                                         |
| `--testSplit`      | float | `0.1`                       | Test split ratio                                                               |
| `--tune`           | flag  | False                       | Enable comprehensive tuning mode (tests all 5 YOLO models)                     |
| `--tuneEpochs`     | int   | `30`                        | Epochs per tuning experiment (used if `--tune` enabled)                        |
| `--resume`         | flag  | False                       | Resume tuning from previous progress (skips completed experiments)             |
| `--clean`          | flag  | False                       | Remove existing project directory before starting (WARNING: deletes all data!) |
| `--hparamsFile`    | str   | `hyperparameters.json`      | Path to hyperparameter sets file (JSON or YAML list). See examples below.      |
| `--maxExperiments` | int   | None                        | Max experiments (random subset if specified)                                   |

Notes and behavior changes:

- Training (the single-run path and tuning) now requires a CUDA-enabled GPU. `Step_1_Train.py` checks
  `torch.cuda.is_available()` and exits if CUDA is not available.
- `--hparamsFile` may be JSON or YAML. The file must contain a list/array of hyperparameter mappings. Each entry must
  include required keys: `name`, `lr0`, `lrf`, `momentum`, `weight_decay`, `warmup_epochs`, and `batch`.
- `--maxExperiments` (when tuning) will randomly select a subset of all model/hyperparameter combinations. If omitted,
  the full cross-product of models × hyperparameter sets is run.
- Progress during tuning is saved to `{project}/Tuning_Progress.json`. Use `--resume` to skip already-completed
  experiments.
- After tuning, the best configuration is saved to `{project}/BestConfiguration.json` (includes selected hyperparameters
  and metrics).

### Available Models

| Model          | Size   | Speed | Accuracy | Best For        |
|----------------|--------|-------|----------|-----------------|
| yolo11n-cls.pt | Nano   | ⚡⚡⚡   | ⭐⭐       | Quick tests     |
| yolo11s-cls.pt | Small  | ⚡⚡    | ⭐⭐⭐      | Balanced        |
| yolo11m-cls.pt | Medium | ⚡     | ⭐⭐⭐⭐     | **Recommended** |
| yolo11l-cls.pt | Large  | 🐌    | ⭐⭐⭐⭐⭐    | High accuracy   |
| yolo11x-cls.pt | XLarge | 🐌🐌  | ⭐⭐⭐⭐⭐    | Max accuracy    |

### Training Examples

**Quick Test (5 epochs, single model):**

```bash
python Step_1_Train.py --dataset "path/to/dataset" --epochs 5
```

**Standard Training (50 epochs):**

```bash
python Step_1_Train.py --dataset "path/to/dataset" --epochs 50 --batch 16
```

**Comprehensive Tuning (all 5 models, all hyperparams):**

```bash
python Step_1_Train.py \
  --dataset "path/to/dataset" \
  --tune \
  --tuneEpochs 30 \
  --hparamsFile hyperparameters.json
```

**Limited Tuning (10 random experiments):**

```bash
python Step_1_Train.py \
  --dataset "path/to/dataset" \
  --tune \
  --tuneEpochs 30 \
  --maxExperiments 10
```

**Resume Interrupted Tuning:**

```bash
python Step_1_Train.py \
  --dataset "path/to/dataset" \
  --tune \
  --tuneEpochs 30 \
  --resume
```

**Clean Start (removes old experiments):**

```bash
python Step_1_Train.py \
  --dataset "path/to/dataset" \
  --tune \
  --tuneEpochs 30 \
  --clean
```

**Timestamp Mode (use RunPipeline scripts with TIMESTAMP_POSTFIX=1):**

```bash
# Edit RunPipeline.bat or RunPipeline.sh and set:
TIMESTAMP_POSTFIX=1
RUN_STEP_1=1

# Then run:
RunPipeline.bat     # Windows
# or
./RunPipeline.sh    # Linux/Mac
```

**Combined: Clean start with timestamp (using RunPipeline):**

```bash
# Edit RunPipeline and set:
CLEAN_START=1
TIMESTAMP_POSTFIX=1

# Then run:
./RunPipeline.sh
```

**Direct command-line (timestamp not available when running Step_1_Train.py directly):**

**Note:** Timestamp functionality is only available when using RunPipeline.bat or RunPipeline.sh scripts.
For individual Step 1 execution, use `--project` with custom names if you need versioning.

**Example: Using a dataset config template**

```bash
python Step_1_Train.py \
  --dataset "path/to/your/dataset" \
  --datasetConfig dataset_config_template.json \
  --model yolo11m-cls.pt \
  --epochs 50 \
  --tune
```

(For convenience the repository contains sample dataset config files used during development; inspect
`dataset_config_iq_othnccd.json` and `dataset_config_ct_scan.json` for concrete mapping examples.)

### Output Structure

```
Experiments/
├── Tuning/                              # Tuned experiments.
│   ├── yolo11n-cls_Default/
│   ├── yolo11s-cls_LargeBatch/
│   └── yolo11m-cls_HighLR/
│       └── weights/
│           ├── best.pt                  # Best model.
│           └── last.pt                  # Last epoch.
├── SingleRun/                           # Single training run.
│   └── weights/
│       ├── best.pt
│       └── last.pt
├── Tuning_Results.csv                   # Results summary (if tuning).
└── Tuning_Progress.json                 # Progress tracking (for resume).
```

### Resume Tuning Feature

The `--resume` flag allows you to continue interrupted tuning sessions without re-running completed experiments.

**How it works:**

1. After each experiment completes, progress is saved to `Tuning_Progress.json`
2. When resuming, completed experiments are automatically skipped
3. All previous results are preserved in final outputs

**Use cases:**

- System crashes or power outages during long tuning sessions
- Manual interruption to check intermediate results
- Adding more experiments to a previous run

**Example workflow:**

```bash
# Day 1: Start tuning (gets interrupted after 15 experiments)
python Step_1_Train.py --dataset "path/to/dataset" --tune --tuneEpochs 30 --maxExperiments 50

# Day 2: Resume from where you left off
python Step_1_Train.py --dataset "path/to/dataset" --tune --tuneEpochs 30 --maxExperiments 50 --resume
```

**Progress file structure:**

```json
{
  "last_updated": "2025-12-16 14:30:45",
  "total_experiments_planned": 50,
  "completed_count": 15,
  "skipped_count": 0,
  "experiments": [
    {
      "experiment_id": "yolo11n-cls.pt_Default",
      "model": "yolo11n-cls.pt",
      "hyperparams_name": "Default",
      "completed": true,
      "result": {}
    }
  ]
}
```

**Notes:**

- Progress file location: `{project}/Tuning_Progress.json` (default: `Experiments/Tuning_Progress.json`)
- To start fresh: delete or rename the progress file
- Safe to use `--resume` even if no progress file exists (starts normally)
- See the "Resume Tuning" notes above for how the `--resume` flag works (progress is saved to
  `{project}/Tuning_Progress.json`).

### Clean Start Mode

The `--clean` flag removes the existing project directory before starting training. **WARNING: This deletes ALL previous
experiments!**

**When to use:**

- Starting completely fresh experiments
- Cleaning up failed or corrupted runs
- Testing different configurations from scratch

**Example:**

```bash
python Step_1_Train.py --dataset "path/to/dataset" --tune --clean
```

**⚠️ Warning:** This permanently deletes:

- All trained models
- All experiment results
- Progress tracking files
- Evaluation results

### Timestamp Mode

The `TIMESTAMP_POSTFIX` configuration in RunPipeline scripts automatically appends a timestamp to your project directory
name. This is **only available when using RunPipeline.bat or RunPipeline.sh**.

**How it works:**

1. RunPipeline generates a timestamp at startup: `YYYYMMDD_HHMMSS`
2. Appends it to the project directory: `{project}_{timestamp}`
3. Passes the timestamped directory to ALL steps (1-4)
4. All steps automatically use the same timestamped directory

**Benefits:**

- Automatic versioning of experiment runs
- No manual directory name management
- Easy to track when experiments were run
- Prevents accidental overwriting
- Timestamp is consistent across all 4 steps

**Format:** `{project}_{YYYYMMDD_HHMMSS}`  
**Example:** `Experiments_20231216_143052`

**Setup in RunPipeline:**

**Windows (RunPipeline.bat):**

```batch
REM Enable timestamp postfix
set "TIMESTAMP_POSTFIX=1"
REM Results in: Experiments_20231216_143052
```

**Linux/Mac (RunPipeline.sh):**

```bash
# Enable timestamp postfix
TIMESTAMP_POSTFIX=1
# Results in: Experiments_20231216_143052
```

**Combined with clean mode:**

```batch
# Remove old "Experiments" folder and create new timestamped one
set "CLEAN_START=1"
set "TIMESTAMP_POSTFIX=1"
```

**Notes:**

- When `TIMESTAMP_POSTFIX=0` (default), project directory name is used as-is
- The same timestamped directory is automatically passed to Steps 2, 3, and 4
- No manual path updates needed across steps
- If you manually run individual steps, use the timestamped directory name explicitly

---

## 📊 Step 2: Evaluation

### Command-Line Arguments

| Argument           | Type | Default                 | Description                                                                       |
|--------------------|------|-------------------------|-----------------------------------------------------------------------------------|
| `--project`        | str  | `Experiments`           | Project directory containing experiment runs                                      |
| `--subset`         | str  | `tuning`                | Which runs to evaluate: `tuning`, `runs`, or `all`                                |
| `--split`          | str  | `test`                  | Dataset split to evaluate on: `test` or `val`                                     |
| `--output`         | str  | `EvaluationResults.csv` | Output CSV filename (written under project directory)                             |
| `--figuresDir`     | str  | `EvaluationFigures`     | Directory to save confusion matrix/ROC/PRC figures (under each run)               |
| `--failFast`       | flag | False                   | Stop evaluation on first failure                                                  |
| `--heavy`          | flag | False                   | Enable heavy evaluation: per-class metrics, calibration curves, and figure saving |
| `--exportFailures` | flag | False                   | Export misclassified samples to a CSV under the run directory                     |
| `--ece`            | flag | False                   | Compute Expected Calibration Error (ECE) when probabilities are available         |

Notes:

- Use `--heavy` to compute per-class metrics and save ROC/PRC figures (may be slower). When using `--heavy` the
  evaluation will attempt to compute per-class metrics and save figures under each run's `--figuresDir`.
- Use `--exportFailures` to create per-run `Failures_{split}.csv` listing misclassified samples for inspection.
- `--ece` computes the Expected Calibration Error using predicted probabilities (if available) and adds an `ece` column
  to the output CSV.
- An aggregated summary is written to `{project}/EvaluationSummary.json` containing top runs and any failures
  encountered.

---

## 📈 Step 3: Visualization

### Command-Line Arguments

| Argument        | Type | Default       | Description                                                                                        |
|-----------------|------|---------------|----------------------------------------------------------------------------------------------------|
| `--csv`         | str  | **Required**  | Path to evaluation results CSV                                                                     |
| `--output`      | str  | Auto-detected | Output path for plot (default: BubblePlot.png in same directory as CSV)                            |
| `--figsize`     | str  | `12x6`        | Figure size as WIDTHxHEIGHT                                                                        |
| `--dpi`         | int  | `300`         | Output DPI (dots per inch)                                                                         |
| `--calibration` | flag | False         | If set, attempt to produce calibration/reliability diagrams (requires ECE/probability data in CSV) |
| `--perclass`    | flag | False         | If set, plot per-class precision/recall/F1 bars when per-class data is present                     |
| `--fast`        | flag | False         | Skip heavy publication plots (calibration/per-class) for speed                                     |

Notes:

- `--calibration` and `--perclass` are useful for publication-quality figures but require the corresponding data to be
  present in the CSV (evaluation must have been run with `--heavy` / `--ece` to fill those columns).
- `--fast` skips additional heavy plots.

---

## 🔄 Step 4: Multi-Trial Validation

### Overview

Trains the best model from Step 2 multiple times with different random data splits to estimate robustness and confidence
intervals.

### Command-Line Arguments

| Argument       | Type  | Default                             | Description                                                                   |
|----------------|-------|-------------------------------------|-------------------------------------------------------------------------------|
| `--evalCsv`    | str   | `Experiments/EvaluationResults.csv` | Path to evaluation results CSV (from Step 2)                                  |
| `--dataset`    | str   | `PreparedDataset-YOLO`              | Path to prepared dataset (YOLO format, from Step 1)                           |
| `--numTrials`  | int   | `10`                                | Number of independent trials                                                  |
| `--trainSplit` | float | `0.8`                               | Train/test split ratio per trial (0.8 = 80% train, 20% test)                  |
| `--epochs`     | int   | `50`                                | Epochs per trial                                                              |
| `--batchSize`  | int   | None                                | Batch size per trial (overrides auto-detected batch if provided)              |
| `--seed`       | int   | `42`                                | Random seed for reproducibility                                               |
| `--hparams`    | str   | `hyperparameters.json`              | Path to hyperparameters JSON file (used when re-training with a named config) |
| `--output`     | str   | None                                | Output directory for results (auto-generated if not specified)                |
| `--reevalOnly` | flag  | False                               | Skip retraining; just re-evaluate the selected best weights (fast path)       |

Notes and behavior:

- The script selects the top model from the evaluation CSV by `Weighted Average` and locates its `best.pt` checkpoint
  under `Tuning/<run>/weights/best.pt` (or the equivalent run folder). If found, this checkpoint path is returned and
  used as the reference model for retraining/evaluation.
- `--reevalOnly` performs a fast re-evaluation on the test split using the selected `best.pt` without retraining. It
  writes a small `Reevaluation.json` summary and returns quickly.
- After selecting the top model, the script copies (promotes) the referenced `best.pt` into the project root as
  `Experiments/best.pt` for convenience — this is useful when you want a single canonical checkpoint to inspect or
  distribute.
- You can override the batch size detected from the evaluation record by specifying `--batchSize` on the command line.
- Re-training uses hyperparameters from `--hparams` when a `configName` is available; if not provided, sensible defaults
  are used.

### Examples

**Standard multi-trial validation (10 trials):**

```bash
python Step_4_MultiTrial.py \
  --evalCsv Experiments/EvaluationResults.csv \
  --dataset PreparedDataset-YOLO \
  --numTrials 10 \
  --epochs 50 \
  --output "Experiments/MultiTrialResults_WithTraining"
```

**Quick validation (3 trials, 4 epochs) - Current RunPipeline default:**

```bash
python Step_4_MultiTrial.py \
  --evalCsv Experiments/EvaluationResults.csv \
  --dataset PreparedDataset-YOLO \
  --numTrials 3 \
  --epochs 4 \
  --output "Experiments/MultiTrialResults_WithTraining"
```

**Extended validation (20 trials):**

```bash
python Step_4_MultiTrial.py \
  --evalCsv Experiments/EvaluationResults.csv \
  --dataset PreparedDataset-YOLO \
  --numTrials 20 \
  --epochs 50 \
  --output "Experiments/MultiTrialResults_WithTraining"
```

---

## 📊 Step 5: Explainability

This repository includes a Step 5 explainability utility that generates visual and numeric explanations for
classification models using Grad-CAM style saliency.

- Purpose: Produce per-image heatmap overlays and numerical summaries to help interpret model predictions.
- Methods supported: Currently `gradcam` is implemented. The script uses internal Grad-CAM based hooks on the model's
  last Conv2d layer.
- Default behavior: The script explains the model's predicted class only (not all classes). This keeps visuals focused
  and interpretable.
- Visualization: Professional 4-panel layout with JET and VIRIDIS colormaps, colorbars, confidence scores, and detailed
  annotations.
- Framework: PyTorch / Ultralytics YOLO classification models.

### Command-Line Arguments

| Argument      | Type  | Default       | Description.                                                                                                                                            |
|---------------|-------|---------------|---------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--project`   | str   | `Experiments` | Project folder containing runs; used when `--run` is provided and to build default output path.                                                         |
| `--run`       | str   | None          | Specific run folder name under project; script will locate weights under `<project>/<run>/weights`.                                                     |
| `--weights`   | str   | None          | Specific weights file (.pt) to load; overrides `--run` if provided.                                                                                     |
| `--inputDir`  | str   | None          | Directory of images to run explainability on; if omitted the script attempts to read `data` from the run's `args.yaml` and uses the selected `--split`. |
| `--split`     | str   | `test`        | Dataset split to use when inferring input images from the run's dataset (choices: `train`, `val`, `test`).                                              |
| `--device`    | str   | `cpu`         | Device to run computations on (choices: `cpu`, `cuda`). Script will use CUDA if requested and available.                                                |
| `--maxImages` | int   | `200`         | Maximum number of images to process (use small value for smoke tests).                                                                                  |
| `--imgSize`   | int   | `640`         | Resize images to this size for model input (the script resizes images to square `imgSize` x `imgSize`).                                                 |
| `--camType`   | str   | `gradcam`     | CAM variant to compute. Choices: `gradcam` (currently implemented).                                                                                     |
| `--alpha`     | float | `0.45`        | Heatmap overlay alpha blending factor between 0.0 and 1.0.                                                                                              |
| `--outputDir` | str   | None          | Custom output directory for explainability results; defaults to `Experiments/Explainability/<run_or_weights>/<MethodFolder>`.                           |
| `--debug`     | flag  | False         | Enable per-image debug prints (tensor shapes, devices, dtypes, confidence scores) to help diagnose failures.                                            |
| `--figsize`   | str   | `14x12`       | Figure size in inches as WIDTHxHEIGHT. Controls layout and saved image size.                                                                            |
| `--dpi`       | int   | `300`         | DPI (dots per inch) for saved annotated figure. Higher values produce crisper images.                                                                   |
| `--fontSize`  | int   | `14`          | Base font size for panel titles and annotations.                                                                                                        |
| `--balanced`  | flag  | False         | Enable class-balanced sampling across classes (helpful for imbalanced datasets).                                                                        |
| `--topN`      | int   | `20`          | Produce a Top-N uncertainty/confidence summary (saved as `TopN_Summary.json`) — useful to inspect most/least certain images.                            |
| `--contrast`  | flag  | False         | Enable class-contrast CAM: target the highest-scoring non-predicted class for comparison (gives contrastive explanations).                              |

### Usage Examples.

#### Explain Predicted Class (Standard Usage)

```bash
python Step_5_Explainability.py --run <run_name> --device cpu --maxImages 50 --camType gradcam --alpha 0.45 --figsize 14x12 --dpi 300 --fontSize 14
```

#### Balanced sampling + top-N uncertainty summary

```bash
python Step_5_Explainability.py --run <run_name> --balanced --topN 30 --maxImages 200 --device cuda
```

### Outputs.

For each image, the script generates:

1. **`image__Overlay.png`** - Simple saliency overlay on original image (VIRIDIS colormap).
2. **`image__Annotated.png`** - Professional 4-panel visualization with:
    - Top-left: Original image with prediction info and confidence score.
    - Top-right: Saliency heatmap with JET colormap and colorbar.
    - Bottom-left: Overlay with transparency and annotation of which class is explained (predicted class only by
      default).
    - Bottom-right: Saliency heatmap with VIRIDIS colormap and colorbar.
    - Includes ground truth comparison, method name, and brief legend explaining color meaning.
3. **`image__Heatmap.npy`** - Raw saliency values for further analysis.
4. **`ExplainabilityResults.csv`** contains per-image statistics (mean/max saliency, predicted/true class indices and
   names, processing time).
5. **`Params.json`** - Captures the CLI parameters used for the run (helpful for reproducibility).
6. **`TopN_Summary.json`** - If `--topN` is used (default 20), a JSON summarizing the most uncertain and most confident
   images is saved.

### Method Details

- The current implementation uses a Grad-CAM style approach applied to the model's last convolutional layer. The README
  previously contained a SmoothGrad description; that algorithm is not implemented in the current code and has been
  removed to avoid confusion. If you want additional CAM methods (Grad-CAM++, XGrad-CAM, SmoothGrad, etc.), I can add
  them in a follow-up change and document their parameters and outputs.

---

## 🛠️ Configuration Files

### RunPipeline Launcher Scripts

**RunPipeline.bat / RunPipeline.sh:**

Complete pipeline automation with all configuration options in one place. Edit these files to customize all parameters.
A new `Step 0` is included to auto-generate a dataset config JSON before training. Set `RUN_STEP_0=1` to enable this
step.

**Key Configuration Variables:**

```bash
# Pipeline execution control (RUN_STEP_0=0, RUN_STEP_1=0, RUN_STEP_2=0, RUN_STEP_3=0, RUN_STEP_4=1 by default).
RUN_STEP_0=0  # 1 to enable dataset config generation.
RUN_STEP_1=0  # 1 to enable training/tuning.
RUN_STEP_2=0  # 1 to enable evaluation.
RUN_STEP_3=0  # 1 to enable visualization.
RUN_STEP_4=1  # 1 to enable multi-trial validation.

# Common settings
# Dataset options: set DATASET_PATH to your dataset root and optionally provide a dataset_config JSON mapping file.
DATASET_PATH="path/to/your/dataset"
DATASET_CONFIG="dataset_config_template.json"  # or another dataset_config file in the repo
OUTPUT_DIR="PreparedDataset-YOLO"
PROJECT_DIR="Experiments"
RANDOM_SEED=42

# Step 0 settings
# (no user-configurable options; the step auto-generates a DatasetConfig.json)

# Step 1 settings
MODEL="yolo11n-cls.pt"         # or yolo11s/m/l/x-cls.pt
EPOCHS=5
IMG_SIZE=640
BATCH_SIZE=16
VAL_SPLIT=0.1
TEST_SPLIT=0.1
ENABLE_TUNING=1
TUNE_EPOCHS=5
MAX_EXPERIMENTS=3

# Step 2 settings
EVAL_SUBSET="tuning"           # tuning, runs, or all
EVAL_SPLIT="test"              # test or val

# Step 3 settings
VIZ_FIGSIZE="12x6"
VIZ_DPI=720

# Step 4 settings
NUM_TRIALS=3
TRIAL_TRAIN_SPLIT=0.8
TRIAL_EPOCHS=4
TRIAL_BATCH_SIZE=16
```

**To run full production pipeline:**

```bash
RUN_STEP_1=1
RUN_STEP_2=1
RUN_STEP_3=1
RUN_STEP_4=1
EPOCHS=50
TUNE_EPOCHS=30
MAX_EXPERIMENTS=""  # Empty = run all experiments
NUM_TRIALS=10
TRIAL_EPOCHS=50
```

### Hyperparameter Configuration

**hyperparameters.json:**

Define search space for tuning:

```json
[
  {
    "name": "Default",
    "lr0": 0.01,
    "lrf": 0.2,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "batch": 16
  },
  {
    "name": "HighLR",
    "lr0": 0.1,
    "lrf": 0.2,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "batch": 16
  }
]
```

### Dataset Configuration

**Sample mapping file (template):**

```json
{
  "name": "Example Dataset",
  "classMappings": {
    "folder_class1": "class1",
    "folder_class2": "class2"
  }
}
```

(Concrete sample configs used during development are available in the repository and named
`dataset_config_iq_othnccd.json`, `dataset_config_ct_scan.json`).

---

## 📋 Script Outputs & Examples

### Step 2 Evaluation Output Example

```
Found 15 run(s) to evaluate under 'Experiments'. Subset='tuning'.
[1/15] Evaluating: Experiments/Tuning/yolo11n-cls_Default
[2/15] Evaluating: Experiments/Tuning/yolo11s-cls_HighLR
...
[15/15] Evaluating: Experiments/Tuning/yolo11x-cls_LargeBatch

Aggregated evaluation results saved to: Experiments/EvaluationResults.csv

Top 5 by Top-1 Accuracy:
  1. yolo11m-cls_HighLR: Top-1=89.76%, Top-5=98.54%
  2. yolo11m-cls_Default: Top-1=88.92%, Top-5=97.82%
  3. yolo11l-cls_HighLR: Top-1=87.65%, Top-5=97.19%
  4. yolo11m-cls_HighMomentum: Top-1=87.43%, Top-5=96.88%
  5. yolo11s-cls_LargeBatch: Top-1=86.98%, Top-5=96.45%
```

### Step 4 Multi-Trial Output Example

```
MULTI-TRIAL EVALUATION WITH SEPARATE TRAINING AND TESTING
============================================================

Reference Model: Experiments/Tuning/yolo11m-cls_HighLR/weights/best.pt
Dataset: PreparedDataset-YOLO
Number of trials: 3
Train/Test Split Ratio: 0.80/0.20
Epochs per trial: 4
Batch size: 16
Model architecture: yolo11m-cls.pt

Results will be saved to: Experiments/MultiTrialResults_WithTraining

SUMMARY STATISTICS ACROSS ALL TRIALS
=====================================

Accuracy:
  Mean: 0.8614 (86.14%)
  Std:  0.0234
  Min:  0.8312
  Max:  0.8912

Weighted Average:
  Mean: 0.8523
  Std:  0.0187
  Min:  0.8156
  Max:  0.8745

Files generated:
  - SummaryStatistics.json
  - TrialResults.json
  - TrialResults.csv
  - WeightedMetrics.csv
  - AllPredictions.npy
  - AllGroundTruths.npy
  - AllProbabilities.npy
  - CompleteResults.pkl
  - MultiTrial_ROC_AUC.pdf
  - MultiTrial_PRC.pdf
```

---

## 🧪 Testing the Pipeline

To quickly validate the entire pipeline without your own dataset, use the included `TestPipeline.py` script which
automatically downloads MNIST or CIFAR-10 and runs all 5 steps.

### Quick Test Setup

```bash
# Install TensorFlow for dataset download (if not already installed).
pip install tensorflow

# Run minimal test (MNIST, ~5-15 minutes).
python TestPipeline.py

# Fast smoke test (skip multi-trial & explainability, ~2 minutes).
python TestPipeline.py --skipSteps 4,5

# Full test with CIFAR-10 (all steps, ~20 minutes).
python TestPipeline.py --dataset cifar10 --maxImages 1000 --epochs 3

# Clean start (remove previous test results).
python TestPipeline.py --cleanStart
```

Note: Step 1 (training) requires a CUDA-enabled GPU and `Step_1_Train.py` will exit if CUDA is not available. If
you're running on a CPU-only machine and want to use `TestPipeline.py`, either run it with `--skipSteps 1` to skip the
training step, or use the `--skipSteps` option to skip any other steps that require GPU. If you need a quick test that
does not perform training, run `python TestPipeline.py --skipSteps 1,4,5`.

### TestPipeline.py Options

| Argument       | Default            | Description                                         |
|----------------|--------------------|-----------------------------------------------------|
| `--dataset`    | `mnist`            | Dataset to use: `mnist` or `cifar10`.               |
| `--maxImages`  | `500`              | Training images to download (lower = faster test).  |
| `--epochs`     | `2`                | Training epochs per step.                           |
| `--projectDir` | `Test-Experiments` | Output directory for results.                       |
| `--skipSteps`  | ``                 | Skip specific steps (comma-separated, e.g., `4,5`). |
| `--cleanStart` | `False`            | Remove previous test results before starting.       |

### Test Output Structure

After running `TestPipeline.py`, results are saved to the specified `--projectDir` (default: `Test-Experiments/`):

```
Test-Experiments/
├── Test-Training/                    # Trained model
│   ├── weights/
│   │   ├── best.pt                   # Best checkpoint
│   │   └── last.pt
│   ├── args.yaml                     # Training configuration
│   └── ...
├── EvaluationResults.csv             # Step 2 metrics
├── BubblePlot.png                    # Step 3 visualization
├── MultiTrialResults_Test/           # Step 4 robustness validation
│   ├── SummaryStatistics.json
│   ├── TrialResults.csv
│   └── ...
└── Explainability/                   # Step 5 interpretability
    └── Test-Training/
        └── GradCam/
            ├── Overlays/             # CAM visualizations (PNG)
            └── Heatmaps/             # Raw heatmap files (NPY)
```

### What Gets Tested

The test script runs all 5 pipeline steps:

1. **Step 1: Training** – Trains a YOLO11n model on the test dataset.
2. **Step 2: Evaluation** – Evaluates the trained model and generates metrics CSV.
3. **Step 3: Visualization** – Creates bubble plots of model performance.
4. **Step 4: Multi-Trial** – Performs robustness validation across multiple random splits.
5. **Step 5: Explainability** – Generates Grad-CAM visualizations for sample predictions.

### Success Indicators

A successful test produces:

- ✓ All 5 steps complete without errors.
- ✓ Console shows "✓ PASSED" for each step and "✓ ALL TESTS PASSED!" at the end.
- ✓ `EvaluationResults.csv` generated with reasonable metrics (>50% for CIFAR-10, >80% for MNIST).
- ✓ `BubblePlot.png` visualization created.
- ✓ `best.pt` model saved in `Test-Training/weights/`.
- ✓ Grad-CAM overlays generated in `Explainability/` directory.
- ✓ No Python errors or warnings in output.

### Performance Benchmarks

| Configuration                   | Typical Time | GPU Memory | Expected Accuracy |
|---------------------------------|--------------|------------|-------------------|
| MNIST, 1 epoch, 100 images      | 1–2 min      | 1 GB       | —                 |
| MNIST, 2 epochs, 500 images     | 3–5 min      | 2 GB       | >90%              |
| CIFAR-10, 3 epochs, 1000 images | 10–15 min    | 4 GB       | 70–80%            |
| Full pipeline (all steps)       | 15–30 min    | 4–6 GB     | Dataset dependent |

### Test Troubleshooting

| Issue                              | Solution                                                |
|------------------------------------|---------------------------------------------------------|
| `ModuleNotFoundError: tensorflow`  | `pip install tensorflow`                                |
| `CUDA out of memory`               | Reduce `--maxImages` or `--epochs`                      |
| Step 4 or 5 fails (Steps 1–3 pass) | These are non-critical; use `--skipSteps 4,5`           |
| Dataset download timeout           | Check internet connection; TensorFlow caches data       |
| Tests take too long                | Use `--epochs 1 --maxImages 100` for quick validation   |
| "best.pt not found" error          | Ensure Step 1 completed; check `Test-Training/weights/` |

---

## 🛠️ Troubleshooting

- Training exits with "CUDA is not available": this repository now requires a CUDA-enabled GPU for training. Make sure
  CUDA-capable PyTorch is installed and `nvidia-smi` shows your GPU.
- Evaluation/Visualization: if you want per-class figures and calibration curves, re-run Step 2 with `--heavy` and/or
  `--ece` so Step 3 can pick up the necessary columns.
- Multi-trial: use `--reevalOnly` to quickly re-evaluate a found `best.pt` without retraining.

If a problem persists, open an issue with:

- The command you ran
- The exact error message and traceback
- Python and package versions (output of `python --version` and `python -c "import torch;print(torch.__version__)"`)

---

## 📁 Project Structure

A short overview of the repository layout and the role of main files.

- `RunPipeline.sh`, `RunPipeline.bat`  — Launcher scripts that run Steps 0–5 and expose top-level configuration
  variables.
- `Step_0_GenerateConfig.py`  — Prepare or auto-generate a dataset mapping/config JSON for non-standard datasets.
- `Step_1_Train.py`  — Prepare dataset (YOLO format), train models, and optionally run hyperparameter tuning.
- `Step_2_Evaluate.py`  — Evaluate experiments and produce `EvaluationResults.csv`.
- `Step_3_Visualize.py`  — Produce publication-ready figures (BubblePlot, etc.) from evaluation CSVs.
- `Step_4_MultiTrial.py`  — Run multi-trial robustness experiments (re-train and evaluate multiple times).
- `Step_5_Explainability.py`  — Generate CAM/saliency overlays and per-image explainability outputs.
- `TestPipeline.py`  — Automated end-to-end test harness (downloads MNIST or CIFAR-10 and runs all steps).
- `GenericDatasetHandler.py`  — Utilities to detect and convert dataset layouts into the pipeline's expected format.
- `dataset_config_*.json`  — Sample dataset mapping templates (use or adapt these for custom folder/name mappings).
- `hyperparameters.json`  — Hyperparameter sets used by the tuning mode.
- `requirements.txt`  — Python dependencies for the project.
- `README.md`, `LICENCE`  — Documentation and license.

Example tree (top-level files):

```
Complete-YOLO-Classification-Pipeline-Launcher/
├── RunPipeline.sh
├── RunPipeline.bat
├── Step_0_GenerateConfig.py
├── Step_1_Train.py
├── Step_2_Evaluate.py
├── Step_3_Visualize.py
├── Step_4_MultiTrial.py
├── Step_5_Explainability.py
├── TestPipeline.py
├── GenericDatasetHandler.py
├── dataset_config_template.json
├── dataset_config_iq_othnccd.json
├── dataset_config_ct_scan.json
├── hyperparameters.json
├── requirements.txt
├── README.md
└── LICENCE
```

---

## 📚 References

- **YOLO11:** https://docs.ultralytics.com/models/yolov11/
- **PyTorch:** https://pytorch.org/
- **scikit-learn:** https://scikit-learn.org/
- **Pandas:** https://pandas.pydata.org/
- **Matplotlib:** https://matplotlib.org/

---

## 📜 License

This project is licensed under the Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0).
See the full license text in the repository: `LICENCE` (top-level file) or:
https://creativecommons.org/licenses/by-nc/4.0/legalcode

Summary:

- You are free to share and adapt the material for non-commercial purposes only.
- You must give appropriate credit and indicate if changes were made.
- Commercial use requires a separate license from the project author.

Recommended credit/citation (plain text):
"Courtesy of Hossam Magdy Balaha —
Complete-YOLO-Classification-Pipeline-Launcher — https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher"

Recommended BibTeX entry:

```bibtex
@misc{CompleteYOLOPipeline2025,
  title = {Complete-YOLO-Classification-Pipeline-Launcher},
  author = {Hossam Magdy Balaha},
  year = {2025},
  howpublished = {\url{https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher}}
}
```

This is a short, human-readable summary for convenience and does not substitute for the full legal code. See `LICENCE`
for the definitive terms.
