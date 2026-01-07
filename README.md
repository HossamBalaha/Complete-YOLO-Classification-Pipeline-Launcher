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
5. [Step 0: Generate Config](#step-0-generate-config)
6. [Step 1: Training](#-step-1-training)
7. [Step 2: Evaluation](#-step-2-evaluation)
8. [Step 3: Visualization](#-step-3-visualization)
9. [Step 4: Multi-Trial Validation](#-step-4-multi-trial-validation)
10. [Step 5: Explainability](#-step-5-explainability)
11. [Step 6: Robustness](#-step-6-robustness)
12. [Step 7: Compression & Latency](#-step-7-compression--latency)
13. [Step 8: Active Learning](#-step-8-active-learning)
14. [Step 9: Domain Adaptation](#-step-9-domain-adaptation)
15. [Step 10: Fairness & Subgroup Analysis](#-step-10-fairness--subgroup-analysis)
16. [Configuration Files](#-configuration-files)
17. [Script Outputs & Examples](#-script-outputs--examples)
18. [Testing the Pipeline](#-testing-the-pipeline)
19. [Troubleshooting](#-troubleshooting)
20. [Project Structure](#-project-structure)
21. [References](#-references)
22. [License](#-license)
23. [Contributing](#-contributing)
24. [FAQ](#-faq)

---

## 🚀 Quick Start

### 1-Minute Setup

```bash
# Preferred: install from the pinned requirements file (recommended for reproducibility).
pip install -r requirements.txt

# Alternatively install core packages individually (some packages like torch/ultralytics
# may require platform-specific installation instructions; see notes below).
pip install ultralytics scikit-learn numpy torch torchvision pandas matplotlib pyyaml HMB

# Run complete pipeline (all configured steps).
# The launchers now prefer a local virtual environment (./venv) if present, otherwise fall back to the system python.
# Important: the launchers use the current working directory as the repository root and do NOT change your shell's working directory.
# They also add the repository root to PYTHONPATH automatically so imports work when running the included Step_*.py scripts without installing the package.
./RunPipeline.sh          # Linux/Mac (make executable with `chmod +x RunPipeline.sh` if needed)
# or
RunPipeline.bat           # Windows
```

Quick preflight helpers available in the launchers:

- LIST_MODELS / --listModels: list parsed model names from `ModelsToTest.json` and exit.
- LIST_HPARAMS / --listHparams: list hyperparameter set names and their `active` flag from `hyperparameters.json` and
  exit.
- INCLUDE_INACTIVE / --includeInactive: when set, include hyperparameter sets marked as `active: false` during tuning (
  useful for CI or debug runs).

Examples:

```bash
# List hyperparameter sets and their active flag (no training).
./RunPipeline.sh --listHparams

# Run tuning but include inactive hyperparameter sets (force-run all sets in the file).
INCLUDE_INACTIVE=1 ./RunPipeline.sh

# List models available for tuning (no training).
./RunPipeline.sh --listModels
```

Important notes about hardware and launcher behavior:

- Step 0: Generate Config can run on CPU and will create a `DatasetConfig.json` file for your dataset automatically.
- Training (Step 1 and multi-trial retraining) requires a CUDA-enabled GPU. The training script checks for CUDA
  and will exit with an error if CUDA isn't available. Use a machine with CUDA-compatible GPU (6GB+ VRAM recommended).
- `TestPipeline.py` may attempt to run Step 1 (training). On CPU-only systems run `python TestPipeline.py --skipSteps 1`
  or
  choose `--skipSteps` to avoid training steps that require CUDA.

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

# Check PyTorch and CUDA availability.
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Note: The `RunPipeline` launchers now detect and prefer a local virtual environment located at `./venv` (POSIX:
`venv/bin/python`, Windows: `venv\Scripts\python.exe`) and will automatically use that python executable if found. They
set `PYTHONPATH` to the repository root so `import` statements work when running the included `Step_*.py` scripts
without installing the package. IMPORTANT: the launchers do NOT change your current working directory — they run from
whatever directory you started them in and only use that path as the repository root. If you previously relied on the
scripts to cd into the script folder, update your workflow to run the launcher from the repository root instead.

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
- Resume capability - continue interrupted tuning sessions using `--resume` (progress saved to
  `Step1/Tuning_Progress.json`).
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
  samples, and Expected Calibration Error (ECE).

### ✅ Rich Visualization

- Bubble plots (model size vs performance).
- Color-coded by configuration type.
- Performance zones highlighted (Low/Medium/High).
- Customizable resolution (72-1200 DPI).
- PDF and PNG output formats.
- `Step_3_Visualize.py` gained `--calibration` and `--fast` flags for publication-ready plots and optional heavy
  plots; per-class figures are produced by Step 2 when evaluation is run with `--heavy`.

### ✅ Multi-Trial Validation

- Independent training for each trial with different data splits.
- 95% confidence intervals and statistical analysis (reports generated).
- Per-trial weighted metrics (CSV export).
- ROC-AUC and Precision-Recall curves with confidence bands when probabilities are available.
- `Step_4_MultiTrial.py` can automatically pick the top model from evaluation (`EvaluationResults.csv`), promote the
  `best.pt` to project root for convenience, and supports a fast `--reevalOnly` mode (skip retraining).

### ✅ Explainability

- Multiple CAM and attribution methods are implemented for model interpretability, including:
  Grad-CAM, Grad-CAM++, XGrad-CAM, Eigen-CAM, Layer-CAM, Score-CAM, Ablation-CAM, Saliency (absolute gradients),
  SmoothGrad, SmoothGrad++, Integrated Gradients, Occlusion sensitivity, Grad×Input, and SmoothGrad-CAM++.
- The explainability step supports class-balanced sampling, Top-N uncertainty/confidence summaries, and a
  class-contrast mode that targets the strongest non-predicted class.
- Outputs include per-image Overlays, Annotated panels, raw heatmaps, and run-level CSV/JSON summaries (including
  `TopNSummary.json` and `Params.json`).

### ✅ Robustness, Compression, Active Learning, Domain Adaptation & Fairness

- Step 6: Robustness — automated perturbation-based evaluation (noise, blur, brightness, etc.) across severity
  levels with summarized metrics.
- Step 7: Compression & Latency — quantization/pruning experiments and latency benchmarking with averaged timings.
- Step 8: Active Learning — pool-based sampling, uncertainty-driven selection, and integration helpers for labeling
  loops.
- Step 9: Domain Adaptation — fine-tuning pipelines for transferring models between domains (source→target).
- Step 10: Fairness & Subgroup Analysis — subgroup and fairness metrics from per-image predictions, with CSV and
  report outputs for auditing model performance across sensitive subgroups.

### ✅ Full Automation & UX Improvements

- Complete pipeline scripts (BAT and SH) with environment detection and PYTHONPATH handling.
- New launcher helpers and flags: `--listModels`, `--listHparams`, and `INCLUDE_INACTIVE`.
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

## Step 0: Generate Config

Step 0 prepares a small JSON dataset mapping file when your dataset uses non-standard folder names or you want
explicit control over train/val/test splits and other small dataset options. This step is fast and can run on CPU —
it's intended to make downstream steps robust to irregular dataset layouts.

### What it does

- Auto-detects your dataset layout (nested folders, flat filenames, or pre-split directories) via
  `GenericDatasetHandler` and produces a normalized `DatasetConfig.json` mapping file.
- Optionally writes explicit split ratios, a human-readable description, and a minimum-samples-per-class override.
- Prints the path to the generated config file on success.

### Command-line (script)

The generator script and its available flags mirror `Step_0_GenerateConfig.py`:

```bash
# Basic usage (writes DatasetConfig.json into the dataset root):
python Step_0_GenerateConfig.py --dataset "path/to/your/dataset"

# Optionally override splits and description:
python Step_0_GenerateConfig.py --dataset "path/to/your/dataset" --splits train=0.75,val=0.15,test=0.10 --description "MyDataset"

# Override minimum samples per class and set a custom output path:
python Step_0_GenerateConfig.py --dataset "path/to/your/dataset" --minSamples 10 --output "path/to/your/dataset/DatasetConfig.json"
```

Notes about the generated config file and naming conventions:

- The generator writes a CamelCase file named `DatasetConfig.json` by default in the dataset root.
- The dataset preparation step writes `Dataset.yaml` and a provenance file `DatasetManifest.json` into the prepared
  YOLO dataset folder (`PreparedDataset-YOLO` by default).
- On case-sensitive filesystems (Linux/macOS) the CamelCase filenames matter. If you prefer lower-case filenames change
  the handler or rename files accordingly.
- To include Step 0 in the launcher, set `RUN_STEP_0=1` in `RunPipeline.sh` or `RunPipeline.bat` (this will run
  `Step_0_GenerateConfig.py` before Step 1 when enabled).

---

## 🎯 Step 1: Training

### Overview

Step 1 trains a YOLO11 model on your dataset. It supports comprehensive hyperparameter tuning, multi-trial validation,
and automatic model selection based on evaluation metrics.

### What it does

- Trains YOLOv11 models (Nano to XLarge) on your dataset.
- Supports hyperparameter tuning with customizable search space and random sampling.
- Performs multi-trial validation with independent training runs and statistical analysis.
- Selects the best model automatically based on evaluation metrics.

### Command-line (script)

The training script (`Step_1_Train.py`) has many options; here's the basic usage:

```bash
# Basic training (single trial, default settings):
python Step_1_Train.py --datasetConfig "path/to/your/DatasetConfig.json"

# Specify output folder and model size:
python Step_1_Train.py --datasetConfig "path/to/your/DatasetConfig.json" --output "path/to/output" --modelSize "Small"

# Enable hyperparameter tuning (5 random samples of the search space):
python Step_1_Train.py --datasetConfig "path/to/your/DatasetConfig.json" --tune --maxExperiments 5
```

### Flags

The following table lists all command-line flags supported by `Step_1_Train.py` (name, type, default, description):

| Flag                | Type   | Default                               | Description                                                                                                  |
|---------------------|--------|---------------------------------------|--------------------------------------------------------------------------------------------------------------|
| `--dataset`         | string | None                                  | Path to image classification dataset (auto-detects class structure). Required unless using prepared dataset. |
| `--datasetConfig`   | string | None                                  | Optional path to `DatasetConfig.json` for custom dataset configurations.                                     |
| `--outputDir`       | string | None                                  | Output directory for prepared dataset (auto-generated if not specified).                                     |
| `--model`           | string | `yolo11n-cls.pt`                      | YOLO classification model to use for non-tuning single-run training.                                         |
| `--epochs`          | int    | `50`                                  | Number of training epochs for single-run training.                                                           |
| `--imgsz`           | int    | `640`                                 | Input image size.                                                                                            |
| `--batch`           | int    | `16`                                  | Batch size (used for single-run training unless overridden by tuning hparams).                               |
| `--project`         | string | `Experiments`                         | Project folder name (script writes outputs under this path).                                                 |
| `--name`            | string | `Classification-Experiment`           | Experiment name used by Ultralytics output.                                                                  |
| `--valSplit`        | float  | `0.2`                                 | Validation split ratio when preparing the dataset.                                                           |
| `--testSplit`       | float  | `0.1`                                 | Test split ratio when preparing the dataset.                                                                 |
| `--tune`            | flag   | `False`                               | Enable comprehensive model and hyperparameter tuning mode.                                                   |
| `--tuneEpochs`      | int    | `30`                                  | Number of epochs per tuning experiment.                                                                      |
| `--resume`          | flag   | `False`                               | Resume tuning from previous progress (loads TuningProgress.json and skips completed experiments).            |
| `--clean`           | flag   | `False`                               | Remove existing project directory before starting (clean start). WARNING: deletes previous experiments.      |
| `--hparamsFile`     | string | `hyperparameters.json` (project root) | Path to JSON/YAML file containing hyperparameter sets for tuning.                                            |
| `--includeInactive` | flag   | `False`                               | Include hyperparameter sets marked `active: false` when tuning.                                              |
| `--listHparams`     | flag   | `False`                               | List hyperparameter set names and their `active` state from the HParams file and exit.                       |
| `--maxExperiments`  | int    | None                                  | Maximum number of experiments to run (random subset if smaller than total combinations).                     |
| `--savePredictions` | flag   | `False`                               | Save per-image predictions and probabilities to `Predictions.csv` for the entire dataset (can be large).     |
| `--modelsFile`      | string | `ModelsToTest.json`                   | Optional path to a JSON/YAML file containing a list of models to test during tuning.                         |
| `--listModels`      | flag   | `False`                               | Print parsed models from `--modelsFile` and exit.                                                            |

Notes:

- When using `--tune`, `--hparamsFile` must point to a JSON/YAML list of hyperparameter mappings. Each mapping must
  include required keys: `name`, `lr0`, `lrf`, `momentum`, `weight_decay`, `warmup_epochs`, `batch`.
- Training requires a CUDA-enabled GPU; the script will exit if `torch.cuda.is_available()` is False.

---

## 📊 Step 2: Evaluation

### Overview

Step 2 evaluates the trained model(s) on the validation and test sets. It computes various metrics, generates
confusion matrices, and produces detailed reports for model performance analysis.

### What it does

- Evaluates model(s) on the validation and test sets.
- Computes key metrics: Precision, Recall, F1, Accuracy, Specificity, BAC.
- Generates confusion matrices and per-class metrics.
- Exports evaluation results to CSV and JSON files.

### Command-line (script)

The evaluation script (`Step_2_Evaluate.py`) has many options; here's the basic usage:

```bash
# Basic evaluation (default settings):
python Step_2_Evaluate.py --datasetConfig "path/to/your/DatasetConfig.json" --weights "path/to/your/best.pt"

# Specify output folder for reports:
python Step_2_Evaluate.py --datasetConfig "path/to/your/DatasetConfig.json" --weights "path/to/your/best.pt" --output "path/to/output"

# Enable detailed per-class metrics and confusion matrix export:
python Step_2_Evaluate.py --datasetConfig "path/to/your/DatasetConfig.json" --weights "path/to/your/best.pt" --heavy

# Compute Expected Calibration Error and save probability-based outputs:
python Step_2_Evaluate.py --datasetConfig "path/to/your/DatasetConfig.json" --weights "path/to/your/best.pt" --ece --heavy
```

### Flags

| Flag               | Type   | Default                 | Description                                                                        |
|--------------------|--------|-------------------------|------------------------------------------------------------------------------------|
| `--project`        | string | `Experiments`           | Project directory containing runs (searches Step*/Tuning folders).                 |
| `--subset`         | string | `tuning`                | Which runs to evaluate: `tuning`, `runs`, or `all`.                                |
| `--split`          | string | `test`                  | Dataset split to evaluate on: `test` or `val`.                                     |
| `--outputFileName` | string | `EvaluationResults.csv` | Output CSV filename (written under project Step2 folder by default).               |
| `--failFast`       | flag   | `False`                 | Stop on first failure during evaluation.                                           |
| `--figuresDir`     | string | `EvaluationFigures`     | Directory under each run to save CM/AUC/PRC figures.                               |
| `--heavy`          | flag   | `False`                 | Enable heavy evaluation: per-class metrics, calibration curves, and figure saving. |
| `--exportFailures` | flag   | `False`                 | Export misclassified samples to per-run CSV files.                                 |
| `--ece`            | flag   | `False`                 | Compute Expected Calibration Error (ECE) when probabilities are available.         |

Notes about behavior

- The script automatically detects and uses available GPUs for evaluation when present.
- Detailed metrics and confusion matrices provide insights into model performance and error analysis.
- Evaluation results are saved in the specified output folder; see `EvaluationResults.csv` and `EvaluationSummary.json`.

---

## 📈 Step 3: Visualization

### Overview

Step 3 generates visualizations to help analyze model performance, including bubble plots, calibration plots, and
example misclassifications. It produces high-quality plots for reports and publications.

### What it does

- Generates bubble plots (model size vs performance) color-coded by configuration type.
- Produces calibration plots to assess model calibration.
- Optionally exports high-resolution plots for publication.

### Command-line (script)

The visualization script (`Step_3_Visualize.py`) has many options; here's the basic usage:

```bash
# Basic visualization (default settings):
python Step_3_Visualize.py --datasetConfig "path/to/your/DatasetConfig.json"

# Specify output folder for plots:
python Step_3_Visualize.py --datasetConfig "path/to/your/DatasetConfig.json" --output "path/to/output"

# Enable publication-ready plots (high resolution, PDF/PNG export):
python Step_3_Visualize.py --datasetConfig "path/to/your/DatasetConfig.json" --publication --dpi 300

# Fast mode (skip heavy plots such as calibration curves):
python Step_3_Visualize.py --csv "Experiments/EvaluationResults.csv" --fast
```

### Flags

| Flag            | Type   | Default    | Description                                                                              |
|-----------------|--------|------------|------------------------------------------------------------------------------------------|
| `--csv`         | string | (required) | Path to evaluation results CSV file (required).                                          |
| `--output`      | string | None       | Output path for the generated figure (default: `Step3/BubblePlot.png` under CSV parent). |
| `--figsize`     | string | `12x6`     | Figure size as WIDTHxHEIGHT (e.g., `12x6`).                                              |
| `--dpi`         | int    | `300`      | DPI (dots per inch) for output figure.                                                   |
| `--calibration` | flag   | `False`    | Plot calibration curve if ECE/probabilities are available in CSV (publication mode).     |
| `--fast`        | flag   | `False`    | Skip heavy plots (e.g., calibration) for speed.                                          |

Notes about behavior

- The script reads the evaluation CSV and requires a `Weighted Average` column to generate the bubble plot.
- For calibration plots re-run evaluation with `--heavy` to include probability outputs and ECE per run.

---

## 🔄 Step 4: Multi-Trial Validation

### Overview

Step 4 performs multi-trial validation to assess the stability and robustness of the trained model(s). It analyzes
performance across multiple trials with different data splits and provides statistical insights.

### What it does

- Performs independent training for each trial with different data splits.
- Computes 95% confidence intervals and conducts statistical analysis.
- Exports per-trial weighted metrics and ROC-AUC curves.

### Command-line (script)

The multi-trial validation script (`Step_4_MultiTrial.py`) has many options; here's the basic usage:

```bash
# Basic multi-trial validation (default settings):
python Step_4_MultiTrial.py --datasetConfig "path/to/your/DatasetConfig.json" --weights "path/to/your/best.pt"

# Specify output folder for reports:
python Step_4_MultiTrial.py --datasetConfig "path/to/your/DatasetConfig.json" --weights "path/to/your/best.pt" --output "path/to/output"

# Enable fast re-evaluation mode (skip retraining, use existing evaluation results):
python Step_4_MultiTrial.py --datasetConfig "path/to/your/DatasetConfig.json" --weights "path/to/your/best.pt" --reevalOnly
```

### Flags

| Flag           | Type   | Default                             | Description                                                                         |
|----------------|--------|-------------------------------------|-------------------------------------------------------------------------------------|
| `--evalCsv`    | string | `Experiments/EvaluationResults.csv` | Path to evaluation results CSV file used to pick top model.                         |
| `--dataset`    | string | `IQ-OTHNCCD-YOLO`                   | Path to dataset directory (containing train/val/test folders).                      |
| `--numTrials`  | int    | `10`                                | Number of trials to perform with different splits.                                  |
| `--output`     | string | None                                | Output directory for trial results (default: auto-generated under model directory). |
| `--seed`       | int    | `42`                                | Random seed for reproducibility.                                                    |
| `--trainSplit` | float  | `0.8`                               | Ratio of data to use for training (e.g., `0.8` => 80% train).                       |
| `--epochs`     | int    | `50`                                | Number of epochs to train each trial model.                                         |
| `--batchSize`  | int    | None                                | Batch size for training (default: from best evaluation record or pipeline default). |
| `--hparams`    | string | `hyperparameters.json`              | Path to hyperparameters.json file.                                                  |
| `--reevalOnly` | flag   | `False`                             | Skip retraining; only re-evaluate existing best weights (fast path).                |

Notes about behavior

- The script will attempt to locate the top-1 model from the provided evaluation CSV and can optionally promote
  the best checkpoint to the evaluation folder for convenience.
- When not using `--reevalOnly`, this script retrains a fresh model for each trial using the selected model architecture
  and hyperparameters.

---

## 🧠 Step 5: Explainability

### Overview

Step 5 provides explainability analysis for the trained model(s). It generates class activation maps (CAMs) and
attribution maps to help interpret model predictions and understand decision boundaries.

### What it does

- Computes and visualizes Grad-CAM, Grad-CAM++, and other CAM methods.
- Generates attribution maps using Integrated Gradients, Occlusion sensitivity, and other methods.
- Outputs per-image overlays, annotated panels, and raw heatmaps.

### Command-line (script)

The explainability script (`Step_5_Explainability.py`) has many options; here's the basic usage:

```bash
# Basic explainability analysis (default settings):
python Step_5_Explainability.py --datasetConfig "path/to/your/DatasetConfig.json" --weights "path/to/your/best.pt"

# Specify output folder for explainability results:
python Step_5_Explainability.py --datasetConfig "path/to/your/DatasetConfig.json" --weights "path/to/your/best.pt" --output "path/to/output"

# Enable class-contrast mode (targets strongest non-predicted class):
python Step_5_Explainability.py --datasetConfig "path/to/your/DatasetConfig.json" --weights "path/to/your/best.pt" --classContrast
```

### Flags

| Flag          | Type   | Default       | Description                                                                                                                                                                                                                     |
|---------------|--------|---------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--project`   | string | `Experiments` | Project folder containing runs.                                                                                                                                                                                                 |
| `--run`       | string | None          | Specific run folder name under project (accepts `Step*/RunName` or `RunName`).                                                                                                                                                  |
| `--weights`   | string | None          | Specific weights file (`.pt`) to load.                                                                                                                                                                                          |
| `--inputDir`  | string | None          | Directory of images to process (overrides run dataset path).                                                                                                                                                                    |
| `--split`     | string | `test`        | Dataset split to use: `train`, `val`, or `test`.                                                                                                                                                                                |
| `--device`    | string | `cpu`         | Device to run on: `cpu` or `cuda`.                                                                                                                                                                                              |
| `--maxImages` | int    | `200`         | Maximum number of images to process.                                                                                                                                                                                            |
| `--imgSize`   | int    | `640`         | Input image size for explainability preprocessing.                                                                                                                                                                              |
| `--outputDir` | string | None          | Output directory (default: `Project/Step5/<run>`).                                                                                                                                                                              |
| `--alpha`     | float  | `0.45`        | Overlay transparency for CAM overlays.                                                                                                                                                                                          |
| `--debug`     | flag   | `False`       | Enable debug output.                                                                                                                                                                                                            |
| `--balanced`  | flag   | `False`       | Enable class-balanced sampling for image selection.                                                                                                                                                                             |
| `--camType`   | string | `gradcam`     | CAM/attribution variant to use (choices: `gradcam`, `gradcampp`, `xgradcam`, `eigencam`, `layercam`, `scorecam`, `ablationcam`, `saliency`, `smoothgrad`, `smoothgradcampp`, `integratedgradients`, `occlusion`, `gradxinput`). |
| `--figsize`   | string | `14x12`       | Figure size as WIDTHxHEIGHT in inches.                                                                                                                                                                                          |
| `--dpi`       | int    | `300`         | DPI for saved annotated figures.                                                                                                                                                                                                |
| `--fontSize`  | int    | `14`          | Base font size for figure text.                                                                                                                                                                                                 |
| `--topN`      | int    | `20`          | Top-N images for uncertainty/confidence reports.                                                                                                                                                                                |
| `--contrast`  | flag   | `False`       | Enable class-contrast CAM (targets highest non-predicted class).                                                                                                                                                                |

Notes about behavior

- The script attempts to locate dataset and run metadata (e.g., `args.yaml`) inside the provided `--run` or `--project`
  paths; pass `--inputDir` to override detection and point directly to images.
- Outputs include `ExplainabilityResults.csv`, `TopNSummary.json`, per-image overlays/heatmaps, and `Params.json`.

---

## 🧪 Step 6: Robustness

### Overview

Step 6 evaluates model robustness by applying controlled perturbations to input images (e.g., Gaussian noise, blur,
brightness changes) and measuring performance degradation across severity levels.

### What it does

- Applies one or more perturbations (gaussian noise, brightness, blur, compression, etc.) at multiple severity levels.
- Computes metrics per-perturbation and aggregates summary statistics.
- Produces figures and CSV summaries to compare model resilience.

### Command-line (script)

```bash
# Basic robustness evaluation on a prepared YOLO dataset:
python Step_6_Robustness.py --dataset "path/to/PreparedDataset-YOLO" --model "path/to/best.pt" --perturbations gaussian,brightness --levels 5,10,20
```

### Flags

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--dataset` | string | (required) | Path to prepared dataset root (contains train/val/test). |
| `--model` | string | None | Path to trained model weights (optional). |
| `--project` | string | `Experiments` | Project dir to store reports. |
| `--perturbations` | string | `gaussian,brightness,blur` | Comma-separated perturbations. |
| `--levels` | string | `5,10,20` | Comma-separated numeric levels for perturbations. |
| `--device` | string | `cpu` | Device for inference (`cpu|cuda`). |
| `--batch` | int | 8 | Batch size for batched inference. |
| `--maxSamples` | int | 200 | Max test images to evaluate. |

Notes

- Use `--maxSamples` to limit compute for quick checks. The script supports GPU inference if CUDA is available.

---

## ⚙️ Step 7: Compression & Latency

### Overview

Step 7 runs compression experiments (quantization/pruning) and measures inference latency to help trade off model size vs
performance.

### What it does

- Applies compression methods (quantize/prune) across configured compression levels.
- Benchmarks latency across multiple runs and reports averaged timings and accuracy deltas.
- Produces side-by-side comparison tables and plots.

### Command-line (script)

```bash
# Run quantization experiments and measure latency:
python Step_7_Compression.py --model "path/to/best.pt" --method quantize --levels 0.25,0.5,0.75 --device cpu --runs 20
```

### Flags

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--model` | string | (required) | Path to trained model weights. |
| `--project` | string | `Experiments` | Project dir to store results. |
| `--method` | string | `quantize` | Compression method: `prune` or `quantize`. |
| `--levels` | string | `0.25,0.5,0.75` | Comma-separated compression levels. |
| `--device` | string | `cpu` | Device for latency measurement. |
| `--runs` | int | 20 | Number of runs for latency averaging. |

Notes

- The script focuses on safe, reproducible compression options and records per-level accuracy to help you choose a target.

---

## 🔁 Step 8: Active Learning

### Overview

Step 8 provides active learning utilities to select informative samples from an unlabeled pool for annotation and model
retraining.

### What it does

- Runs model inference on an unlabeled pool and ranks samples by uncertainty or other selection metrics.
- Exports selected batches for manual labeling or integration with a labeling tool.
- Supports iterative AL loops with retraining hooks.

### Command-line (script)

```bash
# Select samples from an unlabeled pool using the current model:
python Step_8_ActiveLearning.py --unlabeled "path/to/unlabeled" --model "path/to/best.pt" --project "Experiments" --iterations 3 --batch 10
```

### Flags

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--unlabeled` | string | (required) | Path to unlabeled images folder. |
| `--model` | string | None | Current model weights (optional). |
| `--project` | string | `Experiments` | Project folder to store artifacts. |
| `--iterations` | int | 3 | Number of AL iterations. |
| `--batch` | int | 10 | Samples to label per iteration. |
| `--selectBatchSize` | int | 8 | Batch size when running predictions for selection. |
| `--numClasses` | int | 3 | Number of classes for deterministic labeling fallback. |

Notes

- The selection policy and scoring heuristics are configurable inside the script; default behavior uses uncertainty-based
  ranking.

---

## 🔄 Step 9: Domain Adaptation

### Overview

Step 9 supports domain adaptation workflows to fine-tune a source model on a target dataset with a small number of epochs
or advanced adaptation strategies.

### What it does

- Fine-tunes source models on target datasets with configurable epochs and hyperparameters.
- Produces evaluation reports comparing source-only, target-only, and adapted models.

### Command-line (script)

```bash
# Fine-tune a source model on target data:
python Step_9_DomainAdaptation.py --sourceModel "path/to/source.pt" --sourceData "path/to/sourceDataset" --targetData "path/to/targetDataset" --epochs 5
```

### Flags

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--sourceModel` | string | (required) | Path to source model weights. |
| `--sourceData` | string | (required) | Path to source dataset. |
| `--targetData` | string | (required) | Path to target dataset. |
| `--epochs` | int | 5 | Number of fine-tuning epochs. |
| `--project` | string | `Experiments` | Project dir to store results. |
| `--batch` | int | 8 | Batch size. |
| `--imgsz` | int | 224 | Input image size. |

Notes

- Domain adaptation runs are best performed with a validation set on the target domain for reliable hyperparameter tuning.

---

## ⚖️ Step 10: Fairness & Subgroup Analysis

### Overview

Step 10 analyzes fairness and subgroup performance using per-image prediction outputs and metadata (when available).
It helps identify performance disparities across groups and produces audit-ready reports.

### What it does

- Computes subgroup metrics and fairness-aware statistics from per-image predictions.
- Supports custom subgroup definitions via CSV metadata or inferred attributes.
- Exports reports and per-group confusion matrices.

### Command-line (script)

```bash
# Run fairness analysis using a predictions CSV file:
python Step_10_Fairness.py --predictions "Experiments/Predictions.csv" --project "Experiments"
```

### Flags

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--predictions` | string | None | Path to per-image predictions CSV (optional). |
| `--project` | string | `Experiments` | Project dir to store report. |

Notes

- If per-image metadata is not available, the script can still run aggregate fairness checks based on available fields.

---

## ⚙️ Configuration Files

This section describes the configuration files used by the pipeline and their key parameters.

### 1. **Dataset Config (`DatasetConfig.json`)**

- **Purpose:** Describes the dataset structure, class mappings, and split ratios.
- **Location:** Dataset root (where your images are located).
- **Key Parameters:**
    - `datasetFormat`: Format of the dataset (nested, flat, pre-split).
    - `classes`: List of class names.
    - `classMappings`: Mapping of folder names to class names (for custom structures).
    - `splits`: Train/val/test split ratios.

### 2. **Hyperparameters Config (`hyperparameters.json`)**

- **Purpose:** Defines the named hyperparameter sets used for tuning (learning rates, augmentation, batch sizes, etc.).
  Each entry supports an `"active"` boolean to control inclusion in tuning runs.
- **Location:** Project root (the default file shipped is `hyperparameters.json`).
- **Key Parameters:**
    - `name`: Friendly name for the hyperparameter set.
    - `batch`, `lr0`, `lrf`, `momentum`, `weight_decay`, `warmup_epochs`: Core training hyperparameters.
    - Augmentation controls: `degrees`, `translate`, `scale`, `shear`, `hsv_h`, `hsv_s`, `hsv_v`, `flipud`, `fliplr`,
      `mosaic`, `mixup`.
    - `active`: Boolean. When true the set is included in tuning (unless `--includeInactive` is provided).

### 3. **Pipeline Config (`pipeline_config.yaml`)**

- **Purpose:** Configures the pipeline settings, including step execution order and logging.
- **Location:** Project root.
- **Key Parameters:**
    - `steps`: Order of steps to execute (e.g., [0, 1, 2, 3, 4]).
    - `logLevel`: Logging level (DEBUG, INFO, WARNING, ERROR).
    - `outputDir`: Default output directory for all steps.

---

## 📂 Script Outputs & Examples

This section provides examples of the output files and directories generated by the pipeline scripts.

### 1. **Training Output (`Step1`)**

- **Files:**
    - `Tuning_Progress.json`: Progress and results of hyperparameter tuning.
    - `Weights/best.pt`: Best model weights file.
    - `Logs/train.log`: Training log file.

### 2. **Evaluation Output (`Step2`)**

- **Files:**
    - `EvaluationResults.csv`: Summary of evaluation metrics.
    - `EvaluationResults.json`: Detailed evaluation results (per-class metrics).
    - `ConfusionMatrix.png`: Confusion matrix plot.

### 3. **Visualization Output (`Step3`)**

- **Files:**
    - `BubblePlot.png`: Bubble plot of model size vs performance.
    - `CalibrationPlot.png`: Calibration plot for model probabilities.
    - `Misclassifications/`: Folder with example misclassifications (if `--exportFailures` was used).

### 4. **Multi-Trial Validation Output (`Step4`)**

- **Files:**
    - `MultiTrialResults.csv`: Summary of multi-trial validation results.
    - `ROC_AUC_Curve.png`: ROC-AUC curve plot (if probabilities are available).
    - `BestModelWeights/`: Folder with the best model weights for each trial.

### 5. **Explainability Output (`Step5`)**

- **Files:**
    - `CAM_GradCAM.png`: Example of Grad-CAM overlay on an image.
    - `AttributionMap.png`: Example of attribution map for a prediction.
    - `TopNSummary.json`: Summary of Top-N predictions and uncertainties.

### 6. **Robustness Output (`Step6`)**

- **Files:**
    - `RobustnessSummary.csv`: Per-perturbation metrics across levels.
    - `PerturbationPlots/`: Plots showing metric degradation vs severity.

### 7. **Compression Output (`Step7`)**

- **Files:**
    - `CompressionResults.csv`: Table of accuracy vs compression level.
    - `LatencyResults.csv`: Averaged latency per configuration.

### 8. **Active Learning Output (`Step8`)**

- **Files:**
    - `SelectedBatches/`: Exported batches for annotation.
    - `AL_SelectionLog.csv`: Selection scores and metadata.

### 9. **Domain Adaptation Output (`Step9`)**

- **Files:**
    - `AdaptationReport.csv`: Source vs adapted performance comparison.

### 10. **Fairness Output (`Step10`)**

- **Files:**
    - `FairnessReport.csv`: Per-group metrics and fairness statistics.

---

## 🧪 Testing the Pipeline

The pipeline includes a test script (`TestPipeline.py`) to quickly verify if the essential parts of the pipeline are
working
on your system. It runs a lightweight version of the pipeline on a small subset of the data.

### Usage

```bash
# Run the test pipeline (all steps, limited data):
python TestPipeline.py

# Skip steps (e.g., skip training if you only want to test evaluation and visualization):
python TestPipeline.py --skipSteps 1,2,3
```

### Notes

- The test pipeline uses a small subset of the data and reduced settings for quick execution.
- It's recommended to run the full pipeline on your dataset for comprehensive testing and validation.

---

## 🐞 Troubleshooting

This section provides solutions to common issues and errors encountered while using the pipeline.

### 1. **Installation Issues**

- **Problem:** `ModuleNotFoundError` for missing packages.
- **Solution:** Ensure all required packages are installed. Use the pinned `requirements.txt` file for installation.

### 2. **CUDA Issues**

- **Problem:** `RuntimeError: CUDA error: out of memory`.
- **Solution:** Reduce the batch size in the hyperparameters config (`hyperparameters.json`). Ensure no other processes
  are
  using the GPU.

### 3. **Data Issues**

- **Problem:** `FileNotFoundError` for dataset files.
- **Solution:** Check the `DatasetConfig.json` file for correct paths. Ensure the dataset is prepared and located as
  expected.

### 4. **Training Issues**

- **Problem:** Training stops with an error related to model architecture.
- **Solution:** Ensure the correct model size is specified in the hyperparameters config (`hyperparameters.json`). Check
  for
  compatibility with your dataset.

### 5. **Evaluation Issues**

- **Problem:** Evaluation metrics are not as expected.
- **Solution:** Check the quality and representativeness of your test set. Ensure the model is trained sufficiently.

---

## 🧭 CLI Arguments Reference (Steps 0–10)

This reference documents the available command-line arguments for each Step_<n> script. Use these when calling the scripts directly (for example `python Step_1_Train.py --help`) or when editing the launcher (`RunPipeline.sh` / `RunPipeline.bat`). Defaults shown are the defaults defined in `Args.py`.

### Step 0 — Generate dataset config (Step_0_GenerateConfig.py)

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--dataset` | string | (required) | Path to the raw dataset root (required). |
| `--output` | string | `<dataset>/DatasetConfig.json` | Output config file path. |
| `--splits` | string | None | Comma-separated splits, e.g. `train=0.8,val=0.1,test=0.1`. |
| `--minSamples` | int | None | Minimum samples per class override. |
| `--description` | string | None | Optional description/name for the dataset. |

### Step 1 — Training & Tuning (Step_1_Train.py)

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--dataset` | string | None | Path to dataset (auto-detects class structure). |
| `--outputDatasetDir` | string | None | Output directory for prepared dataset (auto-generated if not specified). |
| `--balanceDataset` | flag | False | Create a balanced copy of the dataset for training/tuning. |
| `--balanceMethod` | string | `duplication` | Method when balancing: `duplication` or `augmentation`. |
| `--minSamplesPerClass` | int | None | Minimum samples per class when balancing. |
| `--balanceTarget` | string | `max` | Target per-class samples when balancing (`max` or an integer). |
| `--datasetConfig` | string | None | Path to DatasetConfig.json for custom dataset configurations. |
| `--model` | string | `yolo11n-cls.pt` | YOLO classification model to use. |
| `--epochs` | int | 50 | Number of training epochs. |
| `--imgsz` | int | 224 | Input image size for training. |
| `--batch` | int | 16 | Batch size. |
| `--project` | string | `Experiments` | Project folder name. |
| `--name` | string | `Classification-Experiment` | Experiment name. |
| `--valSplit` | float | 0.2 | Validation split ratio. |
| `--testSplit` | float | 0.1 | Test split ratio. |
| `--clean` | flag | False | Remove existing project directory before starting (clean start). |
| `--cuda` | flag | False | Use CUDA if available. |
| `--tune` | flag | False | Enable comprehensive tuning mode. |
| `--tuneEpochs` | int | 30 | Number of epochs used for each tuning experiment. |
| `--resume` | flag | False | Resume tuning from previous progress. |
| `--hparamsFile` | string | `hyperparameters.json` | Path to hyperparameters JSON/YAML file. |
| `--includeInactive` | flag | False | Include hyperparameter sets marked inactive during tuning. |
| `--maxExperiments` | int | None | Maximum number of experiments to run (random subset if set). |
| `--savePredictions` | flag | False | Save per-image predictions/probabilities to CSV. |
| `--modelsFile` | string | `ModelsToTest.json` | Optional path to models list for tuning. |
| `--listHparams` | flag | False | List hyperparameter sets and exit. |
| `--listModels` | flag | False | List parsed models and exit. |

### Step 2 — Evaluation (Step_2_Evaluate.py)

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--project` | string | `Experiments` | Project directory containing runs. |
| `--subset` | string | `tuning` | Which runs to evaluate: `tuning`, `runs`, or `all`. |
| `--split` | string | `test` | Dataset split to evaluate on (`test` or `val`). |
| `--outputFileName` | string | `EvaluationResults.csv` | Output CSV filename (written under project). |
| `--failFast` | flag | False | Stop on first failure. |
| `--figuresDir` | string | `EvaluationFigures` | Directory under each run to save CM/AUC/PRC figures. |
| `--heavy` | flag | False | Enable heavy evaluation (per-class metrics, calibration, figures). |
| `--exportFailures` | flag | False | Export misclassified samples to CSV. |
| `--ece` | flag | False | Compute Expected Calibration Error (ECE). |

### Step 3 — Visualization (Step_3_Visualize.py)

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--csv` | string | (required) | Path to evaluation results CSV. |
| `--output` | string | None | Output path for the figure (defaults to same folder). |
| `--figsize` | string | `12x6` | Figure size WIDTHxHEIGHT (inches). |
| `--dpi` | int | 300 | DPI for output figure. |
| `--calibration` | flag | False | Plot calibration curve if probabilities available. |
| `--fast` | flag | False | Skip heavy plots for speed. |

### Step 4 — Multi-Trial Validation (Step_4_MultiTrial.py)

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--evalCsv` | string | `Experiments/EvaluationResults.csv` | Path to evaluation CSV to select top model. |
| `--dataset` | string | `IQ-OTHNCCD-YOLO` | Prepared dataset root. |
| `--numTrials` | int | 10 | Number of trials. |
| `--output` | string | None | Output directory for trial results. |
| `--trainSplit` | float | 0.8 | Train split ratio. |
| `--epochs` | int | 50 | Epochs per trial training. |
| `--batchSize` | int | None | Batch size (defaults from best record if None). |
| `--hparams` | string | `hyperparameters.json` | Hyperparameters file for training. |
| `--reevalOnly` | flag | False | Skip retraining; re-evaluate existing weights only. |

### Step 5 — Explainability (Step_5_Explainability.py)

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--project` | string | `Experiments` | Project folder containing runs. |
| `--run` | string | None | Specific run folder name under project. |
| `--weights` | string | None | Specific weights file (.pt) to load. |
| `--inputDir` | string | None | Directory of images to process. |
| `--split` | string | `test` | Dataset split to use (train/val/test). |
| `--device` | string | `cpu` | Device for inference (`cpu|cuda`). |
| `--maxImages` | int | 200 | Maximum number of images to process. |
| `--imgSize` | int | 640 | Input image size. |
| `--outputDir` | string | None | Output directory. |
| `--alpha` | float | 0.45 | Overlay transparency. |
| `--debug` | flag | False | Enable debug output. |
| `--balanced` | flag | False | Use class-balanced sampling. |
| `--camType` | string | `gradcam` | CAM/attribution variant to use. |
| `--figsize` | string | `14x12` | Figure size WIDTHxHEIGHT (inches). |
| `--dpi` | int | 300 | DPI for saved annotated figure. |
| `--fontSize` | int | 14 | Base font size for figure text. |
| `--topN` | int | 20 | Top-N images for uncertainty/confidence reports. |
| `--contrast` | flag | False | Enable class-contrast CAM mode. |

### Step 6 — Robustness (Step_6_Robustness.py)

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--dataset` | string | (required) | Path to prepared dataset root (contains train/val/test). |
| `--model` | string | None | Path to trained model weights (optional). |
| `--project` | string | `Experiments` | Project dir to store reports. |
| `--perturbations` | string | `gaussian,brightness,blur` | Comma-separated perturbations. |
| `--levels` | string | `5,10,20` | Comma-separated numeric levels for perturbations. |
| `--device` | string | `cpu` | Device for inference (`cpu|cuda`). |
| `--batch` | int | 8 | Batch size for batched inference. |
| `--maxSamples` | int | 200 | Max test images to evaluate. |

### Step 7 — Compression & Latency (Step_7_Compression.py)

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--model` | string | (required) | Path to trained model weights. |
| `--project` | string | `Experiments` | Project dir to store results. |
| `--method` | string | `quantize` | Compression method: `prune` or `quantize`. |
| `--levels` | string | `0.25,0.5,0.75` | Comma-separated compression levels. |
| `--device` | string | `cpu` | Device for latency measurement. |
| `--runs` | int | 20 | Number of runs for latency averaging. |

### Step 8 — Active Learning (Step_8_ActiveLearning.py)

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--unlabeled` | string | (required) | Path to unlabeled images folder. |
| `--model` | string | None | Current model weights (optional). |
| `--project` | string | `Experiments` | Project folder to store artifacts. |
| `--iterations` | int | 3 | Number of AL iterations. |
| `--batch` | int | 10 | Samples to label per iteration. |
| `--selectBatchSize` | int | 8 | Batch size when running predictions for selection. |
| `--numClasses` | int | 3 | Number of classes for deterministic labeling fallback. |

### Step 9 — Domain Adaptation (Step_9_DomainAdaptation.py)

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--sourceModel` | string | (required) | Path to source model weights. |
| `--sourceData` | string | (required) | Path to source dataset. |
| `--targetData` | string | (required) | Path to target dataset. |
| `--epochs` | int | 5 | Number of fine-tuning epochs. |
| `--project` | string | `Experiments` | Project dir to store results. |
| `--batch` | int | 8 | Batch size. |
| `--imgsz` | int | 224 | Input image size. |

### Step 10 — Fairness & Subgroup Analysis (Step_10_Fairness.py)

| Flag | Type | Default | Description |
|---|---:|---|---|
| `--predictions` | string | None | Path to per-image predictions CSV (optional). |
| `--project` | string | `Experiments` | Project dir to store report. |

---

If you prefer a single quick reference printed to console, most Step scripts respond to `--help` (e.g. `python Step_1_Train.py --help`) with the same options listed above.

---

## Thank You!

Thank you for using the YOLO11 Universal Image Classification Pipeline! If you have questions or feedback, please reach
out or open an issue on GitHub.
