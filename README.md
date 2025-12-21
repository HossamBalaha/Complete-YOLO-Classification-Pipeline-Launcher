# YOLO11 Universal Image Classification Pipeline

Complete end-to-end pipeline for training, evaluating, and validating YOLO11 classification models on **any image
classification dataset** with comprehensive model and hyperparameter tuning, experiment limiting, and robust multi-trial
validation.

**Works with:**

- ✅ IQ-OTHNCCD lung cancer dataset (3 classes: Benign/Malignant/Normal)
- ✅ CT Scan lung cancer dataset (5 classes: Adenocarcinoma/Large Cell/Squamous Cell/Benign/Normal)
- ✅ CIFAR-style datasets
- ✅ Medical imaging datasets
- ✅ Any custom image classification dataset

---

## 📋 Table of Contents

1. [Quick Start](#-quick-start)
2. [Installation](#-installation)
3. [Key Features](#-key-features)
4. [Dataset Support](#-dataset-support)
5. [Step 1: Training](#-step-1-training)
6. [Step 2: Evaluation](#-step-2-evaluation)
7. [Step 3: Visualization](#-step-3-visualization)
8. [Step 4: Multi-Trial Validation](#-step-4-multi-trial-validation)
9. [Step 5: Explainability](#-step-5-explainability)
10. [Advanced Configuration](#-advanced-configuration)
11. [Script Outputs & Examples](#-script-outputs--examples)
12. [Troubleshooting](#-troubleshooting)
13. [Project Structure](#-project-structure)
14. [References](#-references)

---

## 🚀 Quick Start

### 1-Minute Setup

```bash
# Install dependencies.
pip install ultralytics scikit-learn numpy torch torchvision pandas matplotlib pyyaml HMB

# Run complete pipeline (all 5 steps).
./RunPipeline.sh          # Linux/Mac
# or
RunPipeline.bat           # Windows
```

### Quick Test (15 minutes)

**IQ-OTHNCCD Dataset:**

```bash
# Train on IQ-OTHNCCD with quick 5-epoch test.
python Step_1_Train.py \
  --dataset "The IQ-OTHNCCD lung cancer dataset" \
  --datasetConfig dataset_config_iq_othnccd.json \
  --epochs 5 \
  --tune \
  --maxExperiments 3

# Evaluate results.
python Step_2_Evaluate.py --project Experiments --subset tuning

# Visualize results.
python Step_3_Visualize.py --csv Experiments/EvaluationResults.csv --dpi 720

# Multi-trial validation.
python Step_4_MultiTrial.py \
  --evalCsv Experiments/EvaluationResults.csv \
  --dataset PreparedDataset-YOLO \
  --numTrials 3 \
  --epochs 4 \
  --output "Experiments/MultiTrialResults_WithTraining"

# If interrupted, resume with --resume flag:
# python Step_1_Train.py --dataset "..." --tune --resume
```

**CT Scan Dataset:**

```bash
# Train on CT Scan dataset with quick 5-epoch test.
python Step_1_Train.py \
  --dataset "CT Scan Images of Lung Cancer Patients/Lung Cancer Dataset" \
  --datasetConfig dataset_config_ct_scan.json \
  --epochs 5 \
  --tune \
  --maxExperiments 3

# Then run Evaluate, Visualize, and MultiTrial steps as above.
```

### Production Pipeline (3-5 hours)

```bash
# Complete tuning and validation workflow.
./RunPipeline.sh
```

---

## 📥 Installation

### Requirements

- **Python:** 3.8+
- **GPU:** CUDA-enabled (6GB+ VRAM recommended)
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
- Automatic class name fixing (e.g., "Bengin" → "Benign").

### ✅ Comprehensive Tuning

- Tests 5 YOLO models (Nano to XLarge).
- Customizable hyperparameter search space.
- Random sampling with `--maxExperiments` limit.
- Resume capability - continue interrupted tuning sessions.
- Automatic progress tracking after each experiment.
- Reproducible results with seed control.
- Auto-detection of model architecture and batch size.

### ✅ Robust Evaluation

- Confusion matrix computation.
- 6 key metrics: Precision, Recall, F1, Accuracy, Specificity, BAC.
- Weighted Average (comprehensive score).
- Per-run and aggregate analysis.
- Top-1 and Top-5 accuracy metrics.

### ✅ Rich Visualization

- Bubble plots (model size vs performance).
- Color-coded by configuration type.
- Performance zones highlighted (Low/Medium/High).
- Customizable resolution (72-1200 DPI).
- PDF and PNG output formats.

### ✅ Multi-Trial Validation

- Independent training for each trial with different data splits.
- 95% confidence intervals.
- Per-trial weighted metrics (CSV export).
- ROC-AUC and Precision-Recall curves with confidence bands.
- Statistical robustness analysis.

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

#### 4. **IQ-OTHNCCD Lung Cancer Dataset**

```
dataset/
├── Bengin cases/           (with typo)
├── Malignant cases/
└── Normal cases/
```

✅ Use `dataset_config_iq_othnccd.json` to fix class names and auto-map (3 classes).

#### 5. **CT Scan Lung Cancer Dataset**

```
dataset/
├── adenocarcinoma/
├── large cell carcinoma/
├── squamous cell carcinoma/
├── Benign cases/
└── Normal cases/
```

✅ Use `dataset_config_ct_scan.json` to standardize class names and auto-map (5 classes).

#### 6. **Custom Structures**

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
├── dataset.yaml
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
| `--hparamsFile`    | str   | `hyperparameters.json`      | Path to hyperparameter sets JSON file                                          |
| `--maxExperiments` | int   | None                        | Max experiments (random subset if specified)                                   |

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

**IQ-OTHNCCD with Config:**

```bash
python Step_1_Train.py \
  --dataset "The IQ-OTHNCCD lung cancer dataset" \
  --datasetConfig dataset_config_iq_othnccd.json \
  --model yolo11m-cls.pt \
  --epochs 50 \
  --tune
```

**CT Scan Dataset with Config:**

```bash
python Step_1_Train.py \
  --dataset "CT Scan Images of Lung Cancer Patients/Lung Cancer Dataset" \
  --datasetConfig dataset_config_ct_scan.json \
  --model yolo11m-cls.pt \
  --epochs 50 \
  --tune
```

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

| Argument        | Type | Default                 | Description                                                         |
|-----------------|------|-------------------------|---------------------------------------------------------------------|
| `--project`     | str  | `Experiments`           | Project directory containing experiment runs                        |
| `--subset`      | str  | `tuning`                | Which runs to evaluate: `tuning`, `runs`, or `all`                  |
| `--split`       | str  | `test`                  | Dataset split to evaluate on: `test` or `val`                       |
| `--output`      | str  | `EvaluationResults.csv` | Output CSV filename (written under project directory)               |
| `--figures_dir` | str  | `EvaluationFigures`     | Directory to save confusion matrix/ROC/PRC figures (under each run) |
| `--fail_fast`   | flag | False                   | Stop evaluation on first failure                                    |

### Examples

**Evaluate all tuning experiments:**

```bash
python Step_2_Evaluate.py --project Experiments --subset tuning --split test
```

**Evaluate all single runs:**

```bash
python Step_2_Evaluate.py --project Experiments --subset runs --split test
```

**Evaluate both tuning and single runs:**

```bash
python Step_2_Evaluate.py --project Experiments --subset all --split test
```

### Output

**Experiments/EvaluationResults.csv:**
Contains metrics for each experiment:

- run_name: Experiment identifier
- status: success/failed
- model: YOLO model used
- top1_accuracy: Single-label accuracy
- top5_accuracy: Top-5 accuracy
- Weighted Precision/Recall/F1/Accuracy/Specificity/BAC/Average: Comprehensive metrics
- All hyperparameters used (lr0, lrf, momentum, batch, etc.)

**Experiments/EvaluationSummary.json:**

- Aggregated results summary
- Top 5 configurations
- Failure tracking and error messages

---

## 📈 Step 3: Visualization

### Command-Line Arguments

| Argument    | Type | Default       | Description                                                             |
|-------------|------|---------------|-------------------------------------------------------------------------|
| `--csv`     | str  | **Required**  | Path to evaluation results CSV                                          |
| `--output`  | str  | Auto-detected | Output path for plot (default: BubblePlot.png in same directory as CSV) |
| `--figsize` | str  | `12x6`        | Figure size as WIDTHxHEIGHT                                             |
| `--dpi`     | int  | `300`         | Output DPI (dots per inch, 72-1200)                                     |

### Examples

**Basic visualization:**

```bash
python Step_3_Visualize.py --csv Experiments/EvaluationResults.csv
```

**High-resolution output (720 DPI for publication):**

```bash
python Step_3_Visualize.py --csv Experiments/EvaluationResults.csv --dpi 720
```

**Custom size and resolution:**

```bash
python Step_3_Visualize.py --csv Experiments/EvaluationResults.csv --figsize 16x12 --dpi 300
```

### Output

**Experiments/BubblePlot.png / BubblePlot.pdf:**

- X-axis: Weighted Average metric (performance).
- Y-axis: Model size (Nano, Small, Medium, Large, XLarge).
- Bubble size: Top-1 accuracy.
- Color: Configuration type.
- Zones: Performance tiers (Low/Medium/High) with background highlighting.
- Concentration peak: Density region highlighted in gold.

**Features:**

- Horizontal separator lines between models.
- Legend showing all configurations.
- Grid for easier reading.
- High-resolution output (300+ DPI).

---

## 🔄 Step 4: Multi-Trial Validation

### Overview

Trains the best model from Step 2 multiple times with different random data splits to estimate robustness and confidence
intervals.

**Each trial:**

1. Randomly splits ALL dataset images into train/test.
2. Trains a new model from scratch on train split.
3. Evaluates on test split.
4. Collects weighted metrics and predictions.

### Command-Line Arguments

| Argument       | Type  | Default                             | Description                                                    |
|----------------|-------|-------------------------------------|----------------------------------------------------------------|
| `--evalCsv`    | str   | `Experiments/EvaluationResults.csv` | Path to evaluation results CSV (from Step 2)                   |
| `--dataset`    | str   | `PreparedDataset-YOLO`              | Path to prepared dataset (YOLO format, from Step 1)            |
| `--numTrials`  | int   | `10`                                | Number of independent trials                                   |
| `--trainSplit` | float | `0.8`                               | Train/test split ratio per trial (0.8 = 80% train, 20% test)   |
| `--epochs`     | int   | `50`                                | Epochs per trial                                               |
| `--batchSize`  | int   | None                                | Batch size per trial (auto-detected if not specified)          |
| `--seed`       | int   | `42`                                | Random seed for reproducibility                                |
| `--hparams`    | str   | `hyperparameters.json`              | Path to hyperparameters JSON file                              |
| `--output`     | str   | None                                | Output directory for results (auto-generated if not specified) |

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

### Output

**Experiments/MultiTrialResults_WithTraining/** (or custom output directory)

- **SummaryStatistics.json:** Mean/Std/Min/Max across all trials
- **TrialResults.json:** Detailed per-trial metrics and confusion matrices
- **TrialResults.csv:** Results in CSV format
- **WeightedMetrics.csv:** Weighted metrics per trial (Precision, Recall, F1, Accuracy, Specificity, Average)
- **AllPredictions.npy:** NumPy array of predictions for each trial
- **AllGroundTruths.npy:** NumPy array of ground truths for each trial
- **AllProbabilities.npy:** Probability scores for each trial
- **CompleteResults.pkl:** Serialized complete results for loading in Python
- **MultiTrial_ROC_AUC.pdf:** ROC curves with 95% confidence intervals
- **MultiTrial_PRC.pdf:** Precision-Recall curves with 95% confidence intervals

### WeightedMetrics.csv Format

```csv
Precision, Recall, F1, Accuracy, Specificity, Average
0.5556, 0.5556, 0.5556, 0.6667, 0.7333, 0.6133
0.7692, 0.5556, 0.6452, 0.7708, 0.9000, 0.7282
0.8333, 0.2778, 0.4167, 0.7083, 0.9667, 0.6406
0.5882, 0.5556, 0.5714, 0.6875, 0.7667, 0.6339
0.8000, 0.6667, 0.7273, 0.8125, 0.9000, 0.7813
```

**Usage in Python:**

```python
import pandas as pd

# Load metrics.
metricsDF = pd.read_csv("MultiTrialResults/WeightedMetrics.csv")

# Get statistics.
print("Mean Precision:", metricsDF['Precision'].mean())
print("Mean F1:", metricsDF['F1'].mean())
print("Mean Average:", metricsDF['Average'].mean())
print("\nStandard Deviations:")
print(metricsDF.std())

# Find best trial.
bestIdx = metricsDF['Average'].idxmax()
print(f"\nBest trial: {bestIdx + 1}")
print(f"Average: {metricsDF.loc[bestIdx, 'Average']:.4f}")
```

---

## 📊 Step 5: Explainability

This repository includes a Step 5 explainability utility that generates visual and numeric explanations for
classification models using multiple CAM and saliency options.

- Purpose: Produce per-image heatmap overlays and numerical summaries to help interpret model predictions.
- Methods supported: Grad-CAM, Grad-CAM++, XGrad-CAM, Eigen-CAM (activation PCA), Layer-CAM, Score-CAM, Ablation-CAM.
- Default behavior: The script explains the model's predicted class only (not all classes). This keeps visuals focused
  and interpretable.
- Visualization: Professional 4-panel layout with JET and VIRIDIS colormaps, colorbars, confidence scores, and detailed
  annotations.
- Framework: PyTorch / Ultralytics YOLO classification models.

### Command-Line Arguments

| Argument      | Type  | Default       | Description.                                                                                                                                                                                                                                   |
|---------------|-------|---------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------| 
| `--project`   | str   | `Experiments` | Project folder containing runs; used when `--run` is provided and to build default output path.                                                                                                                                                |
| `--run`       | str   | None          | Specific run folder name under project; script will locate weights under `<project>/<run>/weights`.                                                                                                                                            |
| `--weights`   | str   | None          | Specific weights file (.pt) to load; overrides `--run` if provided.                                                                                                                                                                            |
| `--inputDir`  | str   | None          | Directory of images to run explainability on; if omitted the script attempts to read `data` from the run's `args.yaml` and uses the selected `--split`.                                                                                        |
| `--split`     | str   | `test`        | Dataset split to use when inferring input images from the run's dataset (choices: `train`, `val`, `test`).                                                                                                                                     |
| `--device`    | str   | `cpu`         | Device to run computations on (choices: `cpu`, `cuda`).                                                                                                                                                                                        |
| `--maxImages` | int   | `200`         | Maximum number of images to process (use small value for smoke tests).                                                                                                                                                                         |
| `--imgSize`   | int   | `640`         | Resize images to this size for model input (the script resizes images to square `imgSize` x `imgSize`).                                                                                                                                        |
| `--camType`   | str   | `gradcam`     | CAM variant to compute. Choices: `gradcam`, `gradcampp`, `xgradcam`, `eigencam`, `layercam`, `scorecam`, `ablationcam`, plus attribution options `saliency`, `smoothgrad`, `guidedbackprop`, `integratedgradients`, `occlusion`, `gradxinput`. |
| `--alpha`     | float | `0.45`        | Heatmap overlay alpha blending factor between 0.0 and 1.0.                                                                                                                                                                                     |
| `--outputDir` | str   | None          | Custom output directory for explainability results; defaults to `Experiments/Explainability/<run_or_weights>/<MethodFolder>`.                                                                                                                  |
| `--debug`     | flag  | False         | Enable per-image debug prints (tensor shapes, devices, dtypes, confidence scores) to help diagnose failures.                                                                                                                                   |
| `--figsize`   | str   | `14x12`       | Figure size in inches as WIDTHxHEIGHT. Controls layout and saved image size.                                                                                                                                                                   |
| `--dpi`       | int   | `300`         | DPI (dots per inch) for saved annotated figure. Higher values produce crisper images.                                                                                                                                                          |
| `--fontSize`  | int   | `14`          | Base font size for panel titles and annotations.                                                                                                                                                                                               |

### Usage Examples.

#### Explain Predicted Class (Standard Usage)

Compute saliency for the predicted class using default Grad-CAM and custom figure settings:

```bash
python Step_5_Explainability.py --run <run_name> --device cpu --maxImages 50 --camType gradcam --alpha 0.45 --figsize 14x12 --dpi 300 --fontSize 14
```

#### Try SmoothGrad with higher samples (example uses defaults; tune inside script if needed)

```bash
python Step_5_Explainability.py --weights Experiments/<run_name>/weights/best.pt --camType smoothgrad --maxImages 10 --figsize 12x10 --dpi 300 --fontSize 12
```

### Outputs.

For each image, the script generates:

1. **`image__Overlay.png`** - Simple saliency overlay on original image (VIRIDIS colormap).
2. **`image__Annotated.png`** - Professional 4-panel visualization with:
    - Top-left: Original image with prediction info and confidence score.
    - Top-right: Saliency heatmap with JET colormap and colorbar.
    - Bottom-left: Overlay with transparency and annotation of which class is explained (predicted class only).
    - Bottom-right: Saliency heatmap with VIRIDIS colormap and colorbar.
    - Includes ground truth comparison, method name, and brief legend explaining color meaning.
3. **`image__Heatmap.npy`** - Raw saliency values for further analysis.
4. **`ExplainabilityResults.csv`** contains per-image statistics.

### Output Structure

```
Experiments/Explainability/<run_name>/<MethodFolder>/
├── Overlays/
│   ├── image1__Overlay.png
│   ├── image1__Annotated.png
│   ├── image2__Overlay.png
│   ├── image2__Annotated.png
│   └── ...
├── Heatmaps/
│   ├── image1__Heatmap.npy
│   ├── image2__Heatmap.npy
│   └── ...
├── ExplainabilityResults.csv
└── Params.json
```

### Method Details

**SmoothGrad Algorithm:**

- Adds Gaussian noise to input (σ=0.15)
- Computes gradients for 20 noisy samples
- Averages gradients for robust saliency
- Applies bilateral filtering for edge-preserving smoothing

**Visualization Enhancements:**

- CLAHE for local contrast enhancement
- Percentile clipping (5%-95%) to remove noise
- Gamma correction (γ=0.6) for better visibility
- Two colormap options (JET and VIRIDIS)

---

## ⚙️ Advanced Configuration

### RunPipeline Launcher Scripts

**RunPipeline.bat / RunPipeline.sh:**

Complete pipeline automation with all configuration options in one place. Edit these files to customize all parameters.*
*Current defaults run only Step 4** (assumes data is already prepared).

**Key Configuration Variables:**

```bash
# Pipeline execution control (RUN_STEP_1=0, RUN_STEP_2=0, RUN_STEP_3=0, RUN_STEP_4=1 by default).
RUN_STEP_1=0  # 1 to enable training/tuning
RUN_STEP_2=0  # 1 to enable evaluation
RUN_STEP_3=0  # 1 to enable visualization
RUN_STEP_4=1  # 1 to enable multi-trial validation

# Common settings
# Dataset options:
#   IQ-OTHNCCD: "The IQ-OTHNCCD lung cancer dataset" + dataset_config_iq_othnccd.json
#   CT Scan:    "CT Scan Images of Lung Cancer Patients/Lung Cancer Dataset" + dataset_config_ct_scan.json
DATASET_PATH="The IQ-OTHNCCD lung cancer dataset"
DATASET_CONFIG="dataset_config_iq_othnccd.json"
OUTPUT_DIR="PreparedDataset-YOLO"
PROJECT_DIR="Experiments"
RANDOM_SEED=42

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

**dataset_config_iq_othnccd.json:**

Pre-configured for IQ-OTHNCCD:

```json
{
  "name": "IQ-OTHNCCD Lung Cancer Dataset",
  "classMappings": {
    "Bengin cases": "Benign",
    "Malignant cases": "Malignant",
    "Normal cases": "Normal"
  }
}
```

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

## 🐛 Troubleshooting

### GPU Not Found

```bash
# Check CUDA availability.
nvidia-smi

# Verify PyTorch GPU support.
python -c "import torch; print(torch.cuda.is_available())"

# Install with CUDA 11.8.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Dataset Not Found

```bash
# Check dataset path.
ls "The IQ-OTHNCCD lung cancer dataset"

# Or for custom datasets.
python -c "from pathlib import Path; print(Path('your/dataset').exists())"
```

### Out of Memory (OOM)

```bash
# Reduce batch size.
python Step_1_Train.py --dataset "path" --batch 8

# Reduce image size.
python Step_1_Train.py --dataset "path" --imgsz 416
```

### No Experiments Found

```bash
# Verify output directory exists.
ls Experiments/Tuning/

# Check evaluation command.
python Step_2_Evaluate.py --project Experiments --subset tuning
```

### Launcher Script Not Executable

```bash
# Make the RunPipeline launcher executable on Linux/macOS and run it:
chmod +x RunPipeline.sh
./RunPipeline.sh

# On Windows, run the batch directly:
RunPipeline.bat
```

### KeyError: 'status' in Step 1

Make sure you're using the latest version with the fix applied. This was resolved in recent updates.

---

## 📁 Project Structure

```
.
├── README.md                                # This file.
├── requirements.txt                         # Python dependencies.
├── .gitignore                               # Git ignore rules.
│
├── Step_1_Train.py                         # Training/Tuning.
├── Step_2_Evaluate.py                      # Evaluation.
├── Step_3_Visualize.py                     # Visualization.
├── Step_4_MultiTrial.py                    # Multi-Trial Validation.
├── Step_5_Explainability.py                # Explainability (new).
│
├── RunPipeline.bat / RunPipeline.sh        # Complete pipeline automation.
│
├── GenericDatasetHandler.py                # Universal dataset handler.
├── hyperparameters.json                    # Hyperparameter search space.
├── dataset_config_template.json            # Generic config template.
├── dataset_config_iq_othnccd.json          # IQ-OTHNCCD specific config.
├── dataset_config_ct_scan.json             # CT Scan specific config.
│
├── Experiments/                            # Output directory.
│   ├── Tuning/                             # Tuned experiments (from Step 1).
│   │   ├── yolo11n-cls_Default/
│   │   ├── yolo11s-cls_LargeBatch/
│   │   └── yolo11m-cls_HighLR/
│   ├── EvaluationResults.csv               # Metrics summary (from Step 2).
│   ├── EvaluationSummary.json              # JSON summary (from Step 2).
│   ├── BubblePlot.png / BubblePlot.pdf     # Visualization (from Step 3).
│   └── MultiTrialResults_WithTraining/     # Multi-trial outputs (from Step 4).
│       ├── SummaryStatistics.json
│       ├── TrialResults.json
│       ├── TrialResults.csv
│       ├── WeightedMetrics.csv
│       ├── AllPredictions.npy
│       ├── AllGroundTruths.npy
│       ├── AllProbabilities.npy
│       ├── CompleteResults.pkl
│       ├── MultiTrial_ROC_AUC.pdf
│       └── MultiTrial_PRC.pdf
│
├── The IQ-OTHNCCD lung cancer dataset/     # Input dataset.
│   ├── Bengin cases/
│   ├── Malignant cases/
│   └── Normal cases/
│
└── PreparedDataset-YOLO/                   # Auto-generated YOLO format (from Step 1).
    ├── dataset.yaml
    ├── train/
    ├── val/
    └── test/
```

---

## 📚 References

- **YOLO11:** https://docs.ultralytics.com/models/yolov11/
- **PyTorch:** https://pytorch.org/
- **scikit-learn:** https://scikit-learn.org/
- **Pandas:** https://pandas.pydata.org/
- **IQ-OTHNCCD Dataset:** Iraq-Oncology Teaching Hospital

---

**Happy Training! 🚀**
