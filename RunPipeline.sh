#!/bin/bash
#SBATCH --job-name=PP
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=48
#SBATCH --mem=250G
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=48:00:00

# ========================================================================
# Complete Classification Pipeline Launcher.
# ========================================================================
# This script runs the complete workflow for image classification:
#   Step 0: Generate dataset config.
#   Step 1: Train/Tune YOLO classification models (YOLO26, YOLO11, YOLO12 scratch, YOLOv8).
#   Step 2: Evaluate all experiments.
#   Step 3: Visualize results.
#   Step 4: Multi-trial robust validation.
#   Step 5: Explainability (Grad-CAM).
#   Step 6: Robustness testing (perturbations & corruption sweeps).
#   Step 7: Compression & latency benchmarking (quantization/pruning).
#   Step 8: Active Learning simulation / selection workflows.
#   Step 9: Domain Adaptation (fine-tune on target dataset).
#  Step 10: Fairness & subgroup analysis (group metrics, disparity).
#  Step 11: Drift Detection.
#  Step 12: Model Calibration.
#  Step 13: Federated Learning & Privacy (federated rounds, DP accounting).
#  Step 14: Continual Learning (incremental updates, forgetting metrics).
# Works with ANY image classification dataset - not limited to IQ-OTHNCCD.
# Edit the CONFIGURATION section below to customize all parameters.
# ========================================================================

set -e

# -- Repository / Python environment detection (NO cd) --
# Use current working directory as repository root (do NOT change directory).
REPO_ROOT="$(pwd)"

echo "Repository root (REPO_ROOT) = $REPO_ROOT"

# Prefer a local venv if present, otherwise prefer python3, then python.
if [[ -x "$REPO_ROOT/venv/bin/python" ]]; then
    PYTHON_CMD="$REPO_ROOT/venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD=python3
else
    PYTHON_CMD=python
fi

# Ensure project root is on PYTHONPATH for imports.
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# Help handling (mirror .bat).
if [[ "$1" = "--help" ]] || [[ "$1" = "-h" ]]; then
    echo
    echo "Complete-YOLO-Classification-Pipeline-Launcher - Launcher help."
    echo
    echo "Usage:"
    echo "  RunPipeline.sh            Run the pipeline using settings in this file."
    echo "  RunPipeline.sh --help     Show this help message and exit."
    echo
    echo "Common options (edit directly in this file):"
    echo "  RUN_STEP_0..14    Enable (1) or disable (0) each pipeline step."
    echo "  DATASET_PATH     Path to your dataset (required for Step 1)."
    echo "  PROJECT_DIR      Where experiment outputs are written."
    echo "  DRY_RUN=1        Print the pre-flight summary and exit without running any step."
    echo "  LIST_MODELS=1    List parsed models from ModelsToTest.json and exit (useful for CI)."
    echo "  LIST_HPARAMS=1   List hyperparameter sets and their 'active' flags from the hyperparameters JSON file and exit."
    echo "  INCLUDE_INACTIVE=1  Include hyperparameter sets marked inactive during tuning (equivalent to --includeInactive)."
    echo
    exit 0
fi

# If user requested to only list models, run the training script in list mode and exit.
if [[ "$1" = "--listModels" ]]; then
    echo
    echo "Listing models from ModelsToTest.json (via Step_1_Train.py)."
    "$PYTHON_CMD" Step_1_Train.py --modelsFile "$REPO_ROOT/ModelsToTest.json" --listModels
    exit $?
fi

# If user requested to only list hyperparameters, run the training script in list mode and exit.
if [[ "$1" = "--listHparams" ]]; then
    echo
    echo "Listing hyperparameter sets from the hyperparameters JSON file (via Step_1_Train.py)."
    "$PYTHON_CMD" Step_1_Train.py --hparamsFile "$REPO_ROOT/hyperparameters-yolo.json" --listHparams
    exit $?
fi

# Support LIST_MODELS env var as an alternative to passing --listModels explicitly.
if [[ "${LIST_MODELS:-0}" = "1" ]]; then
    echo
    echo "LIST_MODELS=1 detected - listing models from ModelsToTest.json (via Step_1_Train.py)."
    "$PYTHON_CMD" Step_1_Train.py --modelsFile "$REPO_ROOT/ModelsToTest.json" --listModels
    exit $?
fi

# Support LIST_HPARAMS env var as an alternative to passing --listHparams explicitly.
if [[ "${LIST_HPARAMS:-0}" = "1" ]]; then
    echo
    echo "LIST_HPARAMS=1 detected - listing hyperparameter sets (via Step_1_Train.py)."
    "$PYTHON_CMD" Step_1_Train.py --hparamsFile "$REPO_ROOT/hyperparameters-yolo.json" --listHparams
    exit $?
fi

# Utility variables and functions.
# (PYTHON_CMD is detected earlier from venv / python3 / python)

pauseIfInteractive() {
    if [[ -t 0 ]]; then
        read -n1 -r -p "Press any key to continue . . ." _
        echo
    fi
}

abortOrContinuePrompt() {
    if [[ -t 0 ]]; then
        read -p "Type C then Enter to cancel, or press Enter to continue anyway: " CONTINUE
        if [[ "${CONTINUE}" = "C" ]] || [[ "${CONTINUE}" = "c" ]]; then
            echo "Aborting per user request."
            exit 1
        fi
    fi
}

echo
echo "NOTE: Edit this file to configure which steps to run and dataset paths."
echo "To enable a step set RUN_STEP_1=1 (or 2/3/4/5) near the top of this file."
echo "For timestamped runs set TIMESTAMP_POSTFIX=1. For a clean start set STEP1_CLEAN_START=1 (WARNING: deletes old results!)."
echo


# ========================================================================
# PIPELINE EXECUTION CONTROL - Set to 1 to enable, 0 to disable.
# ========================================================================
# Enable Step 0 (generate dataset config)? 1 = yes, 0 = no.
RUN_STEP_0=1
# Enable Step 1 (training/tuning)? 1 = yes, 0 = no.
RUN_STEP_1=0
# Enable Step 2 (evaluation)? 1 = yes, 0 = no.
RUN_STEP_2=0
# Enable Step 3 (visualization)? 1 = yes, 0 = no.
RUN_STEP_3=0
# Enable Step 4 (multi-trial)? 1 = yes, 0 = no.
RUN_STEP_4=0
# Enable Step 5 (explainability)? 1 = yes, 0 = no.
RUN_STEP_5=0
# Enable Step 6 (robustness)? 1 = yes, 0 = no.
RUN_STEP_6=0
# Enable Step 7 (compression/latency)? 1 = yes, 0 = no.
RUN_STEP_7=0
# Enable Step 8 (active learning)? 1 = yes, 0 = no.
RUN_STEP_8=0
# Enable Step 9 (domain adaptation)? 1 = yes, 0 = no.
RUN_STEP_9=0
# Enable Step 10 (fairness)? 1 = yes, 0 = no.
RUN_STEP_10=0
# Enable Step 11 (drift detection)? 1 = yes, 0 = no.
RUN_STEP_11=0
# Enable Step 12 (model calibration)? 1 = yes, 0 = no.
RUN_STEP_12=0
# Enable Step 13 (federated learning and privacy)? 1 = yes, 0 = no.
RUN_STEP_13=0
# Enable Step 14 (continual learning)? 1 = yes, 0 = no.
RUN_STEP_14=0

# Dry-run flag: set to 1 to print the pre-flight summary and exit without executing any step.
DRY_RUN="${DRY_RUN:-0}"

# List models preflight flag: set to 1 to list parsed models and exit.
LIST_MODELS=0

# List hyperparameter sets preflight flag: set to 1 to list hparams and exit.
LIST_HPARAMS=0

# Pause-on-error behavior: when 1, the launcher will pause interactively before exiting on an error.
PAUSE_ON_ERROR=1

# ========================================================================
# COMMON CONFIGURATION.
# ========================================================================

# Dataset path - works with any image classification dataset.
# Examples:
#   "path/to/your/dataset"
#   "path/to/cifar10"
#   "medical_images"
# Set DATASET_PATH to your dataset root before running Step 1.
DATASET_PATH="path/to/your/dataset"

# Dataset configuration file (use template or one of the sample configs in the repo).
DATASET_CONFIG="path/to/your/DatasetConfig.json"

# Output directory for prepared YOLO format dataset.
OUTPUT_DIR="PreparedDataset-YOLO"

# Optional Step 0 (Generate dataset config) settings (Args: --dataset, --output, --splits, --minSamples, --description, --preSplitNames, --dpi)
STEP0_OUTPUT=""          # e.g. "$DATASET_PATH/DatasetConfig.json" (if empty Step0 uses default)
STEP0_SPLITS=""          # e.g. "train=0.8,val=0.1,test=0.1"
STEP0_MIN_SAMPLES=""     # integer or empty
STEP0_DESCRIPTION=""     # optional description for dataset
STEP0_PRE_SPLIT_NAMES="" # optional comma-separated names of pre-existing split folders (default: train,val,test)
STEP0_DPI=720             # DPI for any saved figures from Step 0 (default: 720)

# Append timestamp to project directory name?
# 1 = yes (e.g., Experiments_20231216_143052).
# 0 = no (use project name as-is).
TIMESTAMP_POSTFIX=0

# Project directory where all results will be saved.
PROJECT_DIR="Experiments"

# ========================================================================
# STEP 1 CONFIGURATION - Training and Hyperparameter Tuning.
# ========================================================================

# YOLO model architecture.
# Options: any classification-capable identifier — pretrained YOLO26/YOLO11/YOLOv8 -cls.pt weights, YOLO12 -cls.yaml scratch configs, bare stems (auto-resolved), or local .pt paths.
STEP1_MODEL="yolo26n-cls.pt"

# Training epochs for standard training.
STEP1_EPOCHS=5

# Image size for training (square side length in pixels).
STEP1_IMG_SIZE=640

# Batch size for training.
STEP1_BATCH_SIZE=16

# Experiment name prefix (used as run name under the project folder).
STEP1_EXPERIMENT_NAME="Classification-Experiment"

# Data split ratios (validation / test). Values are fractions (0.0-1.0).
# Note: train fraction = 1 - VAL_SPLIT - TEST_SPLIT (if preparing splits automatically).
STEP1_VAL_SPLIT=0.1
STEP1_TEST_SPLIT=0.1

# Dataset balancing options (Step_1 Args: --balanceDataset, --balanceMethod, --minSamplesPerClass, --balanceTarget)
# BALANCE_DATASET: 1 = enable dataset balancing, 0 = disabled.
STEP1_BALANCE_DATASET=0
# BALANCE_METHOD: method to balance ('duplication' or 'augmentation').
STEP1_BALANCE_METHOD="duplication"
# MIN_SAMPLES_PER_CLASS: minimum samples per class when balancing (integer or empty).
STEP1_MIN_SAMPLES_PER_CLASS=""
# BALANCE_TARGET: e.g. 'max' or specific target count.
STEP1_BALANCE_TARGET="max"

# Tuning options.
# ENABLE_TUNING: 1 = run hyperparameter tuning (multiple experiments), 0 = single-run training.
STEP1_ENABLE_TUNING=1
# TUNE_EPOCHS: number of epochs to use for each tuning experiment.
STEP1_TUNE_EPOCHS=5
# HYPERPARAMS_FILE: path to hyperparameters-yolo.json used by the tuning workflow.
STEP1_HYPERPARAMS_FILE="hyperparameters-yolo.json"
# INCLUDE_INACTIVE: 1 = include hyperparameter sets marked inactive (adds --includeInactive), 0 = exclude.
STEP1_INCLUDE_INACTIVE=0
# MAX_EXPERIMENTS: limit number of tuning experiments to run (empty = run all).
STEP1_MAX_EXPERIMENTS=3
# RESUME_TUNING: 1 = resume tuning from progress file, 0 = start fresh.
STEP1_RESUME_TUNING=0
# STEP1_CLEAN_START: 1 = remove existing project outputs before starting (WARNING: deletes files), 0 = keep.
STEP1_CLEAN_START=0

# CUDA and other runtime flags.
# CUDA: 1 = enable CUDA/GPU for training, 0 = CPU only.
STEP1_CUDA=0
# SAVE_PREDICTIONS: 1 = save predictions CSV from training runs, 0 = do not save.
STEP1_SAVE_PREDICTIONS=0
# MODELS_FILE: optional JSON file listing model variants to test.
STEP1_MODELS_FILE="ModelsToTest.json"

# ========================================================================
# STEP 2 CONFIGURATION - Evaluation and Metrics Aggregation.
# ========================================================================

# Which subset of experiments to evaluate. Options: "tuning" | "runs" | "all".
STEP2_EVAL_SUBSET="tuning"

# Which split to evaluate on (test or val).
STEP2_EVAL_SPLIT="test"

# Output filename for aggregated evaluation results.
STEP2_EVAL_OUTPUT="EvaluationResults.csv"

# Fail-fast: 1 = stop on first failure during evaluation, 0 = continue.
STEP2_EVAL_FAIL_FAST=0

# Directory where evaluation figures will be saved.
STEP2_EVAL_FIGURES_DIR="EvaluationFigures"

# Additional evaluation visualization and flags (mirrored from .bat for parity).
STEP2_EVAL_HEAVY=0
STEP2_EVAL_EXPORT_FAILURES=0
STEP2_EVAL_ECE=0
STEP2_MULTITRIAL_REEVAL_ONLY=0

# ========================================================================
# STEP 3 CONFIGURATION - Result Visualization.
# ========================================================================

# Optional CSV input override for visualization (if empty uses project Step2 default).
STEP3_VIZ_CSV=""

# Optional output path for visualization bubble plot.
STEP3_VIZ_OUTPUT=""

# Figure size (width x height in inches, e.g. 14x10).
STEP3_VIZ_FIGSIZE="14x10"

# DPI for output image (controls resolution).
STEP3_VIZ_DPI=720

# ========================================================================
# STEP 4 CONFIGURATION - Multi-Trial Evaluation.
# ========================================================================

# Path to prepared dataset for multi-trial (defaults to OUTPUT_DIR).
STEP4_DATASET="$OUTPUT_DIR"

# Optional override of evaluation CSV used as input for multi-trial.
STEP4_EVALCSV=""

# Number of independent trials to run.
STEP4_NUM_TRIALS=3

# Train split ratio for each trial (e.g., 0.8 means 80% train).
STEP4_TRAIN_SPLIT=0.8

# Number of epochs for each trial's training.
STEP4_EPOCHS=4

# Batch size for trial training.
STEP4_BATCH_SIZE=16

# Output directory for multi-trial results (defaults to ACTUAL_PROJECT_DIR if empty).
STEP4_OUTPUT=""

# ========================================================================
# STEP 5 CONFIGURATION - Explainability (Gradient-Based Saliency).
# ========================================================================

# Choose a run name under the project to explain (overrides EXPL_WEIGHTS if set). Leave empty to auto-discover runs.
STEP5_EXPL_RUN=""

# Alternatively, point to a specific weights file to explain (absolute or relative path).
STEP5_EXPL_WEIGHTS=""

# Device to run explainability on: cpu | cuda.
STEP5_EXPL_DEVICE="cpu"

# Maximum number of images to process for explainability outputs.
STEP5_EXPL_MAX_IMAGES=5

# Image size for explainability (maps to --imgSize).
STEP5_EXPL_IMG_SIZE=640

# Balance classes when selecting images for explanation? 1 = yes, 0 = no.
STEP5_EXPL_BALANCED=1

# Optional output directory for explainability results (defaults under project Step5 folder).
STEP5_EXPL_OUTPUT=""

# Optional input directory containing class subdirectories for explainability. Leave empty to use run dataset.
STEP5_EXPL_INPUT_DIR=""

# CAM variant to use for explainability. Use "all" to run all supported CAM variants in sequence.
STEP5_EXPL_CAM_TYPE="gradcam"

# Figure parameters: size (WxH inches), DPI (resolution), and font size for text overlays.
STEP5_EXPL_FIGSIZE="14x12"
STEP5_EXPL_DPI=720
STEP5_EXPL_FONTSIZE=16

# Additional explainability options mapped to Args.py (alpha blending, number top features, contrast flag).
STEP5_EXPL_ALPHA=0.45
STEP5_EXPL_TOPN=20
STEP5_EXPL_CONTRAST=0

# ========================================================================
# STEP 6 CONFIGURATION - Robustness (perturbation testing).
# ========================================================================

# Description: Runs the model across a set of perturbations and multiple levels.
# Path to prepared dataset for robustness testing (default: OUTPUT_DIR).
STEP6_DATASET="$OUTPUT_DIR"

# Optional: specific model/run to evaluate for robustness (path or project-run name). Leave empty to auto-discover runs under Step4-MultiTrial.
STEP6_MODEL=""

# Comma-separated perturbations to apply (supported by Step_6_Robustness.py).
STEP6_PERTURBATIONS="all"

# Comma-separated levels for the perturbations above (scale/strength values or discrete levels).
STEP6_LEVELS="all"

# Batch size used during robustness evaluation.
STEP6_BATCH=32

# Maximum number of samples to evaluate (useful to limit runtime for large datasets).
STEP6_MAXSAMPLES=500

# DPI for any generated figures (higher -> larger image resolution).
STEP6_DPI=720

# ========================================================================
# STEP 7 CONFIGURATION - Compression and latency benchmarking.
# ========================================================================

# Optional: specific model to compress/evaluate (path or run). Leave empty to auto-discover runs under Step4-MultiTrial.
STEP7_MODEL=""

# Compression method to test (e.g. quantize, prune). Use 'all' to run all supported methods.
STEP7_METHOD="all"

# Comma-separated compression levels or ratios to test.
STEP7_LEVELS="all"

# Number of runs/repeats for latency benchmarking (higher -> more stable timing).
STEP7_RUNS=25

# DPI for any figures produced by compression/latency analyses.
STEP7_DPI=720

# ========================================================================
# STEP 8 CONFIGURATION - Active Learning (simulation).
# ========================================================================

# Path to unlabeled pool used for active learning. Leave empty to disable unlabeled pool override.
STEP8_UNLABELED=""

# Model to use for scoring/selecting candidates during active learning.
STEP8_MODEL=""

# Number of active learning iterations to simulate.
STEP8_ITERATIONS=3

# Batch size of labeled samples to add per iteration.
STEP8_BATCH=10

# Number of samples to select each active-learning selection step.
STEP8_SELECTBATCH=8

# Number of classes in the dataset (used for certain selection heuristics).
STEP8_NUMCLASSES=3

# DPI for visual outputs produced by active learning scripts.
STEP8_DPI=720

# Candidate multiplier controls how many candidate samples are scored per selection (larger -> more diversity).
STEP8_CANDIDATE_MULTIPLIER=5

# Enable diversity sampling heuristics (0 = disabled, 1 = enabled).
STEP8_DIVERSITY_SAMPLING=0

# Number of clusters to use for diversity-based selection (if clustering enabled).
STEP8_CLUSTER_COUNT=10

# Auto ingest labeled results after selection? 1 = yes, 0 = no.
STEP8_AUTO_INGEST=0

# Path to a signal file used to trigger ingestion (used with auto-ingest flows).
STEP8_INGEST_SIGNAL_PATH="$(pwd)/ingest.signal"

# Folder where ingested labeled samples are saved (used by ingestion workflows).
STEP8_INGEST_LABELED_FOLDER="$(pwd)/IngestedLabels"

# Timeout (seconds) to wait for ingestion signals or processes.
STEP8_INGEST_TIMEOUT=86400

# Continue on partial ingestion? 1 = yes (proceed even if some items failed ingestion), 0 = no.
STEP8_CONTINUE_ON_PARTIAL=0

# Thresholds and weights for simulated benefit calculations (used by some AL strategies).
STEP8_BENEFIT_THRESHOLD=0.4
STEP8_BENEFIT_WEIGHT_CLUSTER=0.4

# ========================================================================
# STEP 9 CONFIGURATION - Domain Adaptation.
# ========================================================================

# Source model path (optional) used as a starting point for domain adaptation.
STEP9_SOURCE_MODEL=""

# Source dataset path (optional) if adaptation involves reusing source data.
STEP9_SOURCE_DATA=""

# Target dataset path for adaptation (required for adaptation runs).
STEP9_TARGET_DATA=""

# Number of epochs to run when fine-tuning for domain adaptation.
STEP9_EPOCHS=5

# Batch size for adaptation training.
STEP9_BATCH=8

# Image size for adaptation training/validation.
STEP9_IMGSZ=224

# DPI for any adaptation plots.
STEP9_DPI=720

# ========================================================================
# STEP 10 CONFIGURATION - Fairness and subgroup analysis.
# ========================================================================

# Predictions CSV to use for fairness analysis. Leave empty to auto-discover prediction CSVs under the project runs.
STEP10_PREDICTIONS=""

# DPI for fairness analysis plots.
STEP10_DPI=720

# ========================================================================
# STEP 11 CONFIGURATION - Drift Detection.
# ========================================================================

# Path to predictions CSV used as the current dataset for drift detection. Leave empty to auto-discover prediction CSVs under the project runs.
STEP11_PREDICTIONS=""

# Optional baseline predictions CSV. Leave empty to synthesize baseline from current.
STEP11_BASELINE=""

# Drift metric: psi | jsd | kl.
STEP11_METRIC="psi"

# Action threshold (watch will be derived as half unless defaults used by metric).
STEP11_THRESHOLD=0.1

# Maximum number of samples to use when computing drift metrics (limits runtime/memory).
STEP11_MAXSAMPLES=1000

# DPI for any figures produced by the drift detection step.
STEP11_DPI=720

# ========================================================================
# STEP 12 CONFIGURATION - Model Calibration.
# ========================================================================

# Predictions CSV to use for calibration. Leave empty to auto-discover prediction CSVs under the project runs.
STEP12_PREDICTIONS=""

# Method: "temperature", "platt", "isotonic", "histogram", "beta", "none", or "" for all.
STEP12_METHOD="temperature"

# Fraction to hold out for validation when fitting calibrators (0.0-1.0).
STEP12_VALFRACTION=0.2

# Maximum number of prediction samples to use when fitting calibrators.
STEP12_MAXSAMPLES=20000

# DPI for any calibration figures.
STEP12_DPI=720

# ========================================================================
# STEP 13 CONFIGURATION - Federated Learning and Privacy.
# ========================================================================

# Path to a directory containing per-client dataset folders (each client folder holds class subfolders).
# Required for real federated evaluation; leave empty to run the reporting scaffold only.
STEP13_CLIENTS_DIR=""

# Number of federated aggregation rounds to simulate/report.
STEP13_ROUNDS=5

# Number of local epochs per client per round (informational).
STEP13_LOCAL_EPOCHS=1

# Optional base model weights used as the seed for federated updates (empty = discover the best model from Step 2 outputs).
STEP13_MODEL=""

# Enable differential privacy accounting? 1 = yes (adds --dp with the epsilon/delta below), 0 = no.
STEP13_DP=0

# Per-round epsilon to report when differential privacy accounting is enabled.
STEP13_EPSILON=1.0

# Delta parameter for differential privacy accounting (reported when accounting is enabled).
STEP13_DELTA=1e-5

# Maximum number of samples to evaluate per client (bounds runtime on large client datasets).
STEP13_MAX_SAMPLES=500

# Optional output folder override (empty = <project>/Step13/<run>).
STEP13_OUTPUT=""

# ========================================================================
# STEP 14 CONFIGURATION - Continual Learning.
# ========================================================================

# Path to base model weights to continually update (empty = simulation mode).
STEP14_MODEL=""

# Optional path to a folder of sequential batch subfolders representing the data stream (empty = simulated stream).
STEP14_STREAM_DIR=""

# Continual learning strategy to apply: fineTune | replay | ewc.
STEP14_STRATEGY="replay"

# Maximum number of examples retained in the replay buffer (strategy: replay).
STEP14_REPLAY_SIZE=200

# Maximum number of incremental updates (batches) to process from the stream.
STEP14_UPDATES=10

# When simulating, the number of sequential batches generated for the synthetic stream.
STEP14_STREAM_BATCHES=10

# When simulating, the number of samples per synthetic stream batch.
STEP14_BATCH_SIZE=32

# Run a simulation of continual learning instead of actual model updates? 1 = yes (adds --simulate), 0 = no.
STEP14_SIMULATE=1

# Optional output folder override (empty = <project>/Step14/<run>).
STEP14_OUTPUT=""

# ========================================================================
# EXECUTION.
# ========================================================================

# Generate timestamp and determine actual project directory.
if [[ $TIMESTAMP_POSTFIX -eq 1 ]]; then
    # Generate timestamp in YYYYMMDD_HHMMSS format.
    timestamp=$(date +"%Y%m%d_%H%M%S")
    # Append timestamp to project directory.
    ACTUAL_PROJECT_DIR="${PROJECT_DIR}_${timestamp}"
    echo "Timestamp mode enabled. Generated timestamp: $timestamp"
else
    ACTUAL_PROJECT_DIR="$PROJECT_DIR"
fi

echo "Using project directory: $ACTUAL_PROJECT_DIR"
echo

# Pre-flight summary (mirror of the batch file text).
echo
echo "--------------------- Pre-flight summary."
echo "Dataset path:    $DATASET_PATH"
echo "Dataset config:  $DATASET_CONFIG"
echo "Output dir:      $OUTPUT_DIR"
echo "Project dir:     $PROJECT_DIR"
echo "Steps enabled:    RUN1=$RUN_STEP_1 RUN2=$RUN_STEP_2 RUN3=$RUN_STEP_3 RUN4=$RUN_STEP_4 RUN5=$RUN_STEP_5 RUN6=$RUN_STEP_6 RUN7=$RUN_STEP_7 RUN8=$RUN_STEP_8 RUN9=$RUN_STEP_9 RUN10=$RUN_STEP_10 RUN11=$RUN_STEP_11 RUN12=$RUN_STEP_12 RUN13=$RUN_STEP_13 RUN14=$RUN_STEP_14"
echo "List models:     $LIST_MODELS"
echo "----------------------------------------------------------------------"

# Check whether dataset path exists and warn the user (interactive prompt mirrors .bat).
if [[ ! -d "$DATASET_PATH" ]]; then
    echo
    echo "WARNING: The configured DATASET_PATH does NOT exist:"
    echo "  $DATASET_PATH"
    echo "Please set the correct DATASET_PATH in this file before running Step 1."
    abortOrContinuePrompt
else
    echo "DATASET_PATH found: $DATASET_PATH"
fi

# Notify about OUTPUT_DIR and STEP1_CLEAN_START implications.
if [[ -d "$OUTPUT_DIR" ]]; then
    if [[ "$STEP1_CLEAN_START" -eq 1 ]] 2>/dev/null; then
        echo
        echo "NOTE: STEP1_CLEAN_START=1 - existing Output directory will be removed when Step 1 runs: $OUTPUT_DIR"
    else
        echo
        echo "NOTE: OUTPUT_DIR already exists and may be reused/overwritten: $OUTPUT_DIR"
        echo "If you want a fresh start, set STEP1_CLEAN_START=1 at the top of this file."
    fi
else
    echo "OUTPUT_DIR does not exist yet and will be created when needed: $OUTPUT_DIR"
fi

# Quick check for core Python packages (detailed environment check).
echo
echo "Environmental check: Python and core libraries."
$PYTHON_CMD - <<'PY'
import platform
print("Python", platform.python_version())
try:
    import torch
    print("PyTorch", getattr(torch, "__version__", None))
    print("CUDA available", torch.cuda.is_available())
except Exception as e:
    print("PyTorch import failed:", e)
try:
    import ultralytics
    print("Ultralytics present")
except Exception as e:
    print("Ultralytics import failed:", e)
try:
    import pandas
    print("Pandas present")
except Exception as e:
    print("Pandas import failed:", e)
PY

# Build flag strings.
maybeHeavy=""
[[ $STEP2_EVAL_HEAVY -eq 1 ]] && maybeHeavy="$maybeHeavy --heavy"
[[ $STEP2_EVAL_EXPORT_FAILURES -eq 1 ]] && maybeHeavy="$maybeHeavy --exportFailures"
[[ $STEP2_EVAL_ECE -eq 1 ]] && maybeHeavy="$maybeHeavy --ece"
maybeReevalOnly=""
[[ $STEP2_MULTITRIAL_REEVAL_ONLY -eq 1 ]] && maybeReevalOnly="--reevalOnly"

# If DRY_RUN set, do not execute the following commands; exit after printing summaries.
if [[ "$DRY_RUN" -eq 1 ]] 2>/dev/null; then
    echo "DRY_RUN=1 set - exiting after printing command summaries."
    exit 0
fi

if [[ $RUN_STEP_0 -eq 1 ]]; then
    echo
    echo "========================================================================"
    echo "Step 0: Generate dataset config (DatasetConfig.json)."
    echo "========================================================================"
    echo "Dataset path:    $DATASET_PATH"
    echo "Output config:   ${STEP0_OUTPUT:-$DATASET_PATH/DatasetConfig.json}"
    echo
    if [[ "$DRY_RUN" -eq 0 ]] 2>/dev/null; then
        CMD=("$PYTHON_CMD" Step_0_GenerateConfig.py --dataset "$DATASET_PATH")
        if [[ -n "$STEP0_OUTPUT" ]]; then
            CMD+=(--output "$STEP0_OUTPUT")
        fi
        if [[ -n "$STEP0_SPLITS" ]]; then
            CMD+=(--splits "$STEP0_SPLITS")
        fi
        if [[ -n "$STEP0_MIN_SAMPLES" ]]; then
            CMD+=(--minSamples "$STEP0_MIN_SAMPLES")
        fi
        if [[ -n "$STEP0_DESCRIPTION" ]]; then
            CMD+=(--description "$STEP0_DESCRIPTION")
        fi
        if [[ -n "$STEP0_PRE_SPLIT_NAMES" ]]; then
            CMD+=(--preSplitNames "$STEP0_PRE_SPLIT_NAMES")
        fi
        if [[ -n "$STEP0_DPI" ]]; then
            CMD+=(--dpi "$STEP0_DPI")
        fi
        echo "Running: ${CMD[*]}"
        "${CMD[@]}"
    fi
fi

if [[ $RUN_STEP_1 -eq 1 ]]; then
    echo
    echo "======================================================================="
    echo "Step 1: Training and Hyperparameter Tuning."
    echo "======================================================================="
    echo "NOTE: Step 1 will prepare the YOLO-format dataset in the Output dir and may overwrite files there."
    echo "Dataset:        $DATASET_PATH"
    echo "Model:          $STEP1_MODEL"
    echo "Epochs:         $STEP1_EPOCHS"
    echo "Output:         $OUTPUT_DIR"
    echo "Tuning Enabled: $STEP1_ENABLE_TUNING"
    echo ""

    STEP1_ARGS=(
        "--dataset" "$DATASET_PATH"
        "--outputDatasetDir" "$OUTPUT_DIR"
        "--model" "$STEP1_MODEL"
        "--epochs" "$STEP1_EPOCHS"
        "--imgsz" "$STEP1_IMG_SIZE"
        "--batch" "$STEP1_BATCH_SIZE"
        "--project" "$ACTUAL_PROJECT_DIR"
        "--name" "$STEP1_EXPERIMENT_NAME"
        "--valSplit" "$STEP1_VAL_SPLIT"
        "--testSplit" "$STEP1_TEST_SPLIT"
    )

    if [[ "$DATASET_CONFIG" != "" ]]; then
        STEP1_ARGS+=("--datasetConfig" "$DATASET_CONFIG")
    fi

    if [[ $STEP1_BALANCE_DATASET -eq 1 ]] 2>/dev/null; then
        STEP1_ARGS+=("--balanceDataset")
        STEP1_ARGS+=("--balanceMethod" "$STEP1_BALANCE_METHOD")
        if [[ -n "$STEP1_MIN_SAMPLES_PER_CLASS" ]]; then
            STEP1_ARGS+=("--minSamplesPerClass" "$STEP1_MIN_SAMPLES_PER_CLASS")
        fi
        if [[ -n "$STEP1_BALANCE_TARGET" ]]; then
            STEP1_ARGS+=("--balanceTarget" "$STEP1_BALANCE_TARGET")
        fi
    fi

    if [[ $STEP1_ENABLE_TUNING -eq 1 ]]; then
        STEP1_ARGS+=("--tune")
        STEP1_ARGS+=("--tuneEpochs" "$STEP1_TUNE_EPOCHS")
        STEP1_ARGS+=("--hparamsFile" "$STEP1_HYPERPARAMS_FILE")
        # If INCLUDE_INACTIVE or env var set, pass the include flag to the training script.
        if [[ "${STEP1_INCLUDE_INACTIVE:-0}" = "1" ]] || [[ "${STEP1_INCLUDE_INACTIVE}" = "1" ]]; then
            STEP1_ARGS+=("--includeInactive")
        fi
    fi

    if [[ "$STEP1_MAX_EXPERIMENTS" != "" ]]; then
        STEP1_ARGS+=("--maxExperiments" "$STEP1_MAX_EXPERIMENTS")
    fi

    if [[ $STEP1_RESUME_TUNING -eq 1 ]]; then
        STEP1_ARGS+=("--resume")
    fi

    if [[ $STEP1_CLEAN_START -eq 1 ]]; then
        STEP1_ARGS+=("--clean")
    fi

    if [[ $STEP1_CUDA -eq 1 ]] 2>/dev/null; then
        STEP1_ARGS+=("--cuda")
    fi

    if [[ $STEP1_SAVE_PREDICTIONS -eq 1 ]] 2>/dev/null; then
        STEP1_ARGS+=("--savePredictions")
    fi

    if [[ -n "$STEP1_MODELS_FILE" ]]; then
        STEP1_ARGS+=("--modelsFile" "$STEP1_MODELS_FILE")
    fi

    $PYTHON_CMD Step_1_Train.py "${STEP1_ARGS[@]}"

    if [[ $? -ne 0 ]]; then
        echo "ERROR: Step 1 failed!"
        pauseIfInteractive
        exit 1
    fi
fi

if [[ $RUN_STEP_2 -eq 1 ]]; then
    echo
    echo "[STEP 2] Evaluating experiments..."
    # Use ACTUAL_PROJECT_DIR (may contain timestamp) to evaluate the actual outputs produced by Step 1
    CMD=("$PYTHON_CMD" Step_2_Evaluate.py --project "$ACTUAL_PROJECT_DIR" --subset "$STEP2_EVAL_SUBSET" --split "$STEP2_EVAL_SPLIT" --outputFileName "$STEP2_EVAL_OUTPUT" --figuresDir "$STEP2_EVAL_FIGURES_DIR")
    if [[ $STEP2_EVAL_FAIL_FAST -eq 1 ]] 2>/dev/null; then
        CMD+=(--failFast)
    fi
    # heavy/exportFailures/ece flags appended via maybeHeavy earlier
    if [[ -n "$maybeHeavy" ]]; then
        # Expand maybeHeavy into the command array
        for flag in $maybeHeavy; do
            CMD+=("$flag")
        done
    fi
    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
fi

if [[ $RUN_STEP_3 -eq 1 ]]; then
    echo
    echo "[STEP 3] Visualizing results..."
    CSV_PATH="${STEP3_VIZ_CSV:-$ACTUAL_PROJECT_DIR/Step2-Evaluation/EvaluationResults.csv}"
    CMD=("$PYTHON_CMD" "Step_3_Visualize.py" "--csv" "$CSV_PATH" "--figsize" "$STEP3_VIZ_FIGSIZE" "--dpi" "$STEP3_VIZ_DPI")
    if [[ -n "$STEP3_VIZ_OUTPUT" ]]; then
        CMD+=(--output "$STEP3_VIZ_OUTPUT")
    fi
    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
fi

if [[ $RUN_STEP_4 -eq 1 ]]; then
    echo
    echo "========================================================================"
    echo "Step 4: Multi-Trial Robust Validation."
    echo "========================================================================"
    echo "NOTE: Step 4 may be time-consuming; consider lowering TRIAL_EPOCHS and NUM_TRIALS for quick tests."
    EVAL_CSV_ARG="${STEP4_EVALCSV:-$ACTUAL_PROJECT_DIR/Step2-Evaluation/EvaluationResults.csv}"
    echo "Dataset:      $STEP4_DATASET"
    echo "Trials:       $STEP4_NUM_TRIALS"
    echo "Train Split:  $STEP4_TRAIN_SPLIT"
    echo "Epochs:       $STEP4_EPOCHS"
    echo "Batch Size:   $STEP4_BATCH_SIZE"
    echo

    CMD=("$PYTHON_CMD" "Step_4_MultiTrial.py" "--evalCsv" "$EVAL_CSV_ARG" "--dataset" "$STEP4_DATASET" "--numTrials" "$STEP4_NUM_TRIALS" "--epochs" "$STEP4_EPOCHS")
    # Pass the output override only when one is configured; otherwise the step resolves it next to the evaluation CSV.
    if [[ -n "$STEP4_OUTPUT" ]]; then
        CMD+=("--output" "$STEP4_OUTPUT")
    fi
    CMD+=("--trainSplit" "$STEP4_TRAIN_SPLIT")
    if [[ -n "$STEP4_BATCH_SIZE" ]]; then
        CMD+=("--batchSize" "$STEP4_BATCH_SIZE")
    fi
    if [[ -n "$maybeReevalOnly" ]]; then
        for flag in $maybeReevalOnly; do
            CMD+=("$flag")
        done
    fi
    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
fi

# ========================================================================
# STEP 5: Explainability execution.
# ========================================================================

if [[ "$RUN_STEP_5" -eq 1 ]]; then
    echo
    echo "======================================================================="
    echo "Step 5: Explainability (Grad-CAM variants)."
    echo "======================================================================="
    echo "NOTE: Explainability reads a run or weights file and generates overlays in the Experiments folder."
    echo "Project:     $ACTUAL_PROJECT_DIR"
    echo "Device:      $STEP5_EXPL_DEVICE"
    echo "Max Images:  $STEP5_EXPL_MAX_IMAGES"
    echo "CAM Type:    $STEP5_EXPL_CAM_TYPE"
    echo "Balanced:    $STEP5_EXPL_BALANCED"
    if [[ -n "$STEP5_EXPL_WEIGHTS" ]]; then
        echo "Weights:     $STEP5_EXPL_WEIGHTS"
    else
        echo "Run:         $STEP5_EXPL_RUN"
    fi
    echo "Output dir:  $STEP5_EXPL_OUTPUT"
    echo

    # Single invocation: pass the cam type to the explainability script (script handles 'all' internally)
    if [[ -n "$STEP5_EXPL_WEIGHTS" ]]; then
        CMD=("$PYTHON_CMD" Step_5_Explainability.py --project "$ACTUAL_PROJECT_DIR" --weights "$STEP5_EXPL_WEIGHTS" --device "$STEP5_EXPL_DEVICE" --maxImages "$STEP5_EXPL_MAX_IMAGES" --camType "$STEP5_EXPL_CAM_TYPE" --figsize "$STEP5_EXPL_FIGSIZE" --dpi "$STEP5_EXPL_DPI" --fontSize "$STEP5_EXPL_FONTSIZE")
        if [[ -n "$STEP5_EXPL_INPUT_DIR" ]]; then
            CMD+=(--inputDir "$STEP5_EXPL_INPUT_DIR")
        fi
    else
        if [[ -n "$STEP5_EXPL_RUN" ]]; then
            # Check for tuning.
            if [[ "$STEP1_ENABLE_TUNING" -eq 1 ]]; then
                CMD=("$PYTHON_CMD" Step_5_Explainability.py --project "$ACTUAL_PROJECT_DIR" --model "$ACTUAL_PROJECT_DIR/Step1-Training/Tuning/$STEP5_EXPL_RUN" --device "$STEP5_EXPL_DEVICE" --maxImages "$STEP5_EXPL_MAX_IMAGES" --camType "$STEP5_EXPL_CAM_TYPE" --figsize "$STEP5_EXPL_FIGSIZE" --dpi "$STEP5_EXPL_DPI" --fontSize "$STEP5_EXPL_FONTSIZE")
            else
                CMD=("$PYTHON_CMD" Step_5_Explainability.py --project "$ACTUAL_PROJECT_DIR" --model "$ACTUAL_PROJECT_DIR/Step1-Training/$STEP5_EXPL_RUN" --device "$STEP5_EXPL_DEVICE" --maxImages "$STEP5_EXPL_MAX_IMAGES" --camType "$STEP5_EXPL_CAM_TYPE" --figsize "$STEP5_EXPL_FIGSIZE" --dpi "$STEP5_EXPL_DPI" --fontSize "$STEP5_EXPL_FONTSIZE")
            fi
            if [[ -n "$STEP5_EXPL_INPUT_DIR" ]]; then
                CMD+=(--inputDir "$STEP5_EXPL_INPUT_DIR")
            else
                CMD+=(--split test)
            fi
        else
            CMD=("$PYTHON_CMD" Step_5_Explainability.py --project "$ACTUAL_PROJECT_DIR" --device "$STEP5_EXPL_DEVICE" --maxImages "$STEP5_EXPL_MAX_IMAGES" --camType "$STEP5_EXPL_CAM_TYPE" --figsize "$STEP5_EXPL_FIGSIZE" --dpi "$STEP5_EXPL_DPI" --fontSize "$STEP5_EXPL_FONTSIZE")
            if [[ -n "$STEP5_EXPL_INPUT_DIR" ]]; then
                CMD+=(--inputDir "$STEP5_EXPL_INPUT_DIR")
            else
                CMD+=(--split test)
            fi
        fi
    fi
    if [[ -n "$STEP5_EXPL_OUTPUT" ]]; then
        CMD+=("--outputDir" "$STEP5_EXPL_OUTPUT")
    fi
    if [[ $STEP5_EXPL_BALANCED -eq 1 ]] 2>/dev/null; then
        CMD+=("--balanced")
    fi
    # Additional explainability args
    CMD+=("--imgSize" "$STEP5_EXPL_IMG_SIZE")
    CMD+=("--alpha" "$STEP5_EXPL_ALPHA")
    CMD+=("--topN" "$STEP5_EXPL_TOPN")
    if [[ $STEP5_EXPL_CONTRAST -eq 1 ]] 2>/dev/null; then
        CMD+=(--contrast)
    fi

    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Step 5 failed!" >&2
        if [[ "$PAUSE_ON_ERROR" -eq 1 ]] 2>/dev/null; then
            pauseIfInteractive
        fi
        exit 1
    fi
fi

# ========================================================================
# STEP 6: Robustness execution.
# ========================================================================
if [[ "$RUN_STEP_6" -eq 1 ]]; then
    echo
    echo "[STEP 6] Robustness testing..."
    CMD=("$PYTHON_CMD" "Step_6_Robustness.py" "--dataset" "$STEP6_DATASET" "--project" "$ACTUAL_PROJECT_DIR" "--perturbations" "$STEP6_PERTURBATIONS" "--levels" "$STEP6_LEVELS")
    if [[ -n "$STEP6_MODEL" ]]; then
        CMD+=("--model" "$STEP6_MODEL")
    fi
    if [[ -n "$STEP6_BATCH" ]]; then
        CMD+=("--batch" "$STEP6_BATCH")
    fi
    if [[ -n "$STEP6_MAXSAMPLES" ]]; then
        CMD+=("--maxSamples" "$STEP6_MAXSAMPLES")
    fi
    CMD+=("--dpi" "$STEP6_DPI")

    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Step 6 failed." >&2
        if [[ "$PAUSE_ON_ERROR" -eq 1 ]] 2>/dev/null; then
            pauseIfInteractive
        fi
        exit 1
    fi
fi

# ========================================================================
# STEP 7: Compression & latency benchmarking execution.
# ========================================================================
if [[ "$RUN_STEP_7" -eq 1 ]]; then
    echo
    echo "[STEP 7] Compression & latency benchmarking..."
    CMD=("$PYTHON_CMD" "Step_7_Compression.py" "--project" "$ACTUAL_PROJECT_DIR" "--method" "$STEP7_METHOD" "--levels" "$STEP7_LEVELS")
    if [[ -n "$STEP7_MODEL" ]]; then
        CMD+=("--model" "$STEP7_MODEL")
    fi
    if [[ -n "$STEP7_RUNS" ]]; then
        CMD+=("--runs" "$STEP7_RUNS")
    fi
    CMD+=("--dpi" "$STEP7_DPI")

    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Step 7 failed." >&2
        if [[ "$PAUSE_ON_ERROR" -eq 1 ]] 2>/dev/null; then
            pauseIfInteractive
        fi
        exit 1
    fi
fi

# ========================================================================
# STEP 8: Active Learning execution.
# ========================================================================
if [[ "$RUN_STEP_8" -eq 1 ]]; then
    # Args.py requires --unlabeled for Step 8. Ensure STEP8_UNLABELED is set.
    if [[ -z "$STEP8_UNLABELED" ]]; then
        echo
        echo "ERROR: Step 8 (Active Learning) requires STEP8_UNLABELED to be set in this launcher."
        echo "Please set STEP8_UNLABELED to the path of the unlabeled images folder (matches --unlabeled in Args.py)."
        echo "Example: STEP8_UNLABELED=\"/data/unlabeled\""
        exit 1
    fi

    echo
    echo "[STEP 8] Active Learning..."
    CMD=("$PYTHON_CMD" "Step_8_ActiveLearning.py" "--project" "$ACTUAL_PROJECT_DIR")
    if [[ -n "$STEP8_UNLABELED" ]]; then
        CMD+=("--unlabeled" "$STEP8_UNLABELED")
    fi
    if [[ -n "$STEP8_MODEL" ]]; then
        CMD+=("--model" "$STEP8_MODEL")
    fi
    if [[ -n "$STEP8_ITERATIONS" ]]; then
        CMD+=("--iterations" "$STEP8_ITERATIONS")
    fi
    if [[ -n "$STEP8_BATCH" ]]; then
        CMD+=("--batch" "$STEP8_BATCH")
    fi
    if [[ -n "$STEP8_SELECTBATCH" ]]; then
        CMD+=("--selectBatchSize" "$STEP8_SELECTBATCH")
    fi
    if [[ -n "$STEP8_NUMCLASSES" ]]; then
        CMD+=("--numClasses" "$STEP8_NUMCLASSES")
    fi
    if [[ -n "$STEP8_CANDIDATE_MULTIPLIER" ]]; then
        CMD+=("--candidateMultiplier" "$STEP8_CANDIDATE_MULTIPLIER")
    fi
    if [[ "$STEP8_DIVERSITY_SAMPLING" -eq 1 ]] 2>/dev/null; then
        CMD+=("--diversitySampling")
        if [[ -n "$STEP8_CLUSTER_COUNT" ]]; then
            CMD+=("--clusterCount" "$STEP8_CLUSTER_COUNT")
        fi
    fi
    if [[ "$STEP8_AUTO_INGEST" -eq 1 ]] 2>/dev/null; then
        CMD+=("--autoIngest")
        if [[ "$STEP8_CONTINUE_ON_PARTIAL" -eq 1 ]] 2>/dev/null; then
            CMD+=("--continueOnPartial")
        fi
    fi
    if [[ -n "$STEP8_INGEST_SIGNAL_PATH" ]]; then
        CMD+=("--ingestSignalPath" "$STEP8_INGEST_SIGNAL_PATH")
    fi
    if [[ -n "$STEP8_INGEST_LABELED_FOLDER" ]]; then
        CMD+=("--ingestLabeledFolder" "$STEP8_INGEST_LABELED_FOLDER")
    fi
    if [[ -n "$STEP8_INGEST_TIMEOUT" ]]; then
        CMD+=("--ingestTimeout" "$STEP8_INGEST_TIMEOUT")
    fi
    if [[ -n "$STEP8_BENEFIT_THRESHOLD" ]]; then
        CMD+=("--benefitThreshold" "$STEP8_BENEFIT_THRESHOLD")
    fi
    if [[ -n "$STEP8_BENEFIT_WEIGHT_CLUSTER" ]]; then
        CMD+=("--benefitWeightCluster" "$STEP8_BENEFIT_WEIGHT_CLUSTER")
    fi
    CMD+=("--dpi" "$STEP8_DPI")

    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Step 8 failed." >&2
        if [[ "$PAUSE_ON_ERROR" -eq 1 ]] 2>/dev/null; then
            pauseIfInteractive
        fi
        exit 1
    fi
fi

# ========================================================================
# STEP 9: Domain Adaptation execution.
# ========================================================================
if [[ "$RUN_STEP_9" -eq 1 ]]; then
    # Args.py requires --targetData and --sourceData for Step 9. Ensure they are set.
    if [[ -z "$STEP9_TARGET_DATA" ]] || [[ -z "$STEP9_SOURCE_DATA" ]]; then
        echo
        echo "ERROR: Step 9 (Domain Adaptation) requires STEP9_SOURCE_DATA and STEP9_TARGET_DATA to be set in this launcher."
        echo "Please set STEP9_SOURCE_DATA and STEP9_TARGET_DATA to the respective dataset paths."
        echo "Example: STEP9_SOURCE_DATA=\"/data/source\" STEP9_TARGET_DATA=\"/data/target\""
        exit 1
    fi

    echo
    echo "[STEP 9] Domain Adaptation..."
    CMD=("$PYTHON_CMD" "Step_9_DomainAdaptation.py" "--project" "$ACTUAL_PROJECT_DIR" "--epochs" "$STEP9_EPOCHS" "--batch" "$STEP9_BATCH" "--imgsz" "$STEP9_IMGSZ")
    if [[ -n "$STEP9_SOURCE_MODEL" ]]; then
        CMD+=("--sourceModel" "$STEP9_SOURCE_MODEL")
    fi
    if [[ -n "$STEP9_SOURCE_DATA" ]]; then
        CMD+=("--sourceData" "$STEP9_SOURCE_DATA")
    fi
    if [[ -n "$STEP9_TARGET_DATA" ]]; then
        CMD+=("--targetData" "$STEP9_TARGET_DATA")
    fi
    CMD+=("--dpi" "$STEP9_DPI")

    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Step 9 failed." >&2
        if [[ "$PAUSE_ON_ERROR" -eq 1 ]] 2>/dev/null; then
            pauseIfInteractive
        fi
        exit 1
    fi
fi

# ========================================================================
# STEP 10: Fairness execution.
# ========================================================================
if [[ "$RUN_STEP_10" -eq 1 ]]; then
    echo
    echo "[STEP 10] Fairness and subgroup analysis..."
    CMD=("$PYTHON_CMD" "Step_10_FairnessX.py" "--project" "$ACTUAL_PROJECT_DIR")
    # Pass the predictions CSV only when one is configured; otherwise the step discovers prediction CSVs itself.
    if [[ -n "$STEP10_PREDICTIONS" ]]; then
        CMD+=("--predictions" "$STEP10_PREDICTIONS")
    fi
    CMD+=("--dpi" "$STEP10_DPI")

    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Step 10 failed." >&2
        if [[ "$PAUSE_ON_ERROR" -eq 1 ]] 2>/dev/null; then
            pauseIfInteractive
        fi
        exit 1
    fi
fi

# ========================================================================
# STEP 11: Drift Detection execution.
# ========================================================================
if [[ "$RUN_STEP_11" -eq 1 ]]; then
    echo
    echo "[STEP 11] Drift Detection..."
    CMD=("$PYTHON_CMD" "Step_11_DriftDetection.py" "--project" "$ACTUAL_PROJECT_DIR" "--maxSamples" "$STEP11_MAXSAMPLES" "--dpi" "$STEP11_DPI")
    if [[ -n "$STEP11_METRIC" ]]; then
        CMD+=("--metric" "$STEP11_METRIC")
    fi
    if [[ -n "$STEP11_THRESHOLD" ]]; then
        CMD+=("--threshold" "$STEP11_THRESHOLD")
    fi
    if [[ -n "$STEP11_BASELINE" ]]; then
        CMD+=("--baseline" "$STEP11_BASELINE")
    fi
    if [[ -n "$STEP11_PREDICTIONS" ]]; then
        CMD+=("--current" "$STEP11_PREDICTIONS")
    fi
    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Step 11 failed." >&2
        if [[ "$PAUSE_ON_ERROR" -eq 1 ]] 2>/dev/null; then
            pauseIfInteractive
        fi
        exit 1
    fi
fi

# ========================================================================
# STEP 12: Model Calibration execution.
# ========================================================================
if [[ "$RUN_STEP_12" -eq 1 ]]; then
    echo
    echo "[STEP 12] Model Calibration..."
    CMD=("$PYTHON_CMD" "Step_12_ModelCalibration.py" "--project" "$ACTUAL_PROJECT_DIR" "--valFraction" "$STEP12_VALFRACTION" "--maxSamples" "$STEP12_MAXSAMPLES" "--dpi" "$STEP12_DPI")
    if [[ -n "$STEP12_PREDICTIONS" ]]; then
        CMD+=("--predictions" "$STEP12_PREDICTIONS")
    fi
    if [[ -n "$STEP12_METHOD" ]]; then
        CMD+=("--method" "$STEP12_METHOD")
    fi
    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Step 12 failed." >&2
        if [[ "$PAUSE_ON_ERROR" -eq 1 ]] 2>/dev/null; then
            pauseIfInteractive
        fi
        exit 1
    fi
fi

# ========================================================================
# STEP 13: Federated Learning and Privacy execution.
# ========================================================================
if [[ "$RUN_STEP_13" -eq 1 ]]; then
    echo
    echo "[STEP 13] Federated Learning and Privacy..."
    CMD=("$PYTHON_CMD" "Step_13_FederatedLearning_and_Privacy.py" "--project" "$ACTUAL_PROJECT_DIR" "--rounds" "$STEP13_ROUNDS" "--localEpochs" "$STEP13_LOCAL_EPOCHS" "--maxSamples" "$STEP13_MAX_SAMPLES")
    if [[ -n "$STEP13_CLIENTS_DIR" ]]; then
        CMD+=("--clientsDir" "$STEP13_CLIENTS_DIR")
    fi
    if [[ -n "$STEP13_MODEL" ]]; then
        CMD+=("--model" "$STEP13_MODEL")
    fi
    if [[ "$STEP13_DP" -eq 1 ]]; then
        CMD+=("--dp" "--epsilon" "$STEP13_EPSILON" "--delta" "$STEP13_DELTA")
    fi
    if [[ -n "$STEP13_OUTPUT" ]]; then
        CMD+=("--output" "$STEP13_OUTPUT")
    fi
    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Step 13 failed." >&2
        if [[ "$PAUSE_ON_ERROR" -eq 1 ]] 2>/dev/null; then
            pauseIfInteractive
        fi
        exit 1
    fi
fi

# ========================================================================
# STEP 14: Continual Learning execution.
# ========================================================================
if [[ "$RUN_STEP_14" -eq 1 ]]; then
    echo
    echo "[STEP 14] Continual Learning..."
    CMD=("$PYTHON_CMD" "Step_14_ContinualLearning.py" "--project" "$ACTUAL_PROJECT_DIR" "--strategy" "$STEP14_STRATEGY" "--replaySize" "$STEP14_REPLAY_SIZE" "--updates" "$STEP14_UPDATES")
    if [[ -n "$STEP14_MODEL" ]]; then
        CMD+=("--model" "$STEP14_MODEL")
    fi
    if [[ -n "$STEP14_STREAM_DIR" ]]; then
        CMD+=("--streamDir" "$STEP14_STREAM_DIR")
    else
        CMD+=("--streamBatches" "$STEP14_STREAM_BATCHES" "--batchSize" "$STEP14_BATCH_SIZE")
    fi
    if [[ "$STEP14_SIMULATE" -eq 1 ]]; then
        CMD+=("--simulate")
    fi
    if [[ -n "$STEP14_OUTPUT" ]]; then
        CMD+=("--output" "$STEP14_OUTPUT")
    fi
    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
    if [[ $? -ne 0 ]]; then
        echo "ERROR: Step 14 failed." >&2
        if [[ "$PAUSE_ON_ERROR" -eq 1 ]] 2>/dev/null; then
            pauseIfInteractive
        fi
        exit 1
    fi
fi

echo
echo "======================================================================="
echo "Pipeline finished."
# Show which steps were enabled (1 = enabled)
echo "Steps enabled: RUN1=$RUN_STEP_1 RUN2=$RUN_STEP_2 RUN3=$RUN_STEP_3 RUN4=$RUN_STEP_4 RUN5=$RUN_STEP_5 RUN6=$RUN_STEP_6 RUN7=$RUN_STEP_7 RUN8=$RUN_STEP_8 RUN9=$RUN_STEP_9 RUN10=$RUN_STEP_10 RUN11=$RUN_STEP_11 RUN12=$RUN_STEP_12 RUN13=$RUN_STEP_13 RUN14=$RUN_STEP_14"
echo "Results saved to: $ACTUAL_PROJECT_DIR"
echo "======================================================================="
echo
echo "Generated files (if corresponding steps were run):"
echo "  - Step2-Evaluation/EvaluationResults.csv - Metrics for evaluated experiments."
echo "  - Step3-Bubble/BubblePlot.png - Visualization of model vs config performance (Step 3)."
echo "  - Step4-MultiTrial/ - Multi-trial statistical validation results."
echo "  - Step5-Explainability/ - Grad-CAM family overlays and summaries."
echo "  - Step6-Robustness/ - Robustness sweep outputs."
echo "  - Step7-Compression/ - Compression & latency reports."
echo "  - Step8/ - Active learning logs and selected samples."
echo "  - Step9/ - Domain adaptation outputs."
echo "  - Step10/ - Fairness & subgroup analysis reports."
echo "  - Step11/ - Drift detection reports."
echo "  - Step12/ - Calibration outputs and updated predictions."
echo "  - Step13/ - Federated learning and privacy accounting reports."
echo "  - Step14/ - Continual learning and forgetting metrics."
echo
echo "Next steps:"
echo "  1. Review $ACTUAL_PROJECT_DIR/Step2-Evaluation/$STEP2_EVAL_OUTPUT for best model."
echo "  2. View $ACTUAL_PROJECT_DIR/Step3-Bubble/BubblePlot.png for visual performance comparison (if generated)."
echo "  3. Analyze $ACTUAL_PROJECT_DIR/Step4/ for robustness (if Step 4 was run)."
echo "  4. Inspect $ACTUAL_PROJECT_DIR/Step5/ for interpretation overlays and CSVs (if run)."
echo

echo "Helpful tips:"
echo "  - To re-run only explainability, set RUN_STEP_5=1 and all other RUN_STEP_* to 0."
echo "  - If you want timestamped outputs (separate directories for each run), set TIMESTAMP_POSTFIX=1."
echo "  - If you see PATH or Python errors, ensure your Python environment has required packages (see README.md)."
echo

# Mirror the batch file's final pause (only if interactive).
pauseIfInteractive
