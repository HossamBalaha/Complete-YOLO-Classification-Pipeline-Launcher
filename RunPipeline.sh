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
#   Step 1: Train/Tune YOLO11 models.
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
    echo "  RUN_STEP_0..12    Enable (1) or disable (0) each pipeline step."
    echo "  DATASET_PATH     Path to your dataset (required for Step 1)."
    echo "  PROJECT_DIR      Where experiment outputs are written."
    echo "  DRY_RUN=1        Print commands but do not execute them."
    echo "  LIST_MODELS=1    List parsed models from ModelsToTest.json and exit (useful for CI)."
    echo "  LIST_HPARAMS=1   List hyperparameter sets and their 'active' flags from hyperparameters.json and exit."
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
    echo "Listing hyperparameter sets from hyperparameters.json (via Step_1_Train.py)."
    "$PYTHON_CMD" Step_1_Train.py --hparamsFile "$REPO_ROOT/hyperparameters.json" --listHparams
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
    "$PYTHON_CMD" Step_1_Train.py --hparamsFile "$REPO_ROOT/hyperparameters.json" --listHparams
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
echo "For timestamped runs set TIMESTAMP_POSTFIX=1. For a clean start set CLEAN_START=1 (WARNING: deletes old results!)."
echo


# ========================================================================
# PIPELINE EXECUTION CONTROL - Set to 1 to enable, 0 to disable.
# ========================================================================
RUN_STEP_0=1
RUN_STEP_1=0
RUN_STEP_2=0
RUN_STEP_3=0
RUN_STEP_4=0
RUN_STEP_5=0
RUN_STEP_6=0
RUN_STEP_7=0
RUN_STEP_8=0
RUN_STEP_9=0
RUN_STEP_10=0
RUN_STEP_11=0
RUN_STEP_12=0

# Dry-run flag: set to 1 to only print commands without executing them.
DRY_RUN=0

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
DATASET_CONFIG="dataset_config_template.json"

# Output directory for prepared YOLO format dataset.
OUTPUT_DIR="PreparedDataset-YOLO"

# Optional Step 0 (Generate dataset config) settings (Args: --dataset, --output, --splits, --minSamples, --description)
STEP0_OUTPUT=""          # e.g. "$DATASET_PATH/DatasetConfig.json" (if empty Step0 uses default)
STEP0_SPLITS=""          # e.g. "train=0.8,val=0.1,test=0.1"
STEP0_MIN_SAMPLES=""     # integer or empty
STEP0_DESCRIPTION=""     # optional description for dataset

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
# Options: yolo11n-cls.pt, yolo11s-cls.pt, yolo11m-cls.pt, yolo11l-cls.pt, yolo11x-cls.pt.
MODEL="yolo11n-cls.pt"

# Training epochs for standard training.
EPOCHS=5

# Image size for training.
IMG_SIZE=640

# Batch size for training.
BATCH_SIZE=16

# Experiment name prefix.
EXPERIMENT_NAME="Classification-Experiment"

# Data split ratios (train/val/test must sum to <= 1.0).
VAL_SPLIT=0.1
TEST_SPLIT=0.1

# Dataset balancing options (Step_1 Args: --balanceDataset, --balanceMethod, --minSamplesPerClass, --balanceTarget)
BALANCE_DATASET=0
BALANCE_METHOD="duplication"
MIN_SAMPLES_PER_CLASS=""
BALANCE_TARGET="max"

# Comprehensive tuning configuration.
# Enable tuning? 1 = yes (test multiple models), 0 = no (train single model).
ENABLE_TUNING=1

# Number of epochs for each tuning experiment.
TUNE_EPOCHS=5

# Hyperparameters file path (used for tuning).
HYPERPARAMS_FILE="hyperparameters.json"

# Include inactive hyperparameter sets during tuning? 1 = yes (adds --includeInactive), 0 = no.
INCLUDE_INACTIVE=0

# Maximum number of experiments to run during tuning.
# If less than total possible, random subset will be selected.
# Leave empty (or "") to run all experiments.
MAX_EXPERIMENTS=3

# Resume tuning from previous progress?
# 1 = yes (load Tuning_Progress.json and skip completed experiments).
# 0 = no (start fresh tuning).
RESUME_TUNING=0

# Clean start mode (removes existing project directory)?
# 1 = yes (delete existing experiments before starting - WARNING: deletes all previous experiments!).
# 0 = no (keep existing experiments).
CLEAN_START=0

# CUDA and prediction-saving flags
CUDA=0
SAVE_PREDICTIONS=0
MODELS_FILE="ModelsToTest.json"

# ========================================================================
# STEP 2 CONFIGURATION - Evaluation and Metrics Aggregation.
# ========================================================================

# Which experiments to evaluate.
# Options: "tuning" (tuned models), "runs" (single runs), "all" (both).
EVAL_SUBSET="tuning"

# Which split to evaluate on.
# Options: "test", "val".
EVAL_SPLIT="test"

# Output filename for evaluation results.
EVAL_OUTPUT="EvaluationResults.csv"

# Fail fast and figures directory
EVAL_FAIL_FAST=0
EVAL_FIGURES_DIR="EvaluationFigures"

# Additional evaluation/visualization flags (mirrored from .bat for parity).
EVAL_HEAVY=0
EVAL_EXPORT_FAILURES=0
EVAL_ECE=0
VIZ_CALIBRATION=0
VIZ_FAST=0
MULTITRIAL_REEVAL_ONLY=0

# ========================================================================
# STEP 3 CONFIGURATION - Result Visualization.
# ========================================================================

# CSV input override for visualization (if empty uses project Step2 default)
VIZ_CSV=""
VIZ_OUTPUT=""  # optional output path for bubble plot

# Figure size (WxH).
VIZ_FIGSIZE="14x10"

# DPI for output image.
VIZ_DPI=720

# ========================================================================
# STEP 4 CONFIGURATION - Multi-Trial Evaluation.
# ========================================================================

# Path to prepared dataset for multi-trial.
MULTITRIAL_DATASET="$OUTPUT_DIR"

# Eval CSV override
MULTITRIAL_EVALCSV=""

# Number of independent trials to run.
NUM_TRIALS=3

# Train/test split ratio for each trial (0.8 = 80% train, 20% test).
TRIAL_TRAIN_SPLIT=0.8

# Number of epochs for training in each trial.
TRIAL_EPOCHS=4

# Batch size for trial training.
TRIAL_BATCH_SIZE=16

# Optional per-trial hparams file
MULTITRIAL_HPARAMS="hyperparameters.json"

# Output directory for multi-trial results (defaults to ACTUAL_PROJECT_DIR if empty)
MULTITRIAL_OUTPUT=""

# ========================================================================
# STEP 5 CONFIGURATION - Explainability (Gradient-Based Saliency).
# ========================================================================

# Choose a run name under the project to explain (overrides EXPL_WEIGHTS if set empty).
# Example: yolo11n-cls_VeryLowLR.
EXPL_RUN="yolo11n-cls_VeryLowLR"

# Alternatively, point to a specific weights file to explain.
# Example: Experiments/Tuning/yolo11n-cls_Default/weights/best.pt.
EXPL_WEIGHTS=""

# Device: cpu | cuda.
EXPL_DEVICE="cpu"

# Maximum images to process.
EXPL_MAX_IMAGES=5

# Image size for explainability (maps to --imgSize)
EXPL_IMG_SIZE=640

# Balance classes when selecting images? 1 = yes, 0 = no.
EXPL_BALANCED=1

# Optional output directory for explainability outputs (defaults under Experiments/Step5).
EXPL_OUTPUT=""

# Input directory for explainability (contains class subdirectories).
# Leave empty to use dataset path from run args.yaml.
# Example: "Lung Cancer Dataset YOLO/test" or full path.
EXPL_INPUT_DIR="Lung Cancer Dataset YOLO/test"

# CAM variant to use for explainability.
# Choices: gradcam, gradcampp, xgradcam, eigencam, layercam, scorecam, ablationcam.
# Use "all" to run explainability for every supported method in sequence.
EXPL_CAM_TYPE="gradcam"

# Figure parameters for explainability outputs.
# Size in inches WxH (e.g., 14x12). DPI controls resolution. font size controls text scaling.
EXPL_FIGSIZE="14x12"
EXPL_DPI=720
EXPL_FONTSIZE=16

# Additional explainability options mapped to Args.py
EXPL_ALPHA=0.45
EXPL_TOPN=20
EXPL_CONTRAST=0

# ========================================================================
# STEP 6 CONFIGURATION - Robustness (perturbation testing).
# ========================================================================

# Description: Runs the model across a set of perturbations and multiple levels.
# Path to prepared dataset for robustness testing (default: OUTPUT_DIR).
# Example: "PreparedDataset-YOLO"
ROBUST_DATASET="$OUTPUT_DIR"

# Optional: specific model/run to evaluate for robustness (path or project-run name).
# Example: "Experiments/Step1/Tuning/yolo11n-cls_Default"
ROBUST_MODEL=""

# Comma-separated perturbations to apply (supported by Step_6_Robustness.py).
# Example: "gaussian,brightness,blur,jpeg"
ROBUST_PERTURBATIONS="gaussian,brightness,blur"

# Comma-separated levels for the perturbations above (scale/strength values or discrete levels).
# Example: "5,10,20"
ROBUST_LEVELS="5,10,20"

# Batch size used during robustness evaluation.
ROBUST_BATCH=8

# Maximum number of samples to evaluate (useful to limit runtime for large datasets).
ROBUST_MAXSAMPLES=200

# DPI for any generated figures (higher -> larger image resolution).
ROBUST_DPI=720

# ========================================================================
# STEP 7 CONFIGURATION - Compression and latency benchmarking.
# ========================================================================

# Optional: specific model to compress/evaluate (path or run); leave empty to use selected project model.
# Example: "Experiments/Step1/Tuning/yolo11n-cls_Default/weights/best.pt"
COMP_MODEL=""

# Compression method to test (e.g. quantize, prune). Use 'all' to run all supported methods.
# Examples: quantize, prune, all
COMP_METHOD="all"

# Comma-separated compression levels or ratios to test.
# Example: "0.25,0.5,0.75"
COMP_LEVELS="0.25,0.5,0.75"

# Number of runs/repeats for latency benchmarking (higher -> more stable timing).
COMP_RUNS=20

# DPI for any figures produced by compression/latency analyses.
COMP_DPI=720

# ========================================================================
# STEP 8 CONFIGURATION - Active Learning (simulation).
# ========================================================================

# Path to unlabeled pool used for active learning. Leave empty to disable unlabeled pool override.
# Example: "/data/unlabeled"
AL_UNLABELED=""

# Model to use for scoring/selecting candidates during active learning.
# Example: "Experiments/Step1/BestModel/weights/best.pt"
AL_MODEL=""

# Number of active learning iterations to simulate.
AL_ITERATIONS=3

# Batch size of labeled samples to add per iteration.
AL_BATCH=10

# Number of samples to select each active-learning selection step.
AL_SELECTBATCH=8

# Number of classes in the dataset (used for certain selection heuristics).
AL_NUMCLASSES=3

# DPI for visual outputs produced by active learning scripts.
AL_DPI=720

# Candidate multiplier controls how many candidate samples are scored per selection (larger -> more diversity).
AL_CANDIDATE_MULTIPLIER=5

# Enable diversity sampling heuristics (0 = disabled, 1 = enabled).
AL_DIVERSITY_SAMPLING=0

# Number of clusters to use for diversity-based selection (if clustering enabled).
AL_CLUSTER_COUNT=10

# Auto ingest labeled results after selection? 1 = yes, 0 = no.
AL_AUTO_INGEST=0

# Path to a signal file used to trigger ingestion (used with auto-ingest flows).
AL_INGEST_SIGNAL_PATH="$(pwd)/ingest.signal"

# Folder where ingested labeled samples are saved (used by ingestion workflows).
AL_INGEST_LABELED_FOLDER="$(pwd)/IngestedLabels"

# Timeout (seconds) to wait for ingestion signals or processes.
AL_INGEST_TIMEOUT=86400

# Continue on partial ingestion? 1 = yes (proceed even if some items failed ingestion), 0 = no.
AL_CONTINUE_ON_PARTIAL=0

# Thresholds and weights for simulated benefit calculations (used by some AL strategies).
AL_BENEFIT_THRESHOLD=0.4
AL_BENEFIT_WEIGHT_CLUSTER=0.4

# ========================================================================
# STEP 9 CONFIGURATION - Domain Adaptation.
# ========================================================================

# Source model path (optional) used as a starting point for domain adaptation.
# Example: "Experiments/Step1/BestModel/weights/best.pt"
DA_SOURCE_MODEL=""

# Source dataset path (optional) if adaptation involves reusing source data.
DA_SOURCE_DATA=""

# Target dataset path for adaptation (required for adaptation runs).
DA_TARGET_DATA=""

# Number of epochs to run when fine-tuning for domain adaptation.
DA_EPOCHS=5

# Batch size for adaptation training.
DA_BATCH=8

# Image size for adaptation training/validation.
DA_IMGSZ=224

# DPI for any adaptation plots.
DA_DPI=720

# ========================================================================
# STEP 10 CONFIGURATION - Fairness and subgroup analysis.
# ========================================================================

# Predictions CSV to use for fairness analysis (defaults to project's Step1 predictions if empty).
# Example: "Experiments/Step1/Predictions.csv"
FAIR_PREDICTIONS=""

# DPI for fairness analysis plots.
FAIR_DPI=720

# ========================================================================
# STEP 11 CONFIGURATION - Drift Detection.
# ========================================================================

# Path to predictions CSV used as the current dataset for drift detection.
DRIFT_PREDICTIONS="$PROJECT_DIR/Step1/Predictions.csv"
# Optional baseline predictions CSV. Leave empty to synthesize baseline from current.
DRIFT_BASELINE=""
# Drift metric: psi | jsd | kl.
DRIFT_METRIC="psi"
# Action threshold (watch will be derived as half unless defaults used by metric).
DRIFT_THRESHOLD=0.1
# Maximum number of samples to use when computing drift metrics (limits runtime/memory).
DRIFT_MAXSAMPLES=1000
# DPI for any figures produced by the drift detection step.
DRIFT_DPI=720

# ========================================================================
# STEP 12 CONFIGURATION - Model Calibration.
# ========================================================================

# Predictions CSV to use for calibration. Defaults to Step1 Predictions.csv.
CALIB_PREDICTIONS="$PROJECT_DIR/Step1/Predictions.csv"
# Method: temperature | platt | isotonic | all.
CALIB_METHOD="all"
# Fraction to hold out for validation when fitting calibrators (0.0-1.0).
CALIB_VALFRACTION=0.2
# Maximum number of prediction samples to use when fitting calibrators.
CALIB_MAXSAMPLES=10000
# DPI for any calibration figures.
CALIB_DPI=720

# ========================================================================
# CONFIGURATION & MAINTENANCE NOTES
# ========================================================================
# IMPORTANT: The variables declared in the CONFIGURATION sections below are
# directly mapped to the command-line arguments accepted by the step scripts
# (see Args.py). When you add/remove/rename args in Args.py you MUST update
# these launchers so the variable names and the command-line building logic
# stay in sync.
#
# Guidelines:
#  - Each STEP_N configuration block (STEP 1..STEP 12) contains variables that
#    are passed to the corresponding Python script (Step_N_*.py). Example
#    mapping (non-exhaustive):
#      * Step 1 (training): MODEL -> --model, EPOCHS -> --epochs, IMG_SIZE -> --imgsz,
#        BATCH_SIZE -> --batch, ENABLE_TUNING -> --tune, HYPERPARAMS_FILE -> --hparamsFile
#      * Step 2 (evaluate): EVAL_OUTPUT -> --outputFileName, EVAL_FAIL_FAST -> --failFast,
#        EVAL_HEAVY -> --heavy
#      * Step 3 (visualize): VIZ_CSV -> --csv, VIZ_OUTPUT -> --output, VIZ_FIGSIZE -> --figsize,
#        VIZ_DPI -> --dpi
#      * Step 4 (multi-trial): MULTITRIAL_EVALCSV -> --evalCsv, MULTITRIAL_HPARAMS -> --hparams,
#        MULTITRIAL_OUTPUT -> --output
#      * Step 5 (explainability): EXPL_RUN / EXPL_WEIGHTS -> --model / --weights,
#        EXPL_CAM_TYPE -> --camType (use "all" to request all CAM variants; the explainability
#        script handles iterating internally), EXPL_IMG_SIZE -> --imgSize, EXPL_ALPHA -> --alpha,
#        EXPL_TOPN -> --topN, EXPL_CONTRAST -> --contrast
#      * Step 6 (robustness): ROBUST_PERTURBATIONS -> --perturbations, ROBUST_LEVELS -> --levels,
#        ROBUST_BATCH -> --batch, ROBUST_MAXSAMPLES -> --maxSamples
#      * Step 7 (compression): COMP_METHOD -> --method, COMP_LEVELS -> --levels, COMP_RUNS -> --runs
#      * Step 8 (active learning): AL_UNLABELED -> --unlabeled, AL_ITERATIONS -> --iterations,
#        AL_BATCH -> --batch, AL_AUTO_INGEST -> --autoIngest, etc.
#      * Step 9 (domain adaptation): DA_SOURCE_MODEL -> --sourceModel, DA_SOURCE_DATA -> --sourceData,
#        DA_TARGET_DATA -> --targetData
#      * Step 10 (fairness): FAIR_PREDICTIONS -> --predictions
#      * Step 11 (drift detection): DRIFT_PREDICTIONS -> --current, DRIFT_BASELINE -> --baseline,
#        DRIFT_METRIC -> --metric, DRIFT_THRESHOLD -> --threshold
#      * Step 12 (model calibration): CALIB_PREDICTIONS -> --predictions, CALIB_METHOD -> --method
#
# Notes:
#  - Keep this block updated if Args.py changes. This block is intentionally
#    concise; consult Args.py for the full list of accepted flags and choices.
#  - Step 5: If you set EXPL_CAM_TYPE="all" the explainability script will
#    run all supported attribution/CAM methods internally; launcher only needs
#    to pass the single --camType value.
#
# End of configuration notes.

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
echo "Steps enabled:    RUN1=$RUN_STEP_1 RUN2=$RUN_STEP_2 RUN3=$RUN_STEP_3 RUN4=$RUN_STEP_4 RUN5=$RUN_STEP_5 RUN6=$RUN_STEP_6 RUN7=$RUN_STEP_7 RUN8=$RUN_STEP_8 RUN9=$RUN_STEP_9 RUN10=$RUN_STEP_10 RUN11=$RUN_STEP_11 RUN12=$RUN_STEP_12"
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

# Notify about OUTPUT_DIR and CLEAN_START implications.
if [[ -d "$OUTPUT_DIR" ]]; then
    if [[ "$CLEAN_START" -eq 1 ]] 2>/dev/null; then
        echo
        echo "NOTE: CLEAN_START=1 - existing Output directory will be removed when Step 1 runs: $OUTPUT_DIR"
    else
        echo
        echo "NOTE: OUTPUT_DIR already exists and may be reused/overwritten: $OUTPUT_DIR"
        echo "If you want a fresh start, set CLEAN_START=1 at the top of this file."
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
[[ $EVAL_HEAVY -eq 1 ]] && maybeHeavy="$maybeHeavy --heavy"
[[ $EVAL_EXPORT_FAILURES -eq 1 ]] && maybeHeavy="$maybeHeavy --exportFailures"
[[ $EVAL_ECE -eq 1 ]] && maybeHeavy="$maybeHeavy --ece"
maybeVizCalib=""
[[ $VIZ_CALIBRATION -eq 1 ]] && maybeVizCalib="--calibration"
maybeVizFast=""
[[ $VIZ_FAST -eq 1 ]] && maybeVizFast="--fast"
maybeReevalOnly=""
[[ $MULTITRIAL_REEVAL_ONLY -eq 1 ]] && maybeReevalOnly="--reevalOnly"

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
    echo "Model:          $MODEL"
    echo "Epochs:         $EPOCHS"
    echo "Output:         $OUTPUT_DIR"
    echo "Tuning Enabled: $ENABLE_TUNING"
    echo ""

    STEP1_ARGS=(
        "--dataset" "$DATASET_PATH"
        "--outputDatasetDir" "$OUTPUT_DIR"
        "--model" "$MODEL"
        "--epochs" "$EPOCHS"
        "--imgsz" "$IMG_SIZE"
        "--batch" "$BATCH_SIZE"
        "--project" "$ACTUAL_PROJECT_DIR"
        "--name" "$EXPERIMENT_NAME"
        "--valSplit" "$VAL_SPLIT"
        "--testSplit" "$TEST_SPLIT"
    )

    if [[ "$DATASET_CONFIG" != "" ]]; then
        STEP1_ARGS+=("--datasetConfig" "$DATASET_CONFIG")
    fi

    if [[ $BALANCE_DATASET -eq 1 ]] 2>/dev/null; then
        STEP1_ARGS+=("--balanceDataset")
        STEP1_ARGS+=("--balanceMethod" "$BALANCE_METHOD")
        if [[ -n "$MIN_SAMPLES_PER_CLASS" ]]; then
            STEP1_ARGS+=("--minSamplesPerClass" "$MIN_SAMPLES_PER_CLASS")
        fi
        if [[ -n "$BALANCE_TARGET" ]]; then
            STEP1_ARGS+=("--balanceTarget" "$BALANCE_TARGET")
        fi
    fi

    if [[ $ENABLE_TUNING -eq 1 ]]; then
        STEP1_ARGS+=("--tune")
        STEP1_ARGS+=("--tuneEpochs" "$TUNE_EPOCHS")
        STEP1_ARGS+=("--hparamsFile" "$HYPERPARAMS_FILE")
        # If INCLUDE_INACTIVE or env var set, pass the include flag to the training script.
        if [[ "${INCLUDE_INACTIVE:-0}" = "1" ]] || [[ "${INCLUDE_INACTIVE}" = "1" ]]; then
            STEP1_ARGS+=("--includeInactive")
        fi
    fi

    if [[ "$MAX_EXPERIMENTS" != "" ]]; then
        STEP1_ARGS+=("--maxExperiments" "$MAX_EXPERIMENTS")
    fi

    if [[ $RESUME_TUNING -eq 1 ]]; then
        STEP1_ARGS+=("--resume")
    fi

    if [[ $CLEAN_START -eq 1 ]]; then
        STEP1_ARGS+=("--clean")
    fi

    if [[ $CUDA -eq 1 ]] 2>/dev/null; then
        STEP1_ARGS+=("--cuda")
    fi

    if [[ $SAVE_PREDICTIONS -eq 1 ]] 2>/dev/null; then
        STEP1_ARGS+=("--savePredictions")
    fi

    if [[ -n "$MODELS_FILE" ]]; then
        STEP1_ARGS+=("--modelsFile" "$MODELS_FILE")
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
    CMD=("$PYTHON_CMD" Step_2_Evaluate.py --project "$ACTUAL_PROJECT_DIR" --subset "$EVAL_SUBSET" --split "$EVAL_SPLIT" --outputFileName "$EVAL_OUTPUT" --figuresDir "$EVAL_FIGURES_DIR")
    if [[ $EVAL_FAIL_FAST -eq 1 ]] 2>/dev/null; then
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
    CSV_PATH="${VIZ_CSV:-$ACTUAL_PROJECT_DIR/Step2/EvaluationResults.csv}"
    CMD=("$PYTHON_CMD" "Step_3_Visualize.py" "--csv" "$CSV_PATH" "--figsize" "$VIZ_FIGSIZE" "--dpi" "$VIZ_DPI")
    if [[ -n "$VIZ_OUTPUT" ]]; then
        CMD+=(--output "$VIZ_OUTPUT")
    fi
    if [[ -n "$maybeVizCalib" ]]; then
        for flag in $maybeVizCalib; do
            CMD+=("$flag")
        done
    fi
    if [[ -n "$maybeVizFast" ]]; then
        for flag in $maybeVizFast; do
            CMD+=("$flag")
        done
    fi
    echo "Running: ${CMD[*]}"
    "${CMD[@]}"
fi

if [[ $RUN_STEP_4 -eq 1 ]]; then
    echo
    echo "[STEP 4] Multi-trial validation..."
    EVAL_CSV_ARG="${MULTITRIAL_EVALCSV:-$ACTUAL_PROJECT_DIR/Step2/EvaluationResults.csv}"
    CMD=("$PYTHON_CMD" "Step_4_MultiTrial.py" "--evalCsv" "$EVAL_CSV_ARG" "--dataset" "$MULTITRIAL_DATASET" "--numTrials" "$NUM_TRIALS" "--epochs" "$TRIAL_EPOCHS" "--output" "${MULTITRIAL_OUTPUT:-$ACTUAL_PROJECT_DIR}")
    CMD+=("--trainSplit" "$TRIAL_TRAIN_SPLIT")
    if [[ -n "$TRIAL_BATCH_SIZE" ]]; then
        CMD+=("--batchSize" "$TRIAL_BATCH_SIZE")
    fi
    if [[ -n "$MULTITRIAL_HPARAMS" ]]; then
        CMD+=(--hparams "$MULTITRIAL_HPARAMS")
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
    echo "Device:      $EXPL_DEVICE"
    echo "Max Images:  $EXPL_MAX_IMAGES"
    echo "CAM Type:    $EXPL_CAM_TYPE"
    echo "Balanced:    $EXPL_BALANCED"
    if [[ -n "$EXPL_WEIGHTS" ]]; then
        echo "Weights:     $EXPL_WEIGHTS"
    else
        echo "Run:         $EXPL_RUN"
    fi
    echo "Output dir:  $EXPL_OUTPUT"
    echo

    # Single invocation: pass the cam type to the explainability script (script handles 'all' internally)
    if [[ -n "$EXPL_WEIGHTS" ]]; then
        CMD=("$PYTHON_CMD" Step_5_Explainability.py --project "$ACTUAL_PROJECT_DIR" --weights "$EXPL_WEIGHTS" --device "$EXPL_DEVICE" --maxImages "$EXPL_MAX_IMAGES" --camType "$EXPL_CAM_TYPE" --figsize "$EXPL_FIGSIZE" --dpi "$EXPL_DPI" --fontSize "$EXPL_FONTSIZE")
        if [[ -n "$EXPL_INPUT_DIR" ]]; then
            CMD+=(--inputDir "$EXPL_INPUT_DIR")
        fi
    else
        if [[ -n "$EXPL_RUN" ]]; then
            # Check for tuning.
            if [[ "$ENABLE_TUNING" -eq 1 ]]; then
                CMD=("$PYTHON_CMD" Step_5_Explainability.py --project "$ACTUAL_PROJECT_DIR" --model "$ACTUAL_PROJECT_DIR/Step1/Tuning/$EXPL_RUN" --device "$EXPL_DEVICE" --maxImages "$EXPL_MAX_IMAGES" --camType "$EXPL_CAM_TYPE" --figsize "$EXPL_FIGSIZE" --dpi "$EXPL_DPI" --fontSize "$EXPL_FONTSIZE")
            else
                CMD=("$PYTHON_CMD" Step_5_Explainability.py --project "$ACTUAL_PROJECT_DIR" --model "$ACTUAL_PROJECT_DIR/Step1/$EXPL_RUN" --device "$EXPL_DEVICE" --maxImages "$EXPL_MAX_IMAGES" --camType "$EXPL_CAM_TYPE" --figsize "$EXPL_FIGSIZE" --dpi "$EXPL_DPI" --fontSize "$EXPL_FONTSIZE")
            fi
            if [[ -n "$EXPL_INPUT_DIR" ]]; then
                CMD+=(--inputDir "$EXPL_INPUT_DIR")
            else
                CMD+=(--split test)
            fi
        else
            CMD=("$PYTHON_CMD" Step_5_Explainability.py --project "$ACTUAL_PROJECT_DIR" --device "$EXPL_DEVICE" --maxImages "$EXPL_MAX_IMAGES" --camType "$EXPL_CAM_TYPE" --figsize "$EXPL_FIGSIZE" --dpi "$EXPL_DPI" --fontSize "$EXPL_FONTSIZE")
            if [[ -n "$EXPL_INPUT_DIR" ]]; then
                CMD+=(--inputDir "$EXPL_INPUT_DIR")
            else
                CMD+=(--split test)
            fi
        fi
    fi
    if [[ -n "$EXPL_OUTPUT" ]]; then
        CMD+=("--outputDir" "$EXPL_OUTPUT")
    fi
    if [[ $EXPL_BALANCED -eq 1 ]] 2>/dev/null; then
        CMD+=("--balanced")
    fi
    # Additional explainability args
    CMD+=("--imgSize" "$EXPL_IMG_SIZE")
    CMD+=("--alpha" "$EXPL_ALPHA")
    CMD+=("--topN" "$EXPL_TOPN")
    if [[ $EXPL_CONTRAST -eq 1 ]] 2>/dev/null; then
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
    CMD=("$PYTHON_CMD" "Step_6_Robustness.py" "--dataset" "$ROBUST_DATASET" "--project" "$ACTUAL_PROJECT_DIR" "--perturbations" "$ROBUST_PERTURBATIONS" "--levels" "$ROBUST_LEVELS")
    if [[ -n "$ROBUST_MODEL" ]]; then
        CMD+=("--model" "$ROBUST_MODEL")
    fi
    if [[ -n "$ROBUST_BATCH" ]]; then
        CMD+=("--batch" "$ROBUST_BATCH")
    fi
    if [[ -n "$ROBUST_MAXSAMPLES" ]]; then
        CMD+=("--maxSamples" "$ROBUST_MAXSAMPLES")
    fi
    CMD+=("--dpi" "$ROBUST_DPI")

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
    CMD=("$PYTHON_CMD" "Step_7_Compression.py" "--project" "$ACTUAL_PROJECT_DIR" "--method" "$COMP_METHOD" "--levels" "$COMP_LEVELS")
    if [[ -n "$COMP_MODEL" ]]; then
        CMD+=("--model" "$COMP_MODEL")
    fi
    if [[ -n "$COMP_RUNS" ]]; then
        CMD+=("--runs" "$COMP_RUNS")
    fi
    CMD+=("--dpi" "$COMP_DPI")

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
    # Args.py requires --unlabeled for Step 8. Ensure AL_UNLABELED is set.
    if [[ -z "$AL_UNLABELED" ]]; then
        echo
        echo "ERROR: Step 8 (Active Learning) requires AL_UNLABELED to be set in this launcher."
        echo "Please set AL_UNLABELED to the path of the unlabeled images folder (matches --unlabeled in Args.py)."
        echo "Example: AL_UNLABELED=\"/data/unlabeled\""
        exit 1
    fi

    echo
    echo "[STEP 8] Active Learning..."
    CMD=("$PYTHON_CMD" "Step_8_ActiveLearning.py" "--project" "$ACTUAL_PROJECT_DIR")
    if [[ -n "$AL_UNLABELED" ]]; then
        CMD+=("--unlabeled" "$AL_UNLABELED")
    fi
    if [[ -n "$AL_MODEL" ]]; then
        CMD+=("--model" "$AL_MODEL")
    fi
    if [[ -n "$AL_ITERATIONS" ]]; then
        CMD+=("--iterations" "$AL_ITERATIONS")
    fi
    if [[ -n "$AL_BATCH" ]]; then
        CMD+=("--batch" "$AL_BATCH")
    fi
    if [[ -n "$AL_SELECTBATCH" ]]; then
        CMD+=("--selectBatchSize" "$AL_SELECTBATCH")
    fi
    if [[ -n "$AL_NUMCLASSES" ]]; then
        CMD+=("--numClasses" "$AL_NUMCLASSES")
    fi
    if [[ -n "$AL_CANDIDATE_MULTIPLIER" ]]; then
        CMD+=("--candidateMultiplier" "$AL_CANDIDATE_MULTIPLIER")
    fi
    if [[ "$AL_DIVERSITY_SAMPLING" -eq 1 ]] 2>/dev/null; then
        CMD+=("--diversitySampling")
        if [[ -n "$AL_CLUSTER_COUNT" ]]; then
            CMD+=("--clusterCount" "$AL_CLUSTER_COUNT")
        fi
    fi
    if [[ "$AL_AUTO_INGEST" -eq 1 ]] 2>/dev/null; then
        CMD+=("--autoIngest")
        if [[ "$AL_CONTINUE_ON_PARTIAL" -eq 1 ]] 2>/dev/null; then
            CMD+=("--continueOnPartial")
        fi
    fi
    if [[ -n "$AL_INGEST_SIGNAL_PATH" ]]; then
        CMD+=("--ingestSignalPath" "$AL_INGEST_SIGNAL_PATH")
    fi
    if [[ -n "$AL_INGEST_LABELED_FOLDER" ]]; then
        CMD+=("--ingestLabeledFolder" "$AL_INGEST_LABELED_FOLDER")
    fi
    if [[ -n "$AL_INGEST_TIMEOUT" ]]; then
        CMD+=("--ingestTimeout" "$AL_INGEST_TIMEOUT")
    fi
    if [[ -n "$AL_BENEFIT_THRESHOLD" ]]; then
        CMD+=("--benefitThreshold" "$AL_BENEFIT_THRESHOLD")
    fi
    if [[ -n "$AL_BENEFIT_WEIGHT_CLUSTER" ]]; then
        CMD+=("--benefitWeightCluster" "$AL_BENEFIT_WEIGHT_CLUSTER")
    fi
    CMD+=("--dpi" "$AL_DPI")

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
    if [[ -z "$DA_TARGET_DATA" ]] || [[ -z "$DA_SOURCE_DATA" ]]; then
        echo
        echo "ERROR: Step 9 (Domain Adaptation) requires DA_SOURCE_DATA and DA_TARGET_DATA to be set in this launcher."
        echo "Please set DA_SOURCE_DATA and DA_TARGET_DATA to the respective dataset paths."
        echo "Example: DA_SOURCE_DATA=\"/data/source\" DA_TARGET_DATA=\"/data/target\""
        exit 1
    fi

    echo
    echo "[STEP 9] Domain Adaptation..."
    CMD=("$PYTHON_CMD" "Step_9_DomainAdaptation.py" "--project" "$ACTUAL_PROJECT_DIR" "--epochs" "$DA_EPOCHS" "--batch" "$DA_BATCH" "--imgsz" "$DA_IMGSZ")
    if [[ -n "$DA_SOURCE_MODEL" ]]; then
        CMD+=("--sourceModel" "$DA_SOURCE_MODEL")
    fi
    if [[ -n "$DA_SOURCE_DATA" ]]; then
        CMD+=("--sourceData" "$DA_SOURCE_DATA")
    fi
    if [[ -n "$DA_TARGET_DATA" ]]; then
        CMD+=("--targetData" "$DA_TARGET_DATA")
    fi
    CMD+=("--dpi" "$DA_DPI")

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
    # Determine predictions CSV to use (Args.py requires --predictions)
    FAIR_PRED_CSV="${FAIR_PREDICTIONS:-$ACTUAL_PROJECT_DIR/Step1/Predictions.csv}"
    CMD=("$PYTHON_CMD" "Step_10_Fairness.py" "--project" "$ACTUAL_PROJECT_DIR" "--predictions" "$FAIR_PRED_CSV")
    CMD+=("--dpi" "$FAIR_DPI")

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
    CMD=("$PYTHON_CMD" "Step_11_DriftDetection.py" "--project" "$ACTUAL_PROJECT_DIR" "--current" "$DRIFT_PREDICTIONS" "--metric" "$DRIFT_METRIC" "--threshold" "$DRIFT_THRESHOLD" "--maxSamples" "$DRIFT_MAXSAMPLES" "--dpi" "$DRIFT_DPI")
    if [[ -n "$DRIFT_BASELINE" ]]; then
        CMD+=("--baseline" "$DRIFT_BASELINE")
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
    CMD=("$PYTHON_CMD" "Step_12_ModelCalibration.py" "--project" "$ACTUAL_PROJECT_DIR" "--predictions" "$CALIB_PREDICTIONS" "--method" "$CALIB_METHOD" "--valFraction" "$CALIB_VALFRACTION" "--maxSamples" "$CALIB_MAXSAMPLES" "--dpi" "$CALIB_DPI")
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

echo
echo "======================================================================="
echo "Pipeline finished."
# Show which steps were enabled (1 = enabled)
echo "Steps enabled: RUN1=$RUN_STEP_1 RUN2=$RUN_STEP_2 RUN3=$RUN_STEP_3 RUN4=$RUN_STEP_4 RUN5=$RUN_STEP_5 RUN6=$RUN_STEP_6 RUN7=$RUN_STEP_7 RUN8=$RUN_STEP_8 RUN9=$RUN_STEP_9 RUN10=$RUN_STEP_10 RUN11=$RUN_STEP_11 RUN12=$RUN_STEP_12"
echo "Results saved to: $ACTUAL_PROJECT_DIR"
echo "======================================================================="
echo
echo "Generated files (if corresponding steps were run):"
echo "  - Step2/EvaluationResults.csv - Metrics for evaluated experiments."
echo "  - BubblePlot.png - Visualization of model vs config performance (Step 3)."
echo "  - Step4/ - Multi-trial robustness results."
echo "  - Step5/ - Grad-CAM / Guided Grad-CAM overlays and CSVs."
echo "  - Step6/ - Robustness sweep outputs."
echo "  - Step7/ - Compression & latency reports."
echo "  - Step8/ - Active learning logs and selected samples."
echo "  - Step9/ - Domain adaptation outputs."
echo "  - Step10/ - Fairness & subgroup analysis reports."
echo "  - Step11/ - Drift detection reports."
echo "  - Step12/ - Calibration outputs and updated predictions."
echo
echo "Next steps:"
echo "  1. Review $ACTUAL_PROJECT_DIR/Step2/$EVAL_OUTPUT for best model."
echo "  2. View $ACTUAL_PROJECT_DIR/BubblePlot.png for visual performance comparison (if generated)."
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
