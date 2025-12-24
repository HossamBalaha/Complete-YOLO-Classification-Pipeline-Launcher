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
#   Step 1: Train/Tune YOLO11 models.
#   Step 2: Evaluate all experiments.
#   Step 3: Visualize results.
#   Step 4: Multi-trial robust validation.
#   Step 5: Explainability (Grad-CAM).
# Works with ANY image classification dataset - not limited to IQ-OTHNCCD.
# Edit the CONFIGURATION section below to customize all parameters.
# ========================================================================

set -e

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
    echo "  RUN_STEP_1..5   Enable (1) or disable (0) each pipeline step."
    echo "  DATASET_PATH     Path to your dataset (required for Step 1)."
    echo "  PROJECT_DIR      Where experiment outputs are written."
    echo "  VERBOSE=1        Print exact commands that will be run."
    echo "  DRY_RUN=1        Print commands but do not execute them."
    echo
    echo "Example: set VERBOSE=1 and run to see exact commands before execution."
    exit 0
fi

# Utility variables and functions.
PYTHON_CMD=python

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

echo "----------------------------------------------------------------------"
echo "BEGINNER GUIDE - Quick actions and tips."
echo "1) If you are new: start with only Step 5 (explainability) to test the repo quickly."
echo "   - set RUN_STEP_5=1 and all other RUN_STEP_* to 0, then run RunPipeline.sh."
echo "2) To run training later:"
echo "   - set RUN_STEP_1=1 and ensure DATASET_PATH points to your image folder."
echo "   - DATASET_PATH: provide full path. Use quotes around paths with spaces."
echo "3) Important variables to customize:"
echo "   - DATASET_PATH  : your raw dataset location."
echo "   - OUTPUT_DIR    : where the prepared YOLO dataset will be written."
echo "   - PROJECT_DIR   : where experiment outputs (models, CSVs) will be stored."
echo "   - MODEL/EPOCHS/BATCH_SIZE: control model and training duration."
echo "4) If you don't have a GPU, set device flags to \"cpu\" (runs will be slower)."
echo "5) Quick environment checks before running:"
echo "   - Check Python:    python --version."
echo "   - Check GPU:       nvidia-smi   (if you have NVIDIA drivers)."
echo "   - Check packages:  python -c \"import ultralytics,torch,pandas\"  (no output means imports succeeded)."
echo "6) Resuming long tuning runs: use RESUME_TUNING=1 to skip completed experiments (keep PROJECT_DIR the same)."
echo "7) If you see permission errors, run the terminal as Administrator or choose folders under your user directory."
echo "----------------------------------------------------------------------"

# ========================================================================
# PIPELINE EXECUTION CONTROL - Set to 1 to enable, 0 to disable.
# ========================================================================
RUN_STEP_1=0
RUN_STEP_2=0
RUN_STEP_3=0
RUN_STEP_4=0
RUN_STEP_5=1

# Verbose flag: set to 1 to print summary commands before running each step (useful for debugging).
VERBOSE=0

# Dry-run flag: set to 1 to only print commands without executing them.
DRY_RUN=0

# Pause-on-error behavior: when 1, the launcher will pause interactively before exiting on an error (useful when double-clicking the script).
# Set to 0 to exit immediately on errors (useful for CI / unattended runs).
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

# Project directory where all results will be saved.
PROJECT_DIR="Experiments"

# Random seed for reproducibility.
RANDOM_SEED=42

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

# Comprehensive tuning configuration.
# Enable tuning? 1 = yes (test multiple models), 0 = no (train single model).
ENABLE_TUNING=1

# Number of epochs for each tuning experiment.
TUNE_EPOCHS=5

# Hyperparameters file path (used for tuning).
HYPERPARAMS_FILE="hyperparameters.json"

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

# Append timestamp to project directory name?
# 1 = yes (e.g., Experiments_20231216_143052).
# 0 = no (use project name as-is).
TIMESTAMP_POSTFIX=0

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

# Additional evaluation/visualization flags (mirrored from .bat for parity).
EVAL_HEAVY=0
EVAL_EXPORT_FAILURES=0
EVAL_ECE=0
VIZ_CALIBRATION=0
VIZ_PERCLASS=0
VIZ_FAST=0
MULTITRIAL_REEVAL_ONLY=0

# ========================================================================
# STEP 3 CONFIGURATION - Result Visualization.
# ========================================================================

# Figure size (WxH).
VIZ_FIGSIZE="14x10"

# DPI for output image.
VIZ_DPI=720

# ========================================================================
# STEP 4 CONFIGURATION - Multi-Trial Evaluation.
# ========================================================================

# Path to prepared dataset for multi-trial.
MULTITRIAL_DATASET="$OUTPUT_DIR"

# Number of independent trials to run.
NUM_TRIALS=3

# Train/test split ratio for each trial (0.8 = 80% train, 20% test).
TRIAL_TRAIN_SPLIT=0.8

# Number of epochs for training in each trial.
TRIAL_EPOCHS=4

# Batch size for trial training.
TRIAL_BATCH_SIZE=16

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

# Input directory for explainability (contains class subdirectories).
# Leave empty to use dataset path from run args.yaml.
# Example: "Lung Cancer Dataset YOLO/test" or full path.
EXPL_INPUT_DIR="Lung Cancer Dataset YOLO/test"

# Optional output directory for explainability outputs (defaults under Experiments/Explainability).
EXPL_OUTPUT=""

# Enable debug mode for explainability (1 = yes, 0 = no).
EXPL_DEBUG=0

# CAM variant to use for explainability.
# Choices: gradcam, gradcampp, xgradcam, eigencam, layercam, scorecam, ablationcam.
# Use "all" to run explainability for every supported method in sequence.
EXPL_CAM_TYPE="gradcam"

# Figure parameters for explainability outputs.
# Size in inches WxH (e.g., 14x12). DPI controls resolution. font size controls text scaling.
EXPL_FIGSIZE="14x12"
EXPL_DPI=300
EXPL_FONTSIZE=16

# ========================================================================
# OPTIONAL: Conda Environment Activation.
# ========================================================================

eval "$(conda shell.bash hook)"
conda activate tf
if [[ $? -ne 0 ]]; then
    echo "WARNING: Failed to activate conda environment. Using system Python..."
fi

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
echo "Steps enabled:    RUN1=$RUN_STEP_1 RUN2=$RUN_STEP_2 RUN3=$RUN_STEP_3 RUN4=$RUN_STEP_4 RUN5=$RUN_STEP_5"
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
[[ $EVAL_EXPORT_FAILURES -eq 1 ]] && maybeHeavy="$maybeHeavy --export_failures"
[[ $EVAL_ECE -eq 1 ]] && maybeHeavy="$maybeHeavy --ece"
maybeVizCalib=""
[[ $VIZ_CALIBRATION -eq 1 ]] && maybeVizCalib="--calibration"
maybeVizPerClass=""
[[ $VIZ_PERCLASS -eq 1 ]] && maybeVizPerClass="--perclass"
maybeVizFast=""
[[ $VIZ_FAST -eq 1 ]] && maybeVizFast="--fast"
maybeReevalOnly=""
[[ $MULTITRIAL_REEVAL_ONLY -eq 1 ]] && maybeReevalOnly="--reevalOnly"

# If VERBOSE enabled, print short summaries of the exact commands that will be executed per-step.
if [[ "$VERBOSE" -eq 1 ]] 2>/dev/null; then
    echo
    echo "[VERBOSE] Commands summary (short):"
    if [[ "$RUN_STEP_1" -eq 1 ]] 2>/dev/null; then echo "[VERBOSE] Step 1: $PYTHON_CMD Step_1_Train.py --dataset \"$DATASET_PATH\" --model $MODEL --epochs $EPOCHS --project \"$PROJECT_DIR\" --outputDir \"$OUTPUT_DIR\" [plus tuning flags if enabled]."; fi
    if [[ "$RUN_STEP_2" -eq 1 ]] 2>/dev/null; then echo "[VERBOSE] Step 2: python Step_2_Evaluate.py --project \"$PROJECT_DIR\" --subset $EVAL_SUBSET --split $EVAL_SPLIT --output \"$EVAL_OUTPUT\" --figures_dir \"$EVAL_FIGURES_DIR\" $maybeHeavy."; fi
    if [[ "$RUN_STEP_3" -eq 1 ]] 2>/dev/null; then echo "[VERBOSE] Step 3: python Step_3_Visualize.py --csv \"$PROJECT_DIR/EvaluationResults.csv\" --figsize $VIZ_FIGSIZE --dpi $VIZ_DPI $maybeVizCalib $maybeVizPerClass $maybeVizFast."; fi
    if [[ "$RUN_STEP_4" -eq 1 ]] 2>/dev/null; then echo "[VERBOSE] Step 4: python Step_4_MultiTrial.py --evalCsv \"$PROJECT_DIR/EvaluationResults.csv\" --dataset \"$MULTITRIAL_DATASET\" --numTrials $NUM_TRIALS --epochs $TRIAL_EPOCHS --output \"$PROJECT_DIR/MultiTrialResults_WithTraining\" $maybeReevalOnly."; fi
    if [[ "$RUN_STEP_5" -eq 1 ]] 2>/dev/null; then echo "[VERBOSE] Step 5: $PYTHON_CMD Step_5_Explainability.py --project \"$PROJECT_DIR\" --run $EXPL_RUN --device $EXPL_DEVICE --maxImages $EXPL_MAX_IMAGES --camType $EXPL_CAM_TYPE."; fi
fi

# If DRY_RUN set, do not execute the following commands; exit after printing summaries.
if [[ "$DRY_RUN" -eq 1 ]] 2>/dev/null; then
    echo "DRY_RUN=1 set - exiting after printing command summaries."
    exit 0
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
        "--outputDir" "$OUTPUT_DIR"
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

    if [[ $ENABLE_TUNING -eq 1 ]]; then
        STEP1_ARGS+=("--tune")
        STEP1_ARGS+=("--tuneEpochs" "$TUNE_EPOCHS")
        STEP1_ARGS+=("--hparamsFile" "$HYPERPARAMS_FILE")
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
    $PYTHON_CMD Step_2_Evaluate.py --project "$PROJECT_DIR" --subset $EVAL_SUBSET --split $EVAL_SPLIT --output "$EVAL_OUTPUT" --figures_dir "$EVAL_FIGURES_DIR" $maybeHeavy
fi

if [[ $RUN_STEP_3 -eq 1 ]]; then
    echo
    echo "[STEP 3] Visualizing results..."
    $PYTHON_CMD Step_3_Visualize.py --csv "$PROJECT_DIR/EvaluationResults.csv" --figsize $VIZ_FIGSIZE --dpi $VIZ_DPI $maybeVizCalib $maybeVizPerClass $maybeVizFast
fi

if [[ $RUN_STEP_4 -eq 1 ]]; then
    echo
    echo "[STEP 4] Multi-trial validation..."
    $PYTHON_CMD Step_4_MultiTrial.py --evalCsv "$PROJECT_DIR/EvaluationResults.csv" --dataset "$MULTITRIAL_DATASET" --numTrials $NUM_TRIALS --epochs $TRIAL_EPOCHS --output "$PROJECT_DIR/MultiTrialResults_WithTraining" $maybeReevalOnly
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
    echo "Debug:       $EXPL_DEBUG"
    if [[ -n "$EXPL_WEIGHTS" ]]; then
        echo "Weights:     $EXPL_WEIGHTS"
    else
        echo "Run:         $EXPL_RUN"
    fi
    echo "Output dir:  $EXPL_OUTPUT"
    echo

    # If user selected "all", run explainability for every supported cam type in sequence.
    CAM_METHODS=(gradcam gradcampp xgradcam eigencam layercam scorecam ablationcam saliency smoothgrad guidedbackprop integratedgradients occlusion gradxinput)

    runOneMethod() {
        local cam=$1
        if [[ -n "$EXPL_WEIGHTS" ]]; then
            CMD=("$PYTHON_CMD" Step_5_Explainability.py --weights "$EXPL_WEIGHTS" --device "$EXPL_DEVICE" --maxImages "$EXPL_MAX_IMAGES" --camType "$cam" --figsize "$EXPL_FIGSIZE" --dpi "$EXPL_DPI" --fontSize "$EXPL_FONTSIZE")
            if [[ -n "$EXPL_INPUT_DIR" ]]; then
                CMD+=(--inputDir "$EXPL_INPUT_DIR")
            fi
        else
            if [[ -n "$EXPL_RUN" ]]; then
                CMD=("$PYTHON_CMD" Step_5_Explainability.py --project "$ACTUAL_PROJECT_DIR" --run "$EXPL_RUN" --device "$EXPL_DEVICE" --maxImages "$EXPL_MAX_IMAGES" --camType "$cam" --figsize "$EXPL_FIGSIZE" --dpi "$EXPL_DPI" --fontSize "$EXPL_FONTSIZE")
                if [[ -n "$EXPL_INPUT_DIR" ]]; then
                    CMD+=(--inputDir "$EXPL_INPUT_DIR")
                else
                    CMD+=(--split test)
                fi
            else
                echo "Skipping Step 5: set EXPL_RUN or EXPL_WEIGHTS in the script to run explainability."
                return 0
            fi
        fi
        if [[ $EXPL_DEBUG -eq 1 ]] 2>/dev/null; then
            CMD+=(--debug)
        fi
        if [[ -n "$EXPL_OUTPUT" ]]; then
            CMD+=(--outputDir "$EXPL_OUTPUT")
        fi

        echo "Running: ${CMD[*]}"
        "${CMD[@]}"
        if [[ $? -ne 0 ]]; then
            echo "ERROR: explainability failed for camType=$cam. Exiting." >&2
            # Pause for interactive users if enabled (mirrors batch behavior).
            if [[ "$PAUSE_ON_ERROR" -eq 1 ]] 2>/dev/null; then
                pauseIfInteractive
            fi
            exit 1
        fi
    }

    if [[ "$EXPL_CAM_TYPE" = "all" ]]; then
        for method in "${CAM_METHODS[@]}"; do
            runOneMethod "$method"
        done
    else
        # Single selected method.
        runOneMethod "$EXPL_CAM_TYPE"
    fi
fi

echo
echo "======================================================================="
echo "All steps completed successfully!"
echo "======================================================================="
echo
echo "Results saved to: $PROJECT_DIR"
echo
echo "Generated files:"
echo "  - EvaluationResults.csv - Metrics for all experiments."
echo "  - BubblePlot.png - Visualization of model vs config performance."
echo "  - MultiTrialResults_WithTraining/ - Robust validation results."
echo "  - Explainability/ - Grad-CAM / Guided Grad-CAM overlays and CSVs (if run)."
echo
echo "Next steps:"
echo "  1. Review EvaluationResults.csv for best model."
echo "  2. View BubblePlot.png for visual performance comparison."
echo "  3. Analyze MultiTrialResults_WithTraining for robustness."
echo "  4. Inspect Experiments/Explainability/ for interpretation overlays and CSVs."
echo

echo "Helpful tips:"
echo "  - To re-run only explainability, set RUN_STEP_5=1 and all other RUN_STEP_* to 0."
echo "  - If you want timestamped outputs (separate directories for each run), set TIMESTAMP_POSTFIX=1."
echo "  - If you see PATH or Python errors, ensure your Python environment has required packages (see README.md)."
echo

# Mirror the batch file's final pause (only if interactive).
pauseIfInteractive
