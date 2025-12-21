#!/bin/bash
#SBATCH --job-name=PP                                                          # Job name.
#SBATCH --partition=gpu                                                        # Specify the GPU partition.
#SBATCH --cpus-per-task=48                                                     # Request CPU cores.
#SBATCH --mem=250G                                                             # Request memory.
#SBATCH --nodes=1                                                              # Request one or more nodes.
#SBATCH --gpus=1                                                               # Request one or more GPUs.
#SBATCH --time=48:00:00                                                        # Wall time limit (HH:MM:SS).
# The SBATCH header above is optional and used only when submitting to a SLURM cluster.
# Customize mail-user/output paths if you run this via sbatch; otherwise you can remove these lines.
##SBATCH --mail-type=END,FAIL                                                   # Send email on job end or failure.
##SBATCH --mail-user=you@example.com                                            # Email address for notifications.
##SBATCH --output=/path/to/Jobs/output_%j.log     # Standard output file (adjust as needed).
##SBATCH --error=/path/to/Jobs/error_%j.log       # Standard error file (adjust as needed).

# ========================================================================
# Complete Classification Pipeline Launcher
# ========================================================================
# This script runs the complete workflow for image classification:
#   Step 1: Train/Tune YOLO11 models
#   Step 2: Evaluate all experiments
#   Step 3: Visualize results
#   Step 4: Multi-trial robust validation
#   Step 5: Explainability (Grad-CAM / Guided Grad-CAM / Occlusion)
#
# Works with ANY image classification dataset - not limited to IQ-OTHNCCD
# Edit the CONFIGURATION section below to customize all parameters
#
# Usage:
#   chmod +x RunPipeline.sh
#   ./RunPipeline.sh
# ========================================================================

set -e  # Exit on error

echo ""
echo "========================================================================"
echo "Complete Image Classification Pipeline"
echo "========================================================================"
echo ""

# Check Python availability
if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
    echo "ERROR: Python is not installed or not in PATH"
    exit 1
fi

# Use python3 if available, otherwise python
if command -v python3 &> /dev/null; then
    PYTHON_CMD=python3
else
    PYTHON_CMD=python
fi

echo "Using Python: $PYTHON_CMD"
echo ""

# ========================================================================
# PIPELINE EXECUTION CONTROL - Set to 1 to enable, 0 to disable
# ========================================================================
RUN_STEP_1=0
RUN_STEP_2=0
RUN_STEP_3=0
RUN_STEP_4=0
RUN_STEP_5=1

# ========================================================================
# COMMON CONFIGURATION
# ========================================================================

# Dataset path - works with any image classification dataset
# Examples:
#   "The IQ-OTHNCCD lung cancer dataset"
#   "path/to/cifar10"
#   "medical_images"
#DATASET_PATH="/home/hmbala01/IQ-OTHNCCD/The IQ-OTHNCCD lung cancer dataset"
DATASET_PATH="/home/hmbala01/IQ-OTHNCCD/New Trial/Lung Cancer Dataset"

# Dataset configuration file for IQ-OTHNCCD
#DATASET_CONFIG="dataset_config_iq_othnccd.json"
DATASET_CONFIG="dataset_config_ct_scan.json"

# Output directory for prepared YOLO format dataset
#OUTPUT_DIR="PreparedDataset-YOLO"
OUTPUT_DIR="Lung Cancer Dataset YOLO"

# Project directory where all results will be saved
PROJECT_DIR="Experiments"

# Random seed for reproducibility
RANDOM_SEED=42

# ========================================================================
# STEP 1 CONFIGURATION - Training and Hyperparameter Tuning
# ========================================================================

# YOLO model architecture
# Options: yolo11n-cls.pt, yolo11s-cls.pt, yolo11m-cls.pt, yolo11l-cls.pt, yolo11x-cls.pt
MODEL="yolo11n-cls.pt"

# Training epochs for standard training
EPOCHS=100

# Image size for training
IMG_SIZE=640

# Batch size for training
BATCH_SIZE=16

# Experiment name prefix
EXPERIMENT_NAME="Classification-Experiment"

# Data split ratios (train/val/test must sum to <= 1.0)
VAL_SPLIT=0.1
TEST_SPLIT=0.1

# Comprehensive tuning configuration.
# Enable tuning? 1 = yes (test multiple models), 0 = no (train single model).
ENABLE_TUNING=1

# Number of epochs for each tuning experiment.
TUNE_EPOCHS=100

# Hyperparameters file path (used for tuning).
HYPERPARAMS_FILE="hyperparameters.json"

# Maximum number of experiments to run during tuning.
# If less than total possible, random subset will be selected.
# Leave empty (or "") to run all experiments.
#MAX_EXPERIMENTS=3
MAX_EXPERIMENTS=""
# Example: MAX_EXPERIMENTS=10 to run only 10 random experiments.

# Resume tuning from previous progress?
# 1 = yes (load Tuning_Progress.json and skip completed experiments).
# 0 = no (start fresh tuning).
RESUME_TUNING=0

# Clean start mode (removes existing project directory)?
# 1 = yes (delete existing experiments before starting - WARNING: deletes all data!).
# 0 = no (keep existing experiments).
CLEAN_START=0

# Append timestamp to project directory name?
# 1 = yes (e.g., Experiments_20231216_143052).
# 0 = no (use project name as-is).
TIMESTAMP_POSTFIX=0

# ========================================================================
# STEP 2 CONFIGURATION - Evaluation and Metrics Aggregation
# ========================================================================

# Which experiments to evaluate
# Options: "tuning" (tuned models), "runs" (single runs), "all" (both)
EVAL_SUBSET="tuning"

# Which split to evaluate on
# Options: "test", "val"
EVAL_SPLIT="test"

# Output filename for evaluation results
EVAL_OUTPUT="EvaluationResults.csv"

# ========================================================================
# STEP 3 CONFIGURATION - Result Visualization
# ========================================================================

# Figure size (WxH)
VIZ_FIGSIZE="14x10"

# DPI for output image
VIZ_DPI=720

# ========================================================================
# STEP 4 CONFIGURATION - Multi-Trial Evaluation
# ========================================================================

# Path to prepared dataset for multi-trial
MULTITRIAL_DATASET="$OUTPUT_DIR"

# Number of independent trials to run
NUM_TRIALS=10

# Train/test split ratio for each trial (0.8 = 80% train, 20% test)
TRIAL_TRAIN_SPLIT=0.8

# Number of epochs for training in each trial
TRIAL_EPOCHS=100

# Batch size for trial training
TRIAL_BATCH_SIZE=16

# ========================================================================
# STEP 5 CONFIGURATION - Explainability (Gradient-Based Saliency)
# ========================================================================

# Choose a run name under the project to explain (overrides EXPL_WEIGHTS if set empty).
# Example: yolo11n-cls_VeryLowLR
EXPL_RUN="yolo11n-cls_VeryLowLR"

# Alternatively, point to a specific weights file to explain.
# Example: Experiments/Tuning/yolo11n-cls_Default/weights/best.pt
EXPL_WEIGHTS="Experiments/Tuning/yolo11n-cls_VeryLowLR/weights/best.pt"


# Device: cpu | cuda
EXPL_DEVICE="cpu"

# Maximum images to process.
EXPL_MAX_IMAGES=50

# Input directory for explainability (contains class subdirectories).
# Leave empty to use dataset path from run args.yaml.
# Example: "Lung Cancer Dataset YOLO/test" or full path.
EXPL_INPUT_DIR="Lung Cancer Dataset YOLO/test"

# Optional output directory for explainability outputs (defaults under Experiments/Explainability).
EXPL_OUTPUT=""

# Enable debug mode for explainability (1 = yes, 0 = no).
EXPL_DEBUG=1

# CAM variant to use for explainability.
# Choices: gradcam, gradcampp, xgradcam, eigencam, layercam, scorecam, ablationcam,
#          saliency, smoothgrad, guidedbackprop, integratedgradients, occlusion, gradxinput, all.
# Use 'all' to run explainability for every supported method in sequence.
EXPL_CAM_TYPE="gradcam"

# Figure parameters for explainability outputs.
# Size in inches WxH (e.g., 14x12). DPI controls resolution. font size controls text scaling.
EXPL_FIGSIZE="14x12"
EXPL_DPI=720
EXPL_FONTSIZE=16
# ========================================================================
# OPTIONAL: Conda Environment Activation
# ========================================================================

# Uncomment below if using conda virtual environment
 eval "$(conda shell.bash hook)"
 conda activate tf
 if [ $? -ne 0 ]; then
     echo "WARNING: Failed to activate conda environment. Using system Python..."
 fi

# ========================================================================
# EXECUTION
# ========================================================================

# Generate timestamp and determine actual project directory
if [ $TIMESTAMP_POSTFIX -eq 1 ]; then
    # Generate timestamp in YYYYMMDD_HHMMSS format
    timestamp=$(date +"%Y%m%d_%H%M%S")
    # Append timestamp to project directory
    ACTUAL_PROJECT_DIR="${PROJECT_DIR}_${timestamp}"
    echo "Timestamp mode enabled. Generated timestamp: $timestamp"
else
    ACTUAL_PROJECT_DIR="$PROJECT_DIR"
fi

echo "Using project directory: $ACTUAL_PROJECT_DIR"
echo ""

if [ $RUN_STEP_1 -eq 1 ]; then
    echo ""
    echo "========================================================================"
    echo "Step 1: Training and Hyperparameter Tuning"
    echo "========================================================================"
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

    if [ "$DATASET_CONFIG" != "" ]; then
        STEP1_ARGS+=("--datasetConfig" "$DATASET_CONFIG")
    fi

    if [ $ENABLE_TUNING -eq 1 ]; then
        STEP1_ARGS+=("--tune")
        STEP1_ARGS+=("--tuneEpochs" "$TUNE_EPOCHS")
        STEP1_ARGS+=("--hparamsFile" "$HYPERPARAMS_FILE")
    fi

    if [ "$MAX_EXPERIMENTS" != "" ]; then
        STEP1_ARGS+=("--maxExperiments" "$MAX_EXPERIMENTS")
    fi

    if [ $RESUME_TUNING -eq 1 ]; then
        STEP1_ARGS+=("--resume")
    fi

    if [ $CLEAN_START -eq 1 ]; then
        STEP1_ARGS+=("--clean")
    fi


    $PYTHON_CMD Step_1_Train.py "${STEP1_ARGS[@]}"

    if [ $? -ne 0 ]; then
        echo "ERROR: Step 1 failed!"
        exit 1
    fi
fi

if [ $RUN_STEP_2 -eq 1 ]; then
    echo ""
    echo "========================================================================"
    echo "Step 2: Evaluate All Experiments"
    echo "========================================================================"
    echo "Project:  $ACTUAL_PROJECT_DIR"
    echo "Subset:   $EVAL_SUBSET"
    echo "Split:    $EVAL_SPLIT"
    echo "Output:   $EVAL_OUTPUT"
    echo ""

    $PYTHON_CMD Step_2_Evaluate.py \
      --project "$ACTUAL_PROJECT_DIR" \
      --subset "$EVAL_SUBSET" \
      --split "$EVAL_SPLIT" \
      --output "$EVAL_OUTPUT"

    if [ $? -ne 0 ]; then
        echo "ERROR: Step 2 failed!"
        exit 1
    fi
fi

if [ $RUN_STEP_3 -eq 1 ]; then
    echo ""
    echo "========================================================================"
    echo "Step 3: Visualize Results"
    echo "========================================================================"
    echo "CSV File:  $ACTUAL_PROJECT_DIR/EvaluationResults.csv"
    echo "Figure:    $VIZ_FIGSIZE"
    echo "DPI:       $VIZ_DPI"
    echo ""

    $PYTHON_CMD Step_3_Visualize.py \
      --csv "$ACTUAL_PROJECT_DIR/EvaluationResults.csv" \
      --figsize "$VIZ_FIGSIZE" \
      --dpi "$VIZ_DPI"

    if [ $? -ne 0 ]; then
        echo "ERROR: Step 3 failed!"
        exit 1
    fi
fi

if [ $RUN_STEP_4 -eq 1 ]; then
    echo ""
    echo "========================================================================"
    echo "Step 4: Multi-Trial Robust Validation"
    echo "========================================================================"
    echo "Eval CSV:     $ACTUAL_PROJECT_DIR/EvaluationResults.csv"
    echo "Dataset:      $MULTITRIAL_DATASET"
    echo "Trials:       $NUM_TRIALS"
    echo "Train Split:  $TRIAL_TRAIN_SPLIT"
    echo "Epochs:       $TRIAL_EPOCHS"
    echo "Batch Size:   $TRIAL_BATCH_SIZE"
    echo ""

    $PYTHON_CMD Step_4_MultiTrial.py \
      --evalCsv "$ACTUAL_PROJECT_DIR/EvaluationResults.csv" \
      --dataset "$MULTITRIAL_DATASET" \
      --numTrials "$NUM_TRIALS" \
      --trainSplit "$TRIAL_TRAIN_SPLIT" \
      --epochs "$TRIAL_EPOCHS" \
      --batchSize "$TRIAL_BATCH_SIZE" \
      --seed "$RANDOM_SEED" \
      --output "$ACTUAL_PROJECT_DIR/MultiTrialResults_WithTraining"

    if [ $? -ne 0 ]; then
        echo "ERROR: Step 4 failed!"
        exit 1
    fi
fi

# ========================================================================
# STEP 5: Explainability execution
# ========================================================================

if [ "$RUN_STEP_5" -eq 1 ]; then
  echo
  echo "======================================================================="
  echo "Step 5: Explainability (Grad-CAM variants)"
  echo "======================================================================="
  echo "Project:     $ACTUAL_PROJECT_DIR"
  echo "Device:      $EXPL_DEVICE"
  echo "Max Images:  $EXPL_MAX_IMAGES"
  echo "Debug:       $EXPL_DEBUG"
  echo "CAM Type:    $EXPL_CAM_TYPE"
  echo "FigureSize:  $EXPL_FIGSIZE"
  echo "DPI:         $EXPL_DPI"
  echo "FontSize:    $EXPL_FONTSIZE"
  if [ -n "$EXPL_WEIGHTS" ]; then
    echo "Weights:     $EXPL_WEIGHTS"
  else
    echo "Run:         $EXPL_RUN"
  fi
  echo "Output dir:  $EXPL_OUTPUT"
  echo

  # If user selected 'all', run explainability for every supported cam type in sequence.
  CAM_METHODS=(gradcam gradcampp xgradcam eigencam layercam scorecam ablationcam saliency smoothgrad guidedbackprop integratedgradients occlusion gradxinput)

  run_one() {
    local cam=$1
    if [ -n "$EXPL_WEIGHTS" ]; then
      CMD=("$PYTHON_CMD" Step_5_Explainability.py --weights "$EXPL_WEIGHTS" --device "$EXPL_DEVICE" --maxImages "$EXPL_MAX_IMAGES" --camType "$cam" --figsize "$EXPL_FIGSIZE" --dpi "$EXPL_DPI" --fontSize "$EXPL_FONTSIZE")
      if [ -n "$EXPL_INPUT_DIR" ]; then
        CMD+=(--inputDir "$EXPL_INPUT_DIR")
      fi
    else
      CMD=("$PYTHON_CMD" Step_5_Explainability.py --project "$ACTUAL_PROJECT_DIR" --run "$EXPL_RUN" --device "$EXPL_DEVICE" --maxImages "$EXPL_MAX_IMAGES" --camType "$cam" --figsize "$EXPL_FIGSIZE" --dpi "$EXPL_DPI" --fontSize "$EXPL_FONTSIZE")
      if [ -n "$EXPL_INPUT_DIR" ]; then
        CMD+=(--inputDir "$EXPL_INPUT_DIR")
      else
        CMD+=(--split test)
      fi
    fi
    if [ $EXPL_DEBUG -eq 1 ]; then
      CMD+=(--debug)
    fi
    if [ -n "$EXPL_OUTPUT" ]; then
      CMD+=(--outputDir "$EXPL_OUTPUT")
    fi

    echo "Running explainability for camType=$cam..."
    "${CMD[@]}"
    if [ $? -ne 0 ]; then
      echo "WARNING: explainability failed for camType=$cam. Continuing to next method."
    fi
  }

  if [ "$EXPL_CAM_TYPE" = "all" ]; then
    for method in "${CAM_METHODS[@]}"; do
      run_one "$method"
    done
  else
    # Single selected method.
    run_one "$EXPL_CAM_TYPE"
  fi
 fi

echo ""
echo "========================================================================"
echo "All steps completed successfully!"
echo "========================================================================"
echo ""
echo "Results saved to: $PROJECT_DIR"
echo ""
echo "Generated files:"
echo "   - EvaluationResults.csv - Metrics for all experiments"
echo "   - BubblePlot.png - Visualization of model vs config performance"
echo "   - MultiTrialResults_WithTraining/ - Robust validation results"
echo "   - Explainability/ - Grad-CAM / Guided Grad-CAM overlays and CSVs (if run)"
echo ""
echo "Next steps:"
echo "   1. Review EvaluationResults.csv for best model"
echo "   2. View BubblePlot.png for visual performance comparison"
echo "   3. Analyze MultiTrialResults_WithTraining for robustness"
echo "   4. Inspect Experiments/Explainability/ for interpretation overlays and CSVs"
echo ""
