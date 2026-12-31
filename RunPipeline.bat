@echo off
REM ========================================================================
REM Complete Classification Pipeline Launcher.
REM ========================================================================
REM This script runs the complete workflow for image classification:
REM   Step 0: Generate dataset config.
REM   Step 1: Train/Tune YOLO classification models (YOLO26, YOLO11, YOLO12 scratch, YOLOv8).
REM   Step 2: Evaluate all experiments.
REM   Step 3: Visualize results.
REM   Step 4: Multi-trial robust validation.
REM   Step 5: Explainability (e.g. Grad-CAM).
REM   Step 6: Robustness testing (perturbations & corruption sweeps).
REM   Step 7: Compression & latency benchmarking (quantization/pruning).
REM   Step 8: Active Learning simulation / selection workflows.
REM   Step 9: Domain Adaptation (fine-tune on target dataset).
REM  Step 10: Fairness & subgroup analysis (group metrics, disparity).
REM  Step 11: Drift Detection (data distribution shift detection).
REM  Step 12: Model Calibration (temperature scaling, Platt, isotonic).
REM  Step 13: Federated Learning & Privacy (federated rounds, DP accounting).
REM  Step 14: Continual Learning (incremental updates, forgetting metrics).
REM Works with ANY image classification dataset - not limited to IQ-OTHNCCD.
REM Edit the CONFIGURATION section below to customize all parameters.
REM ========================================================================

setlocal enabledelayedexpansion

REM Use current working directory as repository root (do NOT change directory).
set "REPO_ROOT=%cd%"

echo "Repository root (REPO_ROOT) = %REPO_ROOT%"

REM Prefer a local venv if present, otherwise use python on PATH.
if exist "%REPO_ROOT%\venv\Scripts\python.exe" (
    set "PYTHON_CMD=%REPO_ROOT%\venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "PYTHON_CMD=python"
    ) else (
        set "PYTHON_CMD=python"
    )
)

REM Ensure repo root is on PYTHONPATH for imports.
set "PYTHONPATH=%REPO_ROOT%;%PYTHONPATH%"

REM Show help if requested.
if "%~1"=="--help" (
    echo.
    echo "Complete-YOLO-Classification-Pipeline-Launcher - Launcher help."
    echo.
    echo "Usage:"
    echo "  RunPipeline.bat            Run the pipeline using settings in this file."
    echo "  RunPipeline.bat --help     Show this help message and exit."
    echo.
    echo "Common options (edit directly in this file):"
    echo "  RUN_STEP_0..14    Enable (1) or disable (0) each pipeline step."
    echo "  DATASET_PATH     Path to your dataset (required for Step 1)."
    echo "  PROJECT_DIR      Where experiment outputs are written."
    echo "  DRY_RUN=1        Print the pre-flight summary and exit without running any step."
    echo "  LIST_MODELS=1    List parsed models from ModelsToTest.json and exit (useful for CI)."
    echo "  LIST_HPARAMS=1   List hyperparameter sets and their 'active' flags from hyperparameters-yolo.json and exit."
    echo "  INCLUDE_INACTIVE=1  Include hyperparameter sets marked inactive during tuning (equivalent to --includeInactive)."
    echo.
    goto :eof
)
if "%~1"=="-h" (
    echo.
    echo "Complete-YOLO-Classification-Pipeline-Launcher - Launcher help."
    echo.
    echo "Usage:"
    echo "  RunPipeline.bat            Run the pipeline using settings in this file."
    echo "  RunPipeline.bat --help     Show this help message and exit."
    echo.
    echo "Common options (edit directly in this file):"
    echo "  RUN_STEP_0..14   Enable (1) or disable (0) each pipeline step."
    echo "  DATASET_PATH     Path to your dataset (required for Step 1)."
    echo "  PROJECT_DIR      Where experiment outputs are written."
    echo "  DRY_RUN=1        Print commands but do not execute them."
    echo "  LIST_MODELS=1    List parsed models from ModelsToTest.json and exit (useful for CI)."
    echo "  LIST_HPARAMS=1   List hyperparameter sets and their 'active' flags from hyperparameters-yolo.json and exit."
    echo "  INCLUDE_INACTIVE=1  Include hyperparameter sets marked inactive during tuning (equivalent to --includeInactive)."
    echo.
    goto :eof
)

REM If user requested to only list models, run the training script in list mode and exit.
if "%~1"=="--listModels" (
    echo.
    echo "Listing models from ModelsToTest.json (via Step_1_Train.py)."
    "%PYTHON_CMD%" Step_1_Train.py --modelsFile "%~dp0ModelsToTest.json" --listModels
    exit /b %errorlevel%
)

if "%~1"=="--listHparams" (
    echo.
    echo "Listing hyperparameter sets from hyperparameters-yolo.json (via Step_1_Train.py)."
    "%PYTHON_CMD%" Step_1_Train.py --hparamsFile "%~dp0hyperparameters-yolo.json" --listHparams
    exit /b %errorlevel%
)
REM If environment variable LIST_MODELS=1 was set, run the listing action and exit early.
if "%LIST_MODELS%"=="1" (
    echo.
    echo "LIST_MODELS=1 detected - listing models from ModelsToTest.json (via Step_1_Train.py)."
    "%PYTHON_CMD%" Step_1_Train.py --modelsFile "%~dp0ModelsToTest.json" --listModels
    exit /b %errorlevel%
)

REM If environment variable LIST_HPARAMS=1 was set, run listing action and exit early.
if "%LIST_HPARAMS%"=="1" (
    echo.
    echo "LIST_HPARAMS=1 detected - listing hyperparameter sets (via Step_1_Train.py)."
    "%PYTHON_CMD%" Step_1_Train.py --hparamsFile "%~dp0hyperparameters-yolo.json" --listHparams
    exit /b %errorlevel%
)

REM Beginner-friendly guidance (matches RunPipeline.sh).
echo.
echo "NOTE: Edit this file to configure which steps to run and dataset paths."
echo "To enable a step set RUN_STEP_1=1 (or RUN_STEP_2..RUN_STEP_14) near the top of this file."
echo "For timestamped runs set TIMESTAMP_POSTFIX=1. For a clean start set STEP1_CLEAN_START=1 (WARNING: deletes old results!)."
echo.

REM ========================================================================
REM PIPELINE EXECUTION CONTROL - Set to 1 to enable, 0 to disable.
REM ========================================================================
REM Enable Step 0 (generate dataset config)? 1 = yes, 0 = no.
set "RUN_STEP_0=1"
REM Enable Step 1 (training/tuning)? 1 = yes, 0 = no.
set "RUN_STEP_1=0"
REM Enable Step 2 (evaluation)? 1 = yes, 0 = no.
set "RUN_STEP_2=0"
REM Enable Step 3 (visualization)? 1 = yes, 0 = no.
set "RUN_STEP_3=0"
REM Enable Step 4 (multi-trial)? 1 = yes, 0 = no.
set "RUN_STEP_4=0"
REM Enable Step 5 (explainability)? 1 = yes, 0 = no.
set "RUN_STEP_5=0"
REM Enable Step 6 (robustness)? 1 = yes, 0 = no.
set "RUN_STEP_6=0"
REM Enable Step 7 (compression/latency)? 1 = yes, 0 = no.
set "RUN_STEP_7=0"
REM Enable Step 8 (active learning)? 1 = yes, 0 = no.
set "RUN_STEP_8=0"
REM Enable Step 9 (domain adaptation)? 1 = yes, 0 = no.
set "RUN_STEP_9=0"
REM Enable Step 10 (fairness)? 1 = yes, 0 = no.
set "RUN_STEP_10=0"
REM Enable Step 11 (drift detection)? 1 = yes, 0 = no.
set "RUN_STEP_11=0"
REM Enable Step 12 (model calibration)? 1 = yes, 0 = no.
set "RUN_STEP_12=0"
REM Enable Step 13 (federated learning and privacy)? 1 = yes, 0 = no.
set "RUN_STEP_13=0"
REM Enable Step 14 (continual learning)? 1 = yes, 0 = no.
set "RUN_STEP_14=0"

REM Dry-run flag: set to 1 to print the pre-flight summary and exit without executing any step.
if not defined DRY_RUN set "DRY_RUN=0"

REM List models preflight flag: set to 1 to list parsed models and exit.
set "LIST_MODELS=0"

REM List hyperparameter sets preflight flag: set to 1 to list hparams and exit.
set "LIST_HPARAMS=0"

REM Pause-on-error behavior: when 1, the launcher will pause interactively before
REM exiting on an error (useful when double-clicking the script).
REM Set to 0 to exit immediately on errors (useful for CI / unattended runs).
set "PAUSE_ON_ERROR=1"

REM ========================================================================
REM COMMON CONFIGURATION.
REM ========================================================================

REM Dataset path - works with any image classification dataset.
REM Examples:
REM   "path/to/your/dataset"
REM   "path/to/cifar10"
REM   "medical_images"
REM Set DATASET_PATH to your dataset root before running Step 1.
set "DATASET_PATH=path/to/your/Dataset"

REM Dataset configuration file (use template or one of the sample configs in the repo).
set "DATASET_CONFIG=path/to/your/DatasetConfig.json"

REM Output directory for prepared YOLO format dataset.
set "OUTPUT_DIR=path/to/your/Dataset-YOLO"

REM Optional Step 0 (Generate dataset config) settings (Args: --dataset, --output, --splits, --minSamples, --description, --preSplitNames, --dpi)
REM e.g.: "%DATASET_PATH%/DatasetConfig.json"
set "STEP0_OUTPUT="
REM e.g.: "train=0.8,val=0.1,test=0.1"
set "STEP0_SPLITS="
REM Minimum samples per class when preparing splits (integer or empty)
set "STEP0_MIN_SAMPLES="
REM Optional description to embed in generated dataset config
set "STEP0_DESCRIPTION="
REM Optional comma-separated names of pre-existing split folders inside the dataset (default: train,val,test)
set "STEP0_PRE_SPLIT_NAMES="
REM DPI for any saved figures from Step 0 (defaults to 720)
set "STEP0_DPI=720"

REM Append timestamp to project directory name?
REM 1 = yes (e.g., Experiments_20231216_143052).
REM 0 = no (use project name as-is).
set "TIMESTAMP_POSTFIX=0"

REM Project directory where all results will be saved.
set "PROJECT_DIR=path/to/your/Experiments"

REM ========================================================================
REM STEP 1 CONFIGURATION - Training and Hyperparameter Tuning.
REM ========================================================================

REM YOLO model architecture.
REM Options: any classification-capable identifier — pretrained YOLO26/YOLO11/YOLOv8 -cls.pt weights, YOLO12 -cls.yaml scratch configs, bare stems (auto-resolved), or local .pt paths.
set "STEP1_MODEL=yolo26n-cls.pt"

REM Training epochs for standard training.
set "STEP1_EPOCHS=5"

REM Image size for training (square side length in pixels).
set "STEP1_IMG_SIZE=640"

REM Batch size for training.
set "STEP1_BATCH_SIZE=16"

REM Experiment name prefix (used as run name under the project folder).
set "STEP1_EXPERIMENT_NAME=Classification-Experiment"

REM Data split ratios (validation / test). Values are fractions (0.0-1.0).
set "STEP1_VAL_SPLIT=0.1"
set "STEP1_TEST_SPLIT=0.1"

REM Dataset balancing options (Step_1 Args: --balanceDataset, --balanceMethod, --minSamplesPerClass, --balanceTarget)
set "STEP1_BALANCE_DATASET=0"
set "STEP1_BALANCE_METHOD=duplication"
set "STEP1_MIN_SAMPLES_PER_CLASS="
set "STEP1_BALANCE_TARGET=max"

REM Tuning options.
set "STEP1_ENABLE_TUNING=1"
set "STEP1_TUNE_EPOCHS=5"
set "STEP1_HYPERPARAMS_FILE=hyperparameters-yolo.json"
set "STEP1_INCLUDE_INACTIVE=0"
set "STEP1_MAX_EXPERIMENTS=3"
set "STEP1_RESUME_TUNING=0"
set "STEP1_CLEAN_START=0"

REM CUDA and other runtime flags.
set "STEP1_CUDA=0"
set "STEP1_SAVE_PREDICTIONS=0"
set "STEP1_MODELS_FILE=ModelsToTest.json"

REM ========================================================================
REM STEP 2 CONFIGURATION - Evaluation and Metrics Aggregation.
REM ========================================================================

REM Which subset of experiments to evaluate. Options: "tuning" | "runs" | "all".
set "STEP2_EVAL_SUBSET=tuning"

REM Which split to evaluate on (test or val).
set "STEP2_EVAL_SPLIT=test"

REM Output filename for aggregated evaluation results.
set "STEP2_EVAL_OUTPUT=EvaluationResults.csv"

REM Fail-fast: 1 = stop on first failure during evaluation, 0 = continue.
set "STEP2_EVAL_FAIL_FAST=0"

REM Directory where evaluation figures will be saved.
set "STEP2_EVAL_FIGURES_DIR=EvaluationFigures"

REM Additional evaluation visualization and flags (heavy analyses, export failures, ECE)
set "STEP2_EVAL_HEAVY=0"
set "STEP2_EVAL_EXPORT_FAILURES=0"
set "STEP2_EVAL_ECE=0"
set "STEP2_MULTITRIAL_REEVAL_ONLY=0"

REM ========================================================================
REM STEP 3 CONFIGURATION - Result Visualization.
REM ========================================================================

REM Optional CSV input override for visualization (if empty uses project Step2 default).
set "STEP3_VIZ_CSV="

REM Optional output path for visualization bubble plot.
set "STEP3_VIZ_OUTPUT="

REM Figure size (width x height in inches, e.g. 14x10).
set "STEP3_VIZ_FIGSIZE=14x10"

REM DPI for output image (controls resolution).
set "STEP3_VIZ_DPI=720"

REM ========================================================================
REM STEP 4 CONFIGURATION - Multi-Trial Evaluation.
REM ========================================================================

REM Path to prepared dataset for multi-trial (defaults to OUTPUT_DIR).
set "STEP4_DATASET=%OUTPUT_DIR%"

REM Optional override of evaluation CSV used as input for multi-trial.
set "STEP4_EVALCSV="

REM Number of independent trials to run.
set "STEP4_NUM_TRIALS=3"

REM Train split ratio for each trial (e.g., 0.8 means 80% train).
set "STEP4_TRAIN_SPLIT=0.8"

REM Number of epochs for each trial's training.
set "STEP4_EPOCHS=4"

REM Batch size for trial training.
set "STEP4_BATCH_SIZE=16"

REM Output directory for multi-trial results (defaults to ACTUAL_PROJECT_DIR if empty).
set "STEP4_OUTPUT="

REM ========================================================================
REM STEP 5 CONFIGURATION - Explainability (Grad-CAM variants).
REM ========================================================================

REM Choose a run name under the project to explain (overrides EXPL_WEIGHTS if set). Leave empty to auto-discover runs.
set "STEP5_EXPL_RUN="

REM Alternatively, point to a specific weights file to explain (absolute or relative path).
set "STEP5_EXPL_WEIGHTS="

REM Device to run explainability on: cpu | cuda.
set "STEP5_EXPL_DEVICE=cpu"

REM Maximum number of images to process for explainability outputs.
set "STEP5_EXPL_MAX_IMAGES=5"

REM Image size for explainability (maps to --imgSize).
set "STEP5_EXPL_IMG_SIZE=640"

REM Balance classes when selecting images for explanation? 1 = yes, 0 = no.
set "STEP5_EXPL_BALANCED=1"

REM Optional output directory for explainability results (defaults under project Step5 folder).
set "STEP5_EXPL_OUTPUT="

REM Optional input directory containing class subdirectories for explainability. Leave empty to use run dataset.
set "STEP5_EXPL_INPUT_DIR="

REM CAM variant to use for explainability. Use "all" to run all supported CAM variants in sequence.
set "STEP5_EXPL_CAM_TYPE=gradcam"

REM Figure parameters: size (WxH inches), DPI (resolution), and font size for text overlays.
set "STEP5_EXPL_FIGSIZE=14x12"
set "STEP5_EXPL_DPI=720"
set "STEP5_EXPL_FONTSIZE=16"

REM Additional explainability options mapped to Args.py (alpha blending, number top features, contrast flag).
set "STEP5_EXPL_ALPHA=0.45"
set "STEP5_EXPL_TOPN=20"
set "STEP5_EXPL_CONTRAST=0"

REM ========================================================================
REM STEP 6 CONFIGURATION - Robustness (perturbation testing).
REM ========================================================================

REM Description: Runs the model across a set of perturbations and multiple levels.
REM Path to prepared dataset for robustness testing (default: OUTPUT_DIR).
set "STEP6_DATASET=%OUTPUT_DIR%"

REM Optional: specific model/run to evaluate for robustness (path or project-run name). Leave empty to auto-discover runs under Step4-MultiTrial.
set "STEP6_MODEL="

REM Comma-separated perturbations to apply (supported by Step_6_Robustness.py).
set "STEP6_PERTURBATIONS=all"

REM Comma-separated levels for the perturbations above (scale/strength values or discrete levels).
set "STEP6_LEVELS=0.1,0.25,0.5,0.75,1.0"

REM Batch size used during robustness evaluation.
set "STEP6_BATCH=32"

REM Maximum number of samples to evaluate (useful to limit runtime for large datasets).
set "STEP6_MAXSAMPLES=500"

REM DPI for any generated figures (higher -> larger image resolution).
set "STEP6_DPI=720"

REM ========================================================================
REM STEP 7 CONFIGURATION - Compression and latency benchmarking.
REM ========================================================================

REM Optional: specific model to compress/evaluate (path or run). Leave empty to auto-discover runs under Step4-MultiTrial.
set "STEP7_MODEL="

REM Compression method to test (e.g. quantize, prune). Use 'all' to run all supported methods.
set "STEP7_METHOD=all"

REM Comma-separated compression levels or ratios to test.
set "STEP7_LEVELS=all"

REM Number of runs/repeats for latency benchmarking (higher -> more stable timing).
set "STEP7_RUNS=25"

REM DPI for any figures produced by compression/latency analyses.
set "STEP7_DPI=720"

REM ========================================================================
REM STEP 8 CONFIGURATION - Active Learning (simulation).
REM ========================================================================

REM Path to unlabeled pool used for active learning. Leave empty to disable unlabeled pool override.
set "STEP8_UNLABELED="

REM Model to use for scoring/selecting candidates during active learning.
set "STEP8_MODEL="

REM Number of active learning iterations to simulate.
set "STEP8_ITERATIONS=3"

REM Batch size of labeled samples to add per iteration.
set "STEP8_BATCH=10"

REM Number of samples to select each active-learning selection step.
set "STEP8_SELECTBATCH=8"

REM Number of classes in the dataset (used for certain selection heuristics).
set "STEP8_NUMCLASSES=3"

REM DPI for visual outputs produced by active learning scripts.
set "STEP8_DPI=720"

REM Candidate multiplier controls how many candidate samples are scored per selection (larger -> more diversity).
set "STEP8_CANDIDATE_MULTIPLIER=5"

REM Enable diversity sampling heuristics (0 = disabled, 1 = enabled).
set "STEP8_DIVERSITY_SAMPLING=0"

REM Number of clusters to use for diversity-based selection (if clustering enabled).
set "STEP8_CLUSTER_COUNT=10"

REM Auto ingest labeled results after selection? 1 = yes, 0 = no.
set "STEP8_AUTO_INGEST=0"

REM Path to a signal file used to trigger ingestion (used with auto-ingest flows).
set "STEP8_INGEST_SIGNAL_PATH=%~dp0ingest.signal"

REM Folder where ingested labeled samples are saved (used by ingestion workflows).
set "STEP8_INGEST_LABELED_FOLDER=%~dp0IngestedLabels"

REM Timeout (seconds) to wait for ingestion signals or processes.
set "STEP8_INGEST_TIMEOUT=86400"

REM Continue on partial ingestion? 1 = yes (proceed even if some items failed ingestion), 0 = no.
set "STEP8_CONTINUE_ON_PARTIAL=0"

REM Thresholds and weights for simulated benefit calculations (used by some AL strategies).
set "STEP8_BENEFIT_THRESHOLD=0.4"
set "STEP8_BENEFIT_WEIGHT_CLUSTER=0.4"

REM ========================================================================
REM STEP 9 CONFIGURATION - Domain Adaptation.
REM ========================================================================

REM Source model path (optional) used as a starting point for domain adaptation.
set "STEP9_SOURCE_MODEL="

REM Source dataset path (optional) if adaptation involves reusing source data.
set "STEP9_SOURCE_DATA="

REM Target dataset path for adaptation (required for adaptation runs).
set "STEP9_TARGET_DATA="

REM Number of epochs to run when fine-tuning for domain adaptation.
set "STEP9_EPOCHS=5"

REM Batch size for adaptation training.
set "STEP9_BATCH=8"

REM Image size for adaptation training/validation.
set "STEP9_IMGSZ=224"

REM DPI for any adaptation plots.
set "STEP9_DPI=720"

REM ========================================================================
REM STEP 10 CONFIGURATION - Fairness and subgroup analysis.
REM ========================================================================

REM Predictions CSV to use for fairness analysis. Leave empty to auto-discover prediction CSVs under the project runs.
set "STEP10_PREDICTIONS="

REM DPI for fairness analysis plots.
set "STEP10_DPI=720"

REM ========================================================================
REM STEP 11 CONFIGURATION - Drift Detection.
REM ========================================================================

REM Path to predictions CSV used as the current dataset for drift detection. Leave empty to auto-discover prediction CSVs under the project runs.
set "STEP11_PREDICTIONS="

REM Optional baseline predictions CSV. Leave empty to synthesize baseline from current.
set "STEP11_BASELINE="

REM Drift metric: psi | jsd | kl.
set "STEP11_METRIC=psi"

REM Action threshold (watch will be derived as half unless defaults used by metric).
set "STEP11_THRESHOLD=0.1"

REM Maximum number of samples to use when computing drift metrics (limits runtime/memory).
set "STEP11_MAXSAMPLES=1000"

REM DPI for any figures produced by the drift detection step.
set "STEP11_DPI=720"

REM ========================================================================
REM STEP 12 CONFIGURATION - Model Calibration.
REM ========================================================================

REM Predictions CSV to use for calibration. Leave empty to auto-discover prediction CSVs under the project runs.
set "STEP12_PREDICTIONS="

REM Method: "temperature", "platt", "isotonic", "histogram", "beta", "none", or "" for all.
set "STEP12_METHOD=temperature"

REM Fraction to hold out for validation when fitting calibrators (0.0-1.0).
set "STEP12_VALFRACTION=0.2"

REM Maximum number of prediction samples to use when fitting calibrators.
set "STEP12_MAXSAMPLES=20000"

REM DPI for any calibration figures.
set "STEP12_DPI=720"

REM ========================================================================
REM STEP 13 CONFIGURATION - Federated Learning and Privacy.
REM ========================================================================

REM Path to a directory containing per-client dataset folders (each client folder holds class subfolders).
REM Required for real federated evaluation; leave empty to run the reporting scaffold only.
set "STEP13_CLIENTS_DIR="

REM Number of federated aggregation rounds to simulate/report.
set "STEP13_ROUNDS=5"

REM Number of local epochs per client per round (informational).
set "STEP13_LOCAL_EPOCHS=1"

REM Optional base model weights used as the seed for federated updates (empty = discover the best model from Step 2 outputs).
set "STEP13_MODEL="

REM Enable differential privacy accounting? 1 = yes (adds --dp with the epsilon/delta below), 0 = no.
set "STEP13_DP=0"

REM Per-round epsilon to report when differential privacy accounting is enabled.
set "STEP13_EPSILON=1.0"

REM Delta parameter for differential privacy accounting (reported when accounting is enabled).
set "STEP13_DELTA=1e-5"

REM Maximum number of samples to evaluate per client (bounds runtime on large client datasets).
set "STEP13_MAX_SAMPLES=500"

REM Optional output folder override (empty = <project>/Step13/<run>).
set "STEP13_OUTPUT="

REM ========================================================================
REM STEP 14 CONFIGURATION - Continual Learning.
REM ========================================================================

REM Path to base model weights to continually update (empty = simulation mode).
set "STEP14_MODEL="

REM Optional path to a folder of sequential batch subfolders representing the data stream (empty = simulated stream).
set "STEP14_STREAM_DIR="

REM Continual learning strategy to apply: fineTune | replay | ewc.
set "STEP14_STRATEGY=replay"

REM Maximum number of examples retained in the replay buffer (strategy: replay).
set "STEP14_REPLAY_SIZE=200"

REM Maximum number of incremental updates (batches) to process from the stream.
set "STEP14_UPDATES=10"

REM When simulating, the number of sequential batches generated for the synthetic stream.
set "STEP14_STREAM_BATCHES=10"

REM When simulating, the number of samples per synthetic stream batch.
set "STEP14_BATCH_SIZE=32"

REM Run a simulation of continual learning instead of actual model updates? 1 = yes (adds --simulate), 0 = no.
set "STEP14_SIMULATE=1"

REM Optional output folder override (empty = <project>/Step14/<run>).
set "STEP14_OUTPUT="

REM ========================================================================
REM EXECUTION.
REM ========================================================================

REM Generate timestamp and determine actual project directory.
REM If TIMESTAMP_POSTFIX=1 then append a timestamp (YYYYMMDD_HHMMSS) to PROJECT_DIR.
REM This mirrors the logic in RunPipeline.sh but uses Windows tooling to produce the timestamp.
if "%TIMESTAMP_POSTFIX%"=="1" (
    REM Generate timestamp in YYYYMMDD_HHMMSS format using PowerShell.
    for /f "usebackq delims=" %%t in (`powershell -NoProfile -Command "Get-Date -Format 'yyyyMMdd_HHmmss'"`) do set "timestamp=%%t"
    REM Append timestamp to project directory name.
    set "ACTUAL_PROJECT_DIR=%PROJECT_DIR%_%timestamp%"
    echo "Timestamp mode enabled. Generated timestamp: %timestamp%"
) else (
    set "ACTUAL_PROJECT_DIR=%PROJECT_DIR%"
)

echo "Using project directory: %ACTUAL_PROJECT_DIR%"
echo

REM Show a short pre-flight summary before execution.
echo.
echo "--------------------- Pre-flight summary."
echo "Dataset path:    %DATASET_PATH%"
echo "Dataset config:  %DATASET_CONFIG%"
echo "Output dir:      %OUTPUT_DIR%"
echo "Project dir:     %PROJECT_DIR%"
echo "Steps enabled:    RUN1=%RUN_STEP_1% RUN2=%RUN_STEP_2% RUN3=%RUN_STEP_3% RUN4=%RUN_STEP_4% RUN5=%RUN_STEP_5% RUN6=%RUN_STEP_6% RUN7=%RUN_STEP_7% RUN8=%RUN_STEP_8% RUN9=%RUN_STEP_9% RUN10=%RUN_STEP_10% RUN11=%RUN_STEP_11% RUN12=%RUN_STEP_12% RUN13=%RUN_STEP_13% RUN14=%RUN_STEP_14%"
echo "List models:     %LIST_MODELS%"
echo "-----------------------------------------------------------------------"

REM NOTE FOR BEGINNERS: The values above are the options the script will use.
REM  - If DATASET_PATH is not correct, Step 1 (training) will fail. Double-check the folder exists.
REM  - OUTPUT_DIR may be created or overwritten by Step 1 when preparing the dataset.
REM  - PROJECT_DIR is where you will find results like EvaluationResults.csv and model weights.

REM Check whether dataset path exists and warn the user.
if not exist "%DATASET_PATH%" (
    echo.
    echo "WARNING: The configured DATASET_PATH does NOT exist:"
    echo "  %DATASET_PATH%"
    echo "Please set the correct DATASET_PATH in this file before running Step 1."
    set /p CONTINUE="Type C then Enter to cancel, or press Enter to continue anyway: "
    if /I "%CONTINUE%"=="C" (
        echo "Aborting per user request."
        exit /b 1
    )
) else (
    echo "DATASET_PATH found: %DATASET_PATH%"
)

REM Notify about OUTPUT_DIR and STEP1_CLEAN_START implications.
if exist "%OUTPUT_DIR%" (
    if "%STEP1_CLEAN_START%"=="1" (
        echo.
        echo "NOTE: STEP1_CLEAN_START=1 - existing Output directory will be removed when Step 1 runs: %OUTPUT_DIR%"
    ) else (
        echo.
        echo "NOTE: OUTPUT_DIR already exists and may be reused/overwritten: %OUTPUT_DIR%"
        echo "If you want a fresh start, set STEP1_CLEAN_START=1 at the top of this file."
    )
) else (
    echo "OUTPUT_DIR does not exist yet and will be created when needed: %OUTPUT_DIR%"
)

REM Quick check for core Python packages (detailed environment check).
echo.
echo "Environmental check: Python and core libraries."
python -c "import sys, torch, ultralytics, matplotlib, pandas, sklearn, numpy; print(f'Python version: {sys.version}'); print(f'Torch version: {torch.__version__}'); print(f'ultralytics version: {ultralytics.__version__}'); print(f'Matplotlib version: {matplotlib.__version__}'); print(f'Pandas version: {pandas.__version__}'); print(f'Scikit-learn version: {sklearn.__version__}')"
if errorlevel 1 (
    echo "WARNING: One or more core Python packages failed to import. Ensure your environment is set up correctly (see README.md)."
    set /p CONTINUE="Type C then Enter to cancel, or press Enter to continue anyway: "
    if /I "%CONTINUE%"=="C" (
        echo "Aborting per user request."
        exit /b 1
    )
)

REM Build flag strings.
set "maybeHeavy="
if %STEP2_EVAL_HEAVY%==1 set "maybeHeavy=%maybeHeavy% --heavy"
if %STEP2_EVAL_EXPORT_FAILURES%==1 set "maybeHeavy=%maybeHeavy% --exportFailures"
if %STEP2_EVAL_ECE%==1 set "maybeHeavy=%maybeHeavy% --ece"
set "maybeReevalOnly="
if %STEP2_MULTITRIAL_REEVAL_ONLY%==1 set "maybeReevalOnly=--reevalOnly"

REM If DRY_RUN set, do not execute the following commands; exit after printing summaries.
if "%DRY_RUN%"=="1" (
    echo "DRY_RUN=1 set - exiting after printing command summaries."
    exit /b 0
)

if !RUN_STEP_0! equ 1 (
        echo.
        echo "========================================================================"
        echo "Step 0: Generate dataset config (DatasetConfig.json)."
        echo "========================================================================"
        echo "Dataset:    !DATASET_PATH!"
        echo "Output:     !STEP0_OUTPUT!"
        if "%DRY_RUN%"=="0" (
            set "CMD=%PYTHON_CMD% Step_0_GenerateConfig.py --dataset "!DATASET_PATH!""
            if not "!STEP0_OUTPUT!"=="" (
                set "CMD=!CMD! --output "!STEP0_OUTPUT!""
            ) else (
                set "CMD=!CMD! --output "!DATASET_PATH!\DatasetConfig.json""
            )
            if not "!STEP0_SPLITS!"=="" set "CMD=!CMD! --splits "!STEP0_SPLITS!""
            if not "!STEP0_MIN_SAMPLES!"=="" set "CMD=!CMD! --minSamples !STEP0_MIN_SAMPLES!"
            if not "!STEP0_DESCRIPTION!"=="" set "CMD=!CMD! --description "!STEP0_DESCRIPTION!""
            if not "!STEP0_PRE_SPLIT_NAMES!"=="" set "CMD=!CMD! --preSplitNames "!STEP0_PRE_SPLIT_NAMES!""
            if not "!STEP0_DPI!"=="" set "CMD=!CMD! --dpi !STEP0_DPI!"
            echo "Running: !CMD!"
            cmd /c !CMD!
        )
    )

if !RUN_STEP_1! equ 1 (
        echo.
        echo "========================================================================"
        echo "Step 1: Training and Hyperparameter Tuning."
        echo "========================================================================"
        echo "NOTE: Step 1 will prepare the YOLO-format dataset in the Output dir and may overwrite files there."
        echo "Dataset:        !DATASET_PATH!"
        echo "Model:          !STEP1_MODEL!"
        echo "Epochs:         !STEP1_EPOCHS!"
        echo "Output:         !OUTPUT_DIR!"
        echo "Tuning Enabled: !STEP1_ENABLE_TUNING!"
        echo.

        REM Build the python command in a variable to avoid complex inline conditionals.
        if "!DATASET_CONFIG!" neq "" (
            set "CMD=%PYTHON_CMD% Step_1_Train.py --dataset "!DATASET_PATH!" --datasetConfig "!DATASET_CONFIG!" --outputDatasetDir "!OUTPUT_DIR!" --model !STEP1_MODEL! --epochs !STEP1_EPOCHS! --imgsz !STEP1_IMG_SIZE! --batch !STEP1_BATCH_SIZE! --project "!ACTUAL_PROJECT_DIR!" --name "!STEP1_EXPERIMENT_NAME!" --valSplit !STEP1_VAL_SPLIT! --testSplit !STEP1_TEST_SPLIT!"
        ) else (
            set "CMD=%PYTHON_CMD% Step_1_Train.py --dataset "!DATASET_PATH!" --outputDatasetDir "!OUTPUT_DIR!" --model !STEP1_MODEL! --epochs !STEP1_EPOCHS! --imgsz !STEP1_IMG_SIZE! --batch !STEP1_BATCH_SIZE! --project "!ACTUAL_PROJECT_DIR!" --name "!STEP1_EXPERIMENT_NAME!" --valSplit !STEP1_VAL_SPLIT! --testSplit !STEP1_TEST_SPLIT!"
        )

        REM Append balance-related flags.
        if !STEP1_BALANCE_DATASET! equ 1 (
            set "CMD=!CMD! --balanceDataset --balanceMethod !STEP1_BALANCE_METHOD!"
            if not "!STEP1_MIN_SAMPLES_PER_CLASS!"=="" set "CMD=!CMD! --minSamplesPerClass !STEP1_MIN_SAMPLES_PER_CLASS!"
            if not "!STEP1_BALANCE_TARGET!"=="" set "CMD=!CMD! --balanceTarget !STEP1_BALANCE_TARGET!"
        )

        REM Append optional flags based on configuration.
        if "!STEP1_ENABLE_TUNING!"=="1" (
            set "CMD=!CMD! --tune --tuneEpochs !STEP1_TUNE_EPOCHS! --hparamsFile "!STEP1_HYPERPARAMS_FILE!""
            REM If INCLUDE_INACTIVE or env var set, pass the include flag to the training script.
            if "%STEP1_INCLUDE_INACTIVE%"=="1" (
                set "CMD=!CMD! --includeInactive"
            )
        )
        if not "!STEP1_MAX_EXPERIMENTS!"=="" (
            set "CMD=!CMD! --maxExperiments !STEP1_MAX_EXPERIMENTS!"
        )
        if "!STEP1_RESUME_TUNING!"=="1" (
            set "CMD=!CMD! --resume"
        )
        if "!STEP1_CLEAN_START!"=="1" (
            set "CMD=!CMD! --clean"
        )

        if !STEP1_CUDA! equ 1 (
            set "CMD=!CMD! --cuda"
        )
        if !STEP1_SAVE_PREDICTIONS! equ 1 (
            set "CMD=!CMD! --savePredictions"
        )
        if not "!STEP1_MODELS_FILE!"=="" (
            set "CMD=!CMD! --modelsFile "!STEP1_MODELS_FILE!""
        )

        echo "Running: !CMD!"
        cmd /c !CMD!

        if errorlevel 1 (
            echo "ERROR: Step 1 failed!"
            if "%PAUSE_ON_ERROR%"=="1" pause
            exit /b 1
        )
    )

if !RUN_STEP_2! equ 1 (
    echo.
    echo "========================================================================"
    echo "Step 2: Evaluate All Experiments."
    echo "========================================================================"
    echo "NOTE: Step 2 expects previous training/tuning results to exist under the project directory."
    echo "Project:  !ACTUAL_PROJECT_DIR!"
    echo "Subset:   !STEP2_EVAL_SUBSET!"
    echo "Split:    !STEP2_EVAL_SPLIT!"
    echo "Output:   !STEP2_EVAL_OUTPUT!"
    echo.

    set "CMD=%PYTHON_CMD% Step_2_Evaluate.py --project "!ACTUAL_PROJECT_DIR!" --subset !STEP2_EVAL_SUBSET! --split !STEP2_EVAL_SPLIT! --outputFileName "!STEP2_EVAL_OUTPUT!" --figuresDir "!STEP2_EVAL_FIGURES_DIR!""
    if !STEP2_EVAL_FAIL_FAST! equ 1 (
        set "CMD=!CMD! --failFast"
    )
    if !STEP2_EVAL_HEAVY! equ 1 (
        set "CMD=!CMD! --heavy"
    )
    if !STEP2_EVAL_EXPORT_FAILURES! equ 1 (
        set "CMD=!CMD! --exportFailures"
    )
    if !STEP2_EVAL_ECE! equ 1 (
        set "CMD=!CMD! --ece"
    )

    echo "Running: !CMD!"
    cmd /c !CMD!

    if errorlevel 1 (
        echo "ERROR: Step 2 failed!"
        if "%PAUSE_ON_ERROR%"=="1" pause
        exit /b 1
    )
)

if !RUN_STEP_3! equ 1 (
     echo.
     echo "========================================================================"
     echo "Step 3: Visualize Results."
     echo "========================================================================"
     echo "NOTE: Visualization reads the CSV file generated by Step 2."
     if not "!STEP3_VIZ_CSV!"=="" (
         set "CSV_FILE=!STEP3_VIZ_CSV!"
     ) else (
         set "CSV_FILE=!ACTUAL_PROJECT_DIR!/Step2-Evaluation/EvaluationResults.csv"
     )
     echo "CSV File:  !CSV_FILE!"
     echo "Figure:    !STEP3_VIZ_FIGSIZE!"
     echo "DPI:       !STEP3_VIZ_DPI!"

     set "CMD=%PYTHON_CMD% Step_3_Visualize.py --csv "!CSV_FILE!" --figsize !STEP3_VIZ_FIGSIZE! --dpi !STEP3_VIZ_DPI!"
     if not "!STEP3_VIZ_OUTPUT!"=="" set "CMD=!CMD! --output "!STEP3_VIZ_OUTPUT!""

     echo "Running: !CMD!"
     cmd /c !CMD!

     if errorlevel 1 (
         echo "ERROR: Step 3 failed!"
         if "%PAUSE_ON_ERROR%"=="1" pause
         exit /b 1
     )
 )

 if !RUN_STEP_4! equ 1 (
     echo.
     echo "========================================================================"
     echo "Step 4: Multi-Trial Robust Validation."
     echo "========================================================================"
     echo "NOTE: Step 4 may be time-consuming; consider lowering TRIAL_EPOCHS and NUM_TRIALS for quick tests."
     if not "!STEP4_EVALCSV!"=="" (
         set "EVAL_CSV_ARG=!STEP4_EVALCSV!"
     ) else (
         set "EVAL_CSV_ARG=!ACTUAL_PROJECT_DIR!/Step2-Evaluation/EvaluationResults.csv"
     )
     echo "Dataset:      !STEP4_DATASET!"
     echo "Trials:       !STEP4_NUM_TRIALS!"
     echo "Train Split:  !STEP4_TRAIN_SPLIT!"
     echo "Epochs:       !STEP4_EPOCHS!"
     echo "Batch Size:   !STEP4_BATCH_SIZE!"
     echo.

     set "CMD=%PYTHON_CMD% Step_4_MultiTrial.py --evalCsv "!EVAL_CSV_ARG!" --dataset "!STEP4_DATASET!" --numTrials !STEP4_NUM_TRIALS! --trainSplit !STEP4_TRAIN_SPLIT! --epochs !STEP4_EPOCHS! --batchSize !STEP4_BATCH_SIZE!"
     if not "!STEP4_OUTPUT!"=="" set "CMD=!CMD! --output "!STEP4_OUTPUT!"
     if !STEP2_MULTITRIAL_REEVAL_ONLY! equ 1 set "CMD=!CMD! --reevalOnly"

     echo "Running: !CMD!"
     cmd /c !CMD!

     if errorlevel 1 (
         echo "ERROR: Step 4 failed!"
         if "%PAUSE_ON_ERROR%"=="1" pause
         exit /b 1
     )
 )

REM ========================================================================
REM STEP 5: Explainability execution.
REM ========================================================================

if !RUN_STEP_5! equ 1 (
    echo.
    echo "========================================================================"
    echo "Step 5: Explainability (Grad-CAM variants)."
    echo "========================================================================"
    echo "NOTE: Explainability reads a run or weights file and generates overlays in the Experiments folder."
    echo "Project:     !ACTUAL_PROJECT_DIR!"
    echo "Device:      !STEP5_EXPL_DEVICE!"
    echo "Max Images:  !STEP5_EXPL_MAX_IMAGES!"
    echo "CAM Type:    !STEP5_EXPL_CAM_TYPE!"
    echo "Balanced:    !STEP5_EXPL_BALANCED!"
    if not "!STEP5_EXPL_WEIGHTS!"=="" (
        echo "Weights:     !STEP5_EXPL_WEIGHTS!"
    ) else (
        echo "Run:         !STEP5_EXPL_RUN!"
    )
    echo "Output dir:  !STEP5_EXPL_OUTPUT!"
    echo.

    set "CMD=%PYTHON_CMD% Step_5_Explainability.py"
    REM If explicit weights provided, prefer weights path (keep project arg)
    if not "!STEP5_EXPL_WEIGHTS!"=="" (
        set "CMD=!CMD! --project "!ACTUAL_PROJECT_DIR!" --weights "!STEP5_EXPL_WEIGHTS!""
    )
    REM If an EXPL_RUN is provided, choose the model path based on STEP1_ENABLE_TUNING (match the .sh behavior)
    if not "!STEP5_EXPL_RUN!"=="" (
        if "!STEP1_ENABLE_TUNING!"=="1" (
            set "CMD=!CMD! --project "!ACTUAL_PROJECT_DIR!" --model "!ACTUAL_PROJECT_DIR!\Step1-Training\Tuning\!STEP5_EXPL_RUN!""
        ) else (
            set "CMD=!CMD! --project "!ACTUAL_PROJECT_DIR!" --model "!ACTUAL_PROJECT_DIR!\Step1-Training\!STEP5_EXPL_RUN!""
        )
    )
    REM Core explainability args
    set "CMD=!CMD! --device !STEP5_EXPL_DEVICE! --maxImages !STEP5_EXPL_MAX_IMAGES! --camType !STEP5_EXPL_CAM_TYPE! --figsize !STEP5_EXPL_FIGSIZE! --dpi !STEP5_EXPL_DPI! --fontSize !STEP5_EXPL_FONTSIZE!"
    REM Input selection: prefer explicit input dir, otherwise use split=test (mirror the .sh logic)
    if not "!STEP5_EXPL_INPUT_DIR!"=="" (
        set "CMD=!CMD! --inputDir "!STEP5_EXPL_INPUT_DIR!""
    ) else (
        set "CMD=!CMD! --split test"
    )
    if not "!STEP5_EXPL_OUTPUT!"=="" set "CMD=!CMD! --outputDir "!STEP5_EXPL_OUTPUT!""
    if !STEP5_EXPL_BALANCED! equ 1 set "CMD=!CMD! --balanced"
    if not "!STEP5_EXPL_IMG_SIZE!"=="" set "CMD=!CMD! --imgSize !STEP5_EXPL_IMG_SIZE!"
    if not "!STEP5_EXPL_ALPHA!"=="" set "CMD=!CMD! --alpha !STEP5_EXPL_ALPHA!"
    if not "!STEP5_EXPL_TOPN!"=="" set "CMD=!CMD! --topN !STEP5_EXPL_TOPN!"
    if !STEP5_EXPL_CONTRAST! equ 1 set "CMD=!CMD! --contrast"

    echo "Running: !CMD!"
    cmd /c !CMD!
    if errorlevel 1 (
        echo "ERROR: Step 5 failed!"
        if "%PAUSE_ON_ERROR%"=="1" pause
        exit /b 1
    )
)

REM ========================================================================
REM STEP 6: Robustness testing execution.
REM ========================================================================

if "%RUN_STEP_6%"=="1" (
    echo.
    echo "[STEP 6] Robustness testing..."
    set "CMD=%PYTHON_CMD% Step_6_Robustness.py --dataset "!STEP6_DATASET!" --project "!ACTUAL_PROJECT_DIR!" --perturbations "!STEP6_PERTURBATIONS!" --levels "!STEP6_LEVELS!""
    if not "!STEP6_MODEL!"=="" set "CMD=!CMD! --model "!STEP6_MODEL!""
    if not "!STEP6_BATCH!"=="" set "CMD=!CMD! --batch !STEP6_BATCH!"
    if not "!STEP6_MAXSAMPLES!"=="" set "CMD=!CMD! --maxSamples !STEP6_MAXSAMPLES!"
    set "CMD=!CMD! --dpi !STEP6_DPI!"
    echo "Running: !CMD!"
    cmd /c !CMD!
    if errorlevel 1 (
        echo "ERROR: Step 6 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

REM ========================================================================
REM STEP 7: Compression & latency benchmarking execution.
REM ========================================================================

if "%RUN_STEP_7%"=="1" (
    echo.
    echo "[STEP 7] Compression & latency benchmarking..."
    set "CMD=%PYTHON_CMD% Step_7_Compression.py --project "!ACTUAL_PROJECT_DIR!" --method "!STEP7_METHOD!" --levels "!STEP7_LEVELS!""
    if not "!STEP7_MODEL!"=="" set "CMD=!CMD! --model "!STEP7_MODEL!""
    if not "!STEP7_RUNS!"=="" set "CMD=!CMD! --runs !STEP7_RUNS!"
    set "CMD=!CMD! --dpi !STEP7_DPI!"
    echo "Running: !CMD!"
    cmd /c !CMD!
    if errorlevel 1 (
        echo "ERROR: Step 7 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

REM ========================================================================
REM STEP 8: Active Learning execution.
REM ========================================================================

if "%RUN_STEP_8%"=="1" (
    echo.
    echo "[STEP 8] Active Learning..."
    set "CMD=%PYTHON_CMD% Step_8_ActiveLearning.py --project "!ACTUAL_PROJECT_DIR!""
    if not "!STEP8_UNLABELED!"=="" set "CMD=!CMD! --unlabeled "!STEP8_UNLABELED!""
    if not "!STEP8_MODEL!"=="" set "CMD=!CMD! --model "!STEP8_MODEL!""
    if not "!STEP8_ITERATIONS!"=="" set "CMD=!CMD! --iterations !STEP8_ITERATIONS!"
    if not "!STEP8_BATCH!"=="" set "CMD=!CMD! --batch !STEP8_BATCH!"
    REM Args.py expects --selectBatchSize (not --selectBatch)
    if not "!STEP8_SELECTBATCH!"=="" set "CMD=!CMD! --selectBatchSize !STEP8_SELECTBATCH!"
    if not "!STEP8_NUMCLASSES!"=="" set "CMD=!CMD! --numClasses !STEP8_NUMCLASSES!"
    if not "!STEP8_CANDIDATE_MULTIPLIER!"=="" set "CMD=!CMD! --candidateMultiplier !STEP8_CANDIDATE_MULTIPLIER!"
    if "!STEP8_DIVERSITY_SAMPLING!"=="1" set "CMD=!CMD! --diversitySampling" & if not "!STEP8_CLUSTER_COUNT!"=="" set "CMD=!CMD! --clusterCount !STEP8_CLUSTER_COUNT!"
    if "!STEP8_AUTO_INGEST!"=="1" (
        set "CMD=!CMD! --autoIngest"
        if "!STEP8_CONTINUE_ON_PARTIAL!"=="1" set "CMD=!CMD! --continueOnPartial"
    )
    if not "!STEP8_INGEST_SIGNAL_PATH!"=="" set "CMD=!CMD! --ingestSignalPath "!STEP8_INGEST_SIGNAL_PATH!""
    if not "!STEP8_INGEST_LABELED_FOLDER!"=="" set "CMD=!CMD! --ingestLabeledFolder "!STEP8_INGEST_LABELED_FOLDER!""
    if not "!STEP8_INGEST_TIMEOUT!"=="" set "CMD=!CMD! --ingestTimeout !STEP8_INGEST_TIMEOUT!"
    if not "!STEP8_BENEFIT_THRESHOLD!"=="" set "CMD=!CMD! --benefitThreshold !STEP8_BENEFIT_THRESHOLD!"
    if not "!STEP8_BENEFIT_WEIGHT_CLUSTER!"=="" set "CMD=!CMD! --benefitWeightCluster !STEP8_BENEFIT_WEIGHT_CLUSTER!"
    set "CMD=!CMD! --dpi !STEP8_DPI!"
    echo "Running: !CMD!"
    cmd /c !CMD!
    if errorlevel 1 (
        echo "ERROR: Step 8 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

REM ========================================================================
REM STEP 9: Domain Adaptation execution.
REM ========================================================================

if "%RUN_STEP_9%"=="1" (
    echo.
    echo "[STEP 9] Domain Adaptation..."
    set "CMD=%PYTHON_CMD% Step_9_DomainAdaptation.py --project "!ACTUAL_PROJECT_DIR!" --epochs !STEP9_EPOCHS! --batch !STEP9_BATCH! --imgsz !STEP9_IMGSZ!"
    if not "!STEP9_SOURCE_MODEL!"=="" set "CMD=!CMD! --sourceModel "!STEP9_SOURCE_MODEL!""
    if not "!STEP9_SOURCE_DATA!"=="" set "CMD=!CMD! --sourceData "!STEP9_SOURCE_DATA!""
    if not "!STEP9_TARGET_DATA!"=="" set "CMD=!CMD! --targetData "!STEP9_TARGET_DATA!""
    set "CMD=!CMD! --dpi !STEP9_DPI!"
    echo "Running: !CMD!"
    cmd /c !CMD!
    if errorlevel 1 (
        echo "ERROR: Step 9 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

REM ========================================================================
REM STEP 10: Fairness and subgroup analysis execution.
REM ========================================================================

if "%RUN_STEP_10%"=="1" (
    echo.
    echo "[STEP 10] Fairness and subgroup analysis..."
    set "CMD=%PYTHON_CMD% Step_10_FairnessX.py --project "!ACTUAL_PROJECT_DIR!""
    if not "!STEP10_PREDICTIONS!"=="" set "CMD=!CMD! --predictions "!STEP10_PREDICTIONS!""
    set "CMD=!CMD! --dpi !STEP10_DPI!"
    echo "Running: !CMD!"
    cmd /c !CMD!
    if errorlevel 1 (
        echo "ERROR: Step 10 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

REM ========================================================================
REM STEP 11: Drift Detection execution.
REM ========================================================================
if "%RUN_STEP_11%"=="1" (
    echo.
    echo "[STEP 11] Drift Detection..."
    set "CMD=%PYTHON_CMD% Step_11_DriftDetection.py --project "!ACTUAL_PROJECT_DIR!" --maxSamples %STEP11_MAXSAMPLES% --dpi %STEP11_DPI%"
    if not "%STEP11_METRIC%"=="" set "CMD=%CMD% --metric %STEP11_METRIC%"
    if not "%STEP11_THRESHOLD%"=="" set "CMD=%CMD% --threshold %STEP11_THRESHOLD%"
    if not "%STEP11_BASELINE%"=="" (
        set "CMD=%CMD% --baseline "!STEP11_BASELINE!""
    )
    if not "%STEP11_PREDICTIONS%"=="" (
        set "CMD=%CMD% --current "!STEP11_PREDICTIONS!""
    )
    echo "Running: %CMD%"
    cmd /c %CMD%
    if errorlevel 1 (
        echo "ERROR: Step 11 failed."
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

REM ========================================================================
REM STEP 12: Model Calibration execution.
REM ========================================================================
if "%RUN_STEP_12%"=="1" (
    echo.
    echo "[STEP 12] Model Calibration..."
    set "STEP12_INPUT=%STEP12_PREDICTIONS%"
    set "CMD=%PYTHON_CMD% Step_12_ModelCalibration.py --project "!ACTUAL_PROJECT_DIR!" --valFraction %STEP12_VALFRACTION% --maxSamples %STEP12_MAXSAMPLES% --dpi %STEP12_DPI%"
    if not "%STEP12_PREDICTIONS%"=="" (
        set "CMD=%CMD% --predictions "%STEP12_PREDICTIONS%""
    )
    if not "%STEP12_METHOD%"=="" (
        set "CMD=%CMD% --method "%STEP12_METHOD%""
    )
    echo "Running: %CMD%"
    cmd /c %CMD%
    if errorlevel 1 (
        echo "ERROR: Step 12 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)


REM ========================================================================
REM STEP 13: Federated Learning and Privacy execution.
REM ========================================================================

if "%RUN_STEP_13%"=="1" (
    echo.
    echo "[STEP 13] Federated Learning and Privacy..."
    set "CMD=%PYTHON_CMD% Step_13_FederatedLearning_and_Privacy.py --project "!ACTUAL_PROJECT_DIR!" --rounds %STEP13_ROUNDS% --localEpochs %STEP13_LOCAL_EPOCHS% --maxSamples %STEP13_MAX_SAMPLES%"
    if not "!STEP13_CLIENTS_DIR!"=="" set "CMD=!CMD! --clientsDir "!STEP13_CLIENTS_DIR!""
    if not "!STEP13_MODEL!"=="" set "CMD=!CMD! --model "!STEP13_MODEL!""
    if "%STEP13_DP%"=="1" set "CMD=!CMD! --dp --epsilon %STEP13_EPSILON% --delta %STEP13_DELTA%"
    if not "!STEP13_OUTPUT!"=="" set "CMD=!CMD! --output "!STEP13_OUTPUT!""
    echo "Running: !CMD!"
    cmd /c !CMD!
    if errorlevel 1 (
        echo "ERROR: Step 13 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

REM ========================================================================
REM STEP 14: Continual Learning execution.
REM ========================================================================

if "%RUN_STEP_14%"=="1" (
    echo.
    echo "[STEP 14] Continual Learning..."
    set "CMD=%PYTHON_CMD% Step_14_ContinualLearning.py --project "!ACTUAL_PROJECT_DIR!" --strategy %STEP14_STRATEGY% --replaySize %STEP14_REPLAY_SIZE% --updates %STEP14_UPDATES%"
    if not "!STEP14_MODEL!"=="" set "CMD=!CMD! --model "!STEP14_MODEL!""
    if not "!STEP14_STREAM_DIR!"=="" (
        set "CMD=!CMD! --streamDir "!STEP14_STREAM_DIR!""
    ) else (
        set "CMD=!CMD! --streamBatches %STEP14_STREAM_BATCHES% --batchSize %STEP14_BATCH_SIZE%"
    )
    if "%STEP14_SIMULATE%"=="1" set "CMD=!CMD! --simulate"
    if not "!STEP14_OUTPUT!"=="" set "CMD=!CMD! --output "!STEP14_OUTPUT!""
    echo "Running: !CMD!"
    cmd /c !CMD!
    if errorlevel 1 (
        echo "ERROR: Step 14 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

echo.
echo "======================================================================="
echo "Pipeline finished."
REM Show which steps were enabled (1 = enabled)
echo "Steps enabled: RUN1=!RUN_STEP_1! RUN2=!RUN_STEP_2! RUN3=!RUN_STEP_3! RUN4=!RUN_STEP_4! RUN5=!RUN_STEP_5! RUN6=!RUN_STEP_6! RUN7=!RUN_STEP_7! RUN8=!RUN_STEP_8! RUN9=!RUN_STEP_9! RUN10=!RUN_STEP_10! RUN11=!RUN_STEP_11! RUN12=!RUN_STEP_12! RUN13=!RUN_STEP_13! RUN14=!RUN_STEP_14!"
echo "Results saved to: !ACTUAL_PROJECT_DIR!"
echo "======================================================================="
echo.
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
echo "  - Step13/ - Federated learning and privacy accounting reports."
echo "  - Step14/ - Continual learning and forgetting metrics."
echo "  - Step12/ - Calibration outputs and updated predictions."
echo.
echo "Next steps:"
echo "  1. Review !ACTUAL_PROJECT_DIR!/Step2-Evaluation/!STEP2_EVAL_OUTPUT! for best model."
echo "  2. View !ACTUAL_PROJECT_DIR!/Step3-Bubble/BubblePlot.png for visual performance comparison (if generated)."
echo "  3. Analyze !ACTUAL_PROJECT_DIR!/Step4-MultiTrial/ for multi-trial statistics (if Step 4 was run)."
echo "  4. Inspect !ACTUAL_PROJECT_DIR!/Step5-Explainability/ for interpretation overlays and CSVs (if run)."
echo.
echo "Helpful tips:"
echo "  - To re-run only explainability, set RUN_STEP_5=1 and all other RUN_STEP_* to 0."
echo "  - If you want timestamped outputs (separate directories for each run), set TIMESTAMP_POSTFIX=1."
echo "  - If you see PATH or Python errors, ensure your Python environment has required packages (see README.md)."
echo.

pause
