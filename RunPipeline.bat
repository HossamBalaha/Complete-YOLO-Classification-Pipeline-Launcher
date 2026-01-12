@echo off
REM ========================================================================
REM Complete Classification Pipeline Launcher.
REM ========================================================================
REM This script runs the complete workflow for image classification:
REM   Step 0: Generate dataset config.
REM   Step 1: Train/Tune YOLO11 models.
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
    echo "  RUN_STEP_0..12    Enable (1) or disable (0) each pipeline step."
    echo "  DATASET_PATH     Path to your dataset (required for Step 1)."
    echo "  PROJECT_DIR      Where experiment outputs are written."
    echo "  DRY_RUN=1        Print commands but do not execute them."
    echo "  LIST_MODELS=1    List parsed models from ModelsToTest.json and exit (useful for CI)."
    echo "  LIST_HPARAMS=1   List hyperparameter sets and their 'active' flags from hyperparameters.json and exit."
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
    echo "  RUN_STEP_0..12   Enable (1) or disable (0) each pipeline step."
    echo "  DATASET_PATH     Path to your dataset (required for Step 1)."
    echo "  PROJECT_DIR      Where experiment outputs are written."
    echo "  DRY_RUN=1        Print commands but do not execute them."
    echo "  LIST_MODELS=1    List parsed models from ModelsToTest.json and exit (useful for CI)."
    echo "  LIST_HPARAMS=1   List hyperparameter sets and their 'active' flags from hyperparameters.json and exit."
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
    echo "Listing hyperparameter sets from hyperparameters.json (via Step_1_Train.py)."
    "%PYTHON_CMD%" Step_1_Train.py --hparamsFile "%~dp0hyperparameters.json" --listHparams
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
    "%PYTHON_CMD%" Step_1_Train.py --hparamsFile "%~dp0hyperparameters.json" --listHparams
    exit /b %errorlevel%
)

REM Beginner-friendly guidance (matches RunPipeline.sh).
echo.
echo "NOTE: Edit this file to configure which steps to run and dataset paths."
echo "To enable a step set RUN_STEP_0=1 (or RUN_STEP_1..RUN_STEP_12) near the top of this file."
echo "For timestamped runs set TIMESTAMP_POSTFIX=1. For a clean start set CLEAN_START=1 (WARNING: deletes old results!)."
echo.

REM ========================================================================
REM PIPELINE EXECUTION CONTROL - Set to 1 to enable, 0 to disable.
REM ========================================================================
set "RUN_STEP_0=1"
set "RUN_STEP_1=0"
set "RUN_STEP_2=0"
set "RUN_STEP_3=0"
set "RUN_STEP_4=0"
set "RUN_STEP_5=0"
set "RUN_STEP_6=0"
set "RUN_STEP_7=0"
set "RUN_STEP_8=0"
set "RUN_STEP_9=0"
set "RUN_STEP_10=0"
set "RUN_STEP_11=0"
set "RUN_STEP_12=0"

REM Dry-run flag: set to 1 to only print commands without executing them.
set "DRY_RUN=0"

REM List models preflight flag: set to 1 to list parsed models and exit.
set "LIST_MODELS=0"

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
set "DATASET_PATH=E:\[Baz] Dental Data\Project Data v2\Lower Incisors Experiments\Lower Incisors"

REM Dataset configuration file (use template or one of the sample configs in the repo).
set "DATASET_CONFIG=dataset_config_test.json"

REM Output directory for prepared YOLO format dataset.
set "OUTPUT_DIR=PreparedDataset-YOLO"

REM Optional Step 0 (Generate dataset config) settings
set "STEP0_OUTPUT="
set "STEP0_SPLITS="
set "STEP0_MIN_SAMPLES="
set "STEP0_DESCRIPTION="

REM Append timestamp to project directory name?
REM 1 = yes (e.g., Experiments_20231216_143052).
REM 0 = no (use project name as-is).
set "TIMESTAMP_POSTFIX=0"

REM Project directory where all results will be saved.
set "PROJECT_DIR=Experiments"

REM ========================================================================
REM STEP 1 CONFIGURATION - Training and Hyperparameter Tuning.
REM ========================================================================

REM YOLO model architecture.
set "MODEL=yolo11n-cls.pt"
set "EPOCHS=5"
set "IMG_SIZE=640"
set "BATCH_SIZE=16"
set "EXPERIMENT_NAME=Classification-Experiment"
set "VAL_SPLIT=0.1"
set "TEST_SPLIT=0.1"

REM Dataset balancing options (maps to Step_1 Args)
set "BALANCE_DATASET=0"
set "BALANCE_METHOD=duplication"
set "MIN_SAMPLES_PER_CLASS="
set "BALANCE_TARGET=max"

REM Tuning options
set "ENABLE_TUNING=1"
set "TUNE_EPOCHS=5"
set "HYPERPARAMS_FILE=hyperparameters.json"
set "INCLUDE_INACTIVE=0"
set "MAX_EXPERIMENTS=3"
set "RESUME_TUNING=0"
set "CLEAN_START=0"

REM CUDA and other flags
set "CUDA=0"
set "SAVE_PREDICTIONS=0"
set "MODELS_FILE=ModelsToTest.json"

REM ========================================================================
REM STEP 2 CONFIGURATION - Evaluation and Metrics Aggregation.
REM ========================================================================
set "EVAL_SUBSET=tuning"
set "EVAL_SPLIT=test"
set "EVAL_OUTPUT=EvaluationResults.csv"
set "EVAL_FAIL_FAST=0"
set "EVAL_FIGURES_DIR=EvaluationFigures"
set "EVAL_HEAVY=0"
set "EVAL_EXPORT_FAILURES=0"
set "EVAL_ECE=0"
set "VIZ_CALIBRATION=0"
set "VIZ_FAST=0"
set "MULTITRIAL_REEVAL_ONLY=0"

REM ========================================================================
REM STEP 3 CONFIGURATION - Result Visualization.
REM ========================================================================
set "VIZ_CSV="
set "VIZ_OUTPUT="
set "VIZ_FIGSIZE=14x10"
set "VIZ_DPI=720"

REM ========================================================================
REM STEP 4 CONFIGURATION - Multi-Trial Evaluation.
REM ========================================================================
set "MULTITRIAL_DATASET=%OUTPUT_DIR%"
set "MULTITRIAL_EVALCSV="
set "NUM_TRIALS=3"
set "TRIAL_TRAIN_SPLIT=0.8"
set "TRIAL_EPOCHS=4"
set "TRIAL_BATCH_SIZE=16"
set "MULTITRIAL_HPARAMS=hyperparameters.json"
set "MULTITRIAL_OUTPUT="

REM ========================================================================
REM STEP 5 CONFIGURATION - Explainability (Grad-CAM variants).
REM ========================================================================
set "EXPL_RUN=yolo11n-cls_VeryLowLR"
set "EXPL_WEIGHTS="
set "EXPL_DEVICE=cpu"
set "EXPL_MAX_IMAGES=5"
set "EXPL_IMG_SIZE=640"
set "EXPL_BALANCED=1"
set "EXPL_OUTPUT="
set "EXPL_INPUT_DIR=\Lung Cancer Dataset YOLO\test"
set "EXPL_CAM_TYPE=gradcam"
set "EXPL_FIGSIZE=14x12"
set "EXPL_DPI=720"
set "EXPL_FONTSIZE=16"
set "EXPL_ALPHA=0.45"
set "EXPL_TOPN=20"
set "EXPL_CONTRAST=0"

REM ========================================================================
REM STEP 6 CONFIGURATION - Robustness (perturbation testing).
REM ========================================================================
REM Description: Runs the model across a set of perturbations and multiple levels.
REM Path to prepared dataset for robustness testing (default: OUTPUT_DIR).
REM Example: "PreparedDataset-YOLO"
set "ROBUST_DATASET=%OUTPUT_DIR%"

REM Optional: specific model/run to evaluate for robustness (path or project-run name).
REM Example: "Experiments/Step1/Tuning/yolo11n-cls_Default"
set "ROBUST_MODEL="

REM Comma-separated perturbations to apply (supported by Step_6_Robustness.py).
REM Example: "gaussian,brightness,blur,jpeg"
set "ROBUST_PERTURBATIONS=gaussian,brightness,blur"

REM Comma-separated levels for the perturbations above (scale/strength values or discrete levels).
REM Example: "5,10,20"
set "ROBUST_LEVELS=5,10,20"

REM Batch size used during robustness evaluation.
set "ROBUST_BATCH=8"

REM Maximum number of samples to evaluate (useful to limit runtime for large datasets).
set "ROBUST_MAXSAMPLES=200"

REM DPI for any generated figures (higher -> larger image resolution).
set "ROBUST_DPI=720"

REM ========================================================================
REM STEP 7 CONFIGURATION - Compression and latency benchmarking.
REM ========================================================================
REM Optional: specific model to compress/evaluate (path or run); leave empty to use selected project model.
REM Example: "Experiments/Step1/Tuning/yolo11n-cls_Default/weights/best.pt"
set "COMP_MODEL="

REM Compression method to test (e.g. quantize, prune). Use 'all' to run all supported methods.
REM Examples: quantize, prune, all
set "COMP_METHOD=quantize"

REM Comma-separated compression levels or ratios to test.
REM Example: "0.25,0.5,0.75"
set "COMP_LEVELS=0.25,0.5,0.75"

REM Number of runs/repeats for latency benchmarking (higher -> more stable timing).
set "COMP_RUNS=20"

REM DPI for any figures produced by compression/latency analyses.
set "COMP_DPI=720"

REM ========================================================================
REM STEP 8 CONFIGURATION - Active Learning (simulation).
REM ========================================================================
REM Path to unlabeled pool used for active learning. Leave empty to disable unlabeled pool override.
REM Example: "%~dp0unlabeled"
set "AL_UNLABELED="

REM Model to use for scoring/selecting candidates during active learning.
REM Example: "Experiments/Step1/BestModel/weights/best.pt"
set "AL_MODEL="

REM Number of active learning iterations to simulate.
set "AL_ITERATIONS=3"

REM Batch size of labeled samples to add per iteration.
set "AL_BATCH=10"

REM Number of samples to select each active-learning selection step.
set "AL_SELECTBATCH=8"

REM Number of classes in the dataset (used for certain selection heuristics).
set "AL_NUMCLASSES=3"

REM DPI for visual outputs produced by active learning scripts.
set "AL_DPI=720"

REM Candidate multiplier controls how many candidate samples are scored per selection (larger -> more diversity).
set "AL_CANDIDATE_MULTIPLIER=5"

REM Enable diversity sampling heuristics (0 = disabled, 1 = enabled).
set "AL_DIVERSITY_SAMPLING=0"

REM Number of clusters to use for diversity-based selection (if clustering enabled).
set "AL_CLUSTER_COUNT=10"

REM Auto ingest labeled results after selection? 1 = yes, 0 = no.
set "AL_AUTO_INGEST=0"

REM Path to a signal file used to trigger ingestion (used with auto-ingest flows).
set "AL_INGEST_SIGNAL_PATH=%~dp0ingest.signal"

REM Folder where ingested labeled samples are saved (used by ingestion workflows).
set "AL_INGEST_LABELED_FOLDER=%~dp0IngestedLabels"

REM Timeout (seconds) to wait for ingestion signals or processes.
set "AL_INGEST_TIMEOUT=86400"

REM Continue on partial ingestion? 1 = yes (proceed even if some items failed ingestion), 0 = no.
set "AL_CONTINUE_ON_PARTIAL=0"

REM Thresholds and weights for simulated benefit calculations (used by some AL strategies).
set "AL_BENEFIT_THRESHOLD=0.4"
set "AL_BENEFIT_WEIGHT_CLUSTER=0.4"

REM ========================================================================
REM STEP 9 CONFIGURATION - Domain Adaptation.
REM ========================================================================
REM Source model path (optional) used as a starting point for domain adaptation.
REM Example: "Experiments/Step1/BestModel/weights/best.pt"
set "DA_SOURCE_MODEL="

REM Source dataset path (optional) if adaptation involves reusing source data.
set "DA_SOURCE_DATA="

REM Target dataset path for adaptation (required for adaptation runs).
set "DA_TARGET_DATA="

REM Number of epochs to run when fine-tuning for domain adaptation.
set "DA_EPOCHS=5"

REM Batch size for adaptation training.
set "DA_BATCH=8"

REM Image size for adaptation training/validation.
set "DA_IMGSZ=224"

REM DPI for any adaptation plots.
set "DA_DPI=720"

REM ========================================================================
REM STEP 10 CONFIGURATION - Fairness and subgroup analysis.
REM ========================================================================
REM Predictions CSV to use for fairness analysis (defaults to project's Step1 predictions if empty).
REM Example: "Experiments/Step1/Predictions.csv"
set "FAIR_PREDICTIONS="

REM DPI for fairness analysis plots.
set "FAIR_DPI=720"

REM ========================================================================
REM STEP 11 CONFIGURATION - Drift Detection.
REM ========================================================================
REM Path to predictions CSV used as the current dataset for drift detection.
REM Example: "%PROJECT_DIR%/Step1/Predictions.csv"
set "DRIFT_PREDICTIONS=%PROJECT_DIR%/Step1/Predictions.csv"

REM Optional baseline predictions CSV. Leave empty to synthesize baseline from current.
REM Example: "baseline/Predictions.csv"
set "DRIFT_BASELINE="

REM Drift metric to use. Options: psi | jsd | kl.
REM psi = population stability index, jsd = Jensen-Shannon divergence, kl = Kullback-Leibler.
set "DRIFT_METRIC=psi"

REM Action threshold for the selected metric (float). If exceeded, the step will flag drift.
REM Example: 0.1 (10% change threshold)
set "DRIFT_THRESHOLD=0.1"

REM Maximum number of samples to use when computing drift metrics (limits runtime/memory).
set "DRIFT_MAXSAMPLES=1000"

REM DPI for any figures produced by the drift detection step.
set "DRIFT_DPI=720"

REM ========================================================================
REM STEP 12 CONFIGURATION - Model Calibration.
REM ========================================================================
REM Predictions CSV to use for calibration. Defaults to Step1 Predictions.csv if empty.
REM Example: "%PROJECT_DIR%/Step1/Predictions.csv"
set "CALIB_PREDICTIONS=%PROJECT_DIR%/Step1/Predictions.csv"

REM Calibration method: temperature | platt | isotonic | all. Use 'all' to run all methods.
set "CALIB_METHOD=all"

REM Fraction to hold out for validation when fitting calibrators (0.0-1.0).
REM Example: 0.2 (20% held out)
set "CALIB_VALFRACTION=0.2"

REM Maximum number of prediction samples to use when fitting calibrators.
set "CALIB_MAXSAMPLES=10000"

REM DPI for any calibration figures.
set "CALIB_DPI=720"

REM ========================================================================
REM CONFIGURATION & MAINTENANCE NOTES
REM ========================================================================
REM IMPORTANT: The variables declared in the CONFIGURATION sections below are
REM directly mapped to the command-line arguments accepted by the step scripts
REM (see Args.py). When you add/remove/rename args in Args.py you MUST update
REM these launchers so the variable names and the command-line building logic
REM stay in sync.
REM
REM Guidelines:
REM  - Each STEP_N configuration block (STEP 1..STEP 12) contains variables that
REM    are passed to the corresponding Python script (Step_N_*.py). Example
REM    mapping (non-exhaustive):
REM      * Step 1 (training): MODEL -> --model, EPOCHS -> --epochs, IMG_SIZE -> --imgsz,
REM        BATCH_SIZE -> --batch, ENABLE_TUNING -> --tune, HYPERPARAMS_FILE -> --hparamsFile
REM      * Step 2 (evaluate): EVAL_OUTPUT -> --outputFileName, EVAL_FAIL_FAST -> --failFast,
REM        EVAL_HEAVY -> --heavy
REM      * Step 3 (visualize): VIZ_CSV -> --csv, VIZ_OUTPUT -> --output, VIZ_FIGSIZE -> --figsize,
REM        VIZ_DPI -> --dpi
REM      * Step 4 (multi-trial): MULTITRIAL_EVALCSV -> --evalCsv, MULTITRIAL_HPARAMS -> --hparams,
REM        MULTITRIAL_OUTPUT -> --output
REM      * Step 5 (explainability): EXPL_RUN / EXPL_WEIGHTS -> --model / --weights,
REM        EXPL_CAM_TYPE -> --camType (use "all" to request all CAM variants; the explainability
REM        script handles iterating internally), EXPL_IMG_SIZE -> --imgSize, EXPL_ALPHA -> --alpha,
REM        EXPL_TOPN -> --topN, EXPL_CONTRAST -> --contrast
REM      * Step 6 (robustness): ROBUST_PERTURBATIONS -> --perturbations, ROBUST_LEVELS -> --levels,
REM        ROBUST_BATCH -> --batch, ROBUST_MAXSAMPLES -> --maxSamples
REM      * Step 7 (compression): COMP_METHOD -> --method, COMP_LEVELS -> --levels, COMP_RUNS -> --runs
REM      * Step 8 (active learning): AL_UNLABELED -> --unlabeled, AL_ITERATIONS -> --iterations,
REM        AL_BATCH -> --batch, AL_AUTO_INGEST -> --autoIngest, etc.
REM      * Step 9 (domain adaptation): DA_SOURCE_MODEL -> --sourceModel, DA_SOURCE_DATA -> --sourceData,
REM        DA_TARGET_DATA -> --targetData
REM      * Step 10 (fairness): FAIR_PREDICTIONS -> --predictions
REM      * Step 11 (drift detection): DRIFT_PREDICTIONS -> --current, DRIFT_BASELINE -> --baseline,
REM        DRIFT_METRIC -> --metric, DRIFT_THRESHOLD -> --threshold
REM      * Step 12 (model calibration): CALIB_PREDICTIONS -> --predictions
REM
REM Notes:
REM  - Keep this block updated if Args.py changes. This block is intentionally
REM    concise; consult Args.py for the full list of accepted flags and choices.
REM  - Step 5: If you set EXPL_CAM_TYPE="all" the explainability script will
REM    run all supported attribution/CAM methods internally; the launcher only
REM    needs to pass the single --camType value.
REM
REM End of configuration notes.
REM ========================================================================

REM ========================================================================
REM EXECUTION.
REM ========================================================================

REM Show a short pre-flight summary before execution.
echo.
echo "--------------------- Pre-flight summary."
echo "Dataset path:    %DATASET_PATH%"
echo "Dataset config:  %DATASET_CONFIG%"
echo "Output dir:      %OUTPUT_DIR%"
echo "Project dir:     %PROJECT_DIR%"
echo "Steps enabled:    RUN1=%RUN_STEP_1% RUN2=%RUN_STEP_2% RUN3=%RUN_STEP_3% RUN4=%RUN_STEP_4% RUN5=%RUN_STEP_5% RUN6=%RUN_STEP_6% RUN7=%RUN_STEP_7% RUN8=%RUN_STEP_8% RUN9=%RUN_STEP_9% RUN10=%RUN_STEP_10% RUN11=%RUN_STEP_11% RUN12=%RUN_STEP_12%"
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

REM Notify about OUTPUT_DIR and CLEAN_START implications.
if exist "%OUTPUT_DIR%" (
    if "%CLEAN_START%"=="1" (
        echo.
        echo "NOTE: CLEAN_START=1 - existing Output directory will be removed when Step 1 runs: %OUTPUT_DIR%"
    ) else (
        echo.
        echo "NOTE: OUTPUT_DIR already exists and may be reused/overwritten: %OUTPUT_DIR%"
        echo "If you want a fresh start, set CLEAN_START=1 at the top of this file."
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
if %EVAL_HEAVY%==1 set "maybeHeavy=%maybeHeavy% --heavy"
if %EVAL_EXPORT_FAILURES%==1 set "maybeHeavy=%maybeHeavy% --exportFailures"
if %EVAL_ECE%==1 set "maybeHeavy=%maybeHeavy% --ece"
set "maybeVizCalib="
if %VIZ_CALIBRATION%==1 set "maybeVizCalib=--calibration"
set "maybeVizFast="
if %VIZ_FAST%==1 set "maybeVizFast=--fast"
set "maybeReevalOnly="
if %MULTITRIAL_REEVAL_ONLY%==1 set "maybeReevalOnly=--reevalOnly"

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
            set "CMD=python Step_0_GenerateConfig.py --dataset \"!DATASET_PATH!\""
            if not "!STEP0_OUTPUT!"=="" (
                set "CMD=!CMD! --output \"!STEP0_OUTPUT!\""
            ) else (
                set "CMD=!CMD! --output \"!DATASET_PATH!\DatasetConfig.json\""
            )
            if not "!STEP0_SPLITS!"=="" set "CMD=!CMD! --splits \"!STEP0_SPLITS!\""
            if not "!STEP0_MIN_SAMPLES!"=="" set "CMD=!CMD! --minSamples !STEP0_MIN_SAMPLES!"
            if not "!STEP0_DESCRIPTION!"=="" set "CMD=!CMD! --description \"!STEP0_DESCRIPTION!\""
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
        echo "Model:          !MODEL!"
        echo "Epochs:         !EPOCHS!"
        echo "Output:         !OUTPUT_DIR!"
        echo "Tuning Enabled: !ENABLE_TUNING!"
        echo.

        REM Build the python command in a variable to avoid complex inline conditionals.
        if "!DATASET_CONFIG!" neq "" (
            set "CMD=python Step_1_Train.py --dataset \"!DATASET_PATH!\" --datasetConfig \"!DATASET_CONFIG!\" --outputDatasetDir \"!OUTPUT_DIR!\" --model !MODEL! --epochs !EPOCHS! --imgsz !IMG_SIZE! --batch !BATCH_SIZE! --project \"!ACTUAL_PROJECT_DIR!\" --name \"!EXPERIMENT_NAME!\" --valSplit !VAL_SPLIT! --testSplit !TEST_SPLIT!"
        ) else (
            set "CMD=python Step_1_Train.py --dataset \"!DATASET_PATH!\" --outputDatasetDir \"!OUTPUT_DIR!\" --model !MODEL! --epochs !EPOCHS! --imgsz !IMG_SIZE! --batch !BATCH_SIZE! --project \"!ACTUAL_PROJECT_DIR!\" --name \"!EXPERIMENT_NAME!\" --valSplit !VAL_SPLIT! --testSplit !TEST_SPLIT!"
        )

        REM Append balance-related flags.
        if !BALANCE_DATASET! equ 1 (
            set "CMD=!CMD! --balanceDataset --balanceMethod !BALANCE_METHOD!"
            if not "!MIN_SAMPLES_PER_CLASS!"=="" set "CMD=!CMD! --minSamplesPerClass !MIN_SAMPLES_PER_CLASS!"
            if not "!BALANCE_TARGET!"=="" set "CMD=!CMD! --balanceTarget !BALANCE_TARGET!"
        )

        REM Append optional flags based on configuration.
        if "!ENABLE_TUNING!"=="1" (
            set "CMD=!CMD! --tune --tuneEpochs !TUNE_EPOCHS! --hparamsFile \"!HYPERPARAMS_FILE!\""
            REM If INCLUDE_INACTIVE or env var set, pass the include flag to the training script.
            if "%INCLUDE_INACTIVE%"=="1" (
                set "CMD=!CMD! --includeInactive"
            )
        )
        if not "!MAX_EXPERIMENTS!"=="" (
            set "CMD=!CMD! --maxExperiments !MAX_EXPERIMENTS!"
        )
        if "!RESUME_TUNING!"=="1" (
            set "CMD=!CMD! --resume"
        )
        if "!CLEAN_START!"=="1" (
            set "CMD=!CMD! --clean"
        )

        if !CUDA! equ 1 (
            set "CMD=!CMD! --cuda"
        )
        if !SAVE_PREDICTIONS! equ 1 (
            set "CMD=!CMD! --savePredictions"
        )
        if not "!MODELS_FILE!"=="" (
            set "CMD=!CMD! --modelsFile \"!MODELS_FILE!\""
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
    echo "Subset:   !EVAL_SUBSET!"
    echo "Split:    !EVAL_SPLIT!"
    echo "Output:   !EVAL_OUTPUT!"
    echo.

    set "CMD=python Step_2_Evaluate.py --project \"!ACTUAL_PROJECT_DIR!\" --subset !EVAL_SUBSET! --split !EVAL_SPLIT! --outputFileName \"!EVAL_OUTPUT!\" --figuresDir \"!EVAL_FIGURES_DIR!\""
    if !EVAL_FAIL_FAST! equ 1 (
        set "CMD=!CMD! --failFast"
    )
    if !EVAL_HEAVY! equ 1 (
        set "CMD=!CMD! --heavy"
    )
    if !EVAL_EXPORT_FAILURES! equ 1 (
        set "CMD=!CMD! --exportFailures"
    )
    if !EVAL_ECE! equ 1 (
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
     if not "!VIZ_CSV!"=="" (
         set "CSV_FILE=!VIZ_CSV!"
     ) else (
         set "CSV_FILE=!ACTUAL_PROJECT_DIR!/Step2/EvaluationResults.csv"
     )
     echo "CSV File:  !CSV_FILE!"
     echo "Figure:    !VIZ_FIGSIZE!"
     echo "DPI:       !VIZ_DPI!"

     set "CMD=python Step_3_Visualize.py --csv \"!CSV_FILE!\" --figsize !VIZ_FIGSIZE! --dpi !VIZ_DPI!"
     if not "!VIZ_OUTPUT!"=="" set "CMD=!CMD! --output \"!VIZ_OUTPUT!\""
     if !VIZ_CALIBRATION! equ 1 set "CMD=!CMD! --calibration"
     if !VIZ_FAST! equ 1 set "CMD=!CMD! --fast"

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
     if not "!MULTITRIAL_EVALCSV!"=="" (
         set "EVAL_CSV_ARG=!MULTITRIAL_EVALCSV!"
     ) else (
         set "EVAL_CSV_ARG=!ACTUAL_PROJECT_DIR!/Step2/EvaluationResults.csv"
     )
     echo "Dataset:      !MULTITRIAL_DATASET!"
     echo "Trials:       !NUM_TRIALS!"
     echo "Train Split:  !TRIAL_TRAIN_SPLIT!"
     echo "Epochs:       !TRIAL_EPOCHS!"
     echo "Batch Size:   !TRIAL_BATCH_SIZE!"
     echo.

     set "CMD=python Step_4_MultiTrial.py --evalCsv \"!EVAL_CSV_ARG!\" --dataset \"!MULTITRIAL_DATASET!\" --numTrials !NUM_TRIALS! --trainSplit !TRIAL_TRAIN_SPLIT! --epochs !TRIAL_EPOCHS! --batchSize !TRIAL_BATCH_SIZE!"
     if not "!MULTITRIAL_OUTPUT!"=="" (
         set "CMD=!CMD! --output \"!MULTITRIAL_OUTPUT!\""
     ) else (
         set "CMD=!CMD! --output \"!ACTUAL_PROJECT_DIR!\""
     )
     if not "!MULTITRIAL_HPARAMS!"=="" set "CMD=!CMD! --hparams \"!MULTITRIAL_HPARAMS!\""
     if !MULTITRIAL_REEVAL_ONLY! equ 1 set "CMD=!CMD! --reevalOnly"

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
    echo "Device:      !EXPL_DEVICE!"
    echo "Max Images:  !EXPL_MAX_IMAGES!"
    echo "CAM Type:    !EXPL_CAM_TYPE!"
    echo "Balanced:    !EXPL_BALANCED!"
    if not "!EXPL_WEIGHTS!"=="" (
        echo "Weights:     !EXPL_WEIGHTS!"
    ) else (
        echo "Run:         !EXPL_RUN!"
    )
    echo "Output dir:  !EXPL_OUTPUT!"
    echo.

    set "CMD=python Step_5_Explainability.py"
    REM If explicit weights provided, prefer weights path (keep project arg)
    if not "!EXPL_WEIGHTS!"=="" (
        set "CMD=!CMD! --project \"!ACTUAL_PROJECT_DIR!\" --weights \"!EXPL_WEIGHTS!\""
    )
    REM If an EXPL_RUN is provided, choose the model path based on ENABLE_TUNING (match the .sh behavior)
    if not "!EXPL_RUN!"=="" (
        if "!ENABLE_TUNING!"=="1" (
            set "CMD=!CMD! --project \"!ACTUAL_PROJECT_DIR!\" --model \"!ACTUAL_PROJECT_DIR!\\Step1\\Tuning\\!EXPL_RUN!\""
        ) else (
            set "CMD=!CMD! --project \"!ACTUAL_PROJECT_DIR!\" --model \"!ACTUAL_PROJECT_DIR!\\Step1\\!EXPL_RUN!\""
        )
    )
    REM Core explainability args
    set "CMD=!CMD! --device !EXPL_DEVICE! --maxImages !EXPL_MAX_IMAGES! --camType !EXPL_CAM_TYPE! --figsize !EXPL_FIGSIZE! --dpi !EXPL_DPI! --fontSize !EXPL_FONTSIZE!"
    REM Input selection: prefer explicit input dir, otherwise use split=test (mirror the .sh logic)
    if not "!EXPL_INPUT_DIR!"=="" (
        set "CMD=!CMD! --inputDir \"!EXPL_INPUT_DIR!\""
    ) else (
        set "CMD=!CMD! --split test"
    )
    if not "!EXPL_OUTPUT!"=="" set "CMD=!CMD! --outputDir \"!EXPL_OUTPUT!\""
    if !EXPL_BALANCED! equ 1 set "CMD=!CMD! --balanced"
    if not "!EXPL_IMG_SIZE!"=="" set "CMD=!CMD! --imgSize !EXPL_IMG_SIZE!"
    if not "!EXPL_ALPHA!"=="" set "CMD=!CMD! --alpha !EXPL_ALPHA!"
    if not "!EXPL_TOPN!"=="" set "CMD=!CMD! --topN !EXPL_TOPN!"
    if !EXPL_CONTRAST! equ 1 set "CMD=!CMD! --contrast"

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
    set "CMD=%PYTHON_CMD% Step_6_Robustness.py --dataset \"!ROBUST_DATASET!\" --project \"!ACTUAL_PROJECT_DIR!\" --perturbations \"!ROBUST_PERTURBATIONS!\" --levels \"!ROBUST_LEVELS!\""
    if not "!ROBUST_MODEL!"=="" set "CMD=!CMD! --model \"!ROBUST_MODEL!\""
    if not "!ROBUST_BATCH!"=="" set "CMD=!CMD! --batch !ROBUST_BATCH!"
    if not "!ROBUST_MAXSAMPLES!"=="" set "CMD=!CMD! --maxSamples !ROBUST_MAXSAMPLES!"
    set "CMD=!CMD! --dpi !ROBUST_DPI!"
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
    set "CMD=%PYTHON_CMD% Step_7_Compression.py --project \"!ACTUAL_PROJECT_DIR!\" --method \"!COMP_METHOD!\" --levels \"!COMP_LEVELS!\""
    if not "!COMP_MODEL!"=="" set "CMD=!CMD! --model \"!COMP_MODEL!\""
    if not "!COMP_RUNS!"=="" set "CMD=!CMD! --runs !COMP_RUNS!"
    set "CMD=!CMD! --dpi !COMP_DPI!"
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
    if not "!AL_UNLABELED!"=="" set "CMD=!CMD! --unlabeled "!AL_UNLABELED!""
    if not "!AL_MODEL!"=="" set "CMD=!CMD! --model "!AL_MODEL!""
    if not "!AL_ITERATIONS!"=="" set "CMD=!CMD! --iterations !AL_ITERATIONS!"
    if not "!AL_BATCH!"=="" set "CMD=!CMD! --batch !AL_BATCH!"
    REM Args.py expects --selectBatchSize (not --selectBatch)
    if not "!AL_SELECTBATCH!"=="" set "CMD=!CMD! --selectBatchSize !AL_SELECTBATCH!"
    if not "!AL_NUMCLASSES!"=="" set "CMD=!CMD! --numClasses !AL_NUMCLASSES!"
    if not "!AL_CANDIDATE_MULTIPLIER!"=="" set "CMD=!CMD! --candidateMultiplier !AL_CANDIDATE_MULTIPLIER!"
    if "!AL_DIVERSITY_SAMPLING!"=="1" set "CMD=!CMD! --diversitySampling" & if not "!AL_CLUSTER_COUNT!"=="" set "CMD=!CMD! --clusterCount !AL_CLUSTER_COUNT!"
    if "!AL_AUTO_INGEST!"=="1" (
        set "CMD=!CMD! --autoIngest"
        if "!AL_CONTINUE_ON_PARTIAL!"=="1" set "CMD=!CMD! --continueOnPartial"
    )
    if not "!AL_INGEST_SIGNAL_PATH!"=="" set "CMD=!CMD! --ingestSignalPath "!AL_INGEST_SIGNAL_PATH!""
    if not "!AL_INGEST_LABELED_FOLDER!"=="" set "CMD=!CMD! --ingestLabeledFolder "!AL_INGEST_LABELED_FOLDER!""
    if not "!AL_INGEST_TIMEOUT!"=="" set "CMD=!CMD! --ingestTimeout !AL_INGEST_TIMEOUT!"
    if not "!AL_BENEFIT_THRESHOLD!"=="" set "CMD=!CMD! --benefitThreshold !AL_BENEFIT_THRESHOLD!"
    if not "!AL_BENEFIT_WEIGHT_CLUSTER!"=="" set "CMD=!CMD! --benefitWeightCluster !AL_BENEFIT_WEIGHT_CLUSTER!"
    set "CMD=!CMD! --dpi !AL_DPI!"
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
    set "CMD=%PYTHON_CMD% Step_9_DomainAdaptation.py --project \"!ACTUAL_PROJECT_DIR!\" --epochs !DA_EPOCHS! --batch !DA_BATCH! --imgsz !DA_IMGSZ!"
    if not "!DA_SOURCE_MODEL!"=="" set "CMD=!CMD! --sourceModel \"!DA_SOURCE_MODEL!\""
    if not "!DA_SOURCE_DATA!"=="" set "CMD=!CMD! --sourceData \"!DA_SOURCE_DATA!\""
    if not "!DA_TARGET_DATA!"=="" set "CMD=!CMD! --targetData \"!DA_TARGET_DATA!\""
    set "CMD=!CMD! --dpi !DA_DPI!"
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
    if not "!FAIR_PREDICTIONS!"=="" (
        set "FAIR_PRED_CSV=!FAIR_PREDICTIONS!"
    ) else (
        set "FAIR_PRED_CSV=!ACTUAL_PROJECT_DIR!/Step1/Predictions.csv"
    )
    set "CMD=%PYTHON_CMD% Step_10_Fairness.py --project "!ACTUAL_PROJECT_DIR!" --predictions "!FAIR_PRED_CSV!""
    set "CMD=!CMD! --dpi !FAIR_DPI!"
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
    set "DRIFT_CURRENT=%DRIFT_PREDICTIONS%"
    if not "%DRIFT_BASELINE%"=="" (
        set "DRIFT_BASELINE_ARG=--baseline "%DRIFT_BASELINE%""
    ) else (
        set "DRIFT_BASELINE_ARG="
    )
    set "CMD=%PYTHON_CMD% Step_11_DriftDetection.py --project "!ACTUAL_PROJECT_DIR!" --current "%DRIFT_CURRENT%" --metric %DRIFT_METRIC% --threshold %DRIFT_THRESHOLD% --maxSamples %DRIFT_MAXSAMPLES% --dpi %DRIFT_DPI%"
    if not "%DRIFT_BASELINE_ARG%"=="" set "CMD=%CMD% %DRIFT_BASELINE_ARG%"
    echo "Running: %CMD%"
    cmd /c %CMD%
    if errorlevel 1 (
        echo "ERROR: Step 11 failed!"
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
    set "CALIB_INPUT=%CALIB_PREDICTIONS%"
    set "CMD=%PYTHON_CMD% Step_12_ModelCalibration.py --project "!ACTUAL_PROJECT_DIR!" --predictions "%CALIB_INPUT%" --method %CALIB_METHOD% --valFraction %CALIB_VALFRACTION% --maxSamples %CALIB_MAXSAMPLES% --dpi %CALIB_DPI%"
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

echo.
echo "======================================================================="
echo "Pipeline finished."
REM Show which steps were enabled (1 = enabled)
echo "Steps enabled: RUN1=!RUN_STEP_1! RUN2=!RUN_STEP_2! RUN3=!RUN_STEP_3! RUN4=!RUN_STEP_4! RUN5=!RUN_STEP_5! RUN6=!RUN_STEP_6! RUN7=!RUN_STEP_7! RUN8=!RUN_STEP_8! RUN9=!RUN_STEP_9! RUN10=!RUN_STEP_10! RUN11=!RUN_STEP_11! RUN12=!RUN_STEP_12!"
echo "Results saved to: !ACTUAL_PROJECT_DIR!"
echo "======================================================================="
echo.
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
echo.
echo "Next steps:"
echo "  1. Review !ACTUAL_PROJECT_DIR!/Step2/!EVAL_OUTPUT! for best model."
echo "  2. View !ACTUAL_PROJECT_DIR!/BubblePlot.png for visual performance comparison (if generated)."
echo "  3. Analyze !ACTUAL_PROJECT_DIR!/Step4/ for robustness (if Step 4 was run)."
echo "  4. Inspect !ACTUAL_PROJECT_DIR!/Step5/ for interpretation overlays and CSVs (if run)."
echo.
echo "Helpful tips:"
echo "  - To re-run only explainability, set RUN_STEP_5=1 and all other RUN_STEP_* to 0."
echo "  - If you want timestamped outputs (separate directories for each run), set TIMESTAMP_POSTFIX=1."
echo "  - If you see PATH or Python errors, ensure your Python environment has required packages (see README.md)."
echo.

pause
