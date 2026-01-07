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
    echo "  RUN_STEP_0..10    Enable (1) or disable (0) each pipeline step."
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
    echo "  RUN_STEP_0..10   Enable (1) or disable (0) each pipeline step."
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
echo "To enable a step set RUN_STEP_0=1 (or RUN_STEP_1..RUN_STEP_10) near the top of this file."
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

REM Append timestamp to project directory name?
REM 1 = yes (e.g., Experiments_20231216_143052).
REM 0 = no (use project name as-is).
set "TIMESTAMP_POSTFIX=0"

REM Project directory where all results will be saved.
set "PROJECT_DIR=Experiments"

REM Random seed for reproducibility.
set "RANDOM_SEED=42"

REM Determine ACTUAL_PROJECT_DIR: append timestamp when TIMESTAMP_POSTFIX=1 so downstream steps reference the real folder
if "%TIMESTAMP_POSTFIX%"=="1" (
    for /f %%t in ('powershell -NoProfile -Command "(Get-Date).ToString('yyyyMMdd_HHmmss')"') do set "timestamp=%%t"
    REM Use delayed expansion for timestamp since setlocal enabledelayedexpansion is active
    set "ACTUAL_PROJECT_DIR=%PROJECT_DIR%_!timestamp!"
) else (
    set "ACTUAL_PROJECT_DIR=%PROJECT_DIR%"
)

REM ========================================================================
REM STEP 1 CONFIGURATION - Training and Hyperparameter Tuning.
REM ========================================================================

REM YOLO model architecture.
REM Options: yolo11n-cls.pt, yolo11s-cls.pt, yolo11m-cls.pt, yolo11l-cls.pt, yolo11x-cls.pt.
set "MODEL=yolo11n-cls.pt"

REM Training epochs for standard training.
set "EPOCHS=5"

REM Image size for training.
set "IMG_SIZE=640"

REM Batch size for training.
set "BATCH_SIZE=16"

REM Experiment name prefix.
set "EXPERIMENT_NAME=Classification-Experiment"

REM Data split ratios (train/val/test must sum to <= 1.0).
set "VAL_SPLIT=0.1"
set "TEST_SPLIT=0.1"

REM Comprehensive tuning configuration.
REM Enable tuning? 1 = yes (test multiple models), 0 = no (train single model).
set "ENABLE_TUNING=1"

REM Number of epochs for each tuning experiment.
set "TUNE_EPOCHS=5"

REM Hyperparameters file path (used for tuning).
set "HYPERPARAMS_FILE=hyperparameters.json"
REM Include inactive hyperparameter sets during tuning? 1 = yes (adds --includeInactive), 0 = no.
set "INCLUDE_INACTIVE=0"

REM Maximum number of experiments to run during tuning.
REM If less than total possible, random subset will be selected.
REM Leave empty (or "") to run all experiments.
set "MAX_EXPERIMENTS=3"

REM Resume tuning from previous progress?
REM 1 = yes (load Tuning_Progress.json and skip completed experiments).
REM 0 = no (start fresh tuning).
set "RESUME_TUNING=0"

REM Clean start mode (removes existing project directory)?
REM 1 = yes (delete existing experiments before starting - WARNING: deletes all previous experiments!).
REM 0 = no (keep existing experiments).
set "CLEAN_START=0"

REM ========================================================================
REM STEP 2 CONFIGURATION - Evaluation and Metrics Aggregation.
REM ========================================================================

REM Which experiments to evaluate.
REM Options: "tuning" (tuned models), "runs" (single runs), "all" (both).
set "EVAL_SUBSET=tuning"

REM Which split to evaluate on.
REM Options: "test", "val".
set "EVAL_SPLIT=test"

REM Output filename for evaluation results.
set "EVAL_OUTPUT=EvaluationResults.csv"

REM Figures output directory for evaluation (optional).
set "EVAL_FIGURES_DIR="

REM Heavy evaluation flags.
set "EVAL_HEAVY=0"
set "EVAL_EXPORT_FAILURES=0"
set "EVAL_ECE=0"

REM Visualization flags for evaluation results.
set "VIZ_CALIBRATION=0"
set "VIZ_FAST=0"

REM Multi-trial re-evaluation flag.
set "MULTITRIAL_REEVAL_ONLY=0"

REM ========================================================================
REM STEP 3 CONFIGURATION - Result Visualization.
REM ========================================================================

REM Figure size (WxH).
set "VIZ_FIGSIZE=14x10"

REM DPI for output image.
set "VIZ_DPI=720"

REM ========================================================================
REM STEP 4 CONFIGURATION - Multi-Trial Evaluation.
REM ========================================================================

REM Path to prepared dataset for multi-trial.
set "MULTITRIAL_DATASET=%OUTPUT_DIR%"

REM Number of independent trials to run.
set "NUM_TRIALS=3"

REM Train/test split ratio for each trial (0.8 = 80% train, 20% test).
set "TRIAL_TRAIN_SPLIT=0.8"

REM Number of epochs for training in each trial.
set "TRIAL_EPOCHS=4"

REM Batch size for trial training.
set "TRIAL_BATCH_SIZE=16"

REM ========================================================================
REM STEP 5 CONFIGURATION - Explainability (Grad-CAM variants).
REM ========================================================================

REM Choose a run name under the project to explain (overrides EXPL_WEIGHTS if set empty).
REM Example: yolo11n-cls_Default.
set "EXPL_RUN=yolo11n-cls_VeryLowLR"

REM Alternatively, point to a specific weights file to explain.
REM Example: Experiments\yolo11n-cls_Default\weights\best.pt.
set "EXPL_WEIGHTS="

REM Device: cpu | cuda.
set "EXPL_DEVICE=cpu"

REM Maximum images to process.
set "EXPL_MAX_IMAGES=5"

REM Balance classes when selecting images? 1 = yes, 0 = no.
set "EXPL_BALANCED=1"

REM Optional output directory for explainability outputs (defaults under Experiments\Step5).
set "EXPL_OUTPUT="

REM Debug mode for explainability. 1 = verbose logging, 0 = normal.
set "EXPL_DEBUG=0"

REM Input directory for explainability (contains class subdirectories).
REM Leave empty to use dataset path from run args.yaml.
REM Example: "Lung Cancer Dataset YOLO\test" or full path.
set "EXPL_INPUT_DIR=Lung Cancer Dataset YOLO\test"

REM CAM variant: supported options include the following.
REM   gradcam, gradcampp, xgradcam, eigencam, layercam, scorecam, ablationcam.
REM Default selects 'gradcam' here; change to any supported option above.
REM Use 'all' to run explainability for every supported method in sequence.
set "EXPL_CAM_TYPE=gradcam"

REM Figure parameters for explainability outputs.
REM Size in inches WxH (e.g., 14x12). DPI controls resolution. font size controls text scaling.
set "EXPL_FIGSIZE=14x12"
set "EXPL_DPI=300"
set "EXPL_FONTSIZE=16"

REM ========================================================================
REM OPTIONAL: Conda Environment Activation.
REM ========================================================================

call conda activate tf
if errorlevel 1 (
    echo "WARNING: Failed to activate conda environment. Using system Python..."
)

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
echo "Steps enabled:    RUN1=%RUN_STEP_1% RUN2=%RUN_STEP_2% RUN3=%RUN_STEP_3% RUN4=%RUN_STEP_4% RUN5=%RUN_STEP_5% RUN6=%RUN_STEP_6% RUN7=%RUN_STEP_7% RUN8=%RUN_STEP_8% RUN9=%RUN_STEP_9% RUN10=%RUN_STEP_10%"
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
    echo "Dataset:    %DATASET_PATH%"
    echo "Output:     %DATASET_PATH%\DatasetConfig.json"
    if "%DRY_RUN%"=="0" (
        python Step_0_GenerateConfig.py --dataset "%DATASET_PATH%" --output "%DATASET_PATH%\DatasetConfig.json"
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
        set "CMD=python Step_1_Train.py --dataset \"!DATASET_PATH!\" --datasetConfig \"!DATASET_CONFIG!\" --outputDir \"!OUTPUT_DIR!\" --model !MODEL! --epochs !EPOCHS! --imgsz !IMG_SIZE! --batch !BATCH_SIZE! --project \"!ACTUAL_PROJECT_DIR!\" --name \"!EXPERIMENT_NAME!\" --valSplit !VAL_SPLIT! --testSplit !TEST_SPLIT!"
    ) else (
        set "CMD=python Step_1_Train.py --dataset \"!DATASET_PATH!\" --outputDir \"!OUTPUT_DIR!\" --model !MODEL! --epochs !EPOCHS! --imgsz !IMG_SIZE! --batch !BATCH_SIZE! --project \"!ACTUAL_PROJECT_DIR!\" --name \"!EXPERIMENT_NAME!\" --valSplit !VAL_SPLIT! --testSplit !TEST_SPLIT!"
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

    python Step_2_Evaluate.py ^
      --project "!ACTUAL_PROJECT_DIR!" ^
      --subset !EVAL_SUBSET! ^
      --split !EVAL_SPLIT! ^
      --output "!EVAL_OUTPUT!" --figuresDir "!EVAL_FIGURES_DIR!" %maybeHeavy%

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
    echo "CSV File:  !ACTUAL_PROJECT_DIR!/Step2/EvaluationResults.csv"
    echo "Figure:    !VIZ_FIGSIZE!"
    echo "DPI:       !VIZ_DPI!"
    echo.

    python Step_3_Visualize.py ^
      --csv "!ACTUAL_PROJECT_DIR!/Step2/EvaluationResults.csv" ^
      --figsize !VIZ_FIGSIZE! ^
      --dpi !VIZ_DPI! %maybeVizCalib% %maybeVizFast%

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
    echo "Eval CSV:     !ACTUAL_PROJECT_DIR!/Step2/EvaluationResults.csv"
    echo "Dataset:      !MULTITRIAL_DATASET!"
    echo "Trials:       !NUM_TRIALS!"
    echo "Train Split:  !TRIAL_TRAIN_SPLIT!"
    echo "Epochs:       !TRIAL_EPOCHS!"
    echo "Batch Size:   !TRIAL_BATCH_SIZE!"
    echo.

    python Step_4_MultiTrial.py ^
      --evalCsv "!ACTUAL_PROJECT_DIR!/Step2/EvaluationResults.csv" ^
      --dataset "!MULTITRIAL_DATASET!" ^
      --numTrials !NUM_TRIALS! ^
      --trainSplit !TRIAL_TRAIN_SPLIT! ^
      --epochs !TRIAL_EPOCHS! ^
      --batchSize !TRIAL_BATCH_SIZE! ^
      --seed !RANDOM_SEED! ^
      --output "!ACTUAL_PROJECT_DIR!" %maybeReevalOnly%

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
    echo "Debug:       !EXPL_DEBUG!"
    if "!EXPL_WEIGHTS!" neq "" (
        echo "Weights:     !EXPL_WEIGHTS!"
    ) else (
        echo "Run:         !EXPL_RUN!"
    )
    echo "Output dir:  !EXPL_OUTPUT!"
    echo.

    REM Support EXPL_CAM_TYPE=all to run all supported methods in sequence.
    if /I "!EXPL_CAM_TYPE!"=="all" (
        REM Iterate through list of methods.
        for %%M in (gradcam gradcampp xgradcam eigencam layercam scorecam ablationcam saliency smoothgrad integratedgradients occlusion gradxinput) do (
            if not "!EXPL_WEIGHTS!"=="" (
                set "CMD=python Step_5_Explainability.py --weights "!EXPL_WEIGHTS!" --device !EXPL_DEVICE! --maxImages !EXPL_MAX_IMAGES! --camType %%M --figsize !EXPL_FIGSIZE! --dpi !EXPL_DPI! --fontSize !EXPL_FONTSIZE!"
                if not "!EXPL_INPUT_DIR!"=="" set "CMD=!CMD! --inputDir "!EXPL_INPUT_DIR!""
            ) else if not "!EXPL_RUN!"=="" (
                set "CMD=python Step_5_Explainability.py --project "!ACTUAL_PROJECT_DIR!" --run "!EXPL_RUN!" --device !EXPL_DEVICE! --maxImages !EXPL_MAX_IMAGES! --camType %%M --figsize !EXPL_FIGSIZE! --dpi !EXPL_DPI! --fontSize !EXPL_FONTSIZE!"
                if not "!EXPL_INPUT_DIR!"=="" (
                    set "CMD=!CMD! --inputDir "!EXPL_INPUT_DIR!""
                ) else (
                    set "CMD=!CMD! --split test"
                )
            ) else (
                echo "Skipping Step 5: set EXPL_RUN or EXPL_WEIGHTS in the script to run explainability."
                if "%PAUSE_ON_ERROR%"=="1" pause
                exit /b 0
            )
            if !EXPL_DEBUG! equ 1 set "CMD=!CMD! --debug"
            if not "!EXPL_OUTPUT!"=="" set "CMD=!CMD! --outputDir !EXPL_OUTPUT!"

            echo "Running: !CMD!"
            cmd /c !CMD!
            if errorlevel 1 (
                echo "ERROR: explainability failed for camType=%%M. Exiting."
                if "%PAUSE_ON_ERROR%"=="1" pause
                exit /b 1
            )
        )
    ) else (
        REM Single selected method behavior (preserve previous logic).
        if not "!EXPL_WEIGHTS!"=="" (
            set "CMD=python Step_5_Explainability.py --weights "!EXPL_WEIGHTS!" --device !EXPL_DEVICE! --maxImages !EXPL_MAX_IMAGES! --camType !EXPL_CAM_TYPE! --figsize !EXPL_FIGSIZE! --dpi !EXPL_DPI! --fontSize !EXPL_FONTSIZE!"
            if not "!EXPL_INPUT_DIR!"=="" set "CMD=!CMD! --inputDir "!EXPL_INPUT_DIR!""
        ) else if not "!EXPL_RUN!"=="" (
            set "CMD=python Step_5_Explainability.py --project "!ACTUAL_PROJECT_DIR!" --run "!EXPL_RUN!" --device !EXPL_DEVICE! --maxImages !EXPL_MAX_IMAGES! --camType !EXPL_CAM_TYPE! --figsize !EXPL_FIGSIZE! --dpi !EXPL_DPI! --fontSize !EXPL_FONTSIZE!"
            if not "!EXPL_INPUT_DIR!"=="" (
                set "CMD=!CMD! --inputDir "!EXPL_INPUT_DIR!""
            ) else (
                set "CMD=!CMD! --split test"
            )
        ) else (
            echo "Skipping Step 5: set EXPL_RUN or EXPL_WEIGHTS in the script to run explainability."
            if "%PAUSE_ON_ERROR%"=="1" pause
            exit /b 0
        )
        if !EXPL_DEBUG! equ 1 set "CMD=!CMD! --debug"
        if not "!EXPL_OUTPUT!"=="" set "CMD=!CMD! --outputDir !EXPL_OUTPUT!"
        if !EXPL_BALANCED! equ 1 set "CMD=!CMD! --balanced"

        REM Use delayed expansion to run the command constructed above reliably inside parentheses.
        echo "Running: !CMD!"
        cmd /c !CMD!
        if errorlevel 1 (
            echo "ERROR: Step 5 failed!"
            if "%PAUSE_ON_ERROR%"=="1" pause
            exit /b 1
        )
    )
)

REM ========================================================================
REM STEP 6 CONFIGURATION - Robustness (perturbation testing).
REM ========================================================================
REM Description: Runs the model (or a deterministic simulator) across a set of
REM perturbations (gaussian noise, brightness, blur, etc.) and multiple levels
REM to produce a robustness report. Provide either a prepared YOLO dataset
REM (ROBUST_DATASET) or a previously saved model path (ROBUST_MODEL).
REM Example: set "ROBUST_DATASET=PreparedDataset-YOLO" and optionally
REM "ROBUST_MODEL=Experiments\BestModel\weights\best.pt"
set "ROBUST_DATASET=%OUTPUT_DIR%"
set "ROBUST_MODEL="
set "ROBUST_PERTURBATIONS=gaussian,brightness,blur"
set "ROBUST_LEVELS=5,10,20"
set "ROBUST_DEVICE=cpu"
set "ROBUST_BATCH=8"
set "ROBUST_MAXSAMPLES=200"

REM ========================================================================
REM STEP 7 CONFIGURATION - Compression and latency benchmarking.
REM ========================================================================
REM Description: Evaluate model size reductions and latency after compression
REM methods (quantize/dynamic or simulated pruning). Set COMP_MODEL to point
REM to the weights file you wish to compress/benchmark.
REM Example: set "COMP_MODEL=Experiments\MyRun\weights\best.pt" and
REM "COMP_METHOD=quantize".
set "COMP_MODEL="
set "COMP_METHOD=quantize"
set "COMP_LEVELS=0.25,0.5,0.75"
set "COMP_DEVICE=cpu"
set "COMP_RUNS=20"

REM ========================================================================
REM STEP 8 CONFIGURATION - Active Learning (simulation).
REM ========================================================================
REM Description: Simulated active learning loop. Provide an "unlabeled" folder
REM containing images to select from. If a model is provided it will be used
REM for uncertainty-based selection; otherwise deterministic selection sim is used.
REM Example: set "AL_UNLABELED=UnlabeledPool" and optionally "AL_MODEL=path\to\model.pt".
set "AL_UNLABELED="
set "AL_MODEL="
set "AL_ITERATIONS=3"
set "AL_BATCH=10"
set "AL_SELECTBATCH=8"
set "AL_NUMCLASSES=3"

REM ========================================================================
REM STEP 9 CONFIGURATION - Domain Adaptation.
REM ========================================================================
REM Description: Fine-tune a source model on a target dataset. Provide source
REM model and paths to source and target datasets. If Ultralytics is unavailable
REM a deterministic simulation is written to the report instead.
REM Example: set "DA_SOURCE_MODEL=Experiments\Best.pt" and "DA_TARGET_DATA=Target-YOLO".
set "DA_SOURCE_MODEL="
set "DA_SOURCE_DATA="
set "DA_TARGET_DATA="
set "DA_EPOCHS=5"
set "DA_BATCH=8"
set "DA_IMGSZ=224"

REM ========================================================================
REM STEP 10 CONFIGURATION - Fairness and subgroup analysis.
REM ========================================================================
REM Description: Compute group-wise metrics and simple disparity measures from
REM a Predictions.csv (per-image predictions). If not provided, a basic
REM deterministic report may be generated.
REM Example: set "FAIR_PREDICTIONS=Experiments\Step2\Predictions.csv".
set "FAIR_PREDICTIONS="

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
echo "Steps enabled:    RUN1=%RUN_STEP_1% RUN2=%RUN_STEP_2% RUN3=%RUN_STEP_3% RUN4=%RUN_STEP_4% RUN5=%RUN_STEP_5% RUN6=%RUN_STEP_6% RUN7=%RUN_STEP_7% RUN8=%RUN_STEP_8% RUN9=%RUN_STEP_9% RUN10=%RUN_STEP_10%"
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
    echo "Dataset:    %DATASET_PATH%"
    echo "Output:     %DATASET_PATH%\DatasetConfig.json"
    if "%DRY_RUN%"=="0" (
        python Step_0_GenerateConfig.py --dataset "%DATASET_PATH%" --output "%DATASET_PATH%\DatasetConfig.json"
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
        set "CMD=python Step_1_Train.py --dataset \"!DATASET_PATH!\" --datasetConfig \"!DATASET_CONFIG!\" --outputDir \"!OUTPUT_DIR!\" --model !MODEL! --epochs !EPOCHS! --imgsz !IMG_SIZE! --batch !BATCH_SIZE! --project \"!ACTUAL_PROJECT_DIR!\" --name \"!EXPERIMENT_NAME!\" --valSplit !VAL_SPLIT! --testSplit !TEST_SPLIT!"
    ) else (
        set "CMD=python Step_1_Train.py --dataset \"!DATASET_PATH!\" --outputDir \"!OUTPUT_DIR!\" --model !MODEL! --epochs !EPOCHS! --imgsz !IMG_SIZE! --batch !BATCH_SIZE! --project \"!ACTUAL_PROJECT_DIR!\" --name \"!EXPERIMENT_NAME!\" --valSplit !VAL_SPLIT! --testSplit !TEST_SPLIT!"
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

    python Step_2_Evaluate.py ^
      --project "!ACTUAL_PROJECT_DIR!" ^
      --subset !EVAL_SUBSET! ^
      --split !EVAL_SPLIT! ^
      --output "!EVAL_OUTPUT!" --figuresDir "!EVAL_FIGURES_DIR!" %maybeHeavy%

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
    echo "CSV File:  !ACTUAL_PROJECT_DIR!/Step2/EvaluationResults.csv"
    echo "Figure:    !VIZ_FIGSIZE!"
    echo "DPI:       !VIZ_DPI!"
    echo.

    python Step_3_Visualize.py ^
      --csv "!ACTUAL_PROJECT_DIR!/Step2/EvaluationResults.csv" ^
      --figsize !VIZ_FIGSIZE! ^
      --dpi !VIZ_DPI! %maybeVizCalib% %maybeVizFast%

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
    echo "Eval CSV:     !ACTUAL_PROJECT_DIR!/Step2/EvaluationResults.csv"
    echo "Dataset:      !MULTITRIAL_DATASET!"
    echo "Trials:       !NUM_TRIALS!"
    echo "Train Split:  !TRIAL_TRAIN_SPLIT!"
    echo "Epochs:       !TRIAL_EPOCHS!"
    echo "Batch Size:   !TRIAL_BATCH_SIZE!"
    echo.

    python Step_4_MultiTrial.py ^
      --evalCsv "!ACTUAL_PROJECT_DIR!/Step2/EvaluationResults.csv" ^
      --dataset "!MULTITRIAL_DATASET!" ^
      --numTrials !NUM_TRIALS! ^
      --trainSplit !TRIAL_TRAIN_SPLIT! ^
      --epochs !TRIAL_EPOCHS! ^
      --batchSize !TRIAL_BATCH_SIZE! ^
      --seed !RANDOM_SEED! ^
      --output "!ACTUAL_PROJECT_DIR!" %maybeReevalOnly%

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
    echo "Debug:       !EXPL_DEBUG!"
    if "!EXPL_WEIGHTS!" neq "" (
        echo "Weights:     !EXPL_WEIGHTS!"
    ) else (
        echo "Run:         !EXPL_RUN!"
    )
    echo "Output dir:  !EXPL_OUTPUT!"
    echo.

    REM Support EXPL_CAM_TYPE=all to run all supported methods in sequence.
    if /I "!EXPL_CAM_TYPE!"=="all" (
        REM Iterate through list of methods.
        for %%M in (gradcam gradcampp xgradcam eigencam layercam scorecam ablationcam saliency smoothgrad integratedgradients occlusion gradxinput) do (
            if not "!EXPL_WEIGHTS!"=="" (
                set "CMD=python Step_5_Explainability.py --weights "!EXPL_WEIGHTS!" --device !EXPL_DEVICE! --maxImages !EXPL_MAX_IMAGES! --camType %%M --figsize !EXPL_FIGSIZE! --dpi !EXPL_DPI! --fontSize !EXPL_FONTSIZE!"
                if not "!EXPL_INPUT_DIR!"=="" set "CMD=!CMD! --inputDir "!EXPL_INPUT_DIR!""
            ) else if not "!EXPL_RUN!"=="" (
                set "CMD=python Step_5_Explainability.py --project "!ACTUAL_PROJECT_DIR!" --run "!EXPL_RUN!" --device !EXPL_DEVICE! --maxImages !EXPL_MAX_IMAGES! --camType %%M --figsize !EXPL_FIGSIZE! --dpi !EXPL_DPI! --fontSize !EXPL_FONTSIZE!"
                if not "!EXPL_INPUT_DIR!"=="" (
                    set "CMD=!CMD! --inputDir "!EXPL_INPUT_DIR!""
                ) else (
                    set "CMD=!CMD! --split test"
                )
            ) else (
                echo "Skipping Step 5: set EXPL_RUN or EXPL_WEIGHTS in the script to run explainability."
                if "%PAUSE_ON_ERROR%"=="1" pause
                exit /b 0
            )
            if !EXPL_DEBUG! equ 1 set "CMD=!CMD! --debug"
            if not "!EXPL_OUTPUT!"=="" set "CMD=!CMD! --outputDir !EXPL_OUTPUT!"

            echo "Running: !CMD!"
            cmd /c !CMD!
            if errorlevel 1 (
                echo "ERROR: explainability failed for camType=%%M. Exiting."
                if "%PAUSE_ON_ERROR%"=="1" pause
                exit /b 1
            )
        )
    ) else (
        REM Single selected method behavior (preserve previous logic).
        if not "!EXPL_WEIGHTS!"=="" (
            set "CMD=python Step_5_Explainability.py --weights "!EXPL_WEIGHTS!" --device !EXPL_DEVICE! --maxImages !EXPL_MAX_IMAGES! --camType !EXPL_CAM_TYPE! --figsize !EXPL_FIGSIZE! --dpi !EXPL_DPI! --fontSize !EXPL_FONTSIZE!"
            if not "!EXPL_INPUT_DIR!"=="" set "CMD=!CMD! --inputDir "!EXPL_INPUT_DIR!""
        ) else if not "!EXPL_RUN!"=="" (
            set "CMD=python Step_5_Explainability.py --project "!ACTUAL_PROJECT_DIR!" --run "!EXPL_RUN!" --device !EXPL_DEVICE! --maxImages !EXPL_MAX_IMAGES! --camType !EXPL_CAM_TYPE! --figsize !EXPL_FIGSIZE! --dpi !EXPL_DPI! --fontSize !EXPL_FONTSIZE!"
            if not "!EXPL_INPUT_DIR!"=="" (
                set "CMD=!CMD! --inputDir "!EXPL_INPUT_DIR!""
            ) else (
                set "CMD=!CMD! --split test"
            )
        ) else (
            echo "Skipping Step 5: set EXPL_RUN or EXPL_WEIGHTS in the script to run explainability."
            if "%PAUSE_ON_ERROR%"=="1" pause
            exit /b 0
        )
        if !EXPL_DEBUG! equ 1 set "CMD=!CMD! --debug"
        if not "!EXPL_OUTPUT!"=="" set "CMD=!CMD! --outputDir !EXPL_OUTPUT!"
        if !EXPL_BALANCED! equ 1 set "CMD=!CMD! --balanced"

        REM Use delayed expansion to run the command constructed above reliably inside parentheses.
        echo "Running: !CMD!"
        cmd /c !CMD!
        if errorlevel 1 (
            echo "ERROR: Step 5 failed!"
            if "%PAUSE_ON_ERROR%"=="1" pause
            exit /b 1
        )
    )
)

if "%RUN_STEP_6%"=="1" (
    echo.
    echo "[STEP 6] Robustness testing..."
    "%PYTHON_CMD%" Step_6_Robustness.py --dataset "%ROBUST_DATASET%" --model "%ROBUST_MODEL%" --project "%ACTUAL_PROJECT_DIR%" --perturbations "%ROBUST_PERTURBATIONS%" --levels "%ROBUST_LEVELS%" --device "%ROBUST_DEVICE%" --batch %ROBUST_BATCH% --maxSamples %ROBUST_MAXSAMPLES%
    if errorlevel 1 (
        echo "ERROR: Step 6 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

if "%RUN_STEP_7%"=="1" (
    echo.
    echo "[STEP 7] Compression and latency benchmarking..."
    "%PYTHON_CMD%" Step_7_Compression.py --model "%COMP_MODEL%" --project "%ACTUAL_PROJECT_DIR%" --method "%COMP_METHOD%" --levels "%COMP_LEVELS%" --device "%COMP_DEVICE%" --runs %COMP_RUNS%
    if errorlevel 1 (
        echo "ERROR: Step 7 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

if "%RUN_STEP_8%"=="1" (
    echo.
    echo "[STEP 8] Active Learning simulation..."
    "%PYTHON_CMD%" Step_8_ActiveLearning.py --unlabeled "%AL_UNLABELED%" --model "%AL_MODEL%" --project "%ACTUAL_PROJECT_DIR%" --iterations %AL_ITERATIONS% --batch %AL_BATCH% --selectBatchSize %AL_SELECTBATCH% --numClasses %AL_NUMCLASSES%
    if errorlevel 1 (
        echo "ERROR: Step 8 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

if "%RUN_STEP_9%"=="1" (
    echo.
    echo "[STEP 9] Domain Adaptation..."
    "%PYTHON_CMD%" Step_9_DomainAdaptation.py --sourceModel "%DA_SOURCE_MODEL%" --sourceData "%DA_SOURCE_DATA%" --targetData "%DA_TARGET_DATA%" --epochs %DA_EPOCHS% --project "%ACTUAL_PROJECT_DIR%" --batch %DA_BATCH% --imgsz %DA_IMGSZ%
    if errorlevel 1 (
        echo "ERROR: Step 9 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

if "%RUN_STEP_10%"=="1" (
    echo.
    echo "[STEP 10] Fairness and subgroup analysis..."
    "%PYTHON_CMD%" Step_10_Fairness.py --predictions "%FAIR_PREDICTIONS%" --project "%ACTUAL_PROJECT_DIR%"
    if errorlevel 1 (
        echo "ERROR: Step 10 failed!"
        if "%PAUSE_ON_ERROR%"=="1" (
            set /p CONTINUE="Press Enter to continue..."
        )
        exit /b 1
    )
)

echo.
echo "========================================================================"
echo "All steps completed successfully!"
echo "========================================================================"
echo.
echo "Results saved to: !ACTUAL_PROJECT_DIR!"
echo.
echo "Generated files:"
echo "  - EvaluationResults.csv - Metrics for all experiments."
echo "  - BubblePlot.png - Visualization of model vs config performance."
echo "  - Step4/ - Robust validation results."
echo "  - Step5/ - Grad-CAM / Guided Grad-CAM overlays and CSVs (if run)."
echo.
echo "Next steps:"
echo "  1. Review EvaluationResults.csv for best model."
echo "  2. View BubblePlot.png for visual performance comparison."
echo "  3. Analyze Step4 for robustness."
echo "  4. Inspect Experiments\Step5\ for interpretation overlays and CSVs."
echo.

echo "Helpful tips:"
echo "  - To re-run only explainability, set RUN_STEP_5=1 and all other RUN_STEP_* to 0."
echo "  - If you want timestamped outputs (separate directories for each run), set TIMESTAMP_POSTFIX=1."
echo "  - If you see PATH or Python errors, ensure your Python environment has required packages (see README.md)."
echo.

pause
