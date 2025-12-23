@echo off
REM ========================================================================
REM Complete Classification Pipeline Launcher
REM ========================================================================
REM This script runs the complete workflow for image classification:
REM   Step 1: Train/Tune YOLO11 models
REM   Step 2: Evaluate all experiments
REM   Step 3: Visualize results
REM   Step 4: Multi-trial robust validation
REM   Step 5: Explainability (e.g. Grad-CAM)
REM
REM Works with ANY image classification dataset - not limited to IQ-OTHNCCD
REM Edit the CONFIGURATION section below to customize all parameters
REM ========================================================================

setlocal enabledelayedexpansion
echo.
echo ========================================================================
echo Complete Image Classification Pipeline
echo ========================================================================
echo.

echo NOTE: Edit this file to configure which steps to run and dataset paths.
echo To enable a step set RUN_STEP_1=1 (or 2/3/4/5) near the top of this file.
echo For timestamped runs set TIMESTAMP_POSTFIX=1. For a clean start set CLEAN_START=1 (WARNING: deletes old results!).
echo.

REM Check Python availability
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo -> Install Python 3.8+ and ensure "python" is available in PATH
    pause
    exit /b 1
)

REM ========================================================================
REM PIPELINE EXECUTION CONTROL - Set to 1 to enable, 0 to disable
REM ========================================================================
set "RUN_STEP_1=0"
set "RUN_STEP_2=0"
set "RUN_STEP_3=0"
set "RUN_STEP_4=0"
set "RUN_STEP_5=1"

REM ========================================================================
REM COMMON CONFIGURATION
REM ========================================================================

REM Dataset path - works with any image classification dataset
REM Examples:
REM   "The IQ-OTHNCCD lung cancer dataset"
REM   "path/to/cifar10"
REM   "medical_images"
REM For Windows local: "The IQ-OTHNCCD lung cancer dataset"
set "DATASET_PATH=C:\Users\Hossam\Downloads\IQ-OTHNCCD\CT Scan Images of Lung Cancer Patients\Lung Cancer Dataset"

REM Dataset configuration file for IQ-OTHNCCD
set "DATASET_CONFIG=dataset_config_ct_scan.json"

REM Output directory for prepared YOLO format dataset
set "OUTPUT_DIR=Lung Cancer Dataset YOLO"

REM Project directory where all results will be saved
set "PROJECT_DIR=Experiments"

REM Random seed for reproducibility
set "RANDOM_SEED=42"

REM ------------------------------------------------------------------------
REM Quick tips: common variables you may want to change before running:
REM  - DATASET_PATH           : path to your dataset (required for Step 1)
REM  - DATASET_CONFIG         : optional JSON mapping file (see dataset_config_*.json)
REM  - OUTPUT_DIR             : where prepared YOLO dataset is written
REM  - PROJECT_DIR            : general experiments/results root
REM  - RUN_STEP_*             : enable/disable pipeline steps
REM  - TIMESTAMP_POSTFIX      : 1 to append timestamp to project dir
REM  - CLEAN_START            : 1 to delete old experiments before Step 1 (WARNING)
REM ------------------------------------------------------------------------

REM ========================================================================
REM STEP 1 CONFIGURATION - Training and Hyperparameter Tuning
REM ========================================================================

REM YOLO model architecture
REM Options: yolo11n-cls.pt, yolo11s-cls.pt, yolo11m-cls.pt, yolo11l-cls.pt, yolo11x-cls.pt
set "MODEL=yolo11n-cls.pt"

REM Training epochs for standard training
set "EPOCHS=5"

REM Image size for training
set "IMG_SIZE=640"

REM Batch size for training
set "BATCH_SIZE=16"

REM Experiment name prefix
set "EXPERIMENT_NAME=Classification-Experiment"

REM Data split ratios (train/val/test must sum to <= 1.0)
set "VAL_SPLIT=0.1"
set "TEST_SPLIT=0.1"

REM Comprehensive tuning configuration.
REM Enable tuning? 1 = yes (test multiple models), 0 = no (train single model).
set "ENABLE_TUNING=1"

REM Number of epochs for each tuning experiment.
set "TUNE_EPOCHS=5"

REM Hyperparameters file path (used for tuning).
set "HYPERPARAMS_FILE=hyperparameters.json"

REM Maximum number of experiments to run during tuning.
REM If less than total possible, random subset will be selected.
REM Leave empty (or "") to run all experiments.
set "MAX_EXPERIMENTS=3"
REM Example: set "MAX_EXPERIMENTS=10" to run only 10 random experiments.

REM Resume tuning from previous progress?
REM 1 = yes (load Tuning_Progress.json and skip completed experiments).
REM 0 = no (start fresh tuning).
set "RESUME_TUNING=0"

REM Clean start mode (removes existing project directory)?
REM 1 = yes (delete existing experiments before starting - WARNING: deletes all data!).
REM 0 = no (keep existing experiments).
set "CLEAN_START=0"

REM Append timestamp to project directory name?
REM 1 = yes (e.g., Experiments_20231216_143052).
REM 0 = no (use project name as-is).
set "TIMESTAMP_POSTFIX=0"

REM ========================================================================
REM STEP 2 CONFIGURATION - Evaluation and Metrics Aggregation
REM ========================================================================

REM Which experiments to evaluate
REM Options: "tuning" (tuned models), "runs" (single runs), "all" (both)
set "EVAL_SUBSET=tuning"

REM Which split to evaluate on
REM Options: "test", "val"
set "EVAL_SPLIT=test"

REM Output filename for evaluation results
set "EVAL_OUTPUT=EvaluationResults.csv"

REM ========================================================================
REM STEP 3 CONFIGURATION - Result Visualization
REM ========================================================================

REM Figure size (WxH)
set "VIZ_FIGSIZE=14x10"

REM DPI for output image
set "VIZ_DPI=720"

REM ========================================================================
REM STEP 4 CONFIGURATION - Multi-Trial Evaluation
REM ========================================================================

REM Path to prepared dataset for multi-trial
set "MULTITRIAL_DATASET=%OUTPUT_DIR%"

REM Number of independent trials to run
set "NUM_TRIALS=10"

REM Train/test split ratio for each trial (0.8 = 80% train, 20% test)
set "TRIAL_TRAIN_SPLIT=0.8"

REM Number of epochs for training in each trial
set "TRIAL_EPOCHS=100"

REM Batch size for trial training
set "TRIAL_BATCH_SIZE=16"

REM ========================================================================
REM STEP 5 CONFIGURATION - Explainability (Grad-CAM variants)
REM ========================================================================

REM Choose a run name under the project to explain (overrides EXPL_WEIGHTS if set empty).
REM Example: yolo11n-cls_Default
set "EXPL_RUN=yolo11n-cls_VeryLowLR"

REM Alternatively, point to a specific weights file to explain.
REM Example: Experiments\yolo11n-cls_Default\weights\best.pt
set "EXPL_WEIGHTS="

REM Device: cpu | cuda
set "EXPL_DEVICE=cpu"

REM Maximum images to process.
set "EXPL_MAX_IMAGES=5"

REM Optional output directory for explainability outputs (defaults under Experiments\Explainability).
set "EXPL_OUTPUT="

REM Debug mode for explainability. 1 = verbose logging, 0 = normal.
set "EXPL_DEBUG=0"

REM Input directory for explainability (contains class subdirectories).
REM Leave empty to use dataset path from run args.yaml.
REM Example: "Lung Cancer Dataset YOLO\test" or full path.
set "EXPL_INPUT_DIR=Lung Cancer Dataset YOLO\test"

REM CAM variant: supported options include the following.
REM   gradcam, gradcampp, xgradcam, eigencam, layercam, scorecam, ablationcam,
REM   saliency, smoothgrad, guidedbackprop, integratedgradients, occlusion, gradxinput.
REM Default selects 'layercam' here; change to any supported option above.
REM Use 'all' to run explainability for every supported method in sequence.
set "EXPL_CAM_TYPE=all"

REM Figure parameters for explainability outputs.
REM Size in inches WxH (e.g., 14x12). DPI controls resolution. font size controls text scaling.
set "EXPL_FIGSIZE=14x12"
set "EXPL_DPI=300"
set "EXPL_FONTSIZE=16"

REM ========================================================================
REM OPTIONAL: Conda Environment Activation
REM ========================================================================

call conda activate tf
if errorlevel 1 (
    echo WARNING: Failed to activate conda environment. Using system Python...
)

REM ========================================================================
REM EXECUTION
REM ========================================================================

REM Show a short pre-flight summary before execution
echo.
echo --------------------- Pre-flight summary -----------------------------
echo Dataset path:    %DATASET_PATH%
echo Dataset config:  %DATASET_CONFIG%
echo Output dir:      %OUTPUT_DIR%
echo Project dir:     %PROJECT_DIR%
echo Steps enabled:    RUN1=%RUN_STEP_1% RUN2=%RUN_STEP_2% RUN3=%RUN_STEP_3% RUN4=%RUN_STEP_4% RUN5=%RUN_STEP_5%
echo ----------------------------------------------------------------------

echo Generating actual project directory name (timestamping disabled unless TIMESTAMP_POSTFIX=1)...

REM Generate timestamp and determine actual project directory
if !TIMESTAMP_POSTFIX! equ 1 (
    REM Generate timestamp in YYYYMMDD_HHMMSS format
    for /f "tokens=1-6 delims=/: " %%a in ("%date% %time%") do (
        set "timestamp=%%c%%a%%b_%%d%%e%%f"
    )
    REM Remove any leading spaces from timestamp
    set "timestamp=!timestamp: =0!"
    REM Append timestamp to project directory
    set "ACTUAL_PROJECT_DIR=!PROJECT_DIR!_!timestamp!"
    echo Timestamp mode enabled. Generated timestamp: !timestamp!
) else (
    set "ACTUAL_PROJECT_DIR=!PROJECT_DIR!"
)

echo Using project directory: !ACTUAL_PROJECT_DIR!
echo.

if !RUN_STEP_1! equ 1 (
    echo.
    echo ========================================================================
    echo Step 1: Training and Hyperparameter Tuning
    echo ========================================================================
    echo NOTE: Step 1 will prepare the YOLO-format dataset in the Output dir and may overwrite files there.
    echo Dataset:        !DATASET_PATH!
    echo Model:          !MODEL!
    echo Epochs:         !EPOCHS!
    echo Output:         !OUTPUT_DIR!
    echo Tuning Enabled: !ENABLE_TUNING!
    echo.

    if "!DATASET_CONFIG!" neq "" (
        python Step_1_Train.py ^
          --dataset "!DATASET_PATH!" ^
          --datasetConfig "!DATASET_CONFIG!" ^
          --outputDir "!OUTPUT_DIR!" ^
          --model !MODEL! ^
          --epochs !EPOCHS! ^
          --imgsz !IMG_SIZE! ^
          --batch !BATCH_SIZE! ^
          --project "!ACTUAL_PROJECT_DIR!" ^
          --name "!EXPERIMENT_NAME!" ^
          --valSplit !VAL_SPLIT! ^
          --testSplit !TEST_SPLIT! ^
          !if "!ENABLE_TUNING!" equ "1" echo --tune! ^
          --tuneEpochs !TUNE_EPOCHS! ^
          --hparamsFile "!HYPERPARAMS_FILE!" ^
          !if "!MAX_EXPERIMENTS!" neq "" echo --maxExperiments !MAX_EXPERIMENTS!! ^
          !if "!RESUME_TUNING!" equ "1" echo --resume! ^
          !if "!CLEAN_START!" equ "1" echo --clean!
    ) else (
        python Step_1_Train.py ^
          --dataset "!DATASET_PATH!" ^
          --outputDir "!OUTPUT_DIR!" ^
          --model !MODEL! ^
          --epochs !EPOCHS! ^
          --imgsz !IMG_SIZE! ^
          --batch !BATCH_SIZE! ^
          --project "!ACTUAL_PROJECT_DIR!" ^
          --name "!EXPERIMENT_NAME!" ^
          --valSplit !VAL_SPLIT! ^
          --testSplit !TEST_SPLIT! ^
          !if "!ENABLE_TUNING!" equ "1" echo --tune! ^
          --tuneEpochs !TUNE_EPOCHS! ^
          --hparamsFile "!HYPERPARAMS_FILE!" ^
          !if "!MAX_EXPERIMENTS!" neq "" echo --maxExperiments !MAX_EXPERIMENTS!! ^
          !if "!RESUME_TUNING!" equ "1" echo --resume! ^
          !if "!CLEAN_START!" equ "1" echo --clean!
    )

    if errorlevel 1 (
        echo ERROR: Step 1 failed!
        pause
        exit /b 1
    )
)

if !RUN_STEP_2! equ 1 (
    echo.
    echo ========================================================================
    echo Step 2: Evaluate All Experiments
    echo ========================================================================
    echo NOTE: Step 2 expects previous training/tuning results to exist under the project directory.
    echo Project:  !ACTUAL_PROJECT_DIR!
    echo Subset:   !EVAL_SUBSET!
    echo Split:    !EVAL_SPLIT!
    echo Output:   !EVAL_OUTPUT!
    echo.

    python Step_2_Evaluate.py ^
      --project "!ACTUAL_PROJECT_DIR!" ^
      --subset !EVAL_SUBSET! ^
      --split !EVAL_SPLIT! ^
      --output "!EVAL_OUTPUT!"

    if errorlevel 1 (
        echo ERROR: Step 2 failed!
        pause
        exit /b 1
    )
)

if !RUN_STEP_3! equ 1 (
    echo.
    echo ========================================================================
    echo Step 3: Visualize Results
    echo ========================================================================
    echo NOTE: Visualization reads the CSV file generated by Step 2.
    echo CSV File:  !ACTUAL_PROJECT_DIR!/EvaluationResults.csv
    echo Figure:    !VIZ_FIGSIZE!
    echo DPI:       !VIZ_DPI!
    echo.

    python Step_3_Visualize.py ^
      --csv "!ACTUAL_PROJECT_DIR!/EvaluationResults.csv" ^
      --figsize !VIZ_FIGSIZE! ^
      --dpi !VIZ_DPI!

    if errorlevel 1 (
        echo ERROR: Step 3 failed!
        pause
        exit /b 1
    )
)

if !RUN_STEP_4! equ 1 (
    echo.
    echo ========================================================================
    echo Step 4: Multi-Trial Robust Validation
    echo ========================================================================
    echo NOTE: Step 4 may be time-consuming; consider lowering TRIAL_EPOCHS and NUM_TRIALS for quick tests.
    echo Eval CSV:     !ACTUAL_PROJECT_DIR!/EvaluationResults.csv
    echo Dataset:      !MULTITRIAL_DATASET!
    echo Trials:       !NUM_TRIALS!
    echo Train Split:  !TRIAL_TRAIN_SPLIT!
    echo Epochs:       !TRIAL_EPOCHS!
    echo Batch Size:   !TRIAL_BATCH_SIZE!
    echo.

    python Step_4_MultiTrial.py ^
      --evalCsv "!ACTUAL_PROJECT_DIR!/EvaluationResults.csv" ^
      --dataset "!MULTITRIAL_DATASET!" ^
      --numTrials !NUM_TRIALS! ^
      --trainSplit !TRIAL_TRAIN_SPLIT! ^
      --epochs !TRIAL_EPOCHS! ^
      --batchSize !TRIAL_BATCH_SIZE! ^
      --seed !RANDOM_SEED! ^
      --output "!ACTUAL_PROJECT_DIR!/MultiTrialResults_WithTraining"

    if errorlevel 1 (
        echo ERROR: Step 4 failed!
        pause
        exit /b 1
    )
)

REM ========================================================================
REM STEP 5: Explainability execution
REM ========================================================================

if !RUN_STEP_5! equ 1 (
    echo.
    echo ========================================================================
    echo Step 5: Explainability (Grad-CAM variants)
    echo ========================================================================
    echo NOTE: Explainability reads a run or weights file and generates overlays in the Experiments folder.
    echo Project:     !ACTUAL_PROJECT_DIR!
    echo Device:      !EXPL_DEVICE!
    echo Max Images:  !EXPL_MAX_IMAGES!
    echo Debug:       !EXPL_DEBUG!
    if "!EXPL_WEIGHTS!" neq "" (
        echo Weights:     !EXPL_WEIGHTS!
    ) else (
        echo Run:         !EXPL_RUN!
    )
    echo Output dir:  !EXPL_OUTPUT!
    echo.

    REM Support EXPL_CAM_TYPE=all to run all supported methods in sequence.
    if /I "!EXPL_CAM_TYPE!"=="all" (
        REM iterate through list of methods.
        for %%M in (gradcam gradcampp xgradcam eigencam layercam scorecam ablationcam saliency smoothgrad guidedbackprop integratedgradients occlusion gradxinput) do (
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
                echo Skipping Step 5: set EXPL_RUN or EXPL_WEIGHTS in the script to run explainability.
                pause
                exit /b 0
            )
            if !EXPL_DEBUG! equ 1 set "CMD=!CMD! --debug"
            if not "!EXPL_OUTPUT!"=="" set "CMD=!CMD! --outputDir !EXPL_OUTPUT!"

            echo Running: !CMD!
            cmd /c !CMD!
            if errorlevel 1 (
                echo WARNING: explainability failed for camType=%%M. Continuing to next method.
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
            echo Skipping Step 5: set EXPL_RUN or EXPL_WEIGHTS in the script to run explainability.
            pause
            exit /b 0
        )
        if !EXPL_DEBUG! equ 1 set "CMD=!CMD! --debug"
        if not "!EXPL_OUTPUT!"=="" set "CMD=!CMD! --outputDir !EXPL_OUTPUT!"

        REM Use delayed expansion to run the command constructed above reliably inside parentheses.
        echo Running: !CMD!
        cmd /c !CMD!
        if errorlevel 1 (
            echo ERROR: Step 5 failed!
            pause
            exit /b 1
        )
    )
)

echo.
echo ========================================================================
echo All steps completed successfully!
echo ========================================================================
echo.
echo Results saved to: !PROJECT_DIR!
echo.
echo Generated files:
echo   - EvaluationResults.csv - Metrics for all experiments
echo   - BubblePlot.png - Visualization of model vs config performance
echo   - MultiTrialResults_WithTraining/ - Robust validation results
echo   - Explainability/ - Grad-CAM / Guided Grad-CAM overlays and CSVs (if run)
echo.
echo Next steps:
echo   1. Review EvaluationResults.csv for best model
echo   2. View BubblePlot.png for visual performance comparison
echo   3. Analyze MultiTrialResults_WithTraining for robustness
echo   4. Inspect Experiments\Explainability\ for interpretation overlays and CSVs
echo.

echo Helpful tips:
echo   - To re-run only explainability, set RUN_STEP_5=1 and all other RUN_STEP_* to 0.
echo   - If you want timestamped outputs (separate directories for each run), set TIMESTAMP_POSTFIX=1.
echo   - If you see PATH or Python errors, ensure your Python environment has required packages (see README.md).
echo.

pause
