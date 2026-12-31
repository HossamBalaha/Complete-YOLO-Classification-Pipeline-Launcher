# Results & Outputs

```{admonition} TL;DR
Where every artifact lands, what each file contains, and how to verify a run completed.
```

## The output tree

Everything lands under `PROJECT_DIR` (default `Experiments/`), one suffixed folder per step. The prepared
dataset itself is written outside the project tree — under `OUTPUT_DIR` (`PreparedDataset-YOLO`) through
the launcher, or `<dataset-name>-DB/` beside the source folder when Step 1 runs with its own defaults.

```text
Experiments/
 ├── Step1-Training/
 │   ├── <run>/                        # A single training run
 │   │   ├── weights/best.pt           # The best checkpoint (last.pt beside it)
 │   │   └── args.yaml                 # The reproducible Ultralytics run record
 │   ├── Tuning/<model>_<hparam>/      # One folder per tuning experiment
 │   │   ├── TrainFigures/             # Training-split metrics and figures
 │   │   ├── ValFigures/               # Validation-split metrics and figures
 │   │   └── TestFigures/              # Test-split metrics and figures
 │   ├── TuningProgress.json           # The resumable sweep state
 │   ├── TuningResults.csv             # One row per experiment
 │   └── BestConfiguration.json        # The winning model + hyperparameters
 ├── Step2-Evaluation/
 │   ├── EvaluationResults.csv         # Per-run metrics for every discovered run
 │   └── EvaluationSummary.json        # Run count, failures, and the top-5 by Top-1
 ├── Step3-Bubble/
 │   └── BubblePlot.png                # Model scale vs weighted metric, config-colored
 ├── Step4-MultiTrial/
 │   ├── Trial_001/ … Trial_NNN/       # One folder per independent trial
 │   │   ├── Dataset/                  # The trial's own train/val/test copy + Dataset.yaml
 │   │   ├── Training/weights/best.pt  # The trial's trained checkpoint
 │   │   ├── TrainEvaluation/          # Per-split evaluation figures
 │   │   ├── ValEvaluation/
 │   │   ├── TestEvaluation/
 │   │   ├── AllEvaluation/
 │   │   └── Artifacts/                # Predictions/GroundTruths/Probabilities/Confidences .npy
 │   ├── SummaryStatistics.json        # Cross-trial statistics
 │   ├── TrialResults.json / .csv      # Per-trial records
 │   ├── WeightedMetrics.csv           # Weighted per-trial metrics
 │   ├── AllPredictions.npy            # Stacked arrays across trials
 │   ├── AllGroundTruths.npy
 │   ├── AllProbabilities.npy
 │   ├── CompleteResults.pkl           # Everything in one pickle
 │   ├── StatisticalAnalysisReport.csv
 │   ├── PerformancePlots/
 │   └── <name>_Best.pt                # The promoted best checkpoint
 ├── Step5-Explainability/<run>/       # CAM overlays, ExplainabilityResults.csv, TopNSummary.json
 ├── Step6-Robustness/<run>/           # Perturbation sweep reports and figures
 ├── Step7-Compression/<run>/          # Artifacts_<method>_<level>/, Interpretation.txt/.png
 ├── Step8/<run>/                      # Iteration_<n>_Selected.json/.csv, Interpretation.*, Recommendations.txt
 ├── Step9/<run>/                      # AdaptationReport.json, Interpretation.*, DomainAdapt/
 ├── Step10/                           # FairnessReport.json (explicit CSV)
 │   └── <run>/                        # … or FairnessReport_<csv>.json per discovered run
 ├── Step11/ProvidedCurrent/           # Explicit --current CSV
 │   └── … or Step11-DriftDetection/<run>/   # DriftReport_*.json, PerClassDrift_*.csv, plots
 ├── Step12/ProvidedCurrent/           # Explicit --predictions CSV
 │   └── … or Step12-ModelCalibration/<run>/ # Calibration_<csv>_<method>/ bundles
 ├── Step13/<run>/                     # FederatedReport.json, Interpretation.txt
 └── Step14/<run>/                     # ContinualReport.json, Interpretation.txt
```

Steps 5-7 write one subfolder per analyzed run (run names such as `Trial_003` from Step 4's trials or a
Step 1 tuning experiment name). Steps 10-12 switch between the flat `ProvidedCurrent` form (an explicit
predictions CSV) and the per-run discovery form depending on how they were invoked.

## Key output files

| File                     | Meaning                                                                                       |
|--------------------------|-----------------------------------------------------------------------------------------------|
| `best.pt`                | The best checkpoint of a training run or trial — the file every later step loads              |
| `args.yaml`              | The exact Ultralytics run record (model, hyperparameters, data path)                          |
| `TuningProgress.json`    | The resumable sweep state, rewritten after every experiment (`--resume` skips completed ones) |
| `TuningResults.csv`      | One row per tuning experiment: metrics, duration, status                                      |
| `BestConfiguration.json` | The top-1-accuracy winner of the sweep (model + hyperparameter set)                           |
| `EvaluationResults.csv`  | The aggregated per-run metrics table every consumer (Steps 3, 4) reads                        |
| `EvaluationSummary.json` | The evaluation summary: project, subset, split, run count, failures, top-5 by Top-1           |
| `SummaryStatistics.json` | The cross-trial statistics of the multi-trial validation                                      |
| `WeightedMetrics.csv`    | The weighted per-trial metrics (precision, recall, F1)                                        |
| `FairnessReport.json`    | Per-group accuracy and counts plus the max-min disparity                                      |
| `DriftReport_*.json`     | The per-(metric, threshold) drift report: scores, per-class rows, verdicts                    |
| `CalibrationReport.json` | The per-method calibration results and reliability statistics                                 |
| `FederatedReport.json`   | The per-client evaluation table, global accuracy line, and the DP accounting block            |
| `ContinualReport.json`   | The per-update accuracy history, final accuracy, and the forgetting metric                    |

## Verifying a run

| Check                     | Where                                                             |
|---------------------------|-------------------------------------------------------------------|
| Training completed        | `best.pt` exists under the run's `weights/`                       |
| Tuning progressed         | `Step1-Training/TuningProgress.json` grows after every experiment |
| Evaluation ran            | `Step2-Evaluation/EvaluationResults.csv` newer than the weights   |
| Model identifier resolved | Console line `Resolved model identifier: '...' -> '...'`          |
| Catalog validated         | `python scripts/VerifyConfig.py` exits 0                          |

## Example console output

A launcher session with Steps 9 and 11 enabled (excerpt; Ultralytics progress lines omitted):

```text
$ ./RunPipeline.sh
Repository root (REPO_ROOT) = /home/user/Complete-YOLO-Classification-Pipeline-Launcher
Using project directory: Experiments

--------------------- Pre-flight summary.
Dataset path:    /data/iq-othnccd
Dataset config:  /data/iq-othnccd/DatasetConfig.json
Output dir:      PreparedDataset-YOLO
Project dir:     Experiments
Steps enabled:    RUN1=0 RUN2=0 RUN3=0 RUN4=0 RUN5=0 RUN6=0 RUN7=0 RUN8=0 RUN9=1 RUN10=0 RUN11=1 RUN12=0 RUN13=0 RUN14=0
List models:     0
----------------------------------------------------------------------
DATASET_PATH found: /data/iq-othnccd

[STEP 9] Domain Adaptation...
Running: python3 Step_9_DomainAdaptation.py --project Experiments --epochs 5 --batch 8 --imgsz 224 \
--sourceModel Experiments/Step1-Training/Tuning/yolo26n-cls_Default/weights/best.pt \
--sourceData /data/source --targetData /data/target --dpi 720
Output directory for this run: Experiments/Step9/yolo26n-cls_Default

[STEP 11] Drift Detection...
Running: python3 Step_11_DriftDetection.py --project Experiments --maxSamples 1000 --dpi 720 \
--metric psi --threshold 0.1

Pipeline finished.
Results saved to: Experiments
```

Each step script then prints its parsed arguments in a `Parsed arguments:` block (from `PrintArgs`) before
doing its work, so every console log records the exact configuration the step ran with.
