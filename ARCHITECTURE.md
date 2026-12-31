# Architecture

This document maps the architecture of the Complete YOLO Classification Pipeline Launcher: the design
principles every step follows, the inventory of the 15 step scripts, the artifact flow between them, the
configuration model, and the repository file layout. The pipeline trains, evaluates, and operationalizes
YOLO classification models on any image dataset: fifteen numbered scripts (`Step_0_GenerateConfig.py`
through `Step_14_ContinualLearning.py`) drive the Ultralytics engine across a multi-generation model catalog (YOLO26,
YOLO11, and YOLOv8 pretrained ImageNet weights plus YOLO12 scratch configs), with the HMB Helpers
Package supplying dataset preparation, evaluation metrics, explainability, statistics, and export helpers.
The execution sequence itself lives in [Commands.md](Commands.md), the per-step behavior details live in
`READMEs/README_Step0.md` … `READMEs/README_Step14.md`, and the ReadTheDocs handbook mirrors both under
`docs/`.

## Design Principles

1. **One step, one standalone script.** Each pipeline stage lives in exactly one `Step_*.py` script: its
   command-line surface is defined once in `Args.py` (one `StepNArgs()` function per step, echoed back by
   `PrintArgs` before any work starts), its shared helpers live in `utils/`, and no step script imports
   another step script. The contract is written down in `CONTRIBUTING.md` ("The one-step-one-script
   contract"): cross-step logic goes into `utils/`, never into another step's script.
2. **A single model-catalog source of truth.** `YOLO_CLASSIFICATION_MODEL_REGISTRY` in
   `utils/SimpleUtils.py` maps every classification-capable generation to its pretrained `-cls.pt` weights (YOLO26,
   YOLO11, YOLOv8) and its scratch `-cls.yaml` configs (YOLO12). Every model entry point funnels
   identifiers through `ResolveClassificationModel` (bare stems such as `yolo26n` gain the `-cls.pt` suffix;
   local paths, scratch YAMLs, and torchvision backbone names pass through) before any Ultralytics call —
   Step 1's single-run path, every tuning experiment in `Step1PerformComprehensiveTuning`, the multi-trial
   re-training, and every entry of `LoadModelsList`. `ValidateClassificationModel` then guards the catalog:
   Step 1's single-run path exits on an unknown seed with a clear message instead of an opaque Ultralytics
   download error, and `LoadModelsList` flags catalog violations at load time so a typo never reaches
   mid-training.
3. **Resumable and bounded work.** The tuning sweep writes `TuningProgress.json` after every experiment and
   reloads it under `--resume` to skip completed model x hyperparameter combinations; `--maxExperiments`
   draws a random subset of the full grid. The analysis steps carry the same bounding discipline:
   `--maxSamples` caps Step 6, 11, 12, and 13, `--maxImages` bounds Step 5, and every figure-producing flag
   carries a `--dpi` control.
4. **Gates over execution in CI.** `.github/workflows/ci.yml` byte-compiles every script (`python -m
   compileall -q .`) across a Python 3.10/3.12 matrix, then validates the configuration surface
   (`scripts/VerifyConfig.py`) and the governance surface (`.github/scripts/CheckRepo.py`). The training
   steps themselves are deliberately not executed in CI — they download pretrained weights, train on GPUs,
   and run multi-minute evaluations meant to be run by the researcher on their own data (documented in
   `KNOWN-ISSUES.md`); their correctness surface in CI is the syntax check plus the issue process.
5. **Launcher-first ergonomics.** `RunPipeline.sh` and `RunPipeline.bat` are the recommended entry points: a
   single edit-in-file CONFIGURATION section, per-step toggles (`RUN_STEP_0` … `RUN_STEP_14`), a `DRY_RUN`
   pre-flight mode that prints the resolved configuration and exits, `LIST_MODELS` / `LIST_HPARAMS`
   inspection modes that print the parsed catalogs and exit, automatic virtualenv detection (a `venv/`
   beside the script wins, otherwise `python3` then `python`), a `PYTHONPATH` export so `utils/` imports
   resolve, and no directory change — the launcher always runs from the current working directory. The `.sh`
   variant additionally carries an SLURM header so it can be submitted to a cluster unchanged.
6. **Validate before compute.** `utils/InputValidation.py` checks every path, perturbation list, level list,
   threshold, figure size, and calibration method before a model is loaded, exiting with a clear message on
   bad input; `utils/LoggerConfigurator.py` silences the Ultralytics, matplotlib, and PIL loggers so
   multi-hour runs stay readable; and every step seeds all RNGs through `HMB.Initializations.SeedEverything`
   before doing anything else.
7. **Code style.** Two-space indentation, `camelCase` variables, `CamelCase` functions/classes/dictionary
   keys, parenthesized `if` statements, double-quoted strings, and a descriptive comment ending with a
   period above every logical statement — the conventions `CONTRIBUTING.md` enforces before any change
   lands.

## Step Inventory

| Step | Script                                     | Responsibility                                                                    | Writes to                                                                                                           |
|------|--------------------------------------------|-----------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------|
| 0    | `Step_0_GenerateConfig.py`                 | Scan a raw dataset and emit a portable dataset config                             | `<dataset>/DatasetConfig.json` (+ `Interpretation.txt`, `ClassDistribution.png`)                                    |
| 1    | `Step_1_Train.py`                          | Prepare the dataset and train a single model or run the tuning sweep              | `<project>/Step1-Training/` (runs, `Tuning/`, `TuningProgress.json`, `TuningResults.csv`, `BestConfiguration.json`) |
| 2    | `Step_2_Evaluate.py`                       | Evaluate every run: metrics, confusion matrices, optional ECE and failure exports | `<project>/Step2-Evaluation/EvaluationResults.csv` + `EvaluationSummary.json`                                       |
| 3    | `Step_3_Visualize.py`                      | Bubble plot of model scale vs weighted metric, colored by config                  | `<project>/Step3-Bubble/BubblePlot.png`                                                                             |
| 4    | `Step_4_MultiTrial.py`                     | Re-train the top-1 model across independent splits and aggregate statistics       | `<project>/Step4-MultiTrial/Trial_XXX/` (+ summary JSON/CSV/NPY/PKL files)                                          |
| 5    | `Step_5_Explainability.py`                 | CAM saliency overlays and summaries per technique                                 | `<project>/Step5-Explainability/<run>/<technique>/`                                                                 |
| 6    | `Step_6_Robustness.py`                     | Accuracy degradation across perturbation families and levels                      | `<project>/Step6-Robustness/<run>/`                                                                                 |
| 7    | `Step_7_Compression.py`                    | Exports, pruning, quantization, and latency benchmarking                          | `<project>/Step7-Compression/<run>/`                                                                                |
| 8    | `Step_8_ActiveLearning.py`                 | Uncertainty/diversity selection loop over an unlabeled pool                       | `<project>/Step8/<run>/`                                                                                            |
| 9    | `Step_9_DomainAdaptation.py`               | Fine-tune a source model onto a target dataset                                    | `<project>/Step9/<run>/`                                                                                            |
| 10   | `Step_10_FairnessX.py`                     | Per-group accuracy and disparity from predictions CSVs                            | `<project>/Step10/` (+ per-run subfolders)                                                                          |
| 11   | `Step_11_DriftDetection.py`                | PSI/JSD/KL drift between a baseline and current predictions                       | `<project>/Step11-DriftDetection/<run>/Drift_<file>_<metric>_<threshold>/`                                          |
| 12   | `Step_12_ModelCalibration.py`              | Fit and judge probability calibrators                                             | `<project>/Step12-ModelCalibration/<run>/Calibration_<file>_<method>/`                                              |
| 13   | `Step_13_FederatedLearning_and_Privacy.py` | Per-client evaluation and differential-privacy accounting                         | `<project>/Step13/Federated_Eval_<timestamp>/`                                                                      |
| 14   | `Step_14_ContinualLearning.py`             | Continual-learning simulation / scaffold and forgetting metrics                   | `<project>/Step14/Continual_Sim_<timestamp>/`                                                                       |

The numbered sequence is the main line: Step 0 configures the dataset, Step 1 prepares and trains, Steps 2-4
measure and validate, Steps 5-12 analyze the trained models, and Steps 13-14 close the production lifecycle (federated
evaluation, continual updates). Every step from Step 0 through Step 14 has a launcher toggle and
a `STEPN_*` configuration group; any step can also be run by direct script invocation.

## Artifact Flow

```mermaid
flowchart LR
    Raw[Raw image dataset] --> S0[Step 0<br>DatasetConfig.json]
    S0 --> Prep[Step 1<br>GenericImagesDatasetHandler.Prepare]
    Prep --> DB[("Prepared dataset<br>train/ val/ test/ + Dataset.yaml")]
    DB --> Train[Step 1 train / tune<br>Ultralytics YOLO]
    Train --> W[("best.pt weights<br>Step1-Training/&lt;run&gt;/")]
    Train --> TP[("TuningProgress.json<br>TuningResults.csv<br>BestConfiguration.json")]
    W --> S2[Step 2 Evaluate]
    S2 --> CSV[("Step2-Evaluation/<br>EvaluationResults.csv")]
    CSV --> S3[Step 3<br>BubblePlot.png]
    CSV --> S4[Step 4<br>Multi-Trial]
    S4 --> TW[("Step4-MultiTrial/Trial_XXX/<br>Training/weights/best.pt")]
    TW --> S5[Step 5 Explainability]
    TW --> S6[Step 6 Robustness]
    TW --> S7[Step 7 Compression]
    W --> S8[Step 8 Active Learning]
    W --> S9[Step 9 Domain Adaptation]
    CSV --> P[("Per-run predictions CSVs")]
    P --> S10[Step 10 Fairness]
    P --> S11[Step 11 Drift]
    P --> S12[Step 12 Calibration]
    W --> S13[Step 13 Federated<br>and Privacy]
    W --> S14[Step 14<br>Continual Learning]
```

| Step | Reads                                                                                                                                 | Writes                                                                                                                                                                                                                                                                                                                                                                                                             |
|------|---------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 0    | The raw dataset root (`--dataset`), optional `--splits` / `--minSamples` / `--description`                                            | `<dataset>/DatasetConfig.json`, `Interpretation.txt`, `ClassDistribution.png` beside it                                                                                                                                                                                                                                                                                                                            |
| 1    | The raw dataset (or an existing `DatasetConfig.json`), a model identifier, optional `ModelsToTest.json` + `hyperparameters-yolo.json` | The prepared dataset (`--outputDatasetDir`, default `<dataset-name>-DB`) and `<project>/Step1-Training/` — single runs under `Step1-Training/<name>/`, tuning runs under `Step1-Training/Tuning/<model>_<hparams>/` with `TuningProgress.json`, `TuningResults.csv`, and `BestConfiguration.json` at the step root                                                                                                 |
| 2    | Runs under `<project>/Step1-Training/` (weights + `args.yaml` per run)                                                                | `<project>/Step2-Evaluation/EvaluationResults.csv`, `EvaluationSummary.json`, per-run figures under `<run>/EvaluationFigures/`                                                                                                                                                                                                                                                                                     |
| 3    | The Step 2 CSV (`--csv`)                                                                                                              | `<project>/Step3-Bubble/BubblePlot.png`                                                                                                                                                                                                                                                                                                                                                                            |
| 4    | `EvaluationResults.csv` (top-1 by `TestWeighted Average`) and the prepared dataset                                                    | `<project>/Step4-MultiTrial/` with `Trial_XXX/Dataset/`, `Trial_XXX/Training/weights/best.pt`, per-split evaluation folders, `Artifacts/` NPY files, and the step-level `SummaryStatistics.json`, `TrialResults.json`, `TrialResults.csv`, `WeightedMetrics.csv`, `AllPredictions.npy`, `AllGroundTruths.npy`, `AllProbabilities.npy`, `CompleteResults.pkl`, `StatisticalAnalysisReport.csv`, `PerformancePlots/` |
| 5    | A run directory (`--model`) or weights file (`--weights`), an image source (`--inputDir` or a split)                                  | `<project>/Step5-Explainability/<run>/<technique>/` with `ExplainabilityResults.csv`, `Params.json`, `TopNSummary.json`, and the overlay grids                                                                                                                                                                                                                                                                     |
| 6    | The prepared dataset and a weights file or discovered run                                                                             | `<project>/Step6-Robustness/<run>/` (the HMB perturbation report set)                                                                                                                                                                                                                                                                                                                                              |
| 7    | A weights file or discovered run                                                                                                      | `<project>/Step7-Compression/<run>/` with `Artifacts_<method>_<level>/Compression.json`, `Interpretation.txt`, `Interpretation.png`                                                                                                                                                                                                                                                                                |
| 8    | An unlabeled image folder (`--unlabeled`), a model for scoring                                                                        | `<project>/Step8/<run>/` with `Iteration_<n>_Selected.json` / `.csv`, `Iteration_<n>_Ingested.json`, `Interpretation.json`, `Interpretation.png`, `Recommendations.txt`                                                                                                                                                                                                                                            |
| 9    | A source model (`--sourceModel` or discovered runs), `--sourceData`, `--targetData`                                                   | `<project>/Step9/<run>/` with the `DomainAdapt/` training outputs, `AdaptationReport.json`, `Interpretation.txt`                                                                                                                                                                                                                                                                                                   |
| 10   | A predictions CSV (`--predictions`) or per-run prediction CSVs                                                                        | `<project>/Step10/` (or `Step10/<run>/`) with `FairnessReport*.json`, `Interpretation.txt` / `.json`, `Recommendations.txt`, `Interpretation.png`                                                                                                                                                                                                                                                                  |
| 11   | A current predictions CSV (`--current`) or per-run prediction CSVs, optional `--baseline`                                             | `<project>/Step11-DriftDetection/<run>/Drift_<file>_<metric>_<threshold>/` with `DriftReport_*.json`, `PerClassDrift_*.csv`, `DriftInterpretation_*.txt`, `DriftPlot_*.png`                                                                                                                                                                                                                                        |
| 12   | A predictions CSV (`--predictions`) or per-run prediction CSVs                                                                        | `<project>/Step12-ModelCalibration/<run>/Calibration_<file>_<method>/` with `Calibrator_*.pkl`, `Calibrated_*.csv`, `CalibrationPlot_*.png`, `CalibrationReport.json`, `MetricsComparison_*.csv`, `CMs/`, `CalibrationInterpretation.txt`, `HowToUseCalibrator.txt`                                                                                                                                                |
| 13   | A base model (`--model` or the Step 2 evaluation outputs) and `--clientsDir`                                                          | `<project>/Step13/Federated_Eval_<timestamp>/` with `FederatedReport.json`, `Interpretation.txt`                                                                                                                                                                                                                                                                                                                   |
| 14   | `--model` and/or `--streamDir`, or nothing (simulation mode)                                                                          | `<project>/Step14/Continual_Sim_<timestamp>/` with `ContinualReport.json`, `Interpretation.txt` (scaffold mode writes `ContinualReport_Scaffold.json`)                                                                                                                                                                                                                                                             |

Every step writes its own output folder under the project directory (never into another step's folder),
closes with a human-readable interpretation file, and prints the resolved inputs before computing so a run
is reproducible from the launcher configuration alone.

## Configuration Model

The pipeline has three configuration surfaces, layered so each audience edits the one it needs:

- **The launcher variables** (`RunPipeline.sh` / `RunPipeline.bat`, the CONFIGURATION section). One
  edit-in-file block holding the execution toggles (`RUN_STEP_0` … `RUN_STEP_14`), the global paths (`DATASET_PATH`,
  `DATASET_CONFIG`, `OUTPUT_DIR`, `PROJECT_DIR`, `TIMESTAMP_POSTFIX`), and one `STEPN_*`
  group per step that maps one-to-one onto the step's CLI flags (for example `STEP1_MODEL` → `--model`,
  `STEP6_PERTURBATIONS` → `--perturbations`). The full variable-by-variable table lives in
  [Commands.md](Commands.md); `RunPipeline.sh --help` prints the same summary.
- **The per-step CLI flags** (`Args.py`). Every step parses its own `StepNArgs()` contract — the single
  source for flags, defaults, and choices (for example Step 5's `--camType` accepts thirteen CAM variants
  plus `all`; Step 12's `--method` accepts `temperature`, `platt`, `isotonic`, `histogram`, `beta`, `none`).
  Defaults in `Args.py` are the direct-invocation defaults; the launcher overrides them with its own
  `STEPN_*` values.
- **The JSON catalogs.** Three shipped files plus the dataset config Step 0 emits:
    - `ModelsToTest.json` — the model sweep, twenty identifiers (the fifteen pretrained `-cls.pt` checkpoints
      plus the five YOLO12 `-cls.yaml` scratch configs). `LoadModelsList` also accepts a `{"models": [...]}`
      wrapper, a list of `{"model"|"name"|"path"}` objects, or a name-keyed mapping; entries are deduplicated,
      resolved, and warned about when outside the catalog.
    - `hyperparameters-yolo.json` — thirty hyperparameter sets, each carrying the nineteen required keys (`name`,
      `active`, `lr0`, `lrf`, `momentum`, `weight_decay`, `warmup_epochs`, `batch`, and the eleven
      augmentation magnitudes) plus the optimizer name. Only sets marked `"active": true` join the default
      sweep (`--includeInactive` pulls in the rest); the shipped file marks exactly one set (`Default`)
      active.
    - `DatasetConfig.json` — the contract Step 0 emits and Step 1 consumes: six required keys (`name`,
      `description`, `datasetFormat`, `classes`, `classMappings`, `splits`), where `classMappings` must map
      every source folder onto a declared class and `splits` must carry train/val/test shares summing to 1.0.
      `dataset_config_template.json`, `dataset_config_ct_scan.json`, and `dataset_config_iq_othnccd.json` ship
      as worked examples, and `scripts/VerifyConfig.py` validates all three against the contract.

## Repository Files

**Root governance and reference documents**

| File                                                                                  | Purpose                                                                                                        |
|---------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------|
| `README.md`                                                                           | The entry inventory: catalog table, quick start, the 15 steps, verification gates                              |
| `Commands.md`                                                                         | The copy-pasteable terminal walk-through covering the full lifecycle                                           |
| `ARCHITECTURE.md`                                                                     | This architecture map                                                                                          |
| `FEATURE-MATRIX.md`                                                                   | The capability matrix: every feature mapped to its implementing file                                           |
| `CHANGELOG.md`                                                                        | The release history (newest first)                                                                             |
| `CONTRIBUTING.md`                                                                     | The one-step-one-script contract, the gate table, the code style, the catalog-change checklist                 |
| `CODE_OF_CONDUCT.md`                                                                  | The community code of conduct                                                                                  |
| `SECURITY.md`                                                                         | The security policy and the no-secrets contract                                                                |
| `KNOWN-ISSUES.md`                                                                     | The deliberate decisions and platform limits with their workarounds                                            |
| `DISCLAIMER.md`, `IP_NOTICE.md`, `ATTRIBUTION.md`                                     | Usage caveats, third-party license notes, dependency credits                                                   |
| `VERIFICATION_REPORT.md`                                                              | The delivery verification record                                                                               |
| `CITATION.cff`                                                                        | The machine-readable citation metadata (the release version's source of truth)                                 |
| `LICENCE`                                                                             | The CC BY-NC 4.0 license terms                                                                                 |
| `.env.example`                                                                        | The no-secrets environment template (every entry optional, none used by the shipped pipeline)                  |
| `.gitignore`, `.lint-warning-budget`, `.readthedocs.yaml`, `robots.txt`, `pytest.ini` | Ignore rules, the lint ratchet budget, the ReadTheDocs wiring, the crawler policy, the test-collection pattern |
| `requirements.txt`                                                                    | The pinned dependency floors (Python 3.10+)                                                                    |

**The engine — step scripts and the shared argument surface**

| File                                                        | Purpose                                                                                  |
|-------------------------------------------------------------|------------------------------------------------------------------------------------------|
| `Args.py`                                                   | One `StepNArgs()` per step (Step 0 through Step 14): every CLI flag, default, and choice |
| `Step_0_GenerateConfig.py` … `Step_14_ContinualLearning.py` | The fifteen step scripts (see the Step Inventory)                                        |

**The launchers**

| File              | Purpose                                                                         |
|-------------------|---------------------------------------------------------------------------------|
| `RunPipeline.sh`  | The Linux/macOS launcher (bash; carries an SLURM header for cluster submission) |
| `RunPipeline.bat` | The Windows mirror of the same configuration section and step execution         |

**Shared helpers**

| File                          | Purpose                                                                                                                                                                                                                                                  |
|-------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `utils/SimpleUtils.py`        | The model catalog (`YOLO_CLASSIFICATION_MODEL_REGISTRY`, `DEFAULT_YOLO_MODELS_SWEEP`), identifier resolution/validation, models/hparams loading, run discovery, weights selection, predictions-CSV loading, drift metrics (PSI/JSD/KL), scale extraction |
| `utils/Utils.py`              | The step engines: comprehensive tuning, run evaluation, the bubble plot, multi-trial evaluation, explainability support, active-learning selection/embeddings/clustering, fairness group metrics, drift detection, calibration fitting and reporting     |
| `utils/InputValidation.py`    | Every step's pre-flight validation: paths, perturbations, levels, methods, thresholds, figure sizes, storage-directory creation                                                                                                                          |
| `utils/LoggerConfigurator.py` | `ConfigureLogger`: silences the Ultralytics/matplotlib/PIL loggers for readable long runs                                                                                                                                                                |

**Tests, gates, and tooling**

| File                           | Purpose                                                                                                       |
|--------------------------------|---------------------------------------------------------------------------------------------------------------|
| `tests/Test_Utils.py`          | The 26-test unit suite over the catalog, resolution, loaders, and helpers                                     |
| `tests/TestPipeline.py`        | The synthetic end-to-end runner (MNIST/CIFAR-10/synthetic datasets, `--runSteps` / `--skipSteps` / `--tune`)  |
| `scripts/VerifyConfig.py`      | The configuration gate: models and hyperparameters against the catalog, dataset fixtures against the contract |
| `.github/scripts/CheckRepo.py` | The governance gate: required files, YAML parsing, no bytecode, no placeholders                               |
| `tools/RunLintBudget.py`       | The lint ratchet against `.lint-warning-budget`                                                               |
| `tools/PackageRelease.py`      | The deterministic release archiver (the local twin of the release workflow)                                   |

**Automation and documentation surfaces**

| File                                                                       | Purpose                                                                                                                                                                                                                                                                                  |
|----------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `.github/workflows/ci.yml`                                                 | The CI gate: compileall matrix + configuration + governance validation                                                                                                                                                                                                                   |
| `.github/workflows/gh-pages.yml`                                           | The GitHub Pages deployment of `docs/index.html`                                                                                                                                                                                                                                         |
| `.github/workflows/release.yml`                                            | The tag-gated release packaging with the CITATION.cff version-match check                                                                                                                                                                                                                |
| `.github/dependabot.yml`, `.github/FUNDING.yml`, `.github/ISSUE_TEMPLATE/` | Dependency updates, funding, the pipeline-issue and documentation-report intake templates                                                                                                                                                                                                |
| `docs/`                                                                    | The ReadTheDocs handbook (Sphinx + MyST + Furo: `index.md`, `getting-started.md`, `steps.md`, one `step-NN.md` page per step, `configuration.md`, `outputs.md`, `resources.md`) and the GitHub Pages site bundle (`index.html`, `qr-code.png`, `robots.txt`, `sitemap.xml`, `.nojekyll`) |
| `READMEs/`                                                                 | One extended per-step reference (`README_Step0.md` … `README_Step14.md`) plus `README_Suggestions.md`                                                                                                                                                                                    |

**Configuration fixtures**

| File                                                            | Purpose                                                       |
|-----------------------------------------------------------------|---------------------------------------------------------------|
| `ModelsToTest.json`                                             | The twenty-identifier model sweep                             |
| `hyperparameters-yolo.json`                                     | The thirty hyperparameter sets (one active)                   |
| `dataset_config_template.json`                                  | The blank dataset-config template                             |
| `dataset_config_ct_scan.json`, `dataset_config_iq_othnccd.json` | Worked dataset configs for the two lung-CT reference datasets |
