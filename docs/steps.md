# The Step Inventory

```{admonition} TL;DR
The map of all 15 step scripts — what each does, its entry command, and its key outputs. One row per
step; the per-step details live on each step's own page and in the `READMEs/` folder shipped beside the
scripts.
```

Every step is a self-contained `Step_N_*.py` script — one step, one standalone script. Each reads its
flags from its own parser in `Args.py`, pulls shared helpers from `utils/`, and never imports another
step. The launchers (`RunPipeline.sh` / `RunPipeline.bat`) orchestrate the sequence through the
`RUN_STEP_0` … `RUN_STEP_14` toggles; each step also runs directly:

```bash
python Step_1_Train.py --dataset ./data --model yolo26n-cls.pt
```

**Every step of the table below has its own dedicated documentation page** — follow the link on the step
number for the full walkthrough: what it does, when to run it, its inputs, its outputs, and its flags.

## The main line

| Step | Script                                                                | What it does                                                              | Key outputs                                                            |
|------|-----------------------------------------------------------------------|---------------------------------------------------------------------------|------------------------------------------------------------------------|
| 0    | {doc}`Step 0 <step-00>` — `Step_0_GenerateConfig.py`                  | Scan a raw dataset and emit a portable dataset config                     | `DatasetConfig.json`, `Interpretation.txt`, `ClassDistribution.png`    |
| 1    | {doc}`Step 1 <step-01>` — `Step_1_Train.py`                           | Prepare the dataset and train or tune YOLO classifiers                    | `Step1-Training/<run>/weights/best.pt`, `Tuning/`, `TuningResults.csv` |
| 2    | {doc}`Step 2 <step-02>` — `Step_2_Evaluate.py`                        | Evaluate every discovered run and aggregate the metrics                   | `Step2-Evaluation/EvaluationResults.csv`, `EvaluationSummary.json`     |
| 3    | {doc}`Step 3 <step-03>` — `Step_3_Visualize.py`                       | Bubble plot of model scale vs weighted metric, config-colored             | `Step3-Bubble/BubblePlot.png`                                          |
| 4    | {doc}`Step 4 <step-04>` — `Step_4_MultiTrial.py`                      | Multi-trial statistical validation of the top-1 model                     | `Step4-MultiTrial/Trial_001..NNN/`, `SummaryStatistics.json`           |
| 5    | {doc}`Step 5 <step-05>` — `Step_5_Explainability.py`                  | Grad-CAM family saliency overlays over balanced class samples             | `Step5-Explainability/<run>/`                                          |
| 6    | {doc}`Step 6 <step-06>` — `Step_6_Robustness.py`                      | Perturbation and corruption sweeps across 19 perturbations                | `Step6-Robustness/<run>/`                                              |
| 7    | {doc}`Step 7 <step-07>` — `Step_7_Compression.py`                     | Compression exports (JIT, ONNX, pruning, quantization) and latency        | `Step7-Compression/<run>/`                                             |
| 8    | {doc}`Step 8 <step-08>` — `Step_8_ActiveLearning.py`                  | Uncertainty + diversity selection of the next images to label             | `Step8/<run>/Iteration_<n>_Selected.json/.csv`                         |
| 9    | {doc}`Step 9 <step-09>` — `Step_9_DomainAdaptation.py`                | Fine-tune a trained model onto a target dataset, before/after report      | `Step9/<run>/AdaptationReport.json`                                    |
| 10   | {doc}`Step 10 <step-10>` — `Step_10_FairnessX.py`                     | Subgroup metrics and disparity reporting                                  | `Step10/FairnessReport.json` or `Step10/<run>/`                        |
| 11   | {doc}`Step 11 <step-11>` — `Step_11_DriftDetection.py`                | PSI/JSD/KL distribution drift between prediction sets                     | `Step11/ProvidedCurrent/` or `Step11-DriftDetection/<run>/`            |
| 12   | {doc}`Step 12 <step-12>` — `Step_12_ModelCalibration.py`              | Fit and apply probability calibration (temperature, isotonic, beta)       | `Step12/ProvidedCurrent/` or `Step12-ModelCalibration/<run>/`          |
| 13   | {doc}`Step 13 <step-13>` — `Step_13_FederatedLearning_and_Privacy.py` | Per-client evaluation, federated report, and DP accounting                | `Step13/<run>/FederatedReport.json`                                    |
| 14   | {doc}`Step 14 <step-14>` — `Step_14_ContinualLearning.py`             | Continual-learning simulation and stream scaffold with forgetting metrics | `Step14/<run>/ContinualReport.json`                                    |

## The dependency graph

Which step consumes which artifact. The training line runs 0 → 1 → 2 → 3/4; the analysis steps hang off
Step 1's runs, Step 4's trials, or the prediction CSVs those runs export:

```mermaid
flowchart TD
    S0["Step 0<br>Dataset Config"] --> S1["Step 1<br>Train & Tune"]
    S1 --> S2["Step 2<br>Evaluate"]
    S2 --> S3["Step 3<br>Visualize"]
    S2 --> S4["Step 4<br>Multi-Trial"]
    S4 --> S5["Step 5<br>Explainability"]
    S4 --> S6["Step 6<br>Robustness"]
    S4 --> S7["Step 7<br>Compression"]
    S1 --> S8["Step 8<br>Active Learning"]
    S1 --> S9["Step 9<br>Domain Adaptation"]
    S1 --> CSV["Prediction CSVs"]
    S4 --> CSV
    CSV --> S10["Step 10<br>Fairness"]
    CSV --> S11["Step 11<br>Drift"]
    CSV --> S12["Step 12<br>Calibration"]
    S2 --> S13["Step 13<br>Federated & Privacy"]
    S1 --> S14["Step 14<br>Continual Learning"]
```

In prose: Step 1's runs (under `Step1-Training/`) feed Step 2's evaluation; Steps 3 and 4 both read Step
2's `EvaluationResults.csv` — Step 3 plots it, Step 4 picks its top model and weights for the trials.
Steps 5, 6, and 7 default to the runs under `Step4-MultiTrial` (Step 8 and Step 9 instead default to the
runs under `Step1-Training`, or take an explicit `--model`). Steps 10, 11, and 12 consume prediction
CSVs: exported by Step 1 with `--savePredictions`, or discovered inside the Step 4 trial runs. Step 13
resolves its base model from Step 2's evaluation outputs (falling back to the first run under
`Step1-Training`), and Step 14 takes any trained checkpoint through `--model` (simulation mode without
one). A `--model` / `--weights` / explicit-CSV flag anywhere on the left of these defaults overrides the
discovery.

## The outputs

Every step writes under `PROJECT_DIR` in its own suffixed folder — the complete artifact map, the key
output files, and how to verify a run completed live on the {doc}`Results & Outputs <outputs>` page. The
extended per-step walkthroughs — every flag with its default, the artifact inventory, and the
interpretation guidance — ship beside the scripts in `READMEs/README_Step0.md` … `README_Step14.md`.

```{note} One step, one script
The contract is documented in the repository's CONTRIBUTING.md and enforced in review: each pipeline
stage lives in exactly one `Step_*.py` script with its arguments in `Args.py` and its helpers in
`utils/` — cross-step logic goes into `utils/`, never into another step's script. The launcher is the
orchestration surface: the per-step toggles (`RUN_STEP_0..14`), the dry-run mode, and the catalog
listing modes belong to `RunPipeline.sh` / `RunPipeline.bat`, while a step's behavior belongs to its
script. New behavior lands behind a new flag with a documented default in the owning step's parser.
```
