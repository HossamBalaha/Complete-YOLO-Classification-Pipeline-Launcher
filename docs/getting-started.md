# Getting Started

```{admonition} TL;DR
Install the requirements, point the launcher at a dataset folder of class subfolders, and run
`RunPipeline.sh` (or `RunPipeline.bat` on Windows). Five minutes from clone to first training run.
```

## What you are installing

A single Python environment (3.10 or newer) with the PyTorch scientific stack. The heavy lifting — the
YOLO engine, the pretrained classification checkpoints, the HMB Helpers Package (0.8.0) — arrives through
`requirements.txt`: `torch`, `torchvision`, `ultralytics`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`,
`pyyaml`, `captum`, both OpenCV flavors, `betacal`, and `hmb-helpers[cv,pytorch]`. Nothing phones home
beyond the first-run checkpoint downloads from the Ultralytics assets release: the pipeline runs locally,
calls no paid APIs, and uploads nothing.

```{tip} Five minutes or less
The minimal path is: create a virtual environment, install the requirements, set `DATASET_PATH` in
`RunPipeline.sh`, enable `RUN_STEP_0=1 RUN_STEP_1=1`, and run `./RunPipeline.sh`. Everything else on this
page is depth for when you need it.
```

The whole first-run path at a glance:

```mermaid
flowchart TD
    INSTALL["Install the environment (Python 3.10+, requirements.txt)"] --> DATASET["Organize the dataset (class folders, pre-split, or JSON-mapped)"]
    DATASET --> CONFIG["Configure RunPipeline.sh: DATASET_PATH, DATASET_CONFIG, RUN_STEP_* toggles"]
    CONFIG --> VERIFY{"scripts/VerifyConfig.py passes?"}
    VERIFY -->|"No"| FIX["Fix the flagged file and re-run the checker"]
    FIX --> VERIFY
    VERIFY -->|"Yes"| RUN["Run the launcher: Step 0 writes DatasetConfig.json, Step 1 trains"]
    RUN --> OUT["Read the outputs under Experiments/ (see the Results & Outputs page)"]
```

## Prerequisites, honestly

| Requirement | Floor | Reality                                                   |
|-------------|-------|-----------------------------------------------------------|
| Python      | 3.10  | Set by hmb-helpers 0.8.0 and the current Ultralytics line |
| PyTorch     | 2.7.1 | CPU works; a GPU cuts Step 1/4/9 runtimes by 5-10x        |
| Disk        | ~6 GB | Weights, exports, and per-trial artifacts                 |
| RAM         | 8 GB+ | Step 4 multi-trial copies per-trial dataset copies        |

## 1. Set up the environment

```bash
# Create and activate a virtual environment (Python 3.10+ is the dependency floor).
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install the pinned floors: torch, torchvision, ultralytics, the HMB Helpers
# Package (0.8.0 module layout), captum, OpenCV, scikit-learn, and betacal.
pip install -r requirements.txt

# GPU users: the command above installs the default PyTorch build. For CUDA builds,
# follow the Ultralytics installation guide (https://docs.ultralytics.com/install/),
# which links the PyTorch CUDA install commands for each platform.
```

Both launchers automatically prefer a `venv/` beside themselves whenever one exists, so creating the
environment with exactly that name in the repository root means `./RunPipeline.sh` and `RunPipeline.bat`
use it without any activation.

## 2. Organize a dataset

Any folder-based image dataset works. Three layouts are accepted, all rooted at `DATASET_PATH`:

| Layout                                 | Shape                                       | Behavior                                                          |
|----------------------------------------|---------------------------------------------|-------------------------------------------------------------------|
| **Nested class folders** (the default) | `<dataset>/<ClassName>/*.png`               | Split automatically by Step 1 from `--valSplit` / `--testSplit`   |
| **Pre-split**                          | `<dataset>/train/<Class>/`, `val/`, `test/` | Used as-is; the split flags are ignored                           |
| **JSON-mapped**                        | Raw folders + a `DatasetConfig.json`        | `classMappings` rename raw folder names onto the declared classes |

The three shipped dataset-config fixtures are worked examples of the JSON-mapped layout — copy the one
closest to your data and edit it:

| Fixture                          | Classes                                                                   | What it demonstrates                                       |
|----------------------------------|---------------------------------------------------------------------------|------------------------------------------------------------|
| `dataset_config_template.json`   | class1, class2, class3                                                    | The generic three-class template with metadata             |
| `dataset_config_ct_scan.json`    | Adenocarcinoma, LargeCellCarcinoma, SquamousCellCarcinoma, Benign, Normal | Mapping raw folder names that contain spaces               |
| `dataset_config_iq_othnccd.json` | Benign, Malignant, Normal                                                 | Mapping a source-dataset typo ("Bengin cases" to "Benign") |

You can also regenerate a config from any raw dataset with {doc}`Step 0 <step-00>`:

```bash
# Scan a raw dataset and emit a portable DatasetConfig.json beside it.
python Step_0_GenerateConfig.py --dataset ./data --splits "train=0.8,val=0.1,test=0.1"
```

Step 0 detects a pre-split layout automatically and then skips splitting entirely; without `--splits` on a
non-pre-split dataset it falls back to a 0.70/0.15/0.15 train/val/test split.

## 3. Configure the launcher

Open the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or `RunPipeline.bat` (Windows) and set the
few variables a first run actually needs:

1. `DATASET_PATH` — your dataset root (replace the `path/to/your/dataset` default).
2. `DATASET_CONFIG` — a `DatasetConfig.json`, or clear it to let Step 1 auto-discover one inside the
   dataset root.
3. `OUTPUT_DIR` (`PreparedDataset-YOLO`) — where the prepared YOLO-format dataset is written.
4. `PROJECT_DIR` (`Experiments`) — the output root every step writes under.
5. `RUN_STEP_0` … `RUN_STEP_14` — the per-step toggles; `RUN_STEP_0=1` ships enabled, the rest `0`.

`RunPipeline.bat` mirrors these variables on Windows, including the Step 13/14 toggles; a few of its
defaults still differ (its `OUTPUT_DIR` and `PROJECT_DIR` ship as `path/to/your/...` values, and
`STEP6_LEVELS` defaults to a numeric list instead of `all`).

Then verify the shipped configuration before the first run:

```bash
python scripts/VerifyConfig.py        # validates the model catalog, hyperparameter sets, and fixtures
python .github/scripts/CheckRepo.py   # validates the governance surface
python Step_1_Train.py --listModels   # prints the 20-entry model sweep
```

`DRY_RUN=1` prints the launcher's pre-flight summary and exits before any step runs — a cheap way to
confirm the toggles and paths before committing to a training run.

## 4. Run the first training

| Way                    | Command                                                                         | When                                |
|------------------------|---------------------------------------------------------------------------------|-------------------------------------|
| Launcher (recommended) | `./RunPipeline.sh` with `RUN_STEP_0=1 RUN_STEP_1=1`                             | Full workflow with per-step toggles |
| Direct script          | `python Step_1_Train.py --dataset ./data --model yolo26n-cls.pt`                | One step, custom arguments          |
| Tuning sweep           | `python Step_1_Train.py --dataset ./data --tune --modelsFile ModelsToTest.json` | Model x hyperparameter search       |

```bash
# Steps 0 and 1 only: write the dataset config, then train.
./RunPipeline.sh
```

Step 1 prepares the dataset under `OUTPUT_DIR` (reusing it when it already exists), resolves the model
identifier through the classification catalog, and writes the run under
`Experiments/Step1-Training/<name>/` with `weights/best.pt` and the reproducible `args.yaml`.

```{note} The launcher default is a small tuning sweep
`RunPipeline.sh` ships `STEP1_ENABLE_TUNING=1` with `STEP1_MAX_EXPERIMENTS=3`, so a default first run
sweeps three random model x hyperparameter combinations for `STEP1_TUNE_EPOCHS=5` epochs each. For a
plain single-model run of `STEP1_MODEL` (`yolo26n-cls.pt`) set `STEP1_ENABLE_TUNING=0`; the run then
trains for `STEP1_EPOCHS` epochs.
```

## 5. Evaluate and aggregate

Set these in the CONFIGURATION section and re-run the launcher:

```bash
RUN_STEP_2=1   # Step 2: evaluate every run -> Experiments/Step2-Evaluation/EvaluationResults.csv
RUN_STEP_3=1   # Step 3: bubble plot      -> Experiments/Step3-Bubble/BubblePlot.png
```

Step 2 aggregates per-run metrics into `EvaluationResults.csv` (plus `EvaluationSummary.json` with the
top-5 by Top-1 accuracy); Step 3 turns that CSV into the scale-vs-metric bubble plot. With
`STEP3_VIZ_CSV` empty the launcher feeds Step 3 the `Step2-Evaluation` CSV automatically.

## 6. Go deeper

From here the numbered steps chain in order, each consuming the previous steps' artifacts:

- **Statistical validation:** {doc}`Step 4 <step-04>` re-trains the top model across independent trials
  with confidence intervals and a `<name>_Best.pt` checkpoint.
- **Model analysis:** {doc}`Step 5 <step-05>` (Grad-CAM saliency), {doc}`Step 6 <step-06>` (perturbation
  sweeps), and {doc}`Step 7 <step-07>` (compression exports and latency).
- **Lifecycle management:** {doc}`Step 8 <step-08>` (active-learning selection), {doc}`Step 9 <step-09>`
  (domain adaptation), {doc}`Step 10 <step-10>` (fairness), {doc}`Step 11 <step-11>` (drift),
  {doc}`Step 12 <step-12>` (calibration).
- **Distributed and continual settings:** {doc}`Step 13 <step-13>` (federated evaluation and privacy
  accounting) and {doc}`Step 14 <step-14>` (continual-learning simulation with forgetting metrics).

The complete map — what every step reads, writes, and needs — lives in the {doc}`Step Inventory <steps>`,
where every step links to its own page with the full walkthrough. Every knob (the JSON contracts, every
launcher variable, every per-step flag) is described in the {doc}`Configuration Reference <configuration>`,
and every artifact in {doc}`Results & Outputs <outputs>`. The command-by-command walk-through lives in the
repository's [Commands.md](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Commands.md).

## Troubleshooting

| Symptom                                                               | Cause                                                                                                                                         | Fix                                                                                              |
|-----------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| The first run pauses while weights download                           | The pretrained `-cls.pt` checkpoints fetch automatically on first use and are cached afterward                                                | Pre-download the checkpoints on a connected machine and reuse the local cache                    |
| A YOLO12 run converges noticeably slower                              | Ultralytics ships YOLO12 detection weights only — its five catalog entries are scratch `-cls.yaml` configs trained from random initialization | Expect longer convergence, or seed the run from a YOLO26 checkpoint                              |
| Step 4 consumes several dataset-sized disk copies                     | Each trial materializes an independent prepared-dataset copy for honest splits                                                                | Keep datasets on fast storage; lower `--numTrials` for smoke runs                                |
| Memory pressure or OOM during Step 1 training                         | The Step 1 training path enables Ultralytics `cache="ram"`                                                                                    | Reduce `--batch`, or edit the constant on memory-constrained hosts                               |
| Path handling breaks in forks or notebooks on Windows                 | `pathlib` picks different concrete path classes per platform; code that bypasses `utils/` loses the shipped normalization patch               | Keep the launcher's Python from the repository venv so the patch always loads                    |
| CheckRepo prints "PyYAML not installed — skipping YAML parse checks." | The YAML reader is not present in the active environment                                                                                      | `pip install pyyaml` (or install `requirements.txt`, which carries it) to enable the YAML checks |

More known issues and their workarounds are tracked in the repository's
[KNOWN-ISSUES.md](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/KNOWN-ISSUES.md).

## Appendix: inference example

A formal example demonstrating how to load a trained classifier for standard single-image inference,
strictly adhering to the repository's coding standards (two-space indentation, `camelCase` locals,
`CamelCase` functions, parenthetical `if` conditions, double quotes, and a descriptive comment ending
with a period above each statement):

```python
# Import the YOLO interface from the Ultralytics package.
from ultralytics import YOLO


# Define the inference function for making a prediction on a single image.
def RunInference(
  modelPath: str,
  imagePath: str,
) -> None:
  # Load the trained classifier from the run's best checkpoint.
  model = YOLO(modelPath)

  # Run the prediction on the single input image.
  results = model(imagePath)

  # Confirm a classification result came back before reading it.
  if (len(results) > 0):
    # Take the first result object (the single queried image).
    topResult = results[0]

    # Read the predicted class index and its human-readable name.
    classIndex = topResult.probs.top1
    className = topResult.names[classIndex]

    # Read the confidence score of the top prediction.
    confidence = topResult.probs.top1conf.item()

    # Print the prediction summary to the console.
    print(f"Predicted class: {className} (index {classIndex})")
    print(f"Confidence: {confidence:.4f}")


# Execute the example with a trained checkpoint and a query image.
RunInference(
  "Experiments/Step1-Training/Classification-Experiment/weights/best.pt",
  "sample.jpg",
)
```
