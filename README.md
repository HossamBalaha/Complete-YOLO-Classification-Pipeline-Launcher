# Complete YOLO Classification Pipeline Launcher

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python Version">
  <img src="https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch Version">
  <img src="https://img.shields.io/badge/Ultralytics-8.3%2B-06c9fc?logo=ultralytics&logoColor=white" alt="Ultralytics Version">
  <img src="https://img.shields.io/badge/HMB%20Helpers-0.8.0-2D963D?logo=python&logoColor=white" alt="HMB Helpers">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Generations-YOLO26%20%7C%20YOLO11%20%7C%20YOLOv8%20%7C%20YOLO12-8A2BE2" alt="Supported YOLO Generations">
  <img src="https://img.shields.io/badge/XAI-GradCAM%20family-FFD700" alt="Explainable AI">
  <img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-blue" alt="License">
</p>

<p align="center">
  <a href="https://complete-yolo-classification-pipeline-launcher.readthedocs.io/">
    <img src="https://img.shields.io/badge/docs-ReadTheDocs-8ca1af?logo=readthedocs" alt="Documentation">
  </a>
  <a href="https://hossambalaha.github.io/Complete-YOLO-Classification-Pipeline-Launcher/">
    <img src="https://img.shields.io/badge/project_site-GitHub_Pages-0f6cbd?logo=github" alt="Project Site">
  </a>
  <a href="https://www.buymeacoffee.com/hossammbalaha">
    <img src="https://img.shields.io/badge/Buy_Me_A_Coffee-say_thanks-FFDD00?logo=buy-me-a-coffee&logoColor=black" alt="Buy Me A Coffee">
  </a>
</p>

<p align="center">
  <a href="https://hossambalaha.github.io/">
    <img src="https://img.shields.io/badge/Author-Hossam%20Magdy%20Balaha-1DA1F2?logo=github" alt="Author">
  </a>
</p>

## Table of Contents

- [Introduction](#introduction)
- [Author Information](#author-information)
- [Documentation](#documentation)
- [Environment Setup](#environment-setup)
- [Dataset Organization](#dataset-organization)
- [Configuration Guide](#configuration-guide)
- [Execution Instructions](#execution-instructions)
- [Advanced Features & Architectures](#advanced-features--architectures)
- [The Analysis Suite at a Glance](#the-analysis-suite-at-a-glance)
- [Explainability & XAI Features](#explainability--xai-features)
- [Verification Gates](#verification-gates)
- [Featured Projects](#featured-projects)
- [Support This Work](#support-this-work)
- [License](#license)
- [Change Log](CHANGELOG.md) · [Architecture](ARCHITECTURE.md) · [Commands](Commands.md) · [Attribution](ATTRIBUTION.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [Disclaimer](DISCLAIMER.md) · [Known Issues](KNOWN-ISSUES.md) · [Updates](UPDATES.md) · [Feature Matrix](FEATURE-MATRIX.md) · [IP Notice](IP_NOTICE.md) · [Citation](CITATION.cff)

---

## Introduction

This repository provides a production-grade, end-to-end pipeline for training, evaluating, and deploying YOLO
classification models on **any image dataset**. It is built for students and researchers who want an accessible
yet deeply configurable framework: one launcher orchestrates fifteen standalone steps — dataset configuration,
training and hyperparameter tuning, statistical validation, explainability, robustness testing, edge-deployment
compression, active learning, domain adaptation, fairness auditing, drift detection, model calibration, federated
learning with privacy accounting, and continual learning — across every classification-capable YOLO generation:
YOLO26, YOLO11, and YOLOv8 pretrained ImageNet weights, plus YOLO12 scratch configurations.

The framework provides industrial-strength tooling for building trustworthy classification systems:

- Universal dataset ingestion — nested class folders, pre-split layouts, or custom folder-to-class mappings
  through the portable `DatasetConfig.json` contract.
- Systematic hyperparameter and architecture tuning across the model catalog, resumably through
  `TuningProgress.json`.
- Statistical validation through multi-trial runs with confidence intervals (Step 4).
- Bias and fairness auditing with per-group metrics and disparity reporting (Step 10).
- Real-world robustness testing across 19 perturbation families (Step 6).
- Explainability with the Grad-CAM family over balanced class samples (Step 5).
- Edge deployment optimization — exports, quantization, pruning, and latency benchmarking (Step 7).
- Production lifecycle management — drift monitoring (Step 11), calibration (Step 12), federated training with
  differential-privacy accounting (Step 13), and incremental class extension (Step 14).

**Every step, every launcher variable, every CLI flag, and every output artifact is documented in depth on the
[ReadTheDocs documentation](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/) — one
dedicated page per step, a full configuration reference, and the results & outputs map.** See the
[Change Log](CHANGELOG.md) for the latest changes and [KNOWN-ISSUES.md](KNOWN-ISSUES.md) for the current known
issues and workarounds.

## Author Information

- **Author:** Hossam Magdy Balaha — Ph.D. Candidate and Graduate Teaching Assistant, Bioengineering Department,
  J.B. Speed School of Engineering, University of Louisville, USA.
- **Online CV:** [https://hossambalaha.github.io/](https://hossambalaha.github.io/)
- **ORCiD:** [https://orcid.org/0000-0002-0686-4411](https://orcid.org/0000-0002-0686-4411)

## Documentation

- **ReadTheDocs documentation:**
  [complete-yolo-classification-pipeline-launcher.readthedocs.io](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/)
  — the guided onboarding path
  ([Getting Started](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/getting-started/)
  guide: environment, dataset layouts, first run, troubleshooting), the
  [Step Inventory](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/steps/)
  with **one dedicated page per step** (what it does, when to run it, inputs, outputs, configuration keys), the
  complete [Configuration Reference](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/configuration/)
  (every launcher variable and CLI flag on a single page), and the
  [Results & Outputs](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/outputs/)
  artifact map. Built with Sphinx, MyST, and the Furo theme from this repository's `docs/` directory;
  `.readthedocs.yaml` wires the build and `docs/requirements.txt` pins the toolchain.
- **Project site on GitHub
  Pages:** [hossambalaha.github.io/Complete-YOLO-Classification-Pipeline-Launcher](https://hossambalaha.github.io/Complete-YOLO-Classification-Pipeline-Launcher/) —
  the landing page with the pipeline overview, the step guide, the author's featured projects, and the support
  page. Published automatically on every push to `master` that touches `docs/` or the README (see
  `.github/workflows/gh-pages.yml`).
- **Per-step references:** `READMEs/README_Step0.md` … `READMEs/README_Step14.md` — one extended reference per
  step (flags, defaults, artifacts), plus `READMEs/README_Suggestions.md` (future directions).
- **Local documentation build:**

  ```bash
  # Install the pinned documentation toolchain.
  pip install -r docs/requirements.txt

  # Build the ReadTheDocs pages locally into _build/.
  sphinx-build -M html docs _build
  ```

The step-by-step execution sequence is in [Commands.md](Commands.md), the design view is in
[ARCHITECTURE.md](ARCHITECTURE.md), the code-first feature inventory is in [FEATURE-MATRIX.md](FEATURE-MATRIX.md),
and the curated learning-resource library behind every technique lives on the
[Learning Resources](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/resources/)
documentation page.

## Environment Setup

### 1. Install Python

Navigate to [Python.org](https://www.python.org/downloads/) and download Python 3.10 or newer (the floor is set
by HMB Helpers 0.8.0 and the current Ultralytics line). **Critical for Windows Users:** Ensure the checkbox
labeled "Add Python to PATH" is selected during installation. **Alternative:** Download
[Anaconda](https://www.anaconda.com/download) for a pre-configured scientific environment.

### 2. Install Required Libraries

Open your Command Prompt (Windows) or Terminal (Mac/Linux) and execute the following commands:

```bash
# Create and activate a virtual environment (recommended).
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install the pinned requirements (Python 3.10+).
pip install -r requirements.txt
```

The requirements install the full stack: `torch`/`torchvision` (2.7.1+), `ultralytics` (8.3+ — the YOLO engine
and the pretrained classification checkpoints), `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `pyyaml`,
`captum`, `opencv-python`/`opencv-contrib-python` (perturbations), `betacal` (beta calibration in Step 12), and
the HMB Helpers Package (`hmb-helpers[cv,pytorch]>=0.8.0`, MIT, by the same author — dataset preparation,
evaluation metrics, XAI, statistical analysis, and export helpers; the 0.8.0 module layout is required).

*(Note: For GPU acceleration, visit the [PyTorch installation page](https://pytorch.org/get-started/locally/)
to obtain the correct CUDA command. A CUDA-enabled GPU is recommended for the training steps; everything else
runs on CPU.)*

## Dataset Organization

The pipeline works with **any folder-based image dataset** — it is not tied to any specific benchmark. Three
layouts are accepted:

| Layout                   | Shape                                                                     | Behavior                                                                                                                        |
|--------------------------|---------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|
| **Nested class folders** | `Dataset/<ClassName>/*.jpg`                                               | Step 1 prepares an Ultralytics-format dataset with the requested splits.                                                        |
| **Pre-split**            | `Dataset/train/<Class>/`, `Dataset/val/<Class>/`, `Dataset/test/<Class>/` | Used as-is by the preparation step.                                                                                             |
| **Custom mapping**       | Any folder shape + a `DatasetConfig.json`                                 | Step 0 scans the raw dataset and emits the portable config; Step 1 consumes it, mapping raw folder names onto declared classes. |

```text
Dataset/
├── ClassA/          <-- Folder name becomes the class name.
│   ├── img1.jpg
│   └── img2.png
├── ClassB/          <-- Another class.
│   ├── img3.jpg
│   └── img4.png
└── ClassC/          <-- Multiple classes are supported.
    └── img5.jpg
```

Three worked examples of the `DatasetConfig.json` contract ship with the repository —
`dataset_config_template.json` (the generic template), `dataset_config_ct_scan.json` (a five-class CT-scan
example with folder-to-class mappings), and `dataset_config_iq_othnccd.json` (a three-class lung-cancer
example) — and `scripts/VerifyConfig.py` validates all three against the contract on every run.

## Configuration Guide

The pipeline is configured in two layers: the **launcher** (`RunPipeline.sh` on Linux/macOS,
`RunPipeline.bat` on Windows) assembles commands from its CONFIGURATION section, and each **step script**
exposes its own CLI flags through the shared argument surface in `Args.py`.

The launcher's key variables (edit the CONFIGURATION section at the top of the file):

```bash
# --- Pipeline execution control ---
RUN_STEP_0=1                  # Step 0: generate dataset config (default on).
RUN_STEP_1..RUN_STEP_14=0     # Every other step is off by default; set 1 to enable.
DRY_RUN=0                     # 1 = print the pre-flight summary and exit without running any step.
LIST_MODELS=0                 # 1 = print the parsed model catalog and exit.
LIST_HPARAMS=0                # 1 = print the hyperparameter sets and exit.

# --- Common configuration ---
DATASET_PATH="path/to/your/dataset"   # Required for Step 1.
DATASET_CONFIG="path/to/your/DatasetConfig.json"
OUTPUT_DIR="PreparedDataset-YOLO"     # Where the prepared Ultralytics dataset is written.
PROJECT_DIR="Experiments"             # Where every step's results are written.

# --- Step 1 (training and tuning) ---
STEP1_MODEL="yolo26n-cls.pt"          # Seed model for the non-tuning run.
STEP1_EPOCHS=5                        # Epochs for standard training.
STEP1_IMG_SIZE=640                    # Square image size in pixels.
STEP1_ENABLE_TUNING=1                 # 1 = tuning sweep, 0 = single-run training.
STEP1_MAX_EXPERIMENTS=3               # Cap on tuning experiments (empty = run all).
```

The highlights:

- The per-step toggles (`RUN_STEP_0` … `RUN_STEP_14`) run the enabled steps **in order** — the launcher wires
  all fifteen steps, from dataset configuration through continual learning.
- `STEP1_ENABLE_TUNING=1` (the shipped default) runs a small resumable tuning sweep of the model catalog
  against the active hyperparameter sets, capped by `STEP1_MAX_EXPERIMENTS`; set it to `0` for a plain
  single-model training run.
- `DRY_RUN=1` prints the pre-flight summary and exits before any step runs; `LIST_MODELS=1` and
  `LIST_HPARAMS=1` are inspection modes (both also work as command-line arguments and are used by CI).
- The launcher defaults intentionally differ from the step parsers' defaults (for example, Step 1's parser
  defaults are 50 epochs at 224 px — the launcher overrides them with quick first-run values); the complete
  mapping of both surfaces lives on the
  [Configuration Reference](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/configuration/)
  page.
- The JSON configuration files: `ModelsToTest.json` (the model catalog — a flat list of strings, a `models`
  key, or a list of dicts), `hyperparameters-yolo.json` (30 hyperparameter sets, exactly one active by
  default; every set carries the 19 required keys plus the optimizer), and the `dataset_config_*.json`
  fixtures (the six-key `DatasetConfig.json` contract).

Validate the shipped configuration before the first run with `python scripts/VerifyConfig.py`.

## Execution Instructions

### 1. Run the Pipeline (Recommended)

```bash
# Set DATASET_PATH in the CONFIGURATION section, enable the steps you want, then:
./RunPipeline.sh                # Linux/macOS
RunPipeline.bat                 # Windows

# Or print the pre-flight summary without running anything.
DRY_RUN=1 ./RunPipeline.sh
```

The launcher auto-detects a local `venv/`, puts the repository root on `PYTHONPATH`, runs the enabled steps in
order, and pauses on errors in interactive sessions.

### 2. Run Individual Steps Directly

```bash
# Train a single model.
python Step_1_Train.py --dataset ./data --model yolo26n-cls.pt --epochs 50 --imgsz 224 --batch 16 --project Experiments --name Run1

# Train a YOLO12 classifier from its scratch config (no pretrained classification weights exist).
python Step_1_Train.py --dataset ./data --model yolo12n-cls.yaml

# Sweep the model catalog against the hyperparameter sets (resumable).
python Step_1_Train.py --dataset ./data --tune --modelsFile ModelsToTest.json --hparamsFile hyperparameters-yolo.json

# Evaluate every run, then visualize the catalog.
python Step_2_Evaluate.py --project Experiments --subset all
python Step_3_Visualize.py --csv Experiments/Step2-Evaluation/EvaluationResults.csv
```

### 3. Inspection Modes

```bash
python Step_1_Train.py --listModels    # Print the 20-entry model catalog.
python Step_1_Train.py --listHparams   # Print the 30 hyperparameter sets and their active flags.
```

### 4. The Analysis Steps

```bash
# 1. Multi-trial statistical validation (confidence intervals over independent trials).
python Step_4_MultiTrial.py --evalCsv Experiments/Step2-Evaluation/EvaluationResults.csv --dataset PreparedDataset-YOLO

# 2. Explainability (Grad-CAM family over balanced class samples).
python Step_5_Explainability.py --project Experiments --camType all

# 3. Robustness sweeps (19 perturbation families).
python Step_6_Robustness.py --dataset PreparedDataset-YOLO --perturbations all

# 4. Compression and latency (ONNX/TorchScript export, quantization, pruning).
python Step_7_Compression.py --project Experiments --method all

# 5. Active learning selection (uncertainty + optional diversity).
python Step_8_ActiveLearning.py --unlabeled ./pool --model Experiments/Step1-Training/<run>/weights/best.pt

# 6. Domain adaptation (fine-tune onto a target dataset).
python Step_9_DomainAdaptation.py --sourceData ./source --targetData ./target

# 7. Fairness auditing (per-group metrics and disparity).
python Step_10_FairnessX.py --project Experiments

# 8. Drift detection (PSI/JSD/KL between prediction distributions).
python Step_11_DriftDetection.py --project Experiments

# 9. Model calibration (temperature, Platt, isotonic, histogram, beta).
python Step_12_ModelCalibration.py --project Experiments
```

### 5. The Lifecycle Steps

```bash
# 10. Federated evaluation with differential-privacy accounting.
python Step_13_FederatedLearning_and_Privacy.py --project Experiments --clientsDir ./clients --dp

# 11. Continual learning (replay/fineTune/EWC strategies, forgetting metrics).
python Step_14_ContinualLearning.py --project Experiments --strategy replay --simulate
```

The full step-by-step terminal sequence (environment, dataset, configuration, every step) is in
[Commands.md](Commands.md); the per-step behavior — what each step reads, writes, and needs — is documented on
the [ReadTheDocs step pages](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/steps/)
and in the `READMEs/` references shipped beside the scripts.

## Advanced Features & Architectures

### The model catalog

| Generation | Pretrained weights     | Scratch configs          | Notes                                                      |
|------------|------------------------|--------------------------|------------------------------------------------------------|
| YOLO26     | yolo26n/s/m/l/x-cls.pt | —                        | Current Ultralytics flagship, ImageNet-pretrained          |
| YOLO11     | yolo11n/s/m/l/x-cls.pt | —                        | ImageNet-pretrained                                        |
| YOLOv8     | yolov8n/s/m/l/x-cls.pt | —                        | ImageNet-pretrained                                        |
| YOLO12     | —                      | yolo12n/s/m/l/x-cls.yaml | Detection weights only; classification trains from scratch |

`ModelsToTest.json` ships all 20 identifiers (15 pretrained checkpoints + 5 scratch configurations). The catalog
lives in `utils/SimpleUtils.py` (`YOLO_CLASSIFICATION_MODEL_REGISTRY`) and every entry point resolves
identifiers through one contract before any Ultralytics call: bare stems (`yolo26n`) resolve to the `-cls.pt`
naming automatically; local `.pt` paths and torchvision backbone names pass through; unknown generations
(`yolo13n-cls.pt`), non-classification task suffixes (`-seg`, `-pose`), and detection-only families (RT-DETR,
YOLO-World, YOLOE, SAM) are rejected with a clear error before Ultralytics raises an opaque download failure.

### The evaluation and analysis surface

The pipeline automatically calculates and exports, per step: confusion matrices and per-class metrics with
macro/micro/weighted averages (Steps 1-2), expected calibration error (Steps 2 and 12), multi-trial statistics
with confidence intervals (Step 4), perturbation-accuracy curves across 19 corruption families (Step 6),
size/latency trade-off tables for every export format (Step 7), per-group accuracy and disparity (Step 10),
PSI/JSD/KL drift scores with watch/action thresholds (Step 11), five calibration methods with before/after
reliability comparison (Step 12), per-client accuracy with differential-privacy epsilon accounting (Step 13),
and forgetting metrics over incremental updates (Step 14).

## The Analysis Suite at a Glance

The pipeline includes dedicated steps for comprehensive model evaluation beyond standard accuracy — statistical
rigor, robustness, and deep interpretability for research and production environments. **Each step has its own
dedicated documentation page** on
[ReadTheDocs](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/steps/):

| Step                                                                                           | Script                                     | Purpose                                                     | Writes to                           |
|------------------------------------------------------------------------------------------------|--------------------------------------------|-------------------------------------------------------------|-------------------------------------|
| [0](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-00/)  | `Step_0_GenerateConfig.py`                 | Scan a raw dataset and emit a portable `DatasetConfig.json` | `<dataset>/DatasetConfig.json`      |
| [1](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-01/)  | `Step_1_Train.py`                          | Dataset preparation + training/tuning                       | `Experiments/Step1-Training/`       |
| [2](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-02/)  | `Step_2_Evaluate.py`                       | Per-run metrics, ECE, failure exports                       | `Experiments/Step2-Evaluation/`     |
| [3](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-03/)  | `Step_3_Visualize.py`                      | Scale-vs-metric bubble plot                                 | `Experiments/Step3-Bubble/`         |
| [4](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-04/)  | `Step_4_MultiTrial.py`                     | Multi-trial statistics with confidence intervals            | `Experiments/Step4-MultiTrial/`     |
| [5](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-05/)  | `Step_5_Explainability.py`                 | Grad-CAM family saliency                                    | `Experiments/Step5-Explainability/` |
| [6](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-06/)  | `Step_6_Robustness.py`                     | Perturbation and corruption sweeps                          | `Experiments/Step6-Robustness/`     |
| [7](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-07/)  | `Step_7_Compression.py`                    | Exports, quantization, pruning, latency                     | `Experiments/Step7-Compression/`    |
| [8](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-08/)  | `Step_8_ActiveLearning.py`                 | Uncertainty + diversity selection                           | `Experiments/Step8/`                |
| [9](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-09/)  | `Step_9_DomainAdaptation.py`               | Target-domain fine-tuning                                   | `Experiments/Step9/`                |
| [10](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-10/) | `Step_10_FairnessX.py`                     | Subgroup metrics and disparity                              | `Experiments/Step10/`               |
| [11](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-11/) | `Step_11_DriftDetection.py`                | PSI/JSD/KL drift                                            | `Experiments/Step11/`               |
| [12](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-12/) | `Step_12_ModelCalibration.py`              | Temperature/isotonic/beta calibration                       | `Experiments/Step12/`               |
| [13](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-13/) | `Step_13_FederatedLearning_and_Privacy.py` | Federated evaluation + DP accounting                        | `Experiments/Step13/`               |
| [14](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-14/) | `Step_14_ContinualLearning.py`             | Incremental updates, forgetting metrics                     | `Experiments/Step14/`               |

## Explainability & XAI Features

To ensure transparency in high-stakes image classification, Step 5 ships an integrated explainability module
built on the Class Activation Mapping techniques of the
[HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package):

- **Supported CAM techniques (7):** Grad-CAM, Grad-CAM++, XGrad-CAM, Eigen-CAM, Layer-CAM, Score-CAM, and
  Ablation-CAM — run individually, as comma-separated lists, or all at once with `--camType all`.
- **Balanced sampling:** `--balanced` selects images evenly across classes (via `GroupImagesByClass` /
  `SelectBalancedImages`) so the saliency gallery covers every class, not just the frequent ones.
- **Per-run artifacts:** overlay grids and heatmaps under `Experiments/Step5-Explainability/<run>/`, plus
  `ExplainabilityResults.csv`, `Params.json`, and a `TopNSummary.json` of the most uncertain and most confident
  predictions.

Every setting comes from the step's flags (`--camType`, `--maxImages`, `--imgSize`, `--split`, `--inputDir`) —
see the [Step 5 documentation
page](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/en/latest/step-05/).

## Verification Gates

```bash
python -m compileall -q .          # Syntax over every script.
python -m pytest tests/            # The shipped unit suite (26 tests).
python scripts/VerifyConfig.py     # Model catalog + hyperparameter + dataset-config validation.
python .github/scripts/CheckRepo.py  # Governance surface validation.
python tools/RunLintBudget.py      # The warning-budget ratchet (budget: 0).
```

CI (`.github/workflows/ci.yml`) byte-compiles every script across a Python 3.10/3.12 matrix and runs the
configuration and repository gates on every push; the GitHub Pages workflow publishes `docs/`; and the release
workflow packages deterministic archives with SHA-256 sidecars, refusing any tag that does not match the
version in `CITATION.cff`. The training steps themselves are deliberately not executed in CI — they download
pretrained weights and train on GPUs, and belong on the researcher's own data (see
[KNOWN-ISSUES.md](KNOWN-ISSUES.md)).

## Featured Projects

A curated selection of the author's other pinned repositories — the toolkits and platforms this pipeline's
ecosystem builds on:

- **[HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package)**
  ([PyPI](https://pypi.org/project/hmb-helpers/) ·
  [Docs](https://hmb-helpers-package.readthedocs.io/en/latest/)) — well-tested Python utility modules for
  computer vision, deep learning, and text analytics; this pipeline's plotting, statistics, efficiency
  profiling, and XAI helpers come from it.

-
**[Statistical Inference for AI Experiments, Vol. 1](https://github.com/HossamBalaha/Statistical-Inference-AI-Experiments-Vol1)** —
the companion repository of the author's book *Foundations of Data and Assumption Checking*:
production-ready helper classes and capstone case studies for rigorous ML validation.

-
**[The AI Starter Kit, Vol. 1](https://github.com/HossamBalaha/Machine-Learning-Deep-Learning-Mastery-Volume-1-Foundations-of-Machine-Learning)** —
*From Data to Models with Python*: hands-on machine learning and deep learning foundations in the same
no-shortcuts style.

- **[Praxam](https://github.com/HossamBalaha/Praxam)** — the browser & desktop polyglot IDE: Python first, plus
  29+ languages, with local-first execution, live variable inspection, and collaboration rooms.

- **[AnatoLab](https://github.com/HossamBalaha/AnatoLab)** — the browser & desktop 3D anatomy and physiology
  study environment with a real-body 3D atlas, live labs, quiz modes, and a zero-config classroom.

## Support This Work

Building and maintaining a production-grade research pipeline — the training and tuning engine, the 15-step
analysis suite, the explainability battery, and this documentation — takes hundreds of hours. Sponsoring is **entirely
optional**: the pipeline stays free for academic, research, and non-commercial use whether you
sponsor or not.

- **[Buy Me A Coffee ☕](https://www.buymeacoffee.com/hossammbalaha)** — the funding badge rides at the top of
  this README, the project site's support section, and `.github/FUNDING.yml` (GitHub's "Sponsor this project"
  button). The QR code below opens the same page — scan it from a phone:
- **[Sponsor on GitHub 💜](https://github.com/sponsors/HossamBalaha)** — the platform-native sponsorship route.

<p align="center">
  <a href="https://www.buymeacoffee.com/hossammbalaha">
    <img src="docs/qr-code.png" alt="Scan to buy the author a coffee" width="220">
  </a>
</p>

Other ways to support: star the repository, report issues through the issue tracker (see
[UPDATES.md](UPDATES.md)), or cite the pipeline in your next paper using [CITATION.cff](CITATION.cff).

## License

This project is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International License**
(CC BY-NC 4.0): the software is provided free of charge for academic, research, and non-commercial purposes,
and any commercial use, exploitation, or distribution requires prior written permission from the copyright
holder. The dedicated [LICENCE](LICENCE) file states the full terms, the [CITATION.cff](CITATION.cff) file
provides the machine-readable citation metadata, and the usage caveats are summarized in the
[DISCLAIMER](DISCLAIMER.md); the boundary between what the license gives and what it reserves is stated in the
[IP_NOTICE](IP_NOTICE.md), and the known-issues and workarounds tracker is [KNOWN-ISSUES.md](KNOWN-ISSUES.md).
Training with the Ultralytics engine binds AGPL-3.0 obligations on the produced models (see
[IP_NOTICE.md](IP_NOTICE.md)). For commercial licensing inquiries, please contact the author.

## Citation

```bibtex
@software{Balaha_Complete_YOLO_Classification_Pipeline,
  author  = {Balaha, Hossam Magdy},
  title   = {Complete YOLO Classification Pipeline Launcher},
  year    = {2027},
  version = {2027-01-01},
  url     = {https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher}
}
```

The machine-readable entry (ORCiD, affiliation, keywords, abstract) is the repository's [CITATION.cff](CITATION.cff).

---

## 📬 Contact

This repository is prepared by `Hossam Magdy Balaha`. For any questions or inquiries, please contact me using
the contact information available on my CV at the following
link: [https://hossambalaha.github.io/](https://hossambalaha.github.io/)

---
*Last Updated: January 2027*
