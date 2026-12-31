# Complete YOLO Classification Pipeline Launcher

```{admonition} TL;DR
A production-grade, end-to-end pipeline for training, evaluating, and deploying YOLO classification models on
any image dataset — driven by a 15-step launcher (dataset preparation, tuning, multi-trial statistics,
explainability, robustness, compression, active learning, fairness, drift, calibration, federated learning,
continual learning) that runs on any YOLO classification-capable generation: YOLO26, YOLO11, and YOLOv8
pretrained weights, plus YOLO12 scratch configs. Clone, install, point the launcher at your dataset, and be
training in five minutes — start with {doc}`Getting Started <getting-started>`, then open the
{doc}`Step Inventory <steps>` for the map and the **one dedicated page per step** for the full walkthrough,
the {doc}`Configuration Reference <configuration>` for every launcher variable and CLI flag, and the
{doc}`Results & Outputs <outputs>` page for the artifact map.
```

```{raw} html
<p style="display: flex; flex-wrap: wrap; gap: 0.35rem; margin: 0.75rem 0 1.25rem;">
  <a href="https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher"><img alt="GitHub repo" src="https://img.shields.io/badge/GitHub-HossamBalaha%2FComplete--YOLO--Classification-181717?logo=github"></a>
  <a href="https://hossambalaha.github.io/Complete-YOLO-Classification-Pipeline-Launcher/"><img alt="Project site" src="https://img.shields.io/badge/project_site-GitHub_Pages-0f6cbd?logo=github"></a>
  <a href="https://complete-yolo-classification-pipeline-launcher.readthedocs.io/"><img alt="Docs on ReadTheDocs" src="https://img.shields.io/badge/docs-ReadTheDocs-8ca1af?logo=readthedocs"></a>
  <a href="https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/LICENCE"><img alt="License: CC BY-NC 4.0" src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-blue"></a>
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.7+" src="https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/CONTRIBUTING.md"><img alt="PRs welcome" src="https://img.shields.io/badge/PRs-welcome-brightgreen?logo=github"></a>
  <a href="https://www.buymeacoffee.com/hossammbalaha"><img alt="Buy Me A Coffee" src="https://img.shields.io/badge/Buy_Me_A_Coffee-say_thanks-FFDD00?logo=buy-me-a-coffee&logoColor=black"></a>
</p>
```

> One launcher, fifteen steps, and a complete validation framework for rigorous YOLO classification research.

The pipeline covers every stage between a raw image dataset and a defensible classification system: universal
dataset ingestion (nested, pre-split, or JSON-mapped), a resumable hyperparameter and architecture tuning
engine over the model catalog, statistical multi-trial validation, Grad-CAM-family explainability, 19-family
robustness sweeps, edge-deployment compression and latency benchmarking, active-learning selection, domain
adaptation, fairness auditing, drift detection, probability calibration, federated-style evaluation with
differential-privacy accounting, and continual learning — every step a standalone script driven by a shared
argument surface and one documented model-catalog contract.

This documentation is the guided entry to the repository: the exhaustive reference stays in the repository
itself —
[`README.md`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/README.md)
for the complete feature inventory and quick-start,
[
`ARCHITECTURE.md`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/ARCHITECTURE.md)
for the design principles and artifact flow, and
[`Commands.md`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Commands.md)
for the step-by-step execution guide.

The numbered sequence chains automatically from the launcher:

```mermaid
flowchart LR
    CFG["RunPipeline.sh / .bat<br/>(CONFIGURATION section)"] --> S0["Step 0 — DatasetConfig.json"]
    S0 --> S1["Step 1 — preparation, training, tuning"]
    S1 --> S2["Step 2 — EvaluationResults.csv / EvaluationSummary.json"]
    S2 --> S3["Step 3 — the scale-vs-metric bubble plot"]
    S2 --> S4["Step 4 — multi-trial statistics"]
    S4 --> MID["Steps 5-7 — explainability, robustness, compression"]
    S1 --> AL["Step 8 — active-learning selection"]
    S1 --> DA["Step 9 — domain adaptation"]
    S2 --> FAIR["Steps 10-12 — fairness, drift, calibration"]
    S1 --> LIFE["Steps 13-14 — federated evaluation, continual learning"]
```

## The documentation map

|    | Section                                            | What you will find                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
|----|----------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 🚀 | **{doc}`Getting Started <getting-started>`**       | Install the stack, organize a dataset, configure the launcher, run the first training — and verify your configuration with `scripts/VerifyConfig.py` before the first run.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 🧭 | **{doc}`The Step Inventory <steps>`**              | The one-table map of all 15 step scripts — each row links to the **dedicated page of that step** elaborating what it does, when to run it, its inputs, outputs, and configuration keys.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ⚙️ | **{doc}`Configuration Reference <configuration>`** | Every launcher variable and every per-step CLI flag on a single page — the model catalog, the hyperparameter file, the dataset-config contract, and the `STEPN_*` groups, each with its default and its effect.                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| 📈 | **{doc}`Results & Outputs <outputs>`**             | The output tree with the real directory names, the key output files, how to verify a run completed, and the example console output.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| 📚 | **{doc}`Learning Resources <resources>`**          | The curated official-documentation and paper library behind every technique the pipeline uses — YOLO classification, explainability, calibration, drift, and privacy-preserving learning.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| 📖 | **The repository references**                      | The [README](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/README.md) (features, configuration guide, model catalog), [ARCHITECTURE.md](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/ARCHITECTURE.md) (design principles, artifact flow), [Commands.md](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Commands.md) (the full command walk-through), and [FEATURE-MATRIX.md](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/FEATURE-MATRIX.md) (the code-first feature inventory).               |
| 🛠️ | **Developer Guide**                                | How to contribute: [CONTRIBUTING.md](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/CONTRIBUTING.md) (the one-step-one-script contract and the gates), [SECURITY.md](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/SECURITY.md) (the reporting policy).                                                                                                                                                                                                                                                                                                                                    |
| 📜 | **Project pages**                                  | The [updates and announcements tracker](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/UPDATES.md), the [known-issues page](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/KNOWN-ISSUES.md), the [disclaimer](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/DISCLAIMER.md), the [IP notice](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/IP_NOTICE.md), and the [attribution record](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/ATTRIBUTION.md). |

## Quick facts

| Area                                                     | Count  |
|----------------------------------------------------------|--------|
| Pipeline step scripts (Step 0 through Step 14)           | **15** |
| Launcher entry points (RunPipeline.sh, RunPipeline.bat)  | **2**  |
| Classification-capable model generations                 | **4**  |
| Pretrained classification checkpoints (n/s/m/l/x)        | **15** |
| Scratch classification configs (YOLO12)                  | **5**  |
| Hyperparameter sets shipped in hyperparameters-yolo.json | **30** |
| Supported CAM explainability techniques (Step 5)         | **7**  |
| Perturbation families in the robustness sweep (Step 6)   | **19** |
| Unit tests in the shipped suite (tests/Test_Utils.py)    | **26** |

## The model catalog

| Generation | Pretrained -cls.pt weights | Scratch -cls.yaml        | Notes                                                |
|------------|----------------------------|--------------------------|------------------------------------------------------|
| YOLO26     | yolo26n/s/m/l/x-cls.pt     | —                        | Current Ultralytics flagship; ImageNet-pretrained    |
| YOLO11     | yolo11n/s/m/l/x-cls.pt     | —                        | ImageNet-pretrained                                  |
| YOLOv8     | yolov8n/s/m/l/x-cls.pt     | —                        | ImageNet-pretrained                                  |
| YOLO12     | —                          | yolo12n/s/m/l/x-cls.yaml | Detection weights only; classify trains from scratch |

The catalog lives in `utils/SimpleUtils.py` (`YOLO_CLASSIFICATION_MODEL_REGISTRY`) and `ModelsToTest.json` ships
all 20 identifiers. Bare stems (for example `yolo26n`) resolve to the `-cls.pt` naming contract automatically;
local `.pt` paths and torchvision backbone names pass through; unknown generations and non-classification task
suffixes (`-seg`, `-pose`, detection-only families such as RT-DETR, YOLO-World, YOLOE, SAM) are rejected with a
clear error before Ultralytics raises an opaque download failure.

## License & attribution

The pipeline is released under the **Creative Commons Attribution-NonCommercial 4.0 International** license (CC BY-NC
4.0) by [Hossam Magdy Balaha](https://hossambalaha.github.io/). See the repository's
[`LICENCE`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/LICENCE),
[
`DISCLAIMER.md`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/DISCLAIMER.md),
and [
`CITATION.cff`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/CITATION.cff)
for terms, limitations, and citation. The
[
`IP_NOTICE.md`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/IP_NOTICE.md)
states what the license gives and what it reserves, including the AGPL-3.0/Enterprise obligations the
Ultralytics engine places on trained models.

Cite the pipeline via the machine-readable `CITATION.cff` (GitHub's "Cite this repository" dialog renders it),
or with the BibTeX entry:

```bibtex
@software{Balaha_Complete_YOLO_Classification_Pipeline,
  author  = {Balaha, Hossam Magdy},
  title   = {Complete YOLO Classification Pipeline Launcher},
  year    = {2027},
  version = {2027-01-01},
  url     = {https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher}
}
```

Support is optional and always appreciated:
[Buy Me A Coffee ☕](https://www.buymeacoffee.com/hossammbalaha) — the coffee QR ships on the
[project site](https://hossambalaha.github.io/Complete-YOLO-Classification-Pipeline-Launcher/) and the badge
rides in the repository README.

```{toctree}
:caption: Start Here
:maxdepth: 2

getting-started.md
steps.md
configuration.md
outputs.md
resources.md
```

```{toctree}
:caption: The Step Pages
:maxdepth: 2

step-00.md
step-01.md
step-02.md
step-03.md
step-04.md
step-05.md
step-06.md
step-07.md
step-08.md
step-09.md
step-10.md
step-11.md
step-12.md
step-13.md
step-14.md
```
