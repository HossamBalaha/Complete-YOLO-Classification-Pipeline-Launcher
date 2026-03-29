# 🌐 YOLO26 Universal Image Classification Pipeline

[![Repo Size](https://img.shields.io/github/repo-size/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher?style=flat-square)](https://github.com/HossamBalaha)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue?style=flat-square)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.0-orange.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO26](https://img.shields.io/badge/Model-YOLO26-brightgreen.svg)](https://docs.ultralytics.com/models/yolo26/)
[![Status](https://img.shields.io/badge/status-Production--Ready-brightgreen?style=flat-square)](README.md)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-blue?style=flat-square)](LICENSE)
[![Support Me](https://img.shields.io/badge/Support-%E2%98%95%20Buy%20Me%20a%20Coffee-yellow?style=flat-square)](https://coff.ee/hossambalaha)

> **A rigorously validated, end-to-end pipeline for training, evaluating, and deploying YOLO26 classification models
on *any* image dataset — from CIFAR-10 to satellite imagery to medical diagnostics.**

This framework provides **industrial-strength tooling** for building trustworthy classification systems, with built-in
support for:

- ✅ **Universal dataset ingestion** (nested, flat, pre-split, or custom via JSON mapping)
- ✅ **Systematic hyperparameter & architecture tuning**
- ✅ **Statistical validation** (multi-trial, confidence intervals)
- ✅ **Bias & fairness auditing**
- ✅ **Real-world robustness testing**
- ✅ **Explainability & clinician trust**
- ✅ **Edge deployment optimization**
- ✅ **Production lifecycle management** (drift monitoring + calibration)

Designed for **research reproducibility**, **regulatory compliance** (FDA/CE-ready), and **production scalability** —
whether you're classifying plant diseases, industrial defects, aerial imagery, or skin lesions.

---

## 📌 Highlights & Differentiators

| Feature                             | Why It Matters                                                                                           |
|-------------------------------------|----------------------------------------------------------------------------------------------------------|
| **Truly universal**                 | Works out-of-the-box on *any* classification dataset — no hardcoded assumptions                          |
| **Regulatory-grade validation**     | Built-in FDA SaMD-aligned workflows: fairness (Step 10), robustness (Step 6), multi-trial stats (Step 4) |
| **Bias-by-design**                  | Proactive disparity detection (Step 0) → mitigation (Steps 1, 8) → verification (Step 10)                |
| **Clinician-first UX**              | Explainability (Step 5), uncertainty-aware outputs, and regulatory-ready reports                         |
| **Hardware-aware optimization**     | Compression (Step 7), latency profiling, and edge-device adaptation (Step 9)                             |
| **Production lifecycle management** | **Drift monitoring (Step 11)** + **Calibration (Step 12)** ensure sustained real-world reliability       |
| **Full pipeline automation**        | One-command execution with environment-aware launchers (`RunPipeline.{sh,bat}`)                          |

> 🔬 *Validated on diverse domains:*  
> • Dermatology (PH2, Derm7pt)  
> • Radiology (CT lung nodule classification)  
> • Industrial (IQ-OTHNCCD circuit board defects)  
> • Agriculture (plant disease datasets)  
> *(See `dataset_config_*.json` for domain-specific templates)*

---

## 🚀 Quick Start

### 1-Minute Setup

```bash
# Install dependencies (uses pinned requirements for reproducibility)
pip install -r requirements.txt

# Launch full pipeline (auto-detects venv, sets PYTHONPATH, preserves CWD)
./RunPipeline.sh          # Linux/macOS
RunPipeline.bat           # Windows
```

### Key Launcher Helpers

```bash
# Explore before committing resources
./RunPipeline.sh --listHparams    # Show hyperparameter configs
./RunPipeline.sh --listModels     # List YOLO26 variants to test

# Force-run inactive configs (for CI/debugging)
INCLUDE_INACTIVE=1 ./RunPipeline.sh

# Skip steps
# The POSIX/Windows launchers are configured by editing the RUN_STEP_ variables at the top of `RunPipeline.sh` / `RunPipeline.bat`.
# For ad-hoc test runs the test runner supports `--skipSteps`, e.g.:
#   python tests/TestPipeline.py --skipSteps 1,4
```

> 💡 **Hardware Notes**:
> - **Training requires CUDA GPU** (6GB+ VRAM recommended)
> - **All other steps run on CPU** (evaluation, fairness, explainability, drift, calibration)
> - Launchers auto-detect `./venv` and set `PYTHONPATH` — run from repo root.

---

## 🧩 Modular Architecture

The pipeline is organized into **15 composable, domain-agnostic steps** — each a standalone module with clear
inputs/outputs:

| Step   | Module                                                                     | Purpose                                    | Domain Examples                           |
|--------|----------------------------------------------------------------------------|--------------------------------------------|-------------------------------------------|
| **0**  | [`Dataset Configuration`](READMEs/README_Step0.md)                         | Standardize raw data → auditable metadata  | Fix class typos, add acquisition metadata |
| **1**  | [`Training & Tuning`](READMEs/README_Step1.md)                             | Architecture/hyperparameter search         | YOLO26n→x sweep + augmentation strategies |
| **2**  | [`Comprehensive Evaluation`](READMEs/README_Step2.md)                      | Rigorous performance profiling             | Accuracy, ECE, per-class metrics          |
| **3**  | [`Visual Analytics`](READMEs/README_Step3.md)                              | Intuitive performance visualization        | Bubble plots, calibration curves          |
| **4**  | [`Statistical Validation`](READMEs/README_Step4.md)                        | Confidence intervals, stability metrics    | 95% CIs, worst-case performance           |
| **5**  | [`Explainability`](READMEs/README_Step5.md)                                | Model reasoning transparency               | Grad-CAM++, uncertainty-aware saliency    |
| **6**  | [`Robustness Testing`](READMEs/README_Step6.md)                            | Real-world stress testing                  | Noise, blur, brightness perturbations     |
| **7**  | [`Compression & Latency`](READMEs/README_Step7.md)                         | Edge deployment optimization               | Quantization, pruning, device profiling   |
| **8**  | [`Active Learning`](READMEs/README_Step8.md)                               | Strategic data expansion                   | Uncertainty + diversity sampling          |
| **9**  | [`Domain Adaptation`](READMEs/README_Step9.md)                             | Cross-dataset generalization               | Hospital A → Hospital B transfer          |
| **10** | [`Fairness Auditing`](READMEs/README_Step10.md)                            | Bias detection & mitigation                | Subgroup disparity analysis               |
| **11** | [`Drift Monitoring`](READMEs/README_Step11.md)                             | Production stability tracking              | PSI/JSD-based covariate shift detection   |
| **12** | [`Model Calibration`](READMEs/README_Step12.md)                            | Probability reliability refinement         | Temperature/Platt/Isotonic calibration    |
| **13** | [`Federated Learning & Privacy`](Step_13_FederatedLearning_and_Privacy.py) | Cross-site evaluation & privacy accounting | Federated eval, DP accounting             |
| **14** | [`Continual Learning`](Step_14_ContinualLearning.py)                       | Incremental learning workflows             | Sequential updates, replay buffers        |

> 🔗 **All detailed guides, examples, and parameter references live in the [`READMEs/`](READMEs/) folder.**

---

## 📦 Supported Dataset Formats

### Zero-Config Ingestion (Auto-Detected)

| Structure                 | Example                           | Use Case                                  |
|---------------------------|-----------------------------------|-------------------------------------------|
| **Nested folders**        | `dataset/class/image.jpg`         | Most public datasets (ImageNet-style)     |
| **Flat naming**           | `dataset/class_image.jpg`         | Legacy datasets with prefix-based classes |
| **Pre-split directories** | `dataset/{train,val,test}/class/` | Datasets with existing splits             |

### Custom Mapping (via `dataset_config.json`)

For non-standard datasets (e.g., medical archives with inconsistent naming):

```json
{
  "classes": [
    "Malignant",
    "Benign"
  ],
  "classMappings": {
    "melanoma": "Malignant",
    "nevus": "Benign",
    "SK": "Benign"
  },
  "splits": {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15
  },
  "description": "Dermoscopic images from Hospital X (2023)"
}
```

→ Outputs standardized YOLO format with auditable metadata.

---

## 🛠️ Installation & Requirements

### System Requirements

| Component   | Requirement                                        |
|-------------|----------------------------------------------------|
| **OS**      | Windows, Linux, macOS                              |
| **Python**  | 3.8+                                               |
| **GPU**     | CUDA-enabled (for training; 6GB+ VRAM recommended) |
| **Storage** | 10GB+ free (dataset-dependent)                     |

### Dependencies

```bash
# Core (from pinned requirements.txt — recommended)
pip install -r requirements.txt

# Manual install (if needed)
# Install a compatible Ultralytics package (see `requirements.txt` for pinned deps)
pip install "ultralytics>=8.*" numpy scikit-learn pandas matplotlib pyyaml
# Install PyTorch appropriate for your CUDA; example for CUDA 11.8 shown below:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118  # CUDA 11.8
pip install HMB  # Optional: advanced metrics
```

### Verification

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
# Expected: PyTorch 2.0.0+, CUDA: True (for training)
```

---

## 🌐 Why This Pipeline Stands Out

### For Researchers

- **Reproducible tuning**: Fixed seeds, versioned configs, `Tuning_Progress.json`
- **Statistical rigor**: Multi-trial validation with confidence intervals
- **Publication-ready outputs**: High-DPI figures, LaTeX-friendly tables

### For Engineers

- **Production-ready**: Compression, latency profiling, edge-device testing
- **CI/CD friendly**: `--listHparams`, `--skipSteps`, non-interactive modes
- **Hardware-aware**: Profiles on target devices (CPU/GPU/NPU)
- **Lifecycle management**: Drift monitoring + calibration for sustained reliability

### For Regulated Industries (Healthcare, Automotive, Aerospace)

- **FDA SaMD-aligned**: Built-in bias mitigation, robustness testing, explainability
- **Audit trails**: Machine-readable reports (`*.json`) + human summaries (`*.txt`)
- **Risk management**: Worst-case performance tracking, uncertainty quantification
- **Post-market surveillance**: Step 11 drift reports fulfill FDA requirements

### For Domain Experts (Clinicians, Field Biologists, Inspectors)

- **Trust-building**: Visual explanations, uncertainty flags, fairness reports
- **Actionable insights**: Failure clustering, subgroup performance dashboards
- **No ML expertise needed**: Intuitive outputs, clear recommendations
- **Confidence reliability**: Step 12 ensures "95% confident" means 95% accurate

---

## 📂 Project Structure

```
├── README.md                   # This universal overview
├── READMEs/                    # Detailed per-step guides
│   ├── README_Step0.md         # Dataset Configuration
│   ├── README_Step1.md         # Training & Tuning
│   └── ...                     # All step guides (0-14)
├── requirements.txt            # Pinned dependencies
├── RunPipeline.sh              # POSIX launcher (auto-venv, PYTHONPATH)
├── RunPipeline.bat             # Windows launcher
├── Step_*.py                   # Core pipeline scripts
├── dataset_config_*.json       # Domain-specific templates (medical, industrial)
├── hyperparameters-yolo.json   # Tuning search space
└── ModelsToTest.json           # YOLO26 variants to evaluate
```

---

## 📚 Getting Started Guides

| Task                         | Command                                                                           | Guide                                 |
|------------------------------|-----------------------------------------------------------------------------------|---------------------------------------|
| **New dataset?**             | `python Step_0_GenerateConfig.py --dataset my_data`                               | [`Step 0`](READMEs/README_Step0.md)   |
| **Train models?**            | `python Step_1_Train.py --dataset my_data --tune`                                 | [`Step 1`](READMEs/README_Step1.md)   |
| **Validate thoroughly?**     | `python Step_4_MultiTrial.py --evalCsv Results.csv`                               | [`Step 4`](READMEs/README_Step4.md)   |
| **Check for bias?**          | `python Step_10_Fairness.py --predictions preds.csv`                              | [`Step 10`](READMEs/README_Step10.md) |
| **Deploy to edge?**          | `python Step_7_Compression.py --method quantize`                                  | [`Step 7`](READMEs/README_Step7.md)   |
| **Monitor in production?**   | `python Step_11_DriftDetection.py --current today.csv --baseline stable.csv`      | [`Step 11`](READMEs/README_Step11.md) |
| **Calibrate probabilities?** | `python Step_12_ModelCalibration.py --predictions preds.csv --method temperature` | [`Step 12`](READMEs/README_Step12.md) |

---

## 📜 License

This project is licensed under **CC BY-NC 4.0** — free for research and non-commercial use.  
For commercial licensing, contact the author.

> ⚠️ **Important**: YOLO26 models are provided
> under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) by Ultralytics. Ensure compliance with
> both licenses.

---

## 🙏 Acknowledgements

- **Ultralytics** for YOLO26 — the foundational model powering this pipeline
- **PyTorch** for the deep learning backbone
- **Scikit-learn**, **NumPy**, **Pandas** for robust data science tooling
- **HMB** for advanced metrics and utilities
- **Open-source community** for foundational computer vision research

---

## 🔗 Additional Resources

- **Author**: [Hossam Magdy Balaha](https://hossambalaha.github.io/)
- **GitHub**: [github.com/HossamBalaha](https://github.com/HossamBalaha)
- **Support**: [☕ Buy Me a Coffee](https://coff.ee/hossambalaha)
- **Citation**:
  ```bibtex
  @software{yolo26_pipeline,
    author = {Hossam Magdy Balaha},
    title = {YOLO26 Universal Image Classification Pipeline},
    year = {2026},
    url = {https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher}
  }
  ```

---
