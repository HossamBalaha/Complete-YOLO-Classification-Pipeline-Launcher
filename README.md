# Complete YOLO Classification Pipeline Launcher

[![Repo Size](https://img.shields.io/github/repo-size/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher?style=flat-square)](https://github.com/HossamBalaha)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.7-orange.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-%3E%3D8.3-06c9fc.svg)](https://docs.ultralytics.com/)
[![Docs](https://img.shields.io/badge/docs-ReadTheDocs-8ca1af?logo=readthedocs)](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/)
[![Project Site](https://img.shields.io/badge/site-GitHub_Pages-0f6cbd?logo=github)](https://hossambalaha.github.io/Complete-YOLO-Classification-Pipeline-Launcher/)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-blue?style=flat-square)](LICENCE)
[![Support Me](https://img.shields.io/badge/Support-%E2%98%95%20Buy%20Me%20a%20Coffee-yellow?style=flat-square)](https://www.buymeacoffee.com/hossammbalaha)

> A 15-step, end-to-end pipeline for training, evaluating, and deploying YOLO classification models on any image
> dataset — covering every classification-capable YOLO generation: YOLO26, YOLO11, and YOLOv8 pretrained ImageNet
> weights,
> plus YOLO12 scratch configs.

The framework provides industrial-strength tooling for building trustworthy classification systems:

- Universal dataset ingestion (nested, flat, pre-split, or custom via JSON mapping)
- Systematic hyperparameter and architecture tuning across the model catalog
- Statistical validation (multi-trial runs with confidence intervals)
- Bias and fairness auditing (Step 10)
- Real-world robustness testing (Step 6)
- Explainability and clinician trust (Step 5)
- Edge deployment optimization (Step 7)
- Production lifecycle management (drift monitoring + calibration + continual + federated)

## The model catalog

| Generation | Pretrained weights     | Scratch configs          | Notes                                                |
|------------|------------------------|--------------------------|------------------------------------------------------|
| YOLO26     | yolo26n/s/m/l/x-cls.pt | —                        | Current Ultralytics flagship, ImageNet-pretrained    |
| YOLO11     | yolo11n/s/m/l/x-cls.pt | —                        | ImageNet-pretrained                                  |
| YOLOv8     | yolov8n/s/m/l/x-cls.pt | —                        | ImageNet-pretrained                                  |
| YOLO12     | —                      | yolo12n/s/m/l/x-cls.yaml | Detection weights only; classify trains from scratch |

`ModelsToTest.json` ships all 20 identifiers. Bare stems (`yolo26n`) resolve to the `-cls.pt` naming contract
automatically; local `.pt` paths and torchvision backbone names pass through; detection-only families (RT-DETR,
YOLO-World, YOLOE, SAM) and non-classification task suffixes are rejected with a clear error before training starts.

## Quick start

```bash
# Install dependencies (pinned floors; Python 3.10+)
pip install -r requirements.txt

# Launch the full pipeline (auto-detects venv, sets PYTHONPATH, preserves CWD)
./RunPipeline.sh                # Linux/macOS
RunPipeline.bat                 # Windows

# Or run one step directly
python Step_1_Train.py --dataset ./data --model yolo26n-cls.pt
python Step_1_Train.py --dataset ./data --model yolo12n-cls.yaml   # scratch config
python Step_1_Train.py --dataset ./data --tune --modelsFile ModelsToTest.json
```

Edit the CONFIGURATION section of `RunPipeline.sh` / `RunPipeline.bat` for dataset path, per-step toggles
(`RUN_STEP_0..14`), and training shape. `DRY_RUN=1` prints commands without executing; `LIST_MODELS=1` prints the
catalog sweep.

## The 15 steps

| Step | Script                                   | Purpose                                 |
|------|------------------------------------------|-----------------------------------------|
| 0    | Step_0_GenerateConfig.py                 | Portable dataset config                 |
| 1    | Step_1_Train.py                          | Dataset preparation + training/tuning   |
| 2    | Step_2_Evaluate.py                       | Per-run metrics, ECE, failure exports   |
| 3    | Step_3_Visualize.py                      | Scale-vs-metric bubble plot             |
| 4    | Step_4_MultiTrial.py                     | Multi-trial statistics                  |
| 5    | Step_5_Explainability.py                 | Grad-CAM saliency                       |
| 6    | Step_6_Robustness.py                     | Perturbation sweeps                     |
| 7    | Step_7_Compression.py                    | Exports, quantization, pruning, latency |
| 8    | Step_8_ActiveLearning.py                 | Uncertainty + diversity selection       |
| 9    | Step_9_DomainAdaptation.py               | Target-domain fine-tuning               |
| 10   | Step_10_FairnessX.py                     | Subgroup metrics and disparity          |
| 11   | Step_11_DriftDetection.py                | PSI/JSD/KL drift                        |
| 12   | Step_12_ModelCalibration.py              | Temperature/isotonic/beta calibration   |
| 13   | Step_13_FederatedLearning_and_Privacy.py | Federated + privacy training            |
| 14   | Step_14_ContinualLearning.py             | Incremental class extension             |

## Documentation

| Surface                     | Where                                                                                                                                                              |
|-----------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ReadTheDocs                 | https://complete-yolo-classification-pipeline-launcher.readthedocs.io/                                                                                             |
| Project site (GitHub Pages) | https://hossambalaha.github.io/Complete-YOLO-Classification-Pipeline-Launcher/                                                                                     |
| Per-step guides             | `READMEs/README_Step0.md` … `README_Step14.md` (one extended reference per step: flags, defaults, artifacts) · `READMEs/README_Suggestions.md` (future directions) |
| Command walk-through        | [Commands.md](Commands.md)                                                                                                                                         |
| Architecture                | [ARCHITECTURE.md](ARCHITECTURE.md)                                                                                                                                 |
| Feature inventory           | [FEATURE-MATRIX.md](FEATURE-MATRIX.md)                                                                                                                             |

## Verification gates

```bash
python -m compileall -q .          # syntax over every script
python -m pytest tests/            # the shipped unit suite
python scripts/VerifyConfig.py     # model catalog + hyperparameter validation
python .github/scripts/CheckRepo.py  # governance surface validation
```

CI (`.github/workflows/ci.yml`) runs the compile and configuration gates on every push; the GitHub Pages workflow
publishes `docs/` and the release workflow packages deterministic archives with SHA-256 sidecars.

## Dependencies

The HMB Helpers Package 0.8.0 (`hmb-helpers[cv,pytorch]>=0.8.0` — MIT, by the same author) provides dataset preparation,
evaluation metrics, XAI, statistical analysis, and export helpers. Ultralytics (8.3+) provides the YOLO engine and the
pretrained classification checkpoints (AGPL-3.0/Enterprise — see [IP_NOTICE.md](IP_NOTICE.md)).

## Known limits

Deliberate decisions and platform limits are documented in [KNOWN-ISSUES.md](KNOWN-ISSUES.md): YOLO12 classification
trains from scratch (no pretrained classification weights exist), detection-only model families are rejected by the
catalog, and the training steps are not executed in CI.

## Legal

- License: CC BY-NC 4.0 — [LICENCE](LICENCE)
- [DISCLAIMER.md](DISCLAIMER.md) — liability, medical-use, and privacy terms
- [IP_NOTICE.md](IP_NOTICE.md) — third-party licenses and trademark notes
- [ATTRIBUTION.md](ATTRIBUTION.md) — dependency and asset origins
- [SECURITY.md](SECURITY.md) — reporting policy and the security contract

## Author

**Hossam Magdy Balaha** — Ph.D. Candidate and Graduate Teaching Assistant, Bioengineering Department, J.B. Speed School
of Engineering, University of Louisville, USA
([portfolio](https://hossambalaha.github.io/), [ORCiD](https://orcid.org/0000-0002-0686-4411)).

**Support**: [Buy Me a Coffee](https://www.buymeacoffee.com/hossammbalaha) — entirely optional; the pipeline stays free
for academic, research, and non-commercial use.

## Citation

```bibtex
@software{Balaha_Complete_YOLO_Classification_Pipeline,
  author  = {Balaha, Hossam Magdy},
  title   = {Complete YOLO Classification Pipeline Launcher},
  year    = {2026},
  version = {2026-12-31},
  url     = {https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher}
}
```

The machine-readable entry (ORCiD, affiliation, keywords) is the repository's [CITATION.cff](CITATION.cff).
