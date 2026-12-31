# Attribution

This file records where this repository's dependencies and assets come from. It is written from the repository's own
manifests (`requirements.txt`, `docs/requirements.txt`, and the vendored assets), not from samples.

## Direct dependencies (requirements.txt)

| Package                                                                        | Role in this pipeline                                                                            |
|--------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| ultralytics (8.3+)                                                             | The YOLO training/validation/prediction engine and the pretrained classification checkpoints     |
| torch / torchvision                                                            | The tensor backend underneath Ultralytics and the perturbation helpers                           |
| hmb-helpers 0.8.0 ([MIT](https://github.com/HossamBalaha/HMB-Helpers-Package)) | Dataset preparation, evaluation metrics, XAI, statistical analysis, exports — by the same author |
| numpy, pandas, scikit-learn                                                    | Array math, result tables, calibration and clustering                                            |
| matplotlib                                                                     | Figures (bubble plots, confusion matrices, calibration curves)                                   |
| pyyaml                                                                         | Dataset YAML and configuration parsing                                                           |
| captum                                                                         | Gradient-based explainability support                                                            |
| opencv-python / opencv-contrib-python                                          | Image transforms and corruption perturbations                                                    |
| betacal 1.1.0                                                                  | Beta calibration in Step 12                                                                      |

## Documentation toolchain (docs/requirements.txt)

| Package                   | Role                            |
|---------------------------|---------------------------------|
| sphinx, furo, myst-parser | The ReadTheDocs build and theme |
| sphinxcontrib-mermaid     | The step-inventory flow diagram |

## Repository assets

| Asset                                                    | Origin                                                                           |
|----------------------------------------------------------|----------------------------------------------------------------------------------|
| `docs/qr-code.png`                                       | Generated programmatically (this delivery) for the author's Buy Me A Coffee page |
| `docs/index.html`, `docs/robots.txt`, `docs/sitemap.xml` | Written for this repository                                                      |
| Badges in README                                         | Shields.io                                                                       |

## Third-party model weights

Ultralytics classification checkpoints (`yolo26*-cls.pt`, `yolo11*-cls.pt`, `yolov8*-cls.pt`) are downloaded from the
Ultralytics assets release under AGPL-3.0 / the Ultralytics Enterprise License; they are not redistributed in this
repository (`.gitignore` excludes `*.pt`).
