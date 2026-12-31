# Intellectual Property Notice

## License of this repository

The Complete YOLO Classification Pipeline Launcher is licensed under the Creative Commons Attribution-NonCommercial 4.0
International License (CC BY-NC 4.0) — see `LICENCE`. The license text is the authoritative
reference: https://creativecommons.org/licenses/by-nc/4.0/legalcode.

## Third-party intellectual property

| Component                                       | License                        | Note                                                                                                                                             |
|-------------------------------------------------|--------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| Ultralytics YOLO (engine + checkpoints)         | AGPL-3.0 / Enterprise          | Training with the Ultralytics package binds AGPL-3.0 obligations on the produced models; commercial use needs the Ultralytics enterprise license |
| PyTorch, torchvision                            | BSD-3                          | Backend only                                                                                                                                     |
| HMB Helpers Package                             | MIT                            | Helper library by the same author                                                                                                                |
| scikit-learn, numpy, pandas, matplotlib, pyyaml | BSD / PSF / Matplotlib license | Standard scientific stack                                                                                                                        |
| captum                                          | BSD-3                          | Explainability                                                                                                                                   |
| betacal                                         | MIT                            | Beta calibration                                                                                                                                 |
| OpenCV                                          | Apache-2.0                     | Image processing                                                                                                                                 |

## Trademarks

"YOLO" and the Ultralytics marks belong to Ultralytics. This repository is an independent research launcher for those
models and is not affiliated with or endorsed by Ultralytics.

## Output ownership

Models trained by users on their own datasets, and the experiment artifacts under `Experiments/`, belong to the user;
the AGPL-3.0 obligations from the Ultralytics training engine apply to redistributed trained models.
