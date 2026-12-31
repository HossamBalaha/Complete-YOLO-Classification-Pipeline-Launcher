# Learning Resources

```{admonition} TL;DR
The official documentation surfaces behind every technique this pipeline uses — the Ultralytics
classification stack, the analysis methods, and the helper library.
```

## YOLO Classification Fundamentals

The engine, the model generations, and the API every step script drives:

1. [Ultralytics classification task](https://docs.ultralytics.com/tasks/classify/) — the task mode
   behind Step 1's training and every evaluation.
2. [YOLO26 models](https://docs.ultralytics.com/models/yolo26/) — the current flagship generation and
   its pretrained `-cls.pt` checkpoints.
3. [YOLO12 models](https://docs.ultralytics.com/models/yolo12/) — the generation this pipeline seeds
   from scratch `-cls.yaml` configs (no pretrained classification weights exist).
4. [YOLO11 models](https://docs.ultralytics.com/models/yolo11/) — the third pretrained generation of
   the catalog.
5. [Ultralytics Python API](https://docs.ultralytics.com/usage/python/) — the `YOLO(...)` interface the
   scripts and the {doc}`inference example <getting-started>` use.
6. [Ultralytics installation guide](https://docs.ultralytics.com/install/) — the platform-specific
   install commands, including the CUDA builds of PyTorch.

## Explainability

The saliency method family behind {doc}`Step 5 <step-05>`:

1. [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](
   https://arxiv.org/abs/1610.02391) — the paper behind the CAM techniques (`gradcam`, `gradcampp`,
   `xgradcam`, `eigencam`, `layercam`, `scorecam`, `ablationcam`) the step applies.

## Calibration & Uncertainty

The confidence-quality machinery behind {doc}`Step 12 <step-12>` and Step 2's `--ece` flag:

1. [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) — the paper that
   introduced the Expected Calibration Error the pipeline computes.

## Drift & Distribution Monitoring

The distribution-shift detection behind {doc}`Step 11 <step-11>`:

1. [Population Stability Index](https://en.wikipedia.org/wiki/Population_stability_index) — the PSI
   metric, alongside the Jensen-Shannon divergence and KL divergence the step also computes.

## Privacy-Preserving Learning

The differential-privacy accounting behind {doc}`Step 13 <step-13>`:

1. [Deep Learning with Differential Privacy](https://arxiv.org/abs/1710.06963) — the DP-SGD paper the
   per-round epsilon/delta reporting block builds on.

## The Helper Library

The shared package the pipeline imports for dataset preparation, evaluation metrics, XAI, statistical
analysis, and export helpers:

1. [HMB Helpers Package](https://hmb-helpers-package.readthedocs.io/) — the documentation for
   `hmb-helpers[cv,pytorch]` 0.8.0 (MIT, by the same author), whose module layout the pipeline requires.
