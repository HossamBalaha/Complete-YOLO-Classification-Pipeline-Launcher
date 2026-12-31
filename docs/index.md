# Complete YOLO Classification Pipeline Launcher

```{admonition} TL;DR
A production-grade, end-to-end pipeline for training, evaluating, and deploying YOLO classification models on any image dataset — driven by a 15-step launcher (dataset preparation, tuning, multi-trial statistics, explainability, robustness, compression, active learning, fairness, drift, calibration, federated learning, continual learning) that runs on any YOLO classification-capable generation: YOLO26, YOLO11, YOLOv8 pretrained weights, and YOLO12 scratch configs. Start with {doc}`Getting Started <getting-started>`, then the {doc}`Step Inventory <steps>` for the map, the {doc}`Configuration Reference <configuration>` for every knob, and the {doc}`Results & Outputs <outputs>` page for the artifact map.
```

> One launcher, fifteen steps, and a complete validation framework for rigorous YOLO classification research.

```{toctree}
:maxdepth: 2
:caption: Documentation

getting-started
steps
step-00
step-01
step-02
step-03
step-04
step-05
step-06
step-07
step-08
step-09
step-10
step-11
step-12
step-13
step-14
configuration
outputs
resources
```

## Quick facts

| Area                                                     | Count                               |
|----------------------------------------------------------|-------------------------------------|
| Pipeline step scripts (Step 0 through Step 14)           | 15                                  |
| Classification-capable model generations                 | 4                                   |
| Pretrained classification checkpoints (n/s/m/l/x)        | 15                                  |
| Scratch classification configs (YOLO12)                  | 5                                   |
| Hyperparameter sets shipped in hyperparameters-yolo.json | 30                                  |
| Launcher entry points                                    | 2 (RunPipeline.sh, RunPipeline.bat) |

## The model generations

| Generation | Pretrained -cls.pt weights | Scratch -cls.yaml        | Notes                                                |
|------------|----------------------------|--------------------------|------------------------------------------------------|
| YOLO26     | yolo26n/s/m/l/x-cls.pt     | —                        | Current Ultralytics flagship; ImageNet-pretrained    |
| YOLO11     | yolo11n/s/m/l/x-cls.pt     | —                        | ImageNet-pretrained                                  |
| YOLOv8     | yolov8n/s/m/l/x-cls.pt     | —                        | ImageNet-pretrained                                  |
| YOLO12     | —                          | yolo12n/s/m/l/x-cls.yaml | Detection weights only; classify trains from scratch |

The catalog lives in `utils/SimpleUtils.py` (`YOLO_CLASSIFICATION_MODEL_REGISTRY`) and `ModelsToTest.json` ships all 20
identifiers. Bare stems (for example `yolo26n`) resolve to the `-cls.pt` naming contract automatically; unknown
generations and non-classification task suffixes (`-seg`, `-pose`, detection-only families such as RT-DETR, YOLO-World,
YOLOE, SAM) are rejected with a clear error before Ultralytics raises an opaque download failure.
