# The Step Inventory

```{admonition} TL;DR
The map of all 15 step scripts — what each does, its entry command, and its key outputs. One row per step; the per-step details live in the `READMEs/` folder shipped beside the scripts.
```

```{mermaid}
flowchart LR
    S0[Step 0<br>Dataset Config] --> S1[Step 1<br>Train & Tune]
    S1 --> S2[Step 2<br>Evaluate]
    S2 --> S3[Step 3<br>Visualize]
    S2 --> S4[Step 4<br>Multi-Trial]
    S4 --> S5[Step 5<br>Explainability]
    S4 --> S6[Step 6<br>Robustness]
    S4 --> S7[Step 7<br>Compression]
    S4 --> S8[Step 8<br>Active Learning]
    S1 --> S9[Step 9<br>Domain Adaptation]
    S2 --> S10[Step 10<br>Fairness]
    S2 --> S11[Step 11<br>Drift]
    S2 --> S12[Step 12<br>Calibration]
    S1 --> S13[Step 13<br>Federated & Privacy]
    S1 --> S14[Step 14<br>Continual Learning]
```

| Step | Script                                                | What it does                                                                      | Key outputs                            |
|------|-------------------------------------------------------|-----------------------------------------------------------------------------------|----------------------------------------|
| 0    | [`Step_0_GenerateConfig.py`](step-00)                 | Scan a raw dataset and emit a portable DatasetConfig.json                         | `DatasetConfig.json`                   |
| 1    | [`Step_1_Train.py`](step-01)                          | Prepare the dataset (GenericImagesDatasetHandler) and train/tune YOLO classifiers | `Step1-Training/<run>/weights/best.pt` |
| 2    | [`Step_2_Evaluate.py`](step-02)                       | Evaluate every run: confusion matrices, ECE, misclassified-sample exports         | `Step2-Evaluation/*.csv`               |
| 3    | [`Step_3_Visualize.py`](step-03)                      | Bubble plot of model scale vs weighted metric with config coloring                | `Step3-Bubble/BubblePlot.png`          |
| 4    | [`Step_4_MultiTrial.py`](step-04)                     | N independent training trials with confidence intervals                           | `Step4-MultiTrial/Trial_*/`            |
| 5    | [`Step_5_Explainability.py`](step-05)                 | Grad-CAM family saliency over balanced class samples                              | `Step5-Explainability/*.png`           |
| 6    | [`Step_6_Robustness.py`](step-06)                     | Perturbation and corruption sweeps through HMB                                    | `Step6-Robustness/`                    |
| 7    | [`Step_7_Compression.py`](step-07)                    | ONNX/TorchScript export, quantization, pruning, latency                           | `Step7-Compression/`                   |
| 8    | [`Step_8_ActiveLearning.py`](step-08)                 | Uncertainty + diversity sample selection simulation                               | `Step8-ActiveLearning/`                |
| 9    | [`Step_9_DomainAdaptation.py`](step-09)               | Fine-tune a trained model onto a target dataset                                   | `Step9-DomainAdaptation/`              |
| 10   | [`Step_10_FairnessX.py`](step-10)                     | Subgroup metrics and disparity reporting                                          | `Step10-Fairness/`                     |
| 11   | [`Step_11_DriftDetection.py`](step-11)                | PSI/JSD/KL distribution drift between predictions                                 | `Step11-Drift/`                        |
| 12   | [`Step_12_ModelCalibration.py`](step-12)              | Temperature / isotonic / beta calibration                                         | `Step12-Calibration/`                  |
| 13   | [`Step_13_FederatedLearning_and_Privacy.py`](step-13) | Federated averaging and DP-SGD style training                                     | `Step13-Federated/`                    |
| 14   | [`Step_14_ContinualLearning.py`](step-14)             | Incremental class extension with replay                                           | `Step14-Continual/`                    |
