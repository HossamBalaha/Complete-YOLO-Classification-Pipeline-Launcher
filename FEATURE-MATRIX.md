# Feature Matrix

Every feature mapped to its implementation file — the code-first inventory.

| Feature                               | Implementation                                                                             |
|---------------------------------------|--------------------------------------------------------------------------------------------|
| Multi-generation YOLO catalog         | `utils/SimpleUtils.py` (`YOLO_CLASSIFICATION_MODEL_REGISTRY`, `DEFAULT_YOLO_MODELS_SWEEP`) |
| Identifier resolution / validation    | `utils/SimpleUtils.py` (`ResolveClassificationModel`, `ValidateClassificationModel`)       |
| Model list loading (JSON/YAML shapes) | `utils/SimpleUtils.py` (`LoadModelsList`, `PrintModelsList`)                               |
| Hyperparameter set loading / listing  | `utils/SimpleUtils.py` (`LoadValidateHyperParams`, `PrintHyperParamsList`)                 |
| Dataset preparation                   | `Step_1_Train.py` + `HMB.DatasetsHelper.GenericImagesDatasetHandler`                       |
| Training + tuning sweep               | `Step_1_Train.py`, `utils/Utils.py` (`Step1PerformComprehensiveTuning`)                    |
| Evaluation, ECE, failure exports      | `Step_2_Evaluate.py`, `utils/Utils.py` (`Step2EvaluateRun`)                                |
| Scale-vs-metric bubble plot           | `Step_3_Visualize.py`, `ExtractClassificationScale`                                        |
| Multi-trial validation                | `Step_4_MultiTrial.py` (`Step4PerformMultiTrialEvaluation`)                                |
| Grad-CAM explainability               | `Step_5_Explainability.py` + `HMB.ExplainabilityHelper.CAMExplainerPyTorch`                |
| Robustness perturbation sweeps        | `Step_6_Robustness.py` + `HMB.PyTorchHelper.EvaluateModelOnPerturbations`                  |
| Compression & latency                 | `Step_7_Compression.py` + `HMB.YOLOHelper` exports                                         |
| Active-learning selection             | `Step_8_ActiveLearning.py` (`Step8SelectUncertainSamples`)                                 |
| Domain adaptation                     | `Step_9_DomainAdaptation.py`                                                               |
| Fairness / subgroup metrics           | `Step_10_FairnessX.py` (`Step10DeterministicGroupMetrics`)                                 |
| Drift detection (PSI/JSD/KL)          | `Step_11_DriftDetection.py`, `utils/SimpleUtils.py` (ComputePSI/ComputeJSD/ComputeKL)      |
| Model calibration                     | `Step_12_ModelCalibration.py`                                                              |
| Federated learning & privacy          | `Step_13_FederatedLearning_and_Privacy.py`                                                 |
| Continual learning                    | `Step_14_ContinualLearning.py`                                                             |
| Input validation surface              | `utils/InputValidation.py`                                                                 |
| Launcher entry points                 | `RunPipeline.sh`, `RunPipeline.bat`                                                        |
| CI gates                              | `.github/workflows/ci.yml`, `scripts/VerifyConfig.py`, `.github/scripts/CheckRepo.py`      |
| Pages deployment                      | `.github/workflows/gh-pages.yml`, `docs/index.html`                                        |
| Release packaging                     | `.github/workflows/release.yml`, `tools/PackageRelease.py`                                 |
| Lint ratchet                          | `tools/RunLintBudget.py`, `.lint-warning-budget`                                           |
| Test suite                            | `tests/Test_Utils.py`, `tests/TestPipeline.py`                                             |
