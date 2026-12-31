# Architecture

## The layer map

| Layer              | Files                                                                                               | Responsibility                                             |
|--------------------|-----------------------------------------------------------------------------------------------------|------------------------------------------------------------|
| Launcher           | `RunPipeline.sh`, `RunPipeline.bat`                                                                 | Environment detection, per-step toggles, argument assembly |
| Argument contracts | `Args.py`                                                                                           | One `StepNArgs()` per step; the CLI surface                |
| Step scripts       | `Step_0`–`Step_14`                                                                                  | One script per pipeline stage; no cross-step imports       |
| Shared utils       | `utils/SimpleUtils.py`, `utils/Utils.py`, `utils/InputValidation.py`, `utils/LoggerConfigurator.py` | Model catalog, tuning engine, evaluation, validation       |
| External engine    | `ultralytics`, `hmb-helpers` (via requirements.txt)                                                 | YOLO training; dataset handling, metrics, XAI, exports     |
| Gates              | `scripts/`, `tools/`, `.github/`                                                                    | Configuration, repository, lint, release automation        |

## The data flow

```mermaid
flowchart LR
    Raw[Raw dataset folders] --> S0[Step 0 DatasetConfig.json]
    S0 --> Prep[Step 1 GenericImagesDatasetHandler]
    Prep --> DB[(Prepared dataset -DB with train/val/test)]
    DB --> Train[Step 1 YOLO train/tune]
    Train --> Weights[(best.pt per run)]
    Weights --> Analysis[Steps 2-12 analysis suite]
    Weights --> Lifecycle[Steps 13-14 lifecycle]
```

## The model catalog contract

`utils/SimpleUtils.py` owns the single source of truth: the registry maps each classification-capable generation to its
pretrained weights and scratch configs; every entry point (Step 1 training, the tuning sweep, the multi-trial path,
`LoadModelsList`) resolves identifiers through `ResolveClassificationModel` and rejects unknown ones through
`ValidateClassificationModel` before any Ultralytics call.
