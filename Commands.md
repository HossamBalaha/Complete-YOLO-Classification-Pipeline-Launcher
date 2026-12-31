# Commands

The command walk-through for the common paths.

## The launcher (recommended)

```bash
./RunPipeline.sh          # runs every RUN_STEP_*=1 step in order
DRY_RUN=1 ./RunPipeline.sh   # prints commands without executing
LIST_MODELS=1 ./RunPipeline.sh  # prints the 20-entry model sweep
```

## Direct step invocations

| Step               | Command                                                                                                                               |
|--------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| 0                  | `python Step_0_GenerateConfig.py --dataset ./data --output ./data/DatasetConfig.json --splits "train=0.8,val=0.1,test=0.1"`           |
| 1 (train)          | `python Step_1_Train.py --dataset ./data --model yolo26n-cls.pt --epochs 50 --imgsz 224 --batch 16 --project Experiments --name Run1` |
| 1 (tune)           | `python Step_1_Train.py --dataset ./data --tune --modelsFile ModelsToTest.json --hparamsFile hyperparameters-yolo.json`               |
| 1 (scratch YOLO12) | `python Step_1_Train.py --dataset ./data --model yolo12n-cls.yaml`                                                                    |
| 2                  | `python Step_2_Evaluate.py --project Experiments --subset all`                                                                        |
| 3                  | `python Step_3_Visualize.py --project Experiments`                                                                                    |
| 4                  | `python Step_4_MultiTrial.py --dataset ./data --numTrials 5`                                                                          |
| 5                  | `python Step_5_Explainability.py --project Experiments --techniques gradcam,eigencam`                                                 |
| 6                  | `python Step_6_Robustness.py --dataset ./data --model Experiments/Step4/Trial_001/training/weights/best.pt`                           |
| 7                  | `python Step_7_Compression.py --model Experiments/Step4/Trial_009/training/weights/best.pt`                                           |
| 8                  | `python Step_8_ActiveLearning.py --dataset ./data --budget 100`                                                                       |
| 9                  | `python Step_9_DomainAdaptation.py --sourceModel <path> --targetData ./target`                                                        |
| 10                 | `python Step_10_FairnessX.py --project Experiments`                                                                                   |
| 11                 | `python Step_11_DriftDetection.py --baseline <csv> --current <csv>`                                                                   |
| 12                 | `python Step_12_ModelCalibration.py --model <path> --method temperature`                                                              |
| 13                 | `python Step_13_FederatedLearning_and_Privacy.py --dataset ./data`                                                                    |
| 14                 | `python Step_14_ContinualLearning.py --dataset ./data --newClassesDir ./extra`                                                        |

## Windows

The same flows run through `RunPipeline.bat` (or `python Step_N_...py` in a configured environment).

## Gates

```bash
python -m compileall -q .
python -m pytest tests/
python scripts/VerifyConfig.py
python .github/scripts/CheckRepo.py
```
