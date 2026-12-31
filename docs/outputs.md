# Results & Outputs

```{admonition} TL;DR
Where every artifact lands, what each file contains, and how to verify a run completed.
```

## The output tree

| Path                                    | Produced by          | Contents                                                       |
|-----------------------------------------|----------------------|----------------------------------------------------------------|
| `<dataset>-DB/`                         | Step 1 (preparation) | Ultralytics-format dataset with train/val/test splits          |
| `Experiments/Step1-Training/<run>/`     | Step 1               | `weights/best.pt`, `args.yaml`, training curves                |
| `Experiments/Step2-Evaluation/`         | Step 2               | Per-run metrics CSV, confusion matrices, misclassified samples |
| `Experiments/Step3-Bubble/`             | Step 3               | `BubblePlot.png` — scale vs weighted metric                    |
| `Experiments/Step4-MultiTrial/Trial_*/` | Step 4               | Independent trials and `WeightedMetrics.csv`                   |
| `Experiments/Step5..14/`                | Steps 5-14           | Per-step analysis artifacts                                    |
| `Tuning_Progress.json`                  | Step 1 (`--tune`)    | Resumable sweep checkpoint                                     |

## Verifying a run

| Check                     | Where                                                    |
|---------------------------|----------------------------------------------------------|
| Training completed        | `best.pt` exists under the run's `weights/`              |
| Evaluation ran            | `Step2-Evaluation/*.csv` newer than the weights          |
| Model identifier resolved | Console line `Resolved model identifier: '...' -> '...'` |
| Catalog validated         | `python scripts/VerifyConfig.py` exits 0                 |
