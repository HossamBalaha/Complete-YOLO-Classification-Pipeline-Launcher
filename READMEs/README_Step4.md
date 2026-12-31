# Step 4 — Multi-Trial Statistical Validation

> **TL;DR** — This page is the extended reference for `Step_4` (`Step_4_MultiTrial.py`): what it does, when to run it,
> the command, all 8 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-04.md`; the full pipeline map lives in the repository README.

## What the step does

Runs repeated trials of the top-ranked model with different random splits and aggregates mean and confidence intervals,
so the reported accuracy carries an uncertainty band instead of a single number. With `--reevalOnly` it re-evaluates an
existing set of trial weights instead of retraining.

## When to run it

Before publishing any number — a single split's accuracy is not a defensible estimate.

## How to run it

```bash
python Step_4_MultiTrial.py --evalCsv Experiments/EvaluationResults.csv --dataset ./data --numTrials 10 --epochs 50 --output Experiments/Step4-MultiTrial
```

Or through the launcher: set `RUN_STEP_4=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                                                              | Content                                                                                                                             |
|-----------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------|
| `Experiments/Step4-MultiTrial/`                                       | The per-trial artifacts (Trial_001 … Trial_NNN, each with its own `Dataset/` and `Training/weights/`) and the aggregated statistics |
| `SummaryStatistics.json, TrialResults.json/.csv, WeightedMetrics.csv` | The per-trial records and the mean/spread aggregates the downstream ranking steps read                                              |

## Flags

| Flag           | Default                             | Meaning                                                                                                                                                                                                                                                                                                    |
|----------------|-------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--evalCsv`    | 'Experiments/EvaluationResults.csv' | Path to the aggregated evaluation CSV produced by Step 2. Step_4 uses this to find the top model (see utils.GetTop1ModelFromEvaluation). If omitted the default under Experiments is used                                                                                                                  |
| `--dataset`    | 'IQ-OTHNCCD-YOLO'                   | Path to the prepared dataset root (train/val/test) to use for multi-trial training/evaluation. This dataset will be re-split per trial unless --reevalOnly is set                                                                                                                                          |
| `--numTrials`  | 10                                  | Number of distinct trials to run with different random splits (default: 10)                                                                                                                                                                                                                                |
| `--output`     | None                                | Output directory where Trial_XXX folders and their CSVs/weights will be written. If omitted the script auto-generates a sensible output path near the model/dataset                                                                                                                                        |
| `--trainSplit` | 0.8                                 | Fraction of data to use for training and validation inside each trial. For example, 0.8 = 80% train and validation, 20% test: the script further splits the train+val portion internally. The test set is held out. Then, within the train+val portion, an 80/20 split is used for training vs. validation |
| `--epochs`     | 50                                  | Number of epochs to train the model for each trial (default: 50)                                                                                                                                                                                                                                           |
| `--batchSize`  | None                                | Batch size to use for training each trial. If omitted the batch size is inferred from the best evaluation record or defaults in code                                                                                                                                                                       |
| `--reevalOnly` | off by default                      | Skip retraining and only run evaluation on existing best weights (fast). Useful when you only want to measure variability of evaluation metrics without full retraining                                                                                                                                    |

## Notes and limits

The default 10 trials with a 0.8 train+validation fraction (an effective 64/16/20 train/val/test split per trial) follow
the shipped configuration; `--batchSize` and `--epochs` control each trial's training shape. The step reads the top
model from `--evalCsv` (the Step 2 output).

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_4_MultiTrial.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_4_MultiTrial.py).
