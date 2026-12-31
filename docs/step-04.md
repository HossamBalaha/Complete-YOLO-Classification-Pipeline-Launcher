# Step 4 — Multi-Trial Statistical Validation

> Script: [
>
> `Step_4_MultiTrial.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_4_MultiTrial.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_4`, `STEP4_*`) · Prerequisites: the
> evaluation CSV of {doc}`Step 2 <step-02>` and a prepared dataset root.

## What it does

Step 4 turns one lucky split into a defensible number: it repeats the full training N times (`--numTrials`,
10 by default), each trial with a fresh stratified split of the dataset, and aggregates mean and spread
across the trials. The multi-trial protocol is what separates a trustworthy reported number from a
single-seed accident.

The step first reads `--evalCsv` and selects the top-1 model — the successful run with the highest
`TestWeighted Average` — then locates its weights by walking up from the CSV through the project's `Step*`
folders (`FindWeightsForRun`). The winning checkpoint is copied into the output directory as
`<runName>_Best.pt`, and its recorded hyperparameters (model, batch, optimizer, LR schedule, augmentation
magnitudes) seed every trial's training call. Each trial re-splits the collected image list stratified by
class — `--trainSplit` 0.8 yields an effective 64% train / 16% val / 20% test split — with a per-trial
random state, copies the images into a fresh `Trial_NNN/Dataset/` tree, trains a newly resolved model from
the recorded architecture, and evaluates the best checkpoint on all four splits (test, val, train, all).

After the trials the step writes the aggregate: `SummaryStatistics.json` (mean/std/min/max of the weighted
accuracy and weighted average), `TrialResults.json`/`.csv` (one row per trial), `WeightedMetrics.csv`, the
stacked NumPy arrays (`AllPredictions.npy`, `AllGroundTruths.npy`, `AllProbabilities.npy`),
`CompleteResults.pkl`, the `PerformancePlots/` folder, and `StatisticalAnalysisReport.csv`. `--reevalOnly`
skips all training and just re-validates the selected weights, writing `Reevaluation.json`.

The output directory is derived from the CSV's location: when the CSV sits in `Step2-Evaluation`, the
results land in the sibling `Step4-MultiTrial` folder — otherwise the CSV's parent directory is used, unless
`--output` says otherwise.

## When to run it

After {doc}`Step 1 <step-01>` converges on a configuration worth validating and {doc}`Step 2 <step-02>` has
ranked it — before publishing any number. The trial weights it leaves behind are the usual input for
{doc}`Step 5 <step-05>`, {doc}`Step 6 <step-06>`, and {doc}`Step 7 <step-07>`.

## How to run it

```bash
# Validate the top-ranked model: 10 trials, 50 epochs each (the flag defaults).
python Step_4_MultiTrial.py --evalCsv Experiments/Step2-Evaluation/EvaluationResults.csv \
  --dataset ./data --numTrials 10 --epochs 50

# A lighter pass: 3 trials with an explicit batch size override.
python Step_4_MultiTrial.py --evalCsv Experiments/Step2-Evaluation/EvaluationResults.csv \
  --dataset ./data --numTrials 3 --batchSize 16

# Skip retraining; re-evaluate the selected weights only.
python Step_4_MultiTrial.py --evalCsv Experiments/Step2-Evaluation/EvaluationResults.csv \
  --dataset ./data --reevalOnly

# Through the launcher (RUN_STEP_4=1; STEP4_* variables shape the command).
```

## Inputs

| Input                 | Source                                                                                  |
|-----------------------|-----------------------------------------------------------------------------------------|
| Evaluation CSV        | `--evalCsv` — Step 2's aggregated results (top model selection + trial hyperparameters) |
| Dataset               | `--dataset` — a prepared dataset root with train/val/test split folders                 |
| Trial count and shape | `--numTrials`, `--epochs`, `--trainSplit`, `--batchSize`                                |

## Outputs

```text
Experiments/Step4-MultiTrial/
 ├── <runName>_Best.pt            # The promoted top-1 checkpoint (copied from the winning run)
 ├── SummaryStatistics.json       # Mean/std/min/max of the weighted metrics across trials
 ├── TrialResults.json / .csv     # The per-trial records (split sizes, model path, weighted metrics)
 ├── WeightedMetrics.csv          # The weighted metric battery per trial
 ├── AllPredictions.npy           # Stacked predictions of all trials
 ├── AllGroundTruths.npy          # Stacked ground truths of all trials
 ├── AllProbabilities.npy         # Stacked probability vectors of all trials
 ├── CompleteResults.pkl          # Everything above in one pickle
 ├── PerformancePlots/            # The metric distribution plots
 ├── StatisticalAnalysisReport.csv
 ├── Reevaluation.json            # Only with --reevalOnly
 └── Trial_001/                   # One folder per trial (Trial_001 … Trial_NNN)
     ├── Dataset/                 # This trial's independent dataset copy (train/val/test class folders)
     ├── Training/                # The Ultralytics training run — weights/best.pt is the trial checkpoint
     ├── TestEvaluation/ … AllEvaluation/   # Per-split evaluation bundles of the trial checkpoint
     └── Artifacts/               # Predictions.npy, GroundTruths.npy, Probabilities.npy, Confidences.npy
```

## Configuration keys

| Flag           | Default                             | Meaning                                                               |
|----------------|-------------------------------------|-----------------------------------------------------------------------|
| `--evalCsv`    | `Experiments/EvaluationResults.csv` | Step 2's CSV; point it at `Step2-Evaluation/EvaluationResults.csv`    |
| `--dataset`    | `IQ-OTHNCCD-YOLO`                   | Prepared dataset root re-split per trial                              |
| `--numTrials`  | `10`                                | Number of trials with different random splits                         |
| `--output`     | derived from the CSV location       | Output directory for the `Trial_NNN` folders and aggregates           |
| `--trainSplit` | `0.8`                               | Train+val fraction (0.8 → 0.64 train / 0.16 val / 0.2 test per trial) |
| `--epochs`     | `50`                                | Training epochs per trial                                             |
| `--batchSize`  | from the winning record             | Batch size override for every trial                                   |
| `--reevalOnly` | off                                 | Skip retraining; re-evaluate the selected weights and exit            |

```{note} Every trial gets an independent dataset copy
Each trial physically copies the images into its own `Trial_NNN/Dataset/` tree — disk usage scales with the trial
count (the {doc}`Getting Started <getting-started>` page budgets RAM and disk accordingly). The copies are what
make trials fully independent: a fresh stratified split, a fresh training run, and a fresh evaluation, with no
shared state beyond the recorded hyperparameters.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
