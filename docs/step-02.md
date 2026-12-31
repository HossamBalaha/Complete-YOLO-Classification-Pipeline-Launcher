# Step 2 — Evaluation & Metrics Aggregation

> Script: [
>
> `Step_2_Evaluate.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_2_Evaluate.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_2`, `STEP2_*`) · Prerequisites: at
> least one trained run or tuning experiment under the project folder.

## What it does

Step 2 walks every discovered run and evaluates it, then aggregates the per-run metrics into a single CSV
that the ranking, plotting, and statistical steps consume. Discovery is rooted at `<project>/Step1-Training`
and goes through `DiscoverRunDirs(subset=...)`: `--subset tuning` inspects the `Tuning/` tree,
`--subset runs` inspects the run folders at the `Step1-Training` root, and `--subset all` searches both
surfaces. The same discovery machinery backs the later analysis steps, so what Step 2 sees is what they see.

For each run the evaluator loads the Ultralytics `args.yaml` (carrying the run's model, data path, epochs,
imgsz, optimizer, patience, and the hyperparameter mapping keys), picks the weights (`best.pt`, falling back
to `last.pt`, then any `.pt` under `weights/`), and validates the recorded dataset path — when the args
carry no dataset, the folder `Dataset-YOLO` beside the working directory is the fallback. The run is then
scored on the requested split (`--split test` or `val`): top-1 and top-5 accuracy from `model.val`, plus the
weighted metric battery (precision, recall, F1, accuracy, specificity, balanced accuracy, and their weighted
average) computed from the confusion matrix.

The optional switches deepen the pass: `--heavy` computes the per-class metric set and additional figures,
`--ece` adds the Expected Calibration Error when probability vectors are available, and `--exportFailures`
writes the misclassified samples of the split to `Failures_<split>.csv` under the run folder for qualitative
review. Figures (confusion matrix and friends) land in `<run>/<figuresDir>` (`EvaluationFigures` by
default). Failures are collected, not fatal — `--failFast` is the opt-in that stops the walk at the first
error instead of continuing.

After the walk the results frame is written to `<project>/Step2-Evaluation/EvaluationResults.csv` (the name
follows `--outputFileName`), and `EvaluationSummary.json` records the run parameters plus the top-5 runs by
top-1 accuracy — the summary {doc}`Step 13 <step-13>` reads when it needs a base model.

## When to run it

After {doc}`Step 1 <step-01>` (and after any re-training or resumed tuning). Everything downstream — the
{doc}`Step 3 <step-03>` bubble plot, {doc}`Step 4 <step-04>` multi-trial selection, and the
prediction-consumer steps — reads its outputs.

## How to run it

```bash
# Evaluate every tuning experiment on the test split (the defaults).
python Step_2_Evaluate.py --project Experiments --subset tuning --split test --outputFileName EvaluationResults.csv

# Evaluate everything — tuning experiments and single training runs alike.
python Step_2_Evaluate.py --project Experiments --subset all

# The full diagnostic pass: per-class metrics, calibration error, and failure exports.
python Step_2_Evaluate.py --project Experiments --subset all --heavy --ece --exportFailures

# Stop at the first failing run (debugging a broken run).
python Step_2_Evaluate.py --project Experiments --failFast

# Through the launcher (RUN_STEP_2=1; STEP2_EVAL_* variables shape the command).
```

## Inputs

| Input           | Source                                                                                          |
|-----------------|-------------------------------------------------------------------------------------------------|
| Run directories | `<project>/Step1-Training/**` — discovered per `--subset` (Tuning tree, run roots, or both)     |
| Weights         | Each run's `weights/best.pt` (fallback `last.pt`, then any `.pt` under `weights/`)              |
| Run metadata    | Each run's `args.yaml` (model, data, epochs, imgsz, optimizer, patience, hparam keys)           |
| Dataset         | The `data` path recorded in `args.yaml` (fallback: `Dataset-YOLO` beside the working directory) |

## Outputs

```text
Experiments/Step2-Evaluation/
 ├── EvaluationResults.csv   # One row per run: runName, runPath, status, model, Top1Accuracy, Top5Accuracy,
 │                           #   and the weighted metric battery — the input of Steps 3 and 4
 └── EvaluationSummary.json  # The run parameters, failure list, and the top-5 runs by top-1 accuracy

<run>/
 ├── EvaluationFigures/      # Confusion-matrix and evaluation figures (per --figuresDir)
 └── Failures_test.csv       # Misclassified samples of the split (only with --exportFailures)
```

## Configuration keys

| Flag               | Default                 | Meaning                                                                    |
|--------------------|-------------------------|----------------------------------------------------------------------------|
| `--project`        | `Experiments`           | Project directory whose runs are evaluated                                 |
| `--subset`         | `tuning`                | Discovery scope: `tuning` (Tuning tree), `runs` (step-root runs), or `all` |
| `--split`          | `test`                  | Dataset split to evaluate on (`test` or `val`)                             |
| `--outputFileName` | `EvaluationResults.csv` | Filename of the aggregated CSV (written under `Step2-Evaluation/`)         |
| `--figuresDir`     | `EvaluationFigures`     | Per-run folder name for the confusion-matrix and evaluation figures        |
| `--heavy`          | off                     | Per-class metrics, calibration curves, and additional figures              |
| `--exportFailures` | off                     | Export misclassified samples to `Failures_<split>.csv` under each run      |
| `--ece`            | off                     | Compute the Expected Calibration Error from the prediction probabilities   |
| `--failFast`       | off                     | Stop the walk on the first failing run instead of collecting all results   |

```{tip} Evaluate the same subset you trained
`--subset tuning` only sees the `Tuning/` tree, so a single training run (no `--tune`) is invisible to it — the
launcher's default. Use `--subset all` after mixing single runs with sweeps, or `--subset runs` to score only the
step-root runs. A run that evaluates to `status: failed` still gets a row in the CSV, which keeps the failure
visible in the aggregate.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
