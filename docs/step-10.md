# Step 10 — Fairness & Subgroup Analysis

> Script: [
>
> `Step_10_FairnessX.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_10_FairnessX.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_10`, `STEP10_*`) · Prerequisites: a
> predictions CSV carrying a `group` column — or discovered runs with prediction CSVs under them.

## What it does

Step 10 computes per-subgroup performance and the disparity between the best- and worst-served group. The
subgroup is whatever the `group` column of the predictions CSV encodes — a demographic attribute, an
acquisition site, a scanner, or any other partition of the test set — so bias verification is a matter of
the CSV you feed in.

The core is `Step10DeterministicGroupMetrics`: it loads the predictions CSV (through the shared loader that
normalizes the label, prediction, and probability column variants), requires the `group` column, and derives
each row's predicted index from its probabilities or prediction field. Groups are auto-discovered as the
sorted unique values of the column (the helper also accepts an explicit group list for programmatic
callers). For each group it reports the accuracy (over rows with a valid true label) and the count, and the
disparity is the range — max minus min — over the groups with a defined accuracy. When no predictions path
is supplied, the step discovers runs under `Step4-MultiTrial/`, finds every CSV with "prediction" in the
filename under
each run, and writes one report per file; when the path is supplied, it writes a single report from that
file. A malformed or group-less CSV makes the metrics function return a clean `None` instead of crashing.

The interpretation layer turns the disparity into an action: at or above 0.10 the judgment is "high
disparity — unreliable for deployment without intervention" with a remediation list (targeted data
collection, label QA, reweighting); 0.05 to 0.10 is "proceed with caution" (calibration, subgroup-specific
augmentation); below 0.05 is "acceptable, continue monitoring". Any group with fewer than 30 samples flags
the whole report as low-confidence — small-group accuracies are noisy — and the ranked table names the
worst-served group first.

## When to run it

After {doc}`Step 2 <step-02>`'s prediction exports (or {doc}`Step 1 <step-01>`'s `--savePredictions` CSVs)
exist — bias verification belongs at the end of every modeling change, and always before a deployment that
touches people.

## How to run it

```bash
# Analyze one explicit predictions CSV (the group column drives the partition).
python Step_10_FairnessX.py --predictions Experiments/Step1-Training/Run1/Predictions.csv --project Experiments

# Discover every Step 4 run's prediction CSVs and report per file.
python Step_10_FairnessX.py --project Experiments

# Through the launcher (RUN_STEP_10=1; STEP10_PREDICTIONS/DPI shape the command).
```

## Inputs

| Input           | Source                                                                                                                               |
|-----------------|--------------------------------------------------------------------------------------------------------------------------------------|
| Predictions CSV | `--predictions` — per-image predictions with a `group` column and true labels (from Step 1's `--savePredictions`, Step 2, or Step 4) |
| Discovered runs | Without `--predictions`: runs under `Step4-MultiTrial/`, filtered to CSVs with "prediction" in the filename                          |

## Outputs

```text
Experiments/Step10/                     # Explicit-CSV mode
 ├── FairnessReport.json                # Groups -> {Accuracy, Count} and the Disparity (max - min)
 ├── Interpretation.txt                 # Group ranking, thresholds, prioritization checklist
 ├── Interpretation.json                # The judgment, recommended actions, confidence indicator
 ├── Interpretation.png                 # Per-group accuracy bars
 └── Recommendations.txt                # The short-form remediation list

Experiments/Step10/<run>/FairnessReport_<stem>.json   # Discovered-run mode: one report per prediction CSV,
                                                      #   with the same interpretation set beside it
```

## Configuration keys

| Flag            | Default                             | Meaning                                                   |
|-----------------|-------------------------------------|-----------------------------------------------------------|
| `--predictions` | discovery under `Step4-MultiTrial/` | Path to a per-image predictions CSV with a `group` column |
| `--project`     | `Experiments`                       | Project directory receiving the `Step10` reports          |
| `--dpi`         | `720`                               | Resolution of the per-group accuracy figure               |

```{note} The CSV contract is the `group` column
Groups are auto-discovered as the sorted unique values of the `group` column — there is no flag to declare them.
A CSV without that column yields a report with no groups (and the interpretation says exactly that), so the
partition you want analyzed has to be materialized as a column before Step 10 runs. Read the numbers from
`FairnessReport.json` (the `Groups` and `Disparity` keys): the interpretation writer looks the same fields up
under lowercase keys, so its `.txt` judgment can read "low disparity" even when the JSON shows a large one.

```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
