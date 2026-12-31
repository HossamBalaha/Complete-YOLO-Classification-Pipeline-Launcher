# Step 11 — Drift Detection

> Script: [
>
> `Step_11_DriftDetection.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_11_DriftDetection.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_11`, `STEP11_*`) · Prerequisites: a
> current predictions CSV — plus a baseline one for a real comparison, or none to synthesize it.

## What it does

Step 11 compares a baseline predictions distribution against a current one and flags the classes that moved.
It is the production monitoring companion to a deployed classifier: run it on a schedule against the
training-day snapshot and the live prediction stream.

Three distribution statistics are supported, selected by `--metric`: PSI (the Population Stability Index
over the class-frequency histograms, computed globally, with the per-class absolute frequency shift reported
alongside), JSD (the Jensen-Shannon divergence between the per-class confidence histograms, 20 bins over [0,
1]), and KL (the Kullback-Leibler divergence of those same histograms, current against baseline). When no
metric is requested, all three run; when no threshold is given, the built-in ladder (0.05, 0.1, 0.2, 0.25,
0.3, 0.5) runs — each metric-and-threshold pair produces its own report folder, so the flag surface doubles
as a sensitivity sweep.

Each comparison loads both CSVs through the shared predictions loader (normalizing
label/prediction/probability columns, capping rows at `--maxSamples`). A missing baseline is synthesized by
subsampling half of the current file, which keeps the machinery exercised but measures self-drift — supply a
real baseline for a meaningful verdict. Every class is judged Safe (below the watch line), Watch (between
the lines), or Action (at or above the action line); the watch line defaults to half the action threshold,
unless the threshold equals the metric's shipped default pair (PSI 0.10/0.25, JSD 0.05/0.15, KL 0.02/0.05).
The report names the alerted classes, and the figure colors the per-class bars by verdict with both
threshold lines drawn.

With `--current` supplied, the output lands under `Step11/ProvidedCurrent`; otherwise the step discovers
runs under `Step4-MultiTrial/`, processes every CSV with "prediction" in the filename, and files the
reports under
`Step11-DriftDetection/<run>`.

## When to run it

With two prediction snapshots (baseline vs. current) from the same model pipeline — after deployment, on a
schedule, when the upstream data source changes.

## How to run it

```bash
# Compare a live prediction stream against the training-day baseline with PSI at the default thresholds.
python Step_11_DriftDetection.py --baseline Experiments/Step1-Training/Run1/Predictions.csv \
  --current Experiments/live_predictions.csv --metric psi

# An explicit action threshold (watch becomes half of it).
python Step_11_DriftDetection.py --baseline Experiments/Step1-Training/Run1/Predictions.csv \
  --current Experiments/live_predictions.csv --metric jsd --threshold 0.15

# All metrics at the built-in threshold ladder, over discovered Step 4 prediction CSVs.
python Step_11_DriftDetection.py --project Experiments

# Through the launcher (RUN_STEP_11=1; STEP11_* variables shape the command).
```

## Inputs

| Input                | Source                                                                        |
|----------------------|-------------------------------------------------------------------------------|
| Current predictions  | `--current` CSV, or discovered prediction CSVs under `Step4-MultiTrial/` runs |
| Baseline predictions | `--baseline` CSV (synthesized from the current file when omitted)             |
| Rows cap             | `--maxSamples` — bounds the CSV load for very large files                     |

## Outputs

```text
Experiments/Step11/ProvidedCurrent/                       # With --current
 └── Drift_<stem>_<metric>_<threshold>/                   # One folder per metric x threshold
     ├── DriftReport_<stem>_<metric>_<threshold>.json     # UsedConfig, NumClasses, PerClass metrics and
     │                                                    #   judgements, GlobalMetricMean, AlertedClasses
     ├── PerClassDrift_<stem>_<metric>_<threshold>.csv    # The per-class table for external analysis
     ├── DriftInterpretation_<stem>_<metric>_<threshold>.txt  # Verdict glossary, per-class breakdown, caveats
     └── DriftPlot_<stem>_<metric>_<threshold>.png        # Per-class bars colored by verdict, threshold lines

Experiments/Step11-DriftDetection/<run>/…                 # Discovered-run mode: the same layout per run
```

## Configuration keys

| Flag           | Default                             | Meaning                                                               |
|----------------|-------------------------------------|-----------------------------------------------------------------------|
| `--baseline`   | synthesized                         | Baseline predictions CSV (half-sample of the current file without it) |
| `--current`    | discovery under `Step4-MultiTrial/` | Current predictions CSV to analyze                                    |
| `--project`    | `Experiments`                       | Project folder receiving the drift reports                            |
| `--metric`     | all of `psi`, `jsd`, `kl`           | The drift statistic                                                   |
| `--threshold`  | the built-in ladder 0.05-0.5        | Action threshold (watch = half, unless it equals the metric default)  |
| `--maxSamples` | `1000`                              | Maximum rows loaded from each CSV                                     |
| `--dpi`        | `720`                               | Resolution of the per-class drift figure                              |

```{tip} Always pass a real baseline
The synthesized baseline is a random half of the current file, so a run without `--baseline` compares the stream
against itself — useful for smoke-testing the plumbing, useless for detecting drift. Point `--baseline` at the
predictions CSV exported when the model was trained ({doc}`Step 1 <step-01>`'s `--savePredictions` output) for a
verdict that means something.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
