# Future Directions — Complete YOLO Classification Pipeline Launcher

> **TL;DR** — This page maps the candidate enhancements for each of the 15 shipped steps: what the enhancement adds, the
> implementation approach, and which other steps it connects to. Every row extends a step that exists in this repository
> today; nothing here is implemented yet, and each row names its prerequisite step. The current pipeline state is
> documented in the per-step READMEs beside this file and in `docs/` on ReadTheDocs.

The pipeline today covers the full lifecycle — dataset configuration, training and tuning, evaluation, statistical
validation, explainability, robustness, compression, active learning, domain adaptation, fairness, drift monitoring,
calibration, federated simulation, and continual learning. The table below proposes the next layer on top of that
foundation, organized by step. Each enhancement is domain-agnostic: it works for agricultural, industrial, and medical
datasets alike because no step hardcodes a domain assumption.

## Step 0 — Dataset configuration

| Enhancement                        | What it adds                                                                                                                                  | Approach                                                                                                     | Connects to                                                                            |
|------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------|
| Structured metadata extraction     | Auto-ingest domain-agnostic metadata (EXIF for camera datasets, DICOM headers for medical archives) into DatasetConfig.json                   | A parser-plugin registry beside the handler: one parser per metadata family, selected by file signature      | Step 1 (informs augmentation), Step 10 (enables bias detection by acquisition device)  |
| Bias-aware dataset profiling       | Detect any subgroup imbalance the dataset carries — sensor model, capture time, source site — not just class imbalance                        | A subgroup analyzer over the generated config: `analyzeSubgroups(df, cols=["sensor", "time", "location"])`   | Step 8 (prioritizes underrepresented subgroups), Step 10 (pre-defines fairness groups) |
| Dataset cards                      | Generate a machine- and human-readable dataset card per dataset: intended use, known limitations, collection methodology, subgroup statistics | A template renderer that consumes DatasetConfig.json and the class-distribution figure Step 0 already writes | All steps (the card hash embeds in run metadata)                                       |
| Content-addressed dataset identity | Link the config to the raw data via a directory hash so training on modified data is detected, not silent                                     | `datasetHash = hashDirectory(rawPath)` stored as a data-hash key in the config                               | Step 1 (refuses modified data), Step 4 (reproduces trials exactly)                     |

## Step 1 — Training and tuning

| Enhancement                    | What it adds                                                                                                                                     | Approach                                                                                                                | Connects to                                                                                              |
|--------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| Adaptive class balancing       | Rebalance any skewed distribution during training, not only the pre-training duplication or augmentation the `--balanceDataset` flag ships today | Online balancing: track per-class loss variance, oversample high-variance classes, apply focal loss for rare categories | Step 2 (improves minority-class recall), Step 10 (reduces disparity at the source)                       |
| Hardware-aware model selection | Select the catalog model against the deployment target's latency and memory budget, not accuracy alone                                           | A constraint filter over the ModelsToTest.json sweep: latency ceiling, memory ceiling, accuracy floor                   | Step 7 (skips redundant compression), Step 9 (pre-optimizes for the target domain)                       |
| Constraint-aware tuning        | Enforce domain constraints during the sweep — a minimum recall for the critical class, a maximum false-alarm rate                                | A constraint checker in the tuning loop that marks failed candidates and records the reason                             | Step 2 (guarantees the constraint by design), Step 10 (the fairness floor becomes a training constraint) |
| Deterministic-run attestation  | Bind each run's args.yaml to the dataset hash and the model catalog state so a run can be re-derived exactly                                     | Record the hash triple (dataset, models file, hparams file) beside args.yaml at run creation                            | Step 4 (reproduces trials), the release workflow (the archive carries the attestation)                   |

## Step 2 — Evaluation

| Enhancement                    | What it adds                                                                                       | Approach                                                                                              | Connects to                                                                                                 |
|--------------------------------|----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------|
| Per-class confidence intervals | Add bootstrap intervals per class to the aggregate CSV so minority classes carry uncertainty bands | Bootstrap resampling over the per-image predictions Step 1's `--savePredictions` flag already exports | Step 4 (the multi-trial statistics extend per-class), Step 10 (disparity claims carry intervals)            |
| Cross-run significance tests   | Pairwise model comparisons with multiple-comparison correction, reported beside the ranking        | Paired bootstrap tests over the runs the CSV already aggregates                                       | Step 3 (the bubble plot can gray out non-significant deltas), Step 8 (the benefit curve gains significance) |

## Step 3 — Visualization

| Enhancement               | What it adds                                                                                            | Approach                                                          | Connects to                                              |
|---------------------------|---------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------|----------------------------------------------------------|
| Pareto front overlay      | Render the accuracy/size Pareto front on the bubble plot so the dominated models are visually separated | Compute the front from the CSV columns the plot already reads     | Step 7 (compression candidates land on the same front)   |
| Interactive figure export | An HTML variant of the bubble plot with hover detail per model                                          | An alternate renderer writing an interactive chart beside the PNG | The project site (the figure embeds on the landing page) |

## Steps 4–6 — Validation, explainability, robustness

| Enhancement                          | What it adds                                                                                                            | Approach                                                                       | Connects to                                                                                            |
|--------------------------------------|-------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|
| Trial-level seed attribution         | Attribute variance to the seed, split, and initialization components separately in the multi-trial statistics           | A variance decomposition over the trial records Step 4 already writes          | Step 12 (calibration stability), Step 13 (federated round variance)                                    |
| Saliency stability metric            | Measure how much the saliency maps move between trials — a model whose explanations are unstable is a model to distrust | Re-run the Step 5 battery per trial weights and compare maps                   | Step 5 (the trust report gains a stability column), Step 11 (saliency drift joins the metric set)      |
| Perturbation severity auto-selection | Choose the perturbation ladder from the deployment environment's measured conditions instead of the fixed default       | A calibration pass that maps environment measurements to the `--levels` ladder | Step 6 (the report reflects the real operating envelope), Step 9 (adaptation targets the measured gap) |

## Steps 7–9 — Compression, active learning, adaptation

| Enhancement                | What it adds                                                                                                 | Approach                                                                                           | Connects to                                                                                                          |
|----------------------------|--------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------|
| Per-target export matrix   | Export the compressed artifacts against the deployment matrix (mobile, embedded, server) in one run          | Extend the method/levels ladder the `--method` flag already drives with per-target export profiles | Step 7 (one run covers every target), the release workflow (the archive carries all flavors)                         |
| Budgeted labeling curves   | Project the benefit curve to the labeling budget's end so the stopping decision is a projection, not a guess | Fit the iteration records Step 8 already writes and extrapolate                                    | Step 8 (the recommendation names the marginal value of the next batch), Step 10 (under-labeled groups surface early) |
| Adaptation gap forecasting | Predict the target-domain gap before any fine-tuning, from the feature distributions alone                   | A distribution-distance precheck over source and target features                                   | Step 9 (the report gains a forecast row), Step 11 (the drift baseline starts pre-adaptation)                         |

## Steps 10–12 — Fairness, drift, calibration

| Enhancement                    | What it adds                                                                                                   | Approach                                                            | Connects to                                                                                                              |
|--------------------------------|----------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|
| Intersectional subgroup scan   | Sweep all subgroup combinations, not only the single-column grouping, with multiple-comparison control         | Compose the subgroup column product and correct the scan            | Step 10 (masked intersectional disparity is a known failure mode), Step 8 (the under-labeled set is found automatically) |
| Drift alerting contract        | A machine-readable alert schema (class, metric, magnitude, baseline age) the monitoring stack can subscribe to | Emit the alert block beside the drift report Step 11 already writes | Step 12 (calibration refresh rides the alert), Step 14 (the stream schedule rides the alert)                             |
| Calibration stability tracking | Track calibration drift itself — a model whose ECE trends upward needs recalibration before its accuracy drops | Append the ECE time series to the calibration report's history      | Step 11 (ECE joins the drift metrics), Step 12 (the refresh interval is chosen from the trend)                           |

## Steps 13–14 — Federated, continual

| Enhancement                     | What it adds                                                                                                | Approach                                                                          | Connects to                                                                                             |
|---------------------------------|-------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------|
| Client-heterogeneity accounting | Report the per-client contribution and the aggregation sensitivity in the federated report                  | Extend the per-round records the simulation already writes with per-client deltas | Step 13 (the report names the dominant client), Step 10 (client-level disparity becomes visible)        |
| Forgetting-cause attribution    | Attribute continual-learning forgetting to the classes, the strategy, and the replay composition separately | Decompose the forgetting metric Step 14 already computes along the stream         | Step 14 (the strategy choice is evidence-based), Step 8 (the replay pool targets the forgetting causes) |

## Priority order

| Order | Enhancement                              | Reason                                                                                  |
|-------|------------------------------------------|-----------------------------------------------------------------------------------------|
| 1     | Per-class confidence intervals (Step 2)  | Every downstream statistical claim inherits the rigor; smallest implementation surface  |
| 2     | Intersectional subgroup scan (Step 10)   | The single-column scan misses the disparities that matter most; bounded scope           |
| 3     | Budgeted labeling curves (Step 8)        | The labeling budget is the binding constraint in practice; the records already exist    |
| 4     | Hardware-aware model selection (Step 1)  | The deployment target is known before tuning starts; the sweep results carry the answer |
| 5     | Calibration stability tracking (Step 12) | Production monitoring already reads the drift report; ECE belongs in it                 |

None of the rows above is implemented in this repository today. Each names the step it extends, the artifact it reads,
and the artifact it would write, so the effort of any row can be scoped from this page alone.
