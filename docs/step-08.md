# Step 8 — Active Learning Simulation

> Script: [
>
> `Step_8_ActiveLearning.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_8_ActiveLearning.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_8`, `STEP8_*`) · Prerequisites: an
> unlabeled image pool and, for model-based scoring, a trained checkpoint.

## What it does

Step 8 runs the sample-selection half of a human-in-the-loop labeling workflow: it scores the unlabeled
pool, picks the `--batch` images most worth labeling, and writes the selection out for the labeling team —
explicitly without simulating or generating any labels itself. The loop answers which images earn their
labeling cost.

Each iteration scores the pool by model uncertainty: the checkpoint predicts in `--selectBatchSize` batches,
each image's probability vector is reduced to its entropy (`EntropyFromProbs`), and the list is sorted
descending — the most-uncertain samples carry the highest entropy, so the top of the list goes first. The
candidate pool is `--batch` × `--candidateMultiplier` images wide; with `--diversitySampling` the candidates
are embedded (a pretrained ResNet18's 512-dim features, with a grayscale fallback), clustered by KMeans (k
capped at `--clusterCount`), and one representative per cluster is picked by a deterministic hash score, so
the batch covers the pool instead of piling onto one mode. Without a usable model the hash score alone ranks
the pool, keeping the run reproducible.

The selected paths are written per iteration as `Iteration_<n>_Selected.json` and
`Iteration_<n>_Selected.csv` and removed from the pool. With `--autoIngest` the script then waits — up to
`--ingestTimeout` seconds — for a signal file or a `labels.csv` (`imagePath,label`) in the ingest folder,
records what arrived in `Iteration_<n>_Ingested.json`, and continues; without it, the run simply proceeds to
the next iteration. After the loop the step computes per-iteration analytics — selection rate, cluster
coverage, a benefit score combining the two (moderate rates earn 0.6; coverage ≥ 0.2 adds
`--benefitWeightCluster`) — and writes the interpretation bundle with judgements, ranked iterations, and a
labeling-prioritization policy.

## When to run it

Anytime after a first model exists (discovery reads the Step 1 runs by default), and before labeling budgets
are spent for real — the benefit analysis exists to prevent wasted label spend.

## How to run it

```bash
# The default loop: 3 iterations x 10 samples, entropy-only selection.
python Step_8_ActiveLearning.py --unlabeled ./pool

# Model-scored selection with diversity clustering over a wider candidate pool.
python Step_8_ActiveLearning.py --unlabeled ./pool \
  --model Experiments/Step1-Training/Run1/weights/best.pt \
  --iterations 5 --batch 10 --candidateMultiplier 5 --diversitySampling --clusterCount 10

# Human-in-the-loop ingest: wait for labels.csv between iterations.
python Step_8_ActiveLearning.py --unlabeled ./pool \
  --model Experiments/Step1-Training/Run1/weights/best.pt \
  --autoIngest --ingestLabeledFolder ./IngestedLabels --ingestTimeout 86400

# Through the launcher (RUN_STEP_8=1; STEP8_* variables shape the command).
```

## Inputs

| Input          | Source                                                                                             |
|----------------|----------------------------------------------------------------------------------------------------|
| Unlabeled pool | `--unlabeled` (required) — scanned recursively for image files                                     |
| Scoring model  | `--model` checkpoint, or discovered runs under `Step1-Training/` (hash-score fallback without one) |
| Loop shape     | `--iterations`, `--batch`, `--candidateMultiplier`, `--selectBatchSize`                            |

## Outputs

```text
Experiments/Step8/<run>/
 ├── Iteration_<n>_Selected.json    # The selected image paths, one file per iteration
 ├── Iteration_<n>_Selected.csv     # The same list as CSV for labeling tools
 ├── Iteration_<n>_Ingested.json    # Ingested labels per iteration (auto-ingest mode only)
 ├── Interpretation.txt             # Per-iteration guidance, judgements, and the used configuration
 ├── Interpretation.json            # The machine-readable summary (benefit scores, cluster coverage)
 ├── Interpretation.png             # Labeled-samples-per-iteration bars
 └── Recommendations.txt            # The next-batch recommendations and labeling-priority policy
```

## Configuration keys

The full surface is the 18-flag `Step8Args` parser; the ones that shape most runs:

| Flag                                            | Default                           | Meaning                                                                |
|-------------------------------------------------|-----------------------------------|------------------------------------------------------------------------|
| `--unlabeled`                                   | required                          | Folder of unlabeled candidate images                                   |
| `--model`                                       | discovery under `Step1-Training/` | Checkpoint used for uncertainty scoring                                |
| `--project`                                     | `Experiments`                     | Project folder receiving the `Step8` artifacts                         |
| `--iterations`                                  | `3`                               | Number of selection iterations                                         |
| `--batch`                                       | `10`                              | Samples selected (and labeled) per iteration                           |
| `--selectBatchSize`                             | `8`                               | Inference batch size while scoring the pool                            |
| `--candidateMultiplier`                         | `5`                               | Candidate pool width (`batch` x multiplier) before diversity selection |
| `--diversitySampling`                           | off                               | Embedding-clustered diversity selection                                |
| `--clusterCount`                                | `10`                              | Cluster cap for diversity sampling                                     |
| `--autoIngest`                                  | off                               | Wait for human labels (signal file or `labels.csv`) between iterations |
| `--ingestTimeout`                               | `86400` (24 h)                    | Seconds to wait for the ingest before stopping                         |
| `--benefitThreshold` / `--benefitWeightCluster` | `0.4` / `0.4`                     | Benefit-score knobs driving the judgements                             |
| `--numClasses` / `--dpi`                        | `3` / `720`                       | Fallback class count; figure resolution                                |

See `READMEs/README_Step8.md` for the complete table and the interpretation guidance.

```{note} Selection is entropy-descending
The uncertainty ranking sorts by entropy in descending order — the highest-entropy (least certain) images are
selected first, which is the standard uncertainty-sampling behavior. When scoring fails (no model, or prediction
errors), the fallback is the deterministic SHA-1 hash score, so the same pool always yields the same selection and
the simulation stays reproducible without weights.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
