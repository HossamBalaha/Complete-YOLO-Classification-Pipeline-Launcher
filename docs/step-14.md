# Step 14 — Continual Learning

> Script: [
>
> `Step_14_ContinualLearning.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_14_ContinualLearning.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_14`, `STEP14_*`) · Prerequisites: for
> the scaffold mode, a stream directory of sequential batch folders; otherwise nothing beyond the project
> folder.

## What it does

Step 14 measures the cost of incremental growth — the forgetting problem continual learning exists to tame —
through two modes.

In simulation mode (the default: `--simulate`, or no `--model` and no `--streamDir`) it generates a
synthetic stream and walks a bounded number of updates (`min(--updates, --streamBatches)`), drawing each
update's accuracy change from a random walk. The `--strategy` shapes the walk: with `replay`, negative drops
are damped by a stabilization factor proportional to the square root of `--replaySize` — the model of a
replay buffer's protection against forgetting — while `fineTune` and `ewc` record their names in the report
without altering the walk. The forgetting metric is the drop from the best accuracy seen to the final one,
reported beside the initial and final values and the full per-update history.

In scaffold mode (a real `--streamDir` of sequential batch subfolders, with a model) the script validates
the stream layout, counts the images per batch for the first `--updates` batches, and writes a scaffolded
report — `ContinualReport_Scaffold.json` — recording the strategy, the replay size, and the per-batch
inventory. No training runs in this mode either: the scaffold is the integration point where a real
continual-learning loop plugs in, and the report says exactly that.

Both modes land under `Step14/Continual_Sim_<UTC timestamp>/` (or `--output`) with the JSON report and a
human-readable `Interpretation.txt` whose recommendations scale with the measured forgetting (grow the
replay buffer, switch to regularization-based methods such as EWC, hold out a set for long-term retention).

## When to run it

When new data arrives after deployment and retraining from scratch is too costly — run the simulation to
size a replay buffer before committing, and the scaffold to inventory a real stream before wiring in the
training loop.

## How to run it

```bash
# The default simulation: replay strategy, a 200-example buffer, 10 updates.
python Step_14_ContinualLearning.py --project Experiments --simulate --strategy replay --replaySize 200 --updates 10

# Compare strategies by re-running the simulation with each.
python Step_14_ContinualLearning.py --project Experiments --simulate --strategy ewc --updates 10

# Inventory a real stream of batch folders (scaffold mode).
python Step_14_ContinualLearning.py --project Experiments \
  --model Experiments/Step1-Training/Run1/weights/best.pt --streamDir ./stream_batches --strategy replay --updates 10

# Through the launcher (RUN_STEP_14=1; STEP14_* variables shape the command).
```

## Inputs

| Input                  | Source                                             |
|------------------------|----------------------------------------------------|
| Stream (scaffold mode) | `--streamDir` — one subfolder per sequential batch |
| Strategy shape         | `--strategy`, `--replaySize`, `--updates`          |
| Synthetic stream shape | `--streamBatches`, `--batchSize` (simulation mode) |

## Outputs

```text
Experiments/Step14/Continual_Sim_<YYYYmmddTHHMMSSZ>/
 ├── ContinualReport.json           # Simulation mode: Strategy, UpdatesProcessed, PerUpdateMetrics
 │                                  #   (SimulatedAcc, Change), InitialAcc, FinalAcc, Forgetting
 ├── ContinualReport_Scaffold.json  # Scaffold mode: the strategy, replay size, and per-batch sample counts
 └── Interpretation.txt             # The trajectory summary, forgetting reading, and recommendations
```

## Configuration keys

| Flag              | Default                  | Meaning                                                            |
|-------------------|--------------------------|--------------------------------------------------------------------|
| `--project`       | `Experiments`            | Project folder receiving the `Step14` reports                      |
| `--model`         | simulation mode          | Base model weights to continually update (scaffold mode)           |
| `--streamDir`     | synthetic stream         | Folder of sequential batch subfolders representing the data stream |
| `--strategy`      | `replay`                 | `fineTune`, `replay`, or `ewc`                                     |
| `--replaySize`    | `200`                    | Replay-buffer cap (replay strategy)                                |
| `--updates`       | `10`                     | Maximum incremental updates processed from the stream              |
| `--streamBatches` | `10`                     | Number of synthetic batches (simulation mode)                      |
| `--batchSize`     | `32`                     | Samples per synthetic batch (simulation mode)                      |
| `--simulate`      | auto                     | Force simulation mode (also the fallback without model and stream) |
| `--output`        | `<project>/Step14/<run>` | Output folder override                                             |

```{note} Forgetting is defined as best-seen minus final
The metric is `max(history) - history[-1]`: how much accuracy was lost from the peak after later updates. A small
final dip after a high peak reads as forgetting; a monotonically rising history reads as zero — check the
per-update table before interpreting the number, and treat the simulated values as strategy sizing, not as
measured retention.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
