# Step 14 — Continual Learning

> **TL;DR** — This page is the extended reference for `Step_14` (`Step_14_ContinualLearning.py`): what it does, when to
> run it, the command, all 10 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-14.md`; the full pipeline map lives in the repository README.

## What the step does

A simulation and scaffold, not a trainer: simulation mode (the default when `--model`/`--streamDir` are absent or
`--simulate` is passed) walks a synthetic accuracy random-walk shaped by the strategy — replay damps the negative
drops — and reports the forgetting metric (the drop from the best accuracy seen to the final). Stream mode (`--model`
plus `--streamDir`) records the batch sample counts into a scaffold report without any training.

## When to run it

When new data arrives after deployment and retraining from scratch is too costly — run the simulation to size a replay
buffer, and the scaffold to inventory a real stream before wiring in a training loop.

## How to run it

```bash
python Step_14_ContinualLearning.py --project Experiments --model Experiments/Step1-Training/Run1/weights/best.pt --streamDir ./stream --strategy replay --replaySize 200 --updates 10
```

Or through the launcher: set `RUN_STEP_14=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                                        | Content                                                                                                                                                                           |
|-------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Experiments/Step14/Continual_Sim_<timestamp>/` | ContinualReport.json (the strategy, the per-update curve, the forgetting metric) or ContinualReport_Scaffold.json (stream mode), plus Interpretation.txt — no weights are written |

## Flags

| Flag              | Default        | Meaning                                                                                                                                                                             |
|-------------------|----------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--project`       | 'Experiments'  | Project folder to store continual learning artifacts and reports                                                                                                                    |
| `--model`         | None           | Path to base model weights to continually update. If omitted the step runs in simulation mode                                                                                       |
| `--streamDir`     | None           | Optional path to a folder containing sequential batches (subfolders) representing data stream. If omitted, a simulated stream will be used based on --streamBatches and --batchSize |
| `--strategy`      | 'replay'       | Continual learning strategy to apply: fineTune                                                                                                                                      | replay | ewc |
| `--replaySize`    | 200            | Maximum number of examples to retain in the replay buffer when using --strategy replay                                                                                              |
| `--updates`       | 10             | Maximum number of incremental updates (batches) to process from the stream                                                                                                          |
| `--streamBatches` | 10             | When simulating, number of sequential batches to generate for the synthetic stream                                                                                                  |
| `--batchSize`     | 32             | When simulating, number of samples per synthetic stream batch                                                                                                                       |
| `--simulate`      | off by default | Run a simulation of continual learning instead of actual model updates. Simulation produces forgetting metrics and a representative report                                          |
| `--output`        | None           | Optional output folder override (defaults to <project>/Step14/<run>)                                                                                                                |

## Notes and limits

`--strategy` selects fineTune/replay/ewc (replay applies its stabilization factor to the simulated drops; the others
record their names in the report); `--replaySize` bounds the modeled replay buffer (replay strategy); `--simulate`
forces simulation mode, which is also the fallback when neither `--model` nor `--streamDir` is supplied. The forgetting
metric is computed as the drop from the maximum seen to the final.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_14_ContinualLearning.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_14_ContinualLearning.py).
