# Step 13 — Federated Learning and Privacy

> **TL;DR** — This page is the extended reference for `Step_13` (`Step_13_FederatedLearning_and_Privacy.py`): what it
> does, when to run it, the command, all 10 flags with their defaults, and the artifacts it writes. The one-screen version
> lives in `docs/step-13.md`; the full pipeline map lives in the repository README.

## What the step does

Evaluates the base model per client folder and reports a federated-style summary: the per-client top-1 accuracy rolls up
into a sample-weighted global accuracy, and `--dp` adds the differential-privacy accounting (per-round epsilon, delta,
and the composed epsilon). No federated averaging training runs — the per-round global line repeats the weighted initial
accuracy, and the epsilon composition is additive.

## When to run it

When the data cannot leave its silos — the scaffold answers what a shared model currently achieves per silo, and what
privacy budget a federated schedule would spend, before any real cross-site protocol is built.

## How to run it

```bash
python Step_13_FederatedLearning_and_Privacy.py --project Experiments --clientsDir ./clients --rounds 5 --localEpochs 1 --dp --epsilon 1.0
```

Or through the launcher: set `RUN_STEP_13=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                                         | Content                                                                                                                      |
|--------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------|
| `Experiments/Step13/Federated_Eval_<timestamp>/` | FederatedReport.json (the per-client table, the per-round global line, the privacy block with `--dp`) and Interpretation.txt |

## Flags

| Flag            | Default        | Meaning                                                                                                                                                                          |
|-----------------|----------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--project`     | 'Experiments'  | Project folder to store federated training reports and artifacts                                                                                                                 |
| `--clientsDir`  | None           | Path to a directory containing per-client dataset folders. Each client folder should contain class subfolders with labeled images. This argument is required for real evaluation |
| `--rounds`      | 5              | Number of federated aggregation rounds to simulate/report (used only for reporting)                                                                                              |
| `--localEpochs` | 1              | Number of local epochs per client per round (informational)                                                                                                                      |
| `--model`       | None           | Optional path to base model weights used as a seed for federated updates. If omitted the script will try to discover the best model from Step2 outputs                           |
| `--dp`          | off by default | Enable differential privacy accounting (assumes per-round epsilon provided)                                                                                                      |
| `--epsilon`     | 1.0            | Per-round epsilon to report when --dp is enabled (simple composition reported)                                                                                                   |
| `--delta`       | 1e-05          | Delta parameter for differential privacy accounting (reported if --dp is set)                                                                                                    |
| `--maxSamples`  | 500            | Maximum number of samples to evaluate per client. Use to bound runtime when clients have many images                                                                             |
| `--output`      | None           | Optional output folder override (defaults to <project>/Step13/<run>)                                                                                                             |

## Notes and limits

`--clientsDir` holds one directory per client; `--rounds`/`--localEpochs` are recorded as the simulation shape (no local
training runs); `--dp` enables the epsilon accounting (per-round epsilon under simple additive composition; `--delta`
defaults to 1e-5). The base model resolves from `--model`, then Step2-Evaluation/EvaluationSummary.json (its topByTop1),
then the EvaluationResults.csv beside it, then the first run under Step1-Training.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_13_FederatedLearning_and_Privacy.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_13_FederatedLearning_and_Privacy.py).
