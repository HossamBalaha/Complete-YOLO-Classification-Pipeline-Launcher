# Step 13 — Federated Learning and Privacy

> **TL;DR** — This page is the extended reference for `Step_13` (`Step_13.py`): what it does, when to run it, the
> command, all 10 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-13.md`; the full pipeline map lives in the repository README.

## What the step does

Simulates the federated aggregation loop over the client directories: averages the client updates round over round,
optionally fits the base model first, and produces the federated report with the differential-privacy accounting
(per-round epsilon, delta) when `--dp` is set.

## When to run it

When the data cannot leave its silos — the simulation answers what federated averaging achieves versus centralized
training before any real cross-site protocol is built.

## How to run it

```bash
python Step_13_FederatedLearning_and_Privacy.py --project Experiments --clientsDir ./clients --rounds 5 --localEpochs 1 --dp --epsilon 1.0
```

Or through the launcher: set `RUN_STEP_13=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the exact command first.

## Outputs

| Artifact                    | Content                                                                            |
|-----------------------------|------------------------------------------------------------------------------------|
| `Experiments/Step13/<run>/` | FederatedReport.json, the round-by-round metrics, and the interpretation artifacts |

## Flags

| Flag            | Default       | Meaning                                                                                                                                                                          |
|-----------------|---------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--project`     | 'Experiments' | Project folder to store federated training reports and artifacts                                                                                                                 |
| `--clientsDir`  | None          | Path to a directory containing per-client dataset folders. Each client folder should contain class subfolders with labeled images. This argument is required for real evaluation |
| `--rounds`      | 5             | Number of federated aggregation rounds to simulate/report (used only for reporting)                                                                                              |
| `--localEpochs` | 1             | Number of local epochs per client per round (informational)                                                                                                                      |
| `--model`       | None          | Optional path to base model weights used as a seed for federated updates. If omitted the script will try to discover the best model from Step2 outputs                           |
| `--dp`          | required      | Enable differential privacy accounting (assumes per-round epsilon provided)                                                                                                      |
| `--epsilon`     | 1.0           | Per-round epsilon to report when --dp is enabled (simple composition reported)                                                                                                   |
| `--delta`       | 1e-05         | Delta parameter for differential privacy accounting (reported if --dp is set)                                                                                                    |
| `--maxSamples`  | 500           | Maximum number of samples to evaluate per client. Use to bound runtime when clients have many images                                                                             |
| `--output`      | None          | Optional output folder override (defaults to <project>/Step13/<run>)                                                                                                             |

## Notes and limits

`--clientsDir` holds one directory per client; `--rounds`/`--localEpochs` control the simulation shape; `--dp` enables
the epsilon accounting (per-round epsilon composition; `--delta` defaults to 1e-5). The report also records the
evaluation snapshot when the project carries Step 2 outputs.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_13.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_13.py).
