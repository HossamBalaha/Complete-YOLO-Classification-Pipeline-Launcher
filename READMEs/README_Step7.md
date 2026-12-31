# Step 7 — Model Compression and Latency Benchmarking

> **TL;DR** — This page is the extended reference for `Step_7` (`Step_7_Compression.py`): what it does, when to run it,
> the command, all 6 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-07.md`; the full pipeline map lives in the repository README.

## What the step does

Exports, quantizes, and prunes the trained model per the requested method and levels, then benchmarks inference latency
over `--runs` repetitions and reports the size/latency deltas so the deployment decision is a table, not a guess.

## When to run it

When the target is edge or mobile deployment, or when inference latency matters. Compare candidates before production.

## How to run it

```bash
python Step_7_Compression.py --model Experiments/Step1-Training/Run1/weights/best.pt --project Experiments --method quantize --levels 0.25,0.5,0.75 --runs 20
```

Or through the launcher: set `RUN_STEP_7=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                         | Content                                                                             |
|----------------------------------|-------------------------------------------------------------------------------------|
| `Experiments/Step7-Compression/` | The per-method compressed artifacts, the latency measurements, and the delta report |

## Flags

| Flag        | Default         | Meaning                                                                                                                                                                                                                                                       |
|-------------|-----------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--model`   | None            | Path to trained model weights to compress/benchmark                                                                                                                                                                                                           |
| `--project` | 'Experiments'   | Project directory to store compression/latency results                                                                                                                                                                                                        |
| `--method`  | 'quantize'      | Compression/optimization method to run: quantize, dynamic, jit, onnx, pruneUnstructured, or all. 'quantize' is an accepted alias of dynamic (both run post-training dynamic quantization); 'pruneUnstructured' runs pruning; 'all' runs all supported methods |
| `--levels`  | '0.25,0.5,0.75' | Comma-separated compression levels. Interpretation depends on method (e.g., sparsity for pruning). Use 'all' to try all built-in levels for the selected method                                                                                               |
| `--runs`    | 20              | Number of inference runs to average latency measurements (higher -> more stable latency estimates)                                                                                                                                                            |
| `--dpi`     | 720             | DPI for saved figures (if any)                                                                                                                                                                                                                                |

## Notes and limits

`--method` selects the compression family (quantize/dynamic by default; jit, onnx, and pruneUnstructured are the other
families, and the validated set is jit, onnx, pruneUnstructured, dynamic — with quantize behaving as dynamic);
`--levels` is the comma-separated ladder per method; `--runs` averages the latency measurement. The step reads the model
from `--model` and writes under the project's Step7-Compression directory.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_7_Compression.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_7_Compression.py).
