# Step 7 — Compression & Latency Benchmarking

> Script: [
>
> `Step_7_Compression.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_7_Compression.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_7`, `STEP7_*`) · Prerequisites: a
> trained checkpoint to compress and benchmark.

## What it does

Step 7 measures the deployment cost curve of a trained model: it exports, quantizes, and prunes the
checkpoint per the requested method and levels, benchmarks inference latency over `--runs` repetitions, and
reports the size and latency deltas — so the deploy decision is a table, not a guess.

Four method families are implemented, each backed by an HMB Helpers routine: TorchScript export
(`ExportYOLO2TorchScript`, writing `<stem>_JIT.pt`), ONNX export (`ExportYOLO2ONNX`, writing
`<stem>_ONNX.onnx`), unstructured magnitude pruning (`ApplyYOLOPruning` at the requested sparsity, writing
`<stem>_Pruned.pth`), and PyTorch dynamic quantization (`ApplyDynamicQuantizationTorch`, writing
`<stem>_Quantized.pt`). Every method-and-level combination gets its own `Artifacts_<method>_<level%>` folder
holding the artifact and a `Compression.json` record — original and compressed size in MB, the averaged
latency, and the artifact path. The export size (imgsz) is read from the model's own config, falling back to
224.

After the sweep the step writes `Interpretation.txt` — the per-method averages, the ranked size-reduction
table, and the deployment guidance (validate accuracy after compression; prefer the original when size does
not shrink but latency worsens) — plus `Interpretation.png` (size before/after per level) and one
`Interpretation_<method>.png` per method combining size bars with the latency line.

## When to run it

After training — the typical input is the best {doc}`Step 4 <step-04>` checkpoint. Run it when the target is
edge or mobile deployment, or whenever inference latency matters, and compare candidates before production.

## How to run it

```bash
# Dynamic quantization at three levels, latency averaged over 20 runs.
python Step_7_Compression.py --model Experiments/Step4-MultiTrial/Trial_001/Training/weights/best.pt \
  --method dynamic --levels 0.25,0.5,0.75 --runs 20

# The full battery: every method at the built-in level ladder.
python Step_7_Compression.py --model Experiments/Step4-MultiTrial/Trial_001/Training/weights/best.pt \
  --method all --levels all

# Pruning only, at two sparsities.
python Step_7_Compression.py --model Experiments/Step4-MultiTrial/Trial_001/Training/weights/best.pt \
  --method pruneUnstructured --levels 0.5,0.75

# Through the launcher (RUN_STEP_7=1; STEP7_* variables shape the command).
```

## Inputs

| Input       | Source                                                                                                      |
|-------------|-------------------------------------------------------------------------------------------------------------|
| Weights     | `--model` checkpoint path, or discovered runs under `Step4-MultiTrial/` (a `Step1` path switches discovery) |
| Export size | The model's own config (`imgsz`), falling back to 224                                                       |
| Sweep shape | `--method`, `--levels`, `--runs`                                                                            |

## Outputs

```text
Experiments/Step7-Compression/<run>/
 ├── Artifacts_<method>_<level%>/   # One folder per method x level (e.g. Artifacts_onnx_25)
 │   ├── <stem>_JIT.pt              # TorchScript export (jit)
 │   ├── <stem>_ONNX.onnx           # ONNX export (onnx)
 │   ├── <stem>_Pruned.pth          # Pruned checkpoint (pruneUnstructured, level = sparsity)
 │   └── Compression.json           # Sizes in MB, averaged latency, artifact path
 ├── <stem>_Quantized.pt            # The dynamic-quantization artifact (quantize/dynamic)
 ├── Interpretation.txt             # Per-method averages, ranked recommendations, cautions
 ├── Interpretation.png             # Size before/after bars across all levels
 └── Interpretation_<method>.png    # Per-method size bars with the latency line
```

## Configuration keys

| Flag        | Default                             | Meaning                                                                                         |
|-------------|-------------------------------------|-------------------------------------------------------------------------------------------------|
| `--model`   | discovery under `Step4-MultiTrial/` | Trained weights to compress and benchmark                                                       |
| `--project` | `Experiments`                       | Project directory receiving the `Step7-Compression` reports                                     |
| `--method`  | `quantize`                          | One of `quantize`, `dynamic`, `jit`, `onnx`, `pruneUnstructured`, or `all` (see the note below) |
| `--levels`  | `0.25,0.5,0.75`                     | Comma-separated levels in [0, 1] (sparsity for pruning), or `all` for 0.0-1.0                   |
| `--runs`    | `20`                                | Inference repetitions averaged into the latency estimate                                        |
| `--dpi`     | `720`                               | Resolution of the saved figures                                                                 |

```{note} The method set and the quantize alias
The validated method set is `jit`, `onnx`, `pruneUnstructured`, and `dynamic` (`all` runs the four). The parser's
default value `quantize` is accepted as an alias of `dynamic` — both drive the same PyTorch dynamic-quantization
code path and produce the `_Quantized.pt` artifact.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
