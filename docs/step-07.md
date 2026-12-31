# Step 7 — Compression & Latency Benchmarking

> Script: [
>
> `Step_7_Compression.py`]
> (https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_7_Compression.py)
> · Configuration: the launcher variables and CLI flags below · Prerequisites: a trained run's artifacts where the
> step consumes them.

## What it does

Step 7 exports the trained model across deployment formats and measures the cost curve: ONNX and TorchScript exports,
dynamic quantization, magnitude pruning at several sparsities, and per-format latency benchmarking (HMB's
`MeasureLatencyWithUltralytics`, `ApplyYOLOPruning`, `ApplyDynamicQuantizationTorch`).

## When to run it

After training — the typical input is the best multi-trial checkpoint.

## How to run it

```bash
python Step_7_Compression.py --model Experiments/Step4/Trial_009/training/weights/best.pt
```

## Inputs

| Input   | Source                    |
|---------|---------------------------|
| Weights | `--model` checkpoint path |

## Outputs

Exported artifacts, the compression report CSV, and the latency table under `Experiments/Step7-Compression/`.

## Configuration keys

| Key       | Default — meaning |
|-----------|-------------------|
| --levels  | `method-specific` |
| --methods | `all default`     |

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
