import numpy as np
import matplotlib.pyplot as plt
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step7Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step7Args()

  projectDir = Path(args.project)
  if (not projectDir.exists()):
    print(f"ERROR: Specified project directory does not exist: {projectDir}")
    return

  # Determine runs to operate on. If a specific model file was provided and exists, use it.
  modelPath = Path(args.model) if args.model else None
  if (modelPath is None or not modelPath.exists()):
    print(f"Warning: Specified model weights file does not exist: {modelPath}")
    print("Attempting to work on all runs under the project directory instead.")
    runs = DiscoverRunDirs(projectDir / "Step1", subset="all")
    print(f"Found {len(runs)} run(s) under project directory.")
  else:
    print(f"Using specified model weights file: {modelPath}")
    runs = [modelPath]

  for run in runs:
    print("\n" + "=" * 60)
    weights = SelectWeights(run)
    if (weights is None):
      print(f"Skipping run (no weights found): {run}")
      continue
    print(f"Processing compression for run: {run}")

    # Store under Step7 and name of the run.
    outputDir = projectDir / "Step7" / run.name
    outputDir.mkdir(parents=True, exist_ok=True)

    levels = [float(x) for x in args.levels.split(",")]
    results = []

    # Try a real quantization flow when torch is available.
    quantizedPath = None
    if (args.method in ("quantize", "dynamic") and weights):
      print("Applying dynamic quantization via PyTorch...")
      try:
        qOut = outputDir / (Path(weights).stem + "_Quantized.pt")
        applied = ApplyDynamicQuantizationTorch(str(weights), str(qOut))
        if (applied):
          quantizedPath = str(qOut)
      except Exception:
        quantizedPath = None
      print(f"  Quantized model path: {quantizedPath}")

    reportEntries = []
    for lvl in levels:
      print(f"Generating compression report for level: {lvl}...")
      if ((lvl < 0.0) or (lvl > 1.0)):
        print(f"  Skipping invalid compression level: {lvl} (must be in [0.0, 1.0])")
        continue
      target = quantizedPath or str(weights)
      latency = MeasureLatencyWithUltralytics(target, runs=args.runs)
      print(f"  Measured latency (ms): {latency}")
      if (latency is None):
        out = SimulateCompressionReport(str(weights), args.method, lvl, outputDir)
        with open(out, "r", encoding="utf-8") as f:
          rep = json.load(f)
      else:
        try:
          origMb = round((Path(weights).stat().st_size / (1024.0 * 1024.0)), 3)
        except Exception:
          origMb = None
        try:
          compMb = round((Path(target).stat().st_size / (1024.0 * 1024.0)), 3) if target else None
        except Exception:
          compMb = None
        rep = {
          "model"           : str(weights),
          "method"          : args.method,
          "level"           : lvl,
          "originalSizeMB"  : origMb,
          "compressedSizeMB": compMb,
          "latencyAvgMS"    : latency,
        }
        out = outputDir / f"Compression_{int(lvl * 100)}.json"
        with open(out, "w", encoding="utf-8") as f:
          json.dump(rep, f, indent=2)
      print(f"Wrote compression report: {out}")
      results.append(str(out))
      reportEntries.append(rep)

    # Write a small interpretation.
    interpTxt = outputDir / "Interpretation.txt"
    lines = [f"Compression report for model: {weights}"]
    # Compute summary stats.
    sizePairs = []
    latencyVals = []
    for r in reportEntries:
      orig = r.get("originalSizeMB") or 0.0
      comp = r.get("compressedSizeMB") or 0.0
      lat = r.get("latencyAvgMS") or r.get("latencyEstimateMS") or 0.0
      sizePairs.append((orig, comp))
      latencyVals.append(float(lat))
      lines.append(
        f"Method {r.get('method')} level {r.get('level')}: "
        f"original (MB)={orig} compressed (MB)={comp} latency (ms)={lat}"
      )
    avgReduction = 0.0
    if sizePairs:
      ratios = []
      for (o, c) in sizePairs:
        try:
          ratio = (o / c) if (c > 0) else float("inf")
        except Exception:
          ratio = float("inf")
        ratios.append((o, c, ratio))
      avgReduction = sum(((o - c) / o) if o > 0 else 0.0 for o, c in sizePairs) / len(sizePairs)
      lines.append("")
      lines.append(f"Average size reduction: {avgReduction * 100:.1f}%")
      if latencyVals:
        lines.append(f"Average measured latency (ms): {sum(latencyVals) / len(latencyVals):.2f}")
    # Recommendations.
    lines.append("")
    lines.append("Recommendations:")
    if avgReduction >= 0.4:
      lines.append(
        "- Large model size reductions achieved. Validate accuracy post-compression "
        "and consider deploying quantized artifact for latency-sensitive targets."
      )
    elif avgReduction >= 0.15:
      lines.append(
        "- Moderate compression achieved. Run full evaluation on held-out test "
        "set to confirm no significant accuracy degradation."
      )
    else:
      lines.append(
        "- Limited compression gain; consider alternative methods "
        "(structured pruning, knowledge distillation) for stronger size/latency wins."
      )
    with open(interpTxt, "w", encoding="utf-8") as f:
      f.write("\n".join(lines))
    print(f"Interpretation written to: {interpTxt}")

    try:
      labels = [str(int(r.get("level") * 100)) for r in reportEntries]
      origs = [r.get("originalSizeMB") or 0 for r in reportEntries]
      comps = [r.get("compressedSizeMB") or 0 for r in reportEntries]
      figPath = outputDir / "Interpretation.png"
      plt.figure(figsize=(8, 4))
      x = range(len(labels))
      plt.bar([i - 0.15 for i in x], origs, width=0.3, label="Original (MB)")
      plt.bar([i + 0.15 for i in x], comps, width=0.3, label="Compressed (MB)")
      plt.xticks(x, labels)
      plt.legend()
      plt.title("Model size before/after compression")
      plt.tight_layout()
      plt.savefig(figPath, dpi=150)
      plt.close()
      print(f"Interpretation figure written to: {figPath}")
    except Exception:
      pass

  print("All done.")


if __name__ == "__main__":
  main()

  # Usage examples for Step_7_Compression.py:
  # python Step_7_Compression.py --project "Test" --method "quantize" --levels "0.1,0.2,0.3" --runs 10
  # python Step_7_Compression.py --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --method "dynamic" --levels "0.1,0.2,0.3" --runs 5
  # python Step_7_Compression.py --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --method "simulate" --levels "0.2,0.4,0.6" --runs 5
