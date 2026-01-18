import numpy as np
import matplotlib.pyplot as plt
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step7Args
from HMB.Initializations import SeedEverything
from HMB.PyTorchHelper import ApplyDynamicQuantizationTorch
from HMB.YOLOHelper import *

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step7Args()

  allLevels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
  allMethods = ["jit", "onnx", "pruneUnstructured", "dynamic"]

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
  elif (modelPath.is_file()):
    print(f"Using specified model weights file: {modelPath}")
    runs = [modelPath]
  else:
    print(f"Using specified run directory: {modelPath}")
    runs = [modelPath]

  for run in runs:
    print("\n" + "=" * 60)
    if (run.is_file()):
      print(f"Processing specified model file: {run}", flush=True)
      weights = run
    else:
      print(f"Processing run directory: {run}", flush=True)
      weights = SelectWeights(run)
    if (weights is None):
      print(f"Skipping run (no weights found): {run}")
      continue
    print(f"Processing compression for run: {run}")

    # Store under Step7 and name of the run.
    if (modelPath is None):
      storeDir = projectDir / "Step7" / run.name
    elif (modelPath.is_file()):
      # Experiment_BS32/Step1/Tuning/yolov8s-cls_VeryLowLR/weights/best.pt
      # We want: yolov8s-cls_VeryLowLR
      # Another example:
      # Experiment_BS32/Step4/Trial_009/training/weights/best.pt
      # We want: Trial_009
      temp = run
      while ("weights" in temp.name or "training" in temp.name or temp.name.endswith(".pt")):
        temp = temp.parent
      storeDir = projectDir / "Step7" / temp.name
    else:
      storeDir = projectDir / "Step7" / run.name
    storeDir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory for this run: {storeDir}", flush=True)

    # Use args.levels (fix bug where "levels" was referenced before assignment)
    if ("all" in args.levels.lower().strip() or len(args.levels.strip()) == 0):
      levels = allLevels
    else:
      try:
        levels = [float(x) for x in args.levels.split(",")]
      except Exception as e:
        print(f"ERROR: Unable to parse levels from input '{args.levels}': {e}")
        print("Will use default levels instead.")
        levels = allLevels
    results = []
    reportEntries = []

    for lvl in levels:
      print(f"Generating compression report for level: {lvl}...")
      if ((lvl < 0.0) or (lvl > 1.0)):
        print(f"  Skipping invalid compression level: {lvl} (must be in [0.0, 1.0])")
        continue

      if ("all" in args.method.lower().strip()):
        selectedMethods = allMethods
      else:
        selectedMethods = [args.method]

      for selectedMethod in selectedMethods:
        print(f"  Applying compression method: {selectedMethod}...")
        artDir = storeDir / f"Artifacts_{selectedMethod}_{int(lvl * 100)}"
        artDir.mkdir(parents=True, exist_ok=True)

        try:
          # Use selectedMethod in branching (fix bug where args.method was used).
          if (selectedMethod == "jit"):
            print("  Exporting to TorchScript (jit)...")
            outPath = artDir / (Path(weights).stem + "_JIT.pt")
            exported = ExportYOLO2TorchScript(str(weights), str(outPath), imgsz=224, device="cpu")
            target = exported or str(weights)
          elif (selectedMethod == "onnx"):
            print("  Exporting to ONNX format...")
            outPath = artDir / (Path(weights).stem + "_ONNX.onnx")
            exported = ExportYOLO2ONNX(str(weights), str(outPath), imgsz=224)
            target = exported or str(weights)
          elif (selectedMethod == "pruneUnstructured"):
            print("  Applying unstructured pruning...")
            prunedOut = artDir / (Path(weights).stem + "_Pruned.pth")
            applied = ApplyYOLOPruning(str(weights), str(prunedOut), sparsity=float(lvl))
            target = prunedOut if (applied) else str(weights)
          elif (selectedMethod in ("quantize", "dynamic") and weights):
            quantizedPath = None
            print("Applying dynamic quantization via PyTorch...")
            try:
              qOut = storeDir / (Path(weights).stem + "_Quantized.pt")
              applied = ApplyDynamicQuantizationTorch(str(weights), str(qOut))
              if (applied):
                quantizedPath = str(qOut)
            except Exception:
              quantizedPath = None
            print(f"  Quantized model path: {quantizedPath}")
            target = quantizedPath if (quantizedPath) else str(weights)
          else:
            raise ValueError(f"Unsupported compression method: {selectedMethod}")

          latency = MeasureLatencyWithUltralytics(target, runs=args.runs)
          try:
            origMb = round((Path(weights).stat().st_size / (1024.0 * 1024.0)), 3)
          except Exception:
            origMb = None
          try:
            compMb = round((Path(target).stat().st_size / (1024.0 * 1024.0)), 3) if (target) else None
          except Exception:
            compMb = None
          rep = {
            "model"           : str(weights),
            "method"          : selectedMethod,
            "level"           : lvl,
            "originalSizeMB"  : origMb,
            "compressedSizeMB": compMb,
            "latencyAvgMS"    : latency,
            "artifact"        : str(target) if (target) else None,
          }
          out = artDir / f"Compression.json"
          # with open(out, "w", encoding="utf-8") as f:
          #   json.dump(rep, f, indent=2)
          DumpJsonFile(str(out), rep)
          print(f"Wrote compression report: {out}")
          reportEntries.append(rep)
          results.append(str(out))
        except Exception as e:
          print(f"  Warning: method {selectedMethod} failed for level {lvl}: {e}")

    # Write a small interpretation.
    interpTxt = storeDir / "Interpretation.txt"
    lines = [f"Compression report for model: {weights}"]
    # Compute summary stats.
    sizePairs = []
    latencyVals = []
    # Build per-method accumulators for clearer summaries.
    perMethod = {}
    for r in reportEntries:
      orig = r.get("originalSizeMB") or 0.0
      comp = r.get("compressedSizeMB") or 0.0
      lat = r.get("latencyAvgMS") or r.get("latencyEstimateMS") or 0.0
      sizePairs.append((orig, comp))
      latencyVals.append(float(lat))
      method = r.get("method") or "unknown"
      perMethod.setdefault(method, []).append({
        "orig" : orig,
        "comp" : comp,
        "lat"  : float(lat),
        "level": r.get("level")
      })

    lines.append("")
    lines.append("Summary by method:")
    if (perMethod):
      bestMethod = None
      bestReduction = -float("inf")
      for method, entries in perMethod.items():
        reductions = []
        origSizes = []
        compSizes = []
        latencies = []
        for e in entries:
          o = e["orig"]
          c = e["comp"]
          origSizes.append(o)
          compSizes.append(c)
          latencies.append(e["lat"])
          if (o > 0):
            reductions.append((o - c) / o)
        avgRed = (sum(reductions) / len(reductions)) if (reductions) else 0.0
        avgOrig = (sum(origSizes) / len(origSizes)) if (origSizes) else 0.0
        avgComp = (sum(compSizes) / len(compSizes)) if (compSizes) else 0.0
        avgLat = (sum(latencies) / len(latencies)) if (latencies) else 0.0
        lines.append(
          f"- {method}: avg reduction={avgRed * 100:.1f}% | "
          f"avg size {avgOrig:.3f}MB -> {avgComp:.3f}MB | "
          f"avg latency {avgLat:.2f}ms | samples={len(entries)}"
        )
        if (avgRed > bestReduction):
          bestReduction = avgRed
          bestMethod = method

      lines.append("")
      lines.append(
        f"Overall average size reduction across all methods: "
        f"{(sum(((o - c) / o) for o, c in sizePairs if o > 0) / len(sizePairs) * 100) if sizePairs else 0.0:.1f}%"
      )
      if (latencyVals):
        lines.append(f"Overall average measured latency (ms): {sum(latencyVals) / len(latencyVals):.2f}")

      # Recommendation logic uses both reduction and latency change trade-off.
      lines.append("")
      lines.append("Top recommendation:")
      if (bestMethod is not None):
        lines.append(
          f"- Method with largest average size reduction: "
          f"{bestMethod} ({bestReduction * 100:.1f}% on average)."
        )
        lines.append(
          "  Action: validate accuracy on a held-out test set, and if accuracy degradation is acceptable, "
          "consider deploying the artifact created by this method."
        )
      else:
        lines.append(
          "- No clear best method identified. "
          "Consider running more levels or different methods (structured pruning, distillation)."
        )

      # Add artifacts and actionable next steps.
      lines.append("")
      lines.append("Artifacts and next steps:")
      for r in reportEntries:
        lines.append(
          f"- Method {r.get('method')} level {r.get('level')}: "
          f"artifact={r.get('artifact')} size={r.get('compressedSizeMB')}MB latency={r.get('latencyAvgMS')}ms"
        )

      lines.append("")
      lines.append("Notes and cautions:")
      lines.append("- Measured latency is a runtime estimate; test in your target environment to confirm.")
      lines.append("- Always re-evaluate model accuracy after compression (especially for pruning and quantization).")
      lines.append(
        "- If compressed size is similar to original but latency worsens, "
        "prefer the original model or try alternative compression techniques."
      )
    else:
      lines.append(
        "No compression reports were generated. "
        "Check that methods executed correctly and that weights/artifacts exist."
      )

    # Add an explanatory section describing the compression step and benefits.
    lines.append("")
    lines.append("Interpretation Help:")
    lines.append(
      "- What this step does: Applies model compression techniques (JIT, ONNX export, pruning, quantization) "
      "and measures their effect on model size and latency."
    )
    lines.append(
      "- Why it matters: Compression can reduce model size and inference latency for deployment "
      "on resource-constrained devices, at the potential cost of accuracy. This step helps quantify that trade-off."
    )
    lines.append(
      "- Practical next steps: Validate the top candidate artifact on a held-out dataset for accuracy. "
      "If accuracy is acceptable, test the artifact in the target runtime environment and monitor "
      "latency, memory, and resource usage."
    )
    lines.append(
      "- How to use results: Use the per-method summary and artifact list to choose a deployment candidate "
      "and to design follow-up experiments (e.g., structured pruning or distillation)."
    )

    # --- Add quick comparison table and prioritization advice ---
    try:
      lines.append("")
      lines.append("Quick comparison and prioritization:")
      if (perMethod):
        # Rank methods by avg reduction and include latency trade-off.
        methodRanks = []
        for method, entries in perMethod.items():
          avgOrig = sum(e["orig"] for e in entries) / len(entries) if (entries) else 0
          avgComp = sum(e["comp"] for e in entries) / len(entries) if (entries) else 0
          avgLat = sum(e["lat"] for e in entries) / len(entries) if (entries) else 0
          reduction = ((avgOrig - avgComp) / avgOrig) if (avgOrig > 0) else 0.0
          methodRanks.append((method, reduction, avgOrig, avgComp, avgLat, len(entries)))
        methodRanks.sort(key=lambda x: x[1], reverse=True)
        lines.append("- Ranked methods (by size reduction, then latency):")
        for (m, red, ao, ac, al, cnt) in methodRanks:
          lines.append(
            f"  - {m}: reduction={red * 100:.1f}%, size {ao:.2f}->{ac:.2f}MB, "
            f"avgLat={al:.1f}ms, samples={cnt}"
          )
        lines.append("")
        lines.append("- How to prioritize:")
        lines.append(
          "  1) Consider methods that give meaningful size reduction (>20%) while not increasing latency significantly. "
          " 2) If latency increases, test in the target runtime; network/IO may dominate on some platforms. "
          "3) For edge devices prioritize size reduction and memory usage over small latency gains."
        )
      else:
        lines.append("- No method summaries to rank.")
    except Exception:
      pass

    # Write the interpretation file to disk.
    with open(interpTxt, "w", encoding="utf-8") as f:
      f.write("\n".join(lines))
    print(f"Interpretation written to: {interpTxt}")

    try:
      labels = [str(int(r.get("level") * 100)) for r in reportEntries]
      origs = [r.get("originalSizeMB") or 0 for r in reportEntries]
      comps = [r.get("compressedSizeMB") or 0 for r in reportEntries]
      figPath = storeDir / "Interpretation.png"
      plt.figure(figsize=(8, 4))
      x = range(len(labels))
      plt.bar([i - 0.15 for i in x], origs, width=0.3, label="Original (MB)")
      plt.bar([i + 0.15 for i in x], comps, width=0.3, label="Compressed (MB)")
      plt.xticks(x, labels)
      plt.legend()
      plt.title("Model size before/after compression")
      plt.tight_layout()
      plt.savefig(figPath, dpi=args.dpi)
      plt.close()
      print(f"Interpretation figure written to: {figPath}")
    except Exception:
      pass

    # Plot a bar plot for each method showing size reduction and latency.
    try:
      for method, entries in perMethod.items():
        labels = [str(int(e["level"] * 100)) for e in entries]
        origs = [e["orig"] for e in entries]
        comps = [e["comp"] for e in entries]
        lats = [e["lat"] for e in entries]
        figPath = storeDir / f"Interpretation_{method}.png"
        plt.figure(figsize=(10, 5))
        x = range(len(labels))
        plt.bar([i - 0.2 for i in x], origs, width=0.3, label="Original (MB)")
        plt.bar([i + 0.2 for i in x], comps, width=0.3, label="Compressed (MB)")
        plt.plot(x, lats, color="red", marker="o", label="Latency (ms)")
        plt.xticks(x, labels)
        plt.legend()
        plt.title(f"Compression results for method: {method}")
        plt.tight_layout()
        plt.savefig(figPath, dpi=args.dpi)
        plt.close()
        print(f"Interpretation figure for method '{method}' written to: {figPath}")
    except Exception:
      pass

  print("All done.")


if __name__ == "__main__":
  main()

  # Usage examples for Step_7_Compression.py:
  # python Step_7_Compression.py --project "Test" --method "quantize" --levels "0.1,0.2,0.3" --runs 10
  # python Step_7_Compression.py --project "Test" --method "jit" --levels "0.1,0.2,0.3" --runs 10
  # python Step_7_Compression.py --project "Test" --method "onnx" --levels "0.1,0.2,0.3" --runs 10
  # python Step_7_Compression.py --project "Test" --method "all" --levels "all" --runs 20
  # python Step_7_Compression.py --project "Test" --method "dynamic" --levels "0.2,0.4,0.6" --runs 20
  # python Step_7_Compression.py --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --method "dynamic" --levels "0.1,0.2,0.3" --runs 5
  # python Step_7_Compression.py --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --method "simulate" --levels "0.2,0.4,0.6" --runs 5
