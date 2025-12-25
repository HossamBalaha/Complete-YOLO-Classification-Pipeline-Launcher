import argparse, sys, json
from utils.LoggerConfigurator import ConfigureLogger
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.calibration import calibration_curve

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def ExtractModelSize(modelName: str) -> str:
  """Extract model size from YOLO model name."""
  # Normalize model name and map abbreviation to human-readable size.
  modelNameLower = modelName.lower()
  sizeMapping = {
    "n": "Nano",
    "s": "Small",
    "m": "Medium",
    "l": "Large",
    "x": "XLarge",
  }
  for abbreviation, fullName in sizeMapping.items():
    if (f"11{abbreviation}" in modelNameLower):
      return fullName
  return modelName


def ExtractConfigName(runName: str) -> str:
  """Extract hyperparameter config name from run directory name."""
  # Return everything after the first underscore as the config name if present.
  parts = runName.split("_")
  if (len(parts) == 1):
    return runName
  return "_".join(parts[1:])


def GenerateBubblePlot(evaluationCsv: Path, outputPath: Path = None, figureSize: tuple = (12, 12), dpiValue: int = 300):
  """Generate a bubble plot showing model size vs weighted average with config coloring."""
  # Load evaluation CSV and validate required columns.
  dataFrame = pd.read_csv(evaluationCsv)
  if ("Weighted Average" not in dataFrame.columns):
    print("ERROR: 'Weighted Average' column not found in CSV.", flush=True)
    print("Available columns:", dataFrame.columns.tolist(), flush=True)
    return False
  dataFrame["model_size"] = dataFrame["run_name"].apply(ExtractModelSize)
  dataFrame["config_name"] = dataFrame["run_name"].apply(ExtractConfigName)
  uniqueModels = sorted(dataFrame["model_size"].unique())
  uniqueConfigs = sorted(dataFrame["config_name"].unique())
  print(f"Found {len(uniqueModels)} unique models: {uniqueModels}", flush=True)
  print(f"Found {len(uniqueConfigs)} unique configs: {uniqueConfigs}", flush=True)
  figure, axis = plt.subplots(figsize=figureSize)
  colors = plt.cm.tab20(np.linspace(0, 1, len(uniqueConfigs)))
  colorMap = {config: colors[index] for index, config in enumerate(uniqueConfigs)}
  for _, row in dataFrame.iterrows():
    weightedAvg = float(row["Weighted Average"])
    modelIndex = uniqueModels.index(row["model_size"])
    top1Accuracy = float(row.get("top1_accuracy", 0.5))
    bubbleSize = 800 + (top1Accuracy * 1700)
    bubbleColor = colorMap[row["config_name"]]
    axis.scatter(weightedAvg, modelIndex, s=bubbleSize, c=[bubbleColor], alpha=0.7, edgecolors="black", linewidth=2)
  for lineIndex in range(1, len(uniqueModels)):
    axis.axhline(y=lineIndex - 0.5, color="gray", linestyle="-", linewidth=0.8, alpha=0.4)
  xLimits = axis.get_xlim()
  xMin, xMax = xLimits[0], xLimits[1]
  xRange = xMax - xMin
  lowThreshold = xMin + (xRange * 0.33)
  highThreshold = xMin + (xRange * 0.66)
  axis.axvspan(xMin, lowThreshold, alpha=0.03, color="red", label="Low Performance Zone")
  axis.axvspan(lowThreshold, highThreshold, alpha=0.03, color="yellow", label="Medium Performance Zone")
  axis.axvspan(highThreshold, xMax, alpha=0.03, color="green", label="High Performance Zone")
  weightedAvgs = dataFrame["Weighted Average"].values
  bins = np.linspace(weightedAvgs.min(), weightedAvgs.max(), 4)
  binCounts = np.histogram(weightedAvgs, bins=bins)[0]
  maxBinIndex = np.argmax(binCounts)
  densestStart = bins[maxBinIndex]
  densestEnd = bins[maxBinIndex + 1]
  axis.axvspan(
    densestStart, densestEnd, alpha=0.15, facecolor="gold", edgecolor="orange", linestyle="--",
    label="Concentration Peak"
  )
  axis.set_yticks(range(len(uniqueModels)))
  axis.set_yticklabels(uniqueModels, fontsize=12, fontweight="bold")
  minAvg = dataFrame["Weighted Average"].min()
  maxAvg = dataFrame["Weighted Average"].max()
  padding = (maxAvg - minAvg) * 0.05
  xMin = max(0, minAvg - padding)
  xMax = min(1.0, maxAvg + padding)
  if ((xMax - xMin) < 0.1):
    xMax = min(1.0, xMin + 0.1)
  axis.set_xlim(xMin, xMax)
  tickInterval = 0.05 if ((xMax - xMin) > 0.2) else 0.02
  axis.set_xticks(np.arange(int(xMin * 100) / 100, xMax + tickInterval, tickInterval))
  axis.set_xlabel("Weighted Average Metric", fontsize=14, fontweight="bold")
  axis.set_ylabel("Model Size", fontsize=14, fontweight="bold")
  axis.set_title(
    "Model Performance Analysis\n(Bubble Size = Top-1 Accuracy | Color = Config | Zones = Performance Tiers)",
    fontsize=16, fontweight="bold")
  axis.grid(True, alpha=0.3, linestyle="--", axis="x")
  legendElements = [Patch(facecolor=colorMap[config], edgecolor="black", label=config) for config in uniqueConfigs]
  legendElements.append(Patch(facecolor="red", alpha=0.2, edgecolor="none", label="Low Performance Zone"))
  legendElements.append(Patch(facecolor="yellow", alpha=0.2, edgecolor="none", label="Medium Performance Zone"))
  legendElements.append(Patch(facecolor="green", alpha=0.2, edgecolor="none", label="High Performance Zone"))
  legendElements.append(
    Patch(facecolor="gold", alpha=0.5, edgecolor="orange", linestyle="--", label="Concentration Peak")
  )
  axis.legend(
    handles=legendElements, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=10, title="Legend",
    title_fontsize=12, frameon=True, fancybox=True
  )
  plt.tight_layout()
  if (outputPath is None):
    stepDir = evaluationCsv.parent
    # Check if the parent is named Step2 and adjust accordingly.
    if (evaluationCsv.parent.name in ("Step2",)):
      stepDir = evaluationCsv.parent.parent
  else:
    stepDir = outputPath.parent
  stepDir = stepDir / "Step3"
  stepDir.mkdir(parents=True, exist_ok=True)
  outputPath = stepDir / "BubblePlot.png"
  figure.savefig(outputPath, dpi=dpiValue, bbox_inches="tight")
  pdfOutputPath = outputPath.with_suffix(".pdf")
  figure.savefig(pdfOutputPath, dpi=dpiValue, bbox_inches="tight")
  print(f"\nBubble plot saved to: {outputPath}", flush=True)
  plt.close(figure)
  return True


def PlotCalibrationCurve(probabilities: np.ndarray, labels: np.ndarray, outputPath: Path, dpiValue: int = 300):
  """Plot reliability diagram (calibration curve)."""
  # Validate input probabilities and labels for calibration curve.
  if ((probabilities.size == 0) or (labels.size == 0)):
    print("No probabilities available for calibration curve.", flush=True)
    return False
  confidences = probabilities.max(axis=1)
  predictions = probabilities.argmax(axis=1)
  correctness = (predictions == labels).astype(int)
  fractionPositive, meanPredicted = calibration_curve(correctness, confidences, n_bins=15, strategy="uniform")
  plt.figure(figsize=(5, 5))
  plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfectly calibrated")
  plt.plot(meanPredicted, fractionPositive, marker="o", label="Model")
  plt.xlabel("Confidence")
  plt.ylabel("Observed accuracy")
  plt.title("Reliability Diagram")
  plt.grid(True, alpha=0.3)
  plt.legend()
  outputPath = Path(outputPath)
  outputPath.parent.mkdir(parents=True, exist_ok=True)
  plt.tight_layout()
  plt.savefig(outputPath, dpi=dpiValue)
  plt.close()
  print(f"Calibration curve saved: {outputPath}", flush=True)
  return True


def main():
  """Main entry point for visualization."""
  parser = argparse.ArgumentParser(description="Generate bubble plot visualization of evaluation results.")
  parser.add_argument("--csv", type=str, required=True, help="Path to evaluation results CSV file.")
  parser.add_argument(
    "--output", type=str, default=None,
    help="Output path for the generated figure (default: BubblePlot.png in same directory as CSV)."
  )
  parser.add_argument("--figsize", type=str, default="12x6", help="Figure size as WIDTHxHEIGHT (default: 12x6).")
  parser.add_argument("--dpi", type=int, default=300, help="DPI (dots per inch) for output figure (default: 300).")
  parser.add_argument(
    "--calibration", action="store_true",
    help="Plot calibration curve if ECE/probabilities are available in CSV (publication mode)."
  )
  parser.add_argument("--fast", action="store_true", help="Skip heavy plots (calibration/per-class) for speed.")
  args = parser.parse_args()
  csvPath = Path(args.csv)
  if (not csvPath.exists()):
    print(f"ERROR: CSV file not found: {csvPath}", flush=True)
    sys.exit(1)
  try:
    figWidth, figHeight = args.figsize.split("x")
    figureSize = (int(figWidth), int(figHeight))
  except Exception:
    print("ERROR: Invalid figsize format. Use WIDTHxHEIGHT (e.g., 12x12).", flush=True)
    sys.exit(1)
  outputPath = Path(args.output) if (args.output is not None) else None
  success = GenerateBubblePlot(csvPath, outputPath, figureSize, args.dpi)
  if (success and (not args.fast)):
    try:
      dataFrame = pd.read_csv(csvPath)
      if (args.calibration and ("ece" in dataFrame.columns) and ("run_name" in dataFrame.columns)):
        print(
          "Calibration summary present; rerun evaluation with --heavy for detailed reliability diagrams.",
          flush=True
        )
    except Exception as error:
      print(f"Warning: additional plots skipped due to error: {error}", flush=True)
  if (not success):
    sys.exit(1)


if (__name__ == "__main__"):
  main()
