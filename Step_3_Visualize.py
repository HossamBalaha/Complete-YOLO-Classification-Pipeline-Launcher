import argparse, sys
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# Extract model size from model name.
def ExtractModelSize(modelName: str) -> str:
  '''
  Extract model size from YOLO model name.
  Examples:
    - yolo11n-cls.pt -> Nano
    - yolo11s-cls.pt -> Small
    - yolo11m-cls.pt -> Medium
    - yolo11l-cls.pt -> Large
    - yolo11x-cls.pt -> XLarge
  '''

  # Convert to lowercase for consistent matching.
  modelNameLower = modelName.lower()

  # Map model abbreviations to size names.
  sizeMapping = {
    "n": "Nano",
    "s": "Small",
    "m": "Medium",
    "l": "Large",
    "x": "XLarge",
  }

  # Extract the size character.
  for abbrev, fullName in sizeMapping.items():
    # Check if abbreviation is in model name.
    if (f"11{abbrev}" in modelNameLower):
      # Return the full size name.
      return fullName

  # Return model name as-is if no match found.
  return modelName


# Extract hyperparameter config name from run name.
def ExtractConfigName(runName: str) -> str:
  '''
  Extract hyperparameter config name from run directory name.
  Examples:
    - yolo11l-cls_LargeBatch -> LargeBatch
    - yolo11m-cls_HighLR -> HighLR
    - yolo11n-cls_Default -> Default
  '''
  # Split by underscore to separate model from config.
  parts = runName.split("_")

  # If only one part, return as-is.
  if (len(parts) == 1):
    return runName

  # Return everything after the first underscore.
  configName = "_".join(parts[1:])
  return configName


# Generate bubble plot visualization.
def GenerateBubblePlot(evaluationCsv: Path, outputPath: Path = None, figsize: tuple = (12, 12), dpi: int = 300):
  '''
  Generate a bubble plot showing:
  - Y-axis: Model size.
  - X-axis: Weighted average metric.
  - Bubble label: Hyperparameter configuration.
  '''

  # Load evaluation results.
  df = pd.read_csv(evaluationCsv)

  # Check if weighted average column exists.
  if ("Weighted Average" not in df.columns):
    # Print error if metric missing.
    print("ERROR: 'Weighted Average' column not found in CSV.", flush=True)
    print("Available columns:", df.columns.tolist(), flush=True)
    return False

  # Extract model size and config name.
  df["model_size"] = df["run_name"].apply(ExtractModelSize)
  df["config_name"] = df["run_name"].apply(ExtractConfigName)

  # Get unique models and configs.
  uniqueModels = sorted(df["model_size"].unique())
  uniqueConfigs = sorted(df["config_name"].unique())

  # Print extracted information.
  print(f"Found {len(uniqueModels)} unique models: {uniqueModels}", flush=True)
  print(f"Found {len(uniqueConfigs)} unique configs: {uniqueConfigs}", flush=True)

  # Create figure and axis.
  fig, ax = plt.subplots(figsize=figsize)

  # Create color mapping for configurations.
  colors = plt.cm.tab20(np.linspace(0, 1, len(uniqueConfigs)))
  colorMap = {config: colors[i] for i, config in enumerate(uniqueConfigs)}

  # Plot each point as a bubble.
  for idx, row in df.iterrows():
    # Get weighted average for x position (normalized 0-1).
    weightedAvg = float(row["Weighted Average"])

    # Get model index for y position.
    modelIdx = uniqueModels.index(row["model_size"])

    # Get top-1 accuracy for bubble size variation.
    top1Acc = float(row.get("top1_accuracy", 0.5))
    # Scale bubble size based on accuracy (range 800-2500).
    bubbleSize = 800 + (top1Acc * 1700)

    # Get color for this configuration.
    bubbleColor = colorMap[row["config_name"]]

    # Plot bubble at (weighted_avg, model_idx) with color representing config.
    ax.scatter(
      weightedAvg,
      modelIdx,
      s=bubbleSize,
      c=[bubbleColor],
      alpha=0.7,
      edgecolors="black",
      linewidth=2,
    )

  # Add horizontal separator lines between models for clarity.
  for i in range(1, len(uniqueModels)):
    # Add horizontal line at model boundaries.
    ax.axhline(y=i - 0.5, color="gray", linestyle="-", linewidth=0.8, alpha=0.4)

  # Add performance zone backgrounds (3-tier system).
  # Get x-axis limits for zone width.
  xLimits = ax.get_xlim()
  xMin, xMax = xLimits[0], xLimits[1]
  xRange = xMax - xMin

  # Define performance zones on x-axis.
  lowThreshold = xMin + (xRange * 0.33)
  highThreshold = xMin + (xRange * 0.66)

  # Zone 1: Low performance (Red).
  ax.axvspan(xMin, lowThreshold, alpha=0.03, color="red", label="Low Performance Zone")
  # Zone 2: Medium performance (Yellow).
  ax.axvspan(lowThreshold, highThreshold, alpha=0.03, color="yellow", label="Medium Performance Zone")
  # Zone 3: High performance (Green).
  ax.axvspan(highThreshold, xMax, alpha=0.03, color="green", label="High Performance Zone")

  # Calculate density/concentration region for background highlight.
  # Find the x-axis region with most bubbles.
  weightedAvgs = df["Weighted Average"].values
  # Define bins for concentration analysis.
  numBins = 3
  bins = np.linspace(weightedAvgs.min(), weightedAvgs.max(), numBins + 1)
  # Count bubbles in each bin.
  binCounts = np.histogram(weightedAvgs, bins=bins)[0]
  # Find bin with most bubbles.
  maxBinIdx = np.argmax(binCounts)
  # Get x-axis range of the densest bin.
  densestBinStart = bins[maxBinIdx]
  densestBinEnd = bins[maxBinIdx + 1]

  # Add semi-transparent background highlight for densest region (gold overlay).
  ax.axvspan(
    densestBinStart, densestBinEnd,
    alpha=0.15, facecolor="gold",
    edgecolor="orange", linestyle="--",
    label="Concentration Peak"
  )

  # Set y-axis (models).
  ax.set_yticks(range(len(uniqueModels)))
  ax.set_yticklabels(uniqueModels, fontsize=12, fontweight="bold")

  # Set x-axis range (weighted average) dynamically based on data.
  minAvg = df["Weighted Average"].min()
  maxAvg = df["Weighted Average"].max()
  # Add 5% padding on both sides.
  padding = (maxAvg - minAvg) * 0.05
  xMin = max(0, minAvg - padding)
  xMax = min(1.0, maxAvg + padding)
  # Ensure minimum range of 0.1.
  if (xMax - xMin < 0.1):
    xMax = min(1.0, xMin + 0.1)
  # Set axis limits.
  ax.set_xlim(xMin, xMax)
  # Create smart ticks based on range.
  tickInterval = 0.05 if (xMax - xMin) > 0.2 else 0.02
  ax.set_xticks(np.arange(int(xMin * 100) / 100, xMax + tickInterval, tickInterval))

  # Set axis labels and title.
  ax.set_xlabel("Weighted Average Metric", fontsize=14, fontweight="bold")
  ax.set_ylabel("Model Size", fontsize=14, fontweight="bold")
  ax.set_title(
    "Model Performance Analysis\n(Bubble Size = Top-1 Accuracy | Color = Config | Zones = Performance Tiers)",
    fontsize=16,
    fontweight="bold"
  )

  # Add grid for easier reading.
  ax.grid(True, alpha=0.3, linestyle="--", axis="x")

  # Create custom legend for configurations and performance zones.
  legendElements = [
    Patch(facecolor=colorMap[config], edgecolor="black", label=config)
    for config in uniqueConfigs
  ]
  # Add performance zone indicators.
  legendElements.append(Patch(facecolor="red", alpha=0.2, edgecolor="none", label="Low Performance Zone"))
  legendElements.append(Patch(facecolor="yellow", alpha=0.2, edgecolor="none", label="Medium Performance Zone"))
  legendElements.append(Patch(facecolor="green", alpha=0.2, edgecolor="none", label="High Performance Zone"))
  # Add concentration peak.
  legendElements.append(
    Patch(facecolor="gold", alpha=0.5, edgecolor="orange", linestyle="--", label="Concentration Peak")
  )

  ax.legend(
    handles=legendElements, loc="upper left", bbox_to_anchor=(1.02, 1),
    fontsize=10, title="Legend", title_fontsize=12, frameon=True, fancybox=True
  )

  # Adjust layout to prevent label cutoff.
  plt.tight_layout()

  # Set default output path if not provided.
  if (outputPath is None):
    outputPath = evaluationCsv.parent / "BubblePlot.png"
  # Save figure.
  fig.savefig(outputPath, dpi=dpi, bbox_inches="tight")
  # Store also as PDF file.
  pdfOutputPath = outputPath.with_suffix(".pdf")
  fig.savefig(pdfOutputPath, dpi=dpi, bbox_inches="tight")
  # Print save location.
  print(f"\nBubble plot saved to: {outputPath}", flush=True)

  # Close the figure to free memory.
  plt.close(fig)

  # Return success.
  return True


# Main entry point.
def Main():
  # Create argument parser.
  parser = argparse.ArgumentParser(
    description="Generate bubble plot visualization of evaluation results."
  )
  # Add argument for evaluation CSV path.
  parser.add_argument(
    "--csv",
    type=str,
    required=True,
    help="Path to evaluation results CSV file.",
  )
  # Add argument for output figure path.
  parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Output path for the generated figure (default: BubblePlot.png in same directory as CSV).",
  )
  # Add argument for figure size.
  parser.add_argument(
    "--figsize",
    type=str,
    default="12x6",
    help="Figure size as WIDTHxHEIGHT (default: 12x6).",
  )
  # Add argument for output DPI (dots per inch).
  parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="DPI (dots per inch) for output figure (default: 300).",
  )
  # Parse arguments.
  args = parser.parse_args()

  # Convert CSV path to Path object.
  csvPath = Path(args.csv)
  # Check if CSV exists.
  if (not csvPath.exists()):
    # Print error if not found.
    print(f"ERROR: CSV file not found: {csvPath}", flush=True)
    # Exit with error.
    sys.exit(1)

  # Parse figure size.
  try:
    # Split by "x".
    figWidth, figHeight = args.figsize.split("x")
    # Convert to integers.
    figsize = (int(figWidth), int(figHeight))
  except Exception:
    # Print error if parsing fails.
    print(f"ERROR: Invalid figsize format. Use WIDTHxHEIGHT (e.g., 12x12).", flush=True)
    # Exit with error.
    sys.exit(1)

  # Convert output path to Path if provided.
  outputPath = Path(args.output) if (args.output is not None) else None

  # Generate bubble plot.
  success = GenerateBubblePlot(csvPath, outputPath, figsize, args.dpi)

  # Exit with appropriate code.
  if (not success):
    sys.exit(1)


# Execute main when script is run directly.
if (__name__ == "__main__"):
  # Call main entry point.
  Main()
