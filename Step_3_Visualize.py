from utils.LoggerConfigurator import ConfigureLogger
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.calibration import calibration_curve
from HMB.Initializations import SeedEverything
from utils.Utils import *
from Args import Step3Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step3Args()

  csvPath = Path(args.csv)
  if (not csvPath.exists()):
    print(f"ERROR: CSV file not found: {csvPath}")
    sys.exit(1)
  try:
    figWidth, figHeight = args.figsize.split("x")
    figureSize = (int(figWidth), int(figHeight))
  except Exception:
    print("ERROR: Invalid `figsize` format. Use WIDTHxHEIGHT (e.g., 12x12).")
    sys.exit(1)
  print(f"Generating bubble plot from: {csvPath}")

  outputPath = Path(args.output) if (args.output is not None) else None
  success = Step3GenerateBubblePlot(csvPath, outputPath, figureSize, args.dpi, targetColumn="TestWeighted Average")
  print("\nBubble plot generation " + ("succeeded." if (success) else "failed."))


if __name__ == "__main__":
  main()

  # Usage examples for Step_3_Visualize.py:
  # python Step_3_Visualize.py --csv "Test/Step2/EvaluationResults.csv"
  # python Step_3_Visualize.py --csv "Test/Step2/EvaluationResults.csv" --figsize "10x8"
  # python Step_3_Visualize.py --csv "Test/Step2/EvaluationResults.csv" --figsize "10x8" --dpi 200
  # python Step_3_Visualize.py --csv "Test/Step2/EvaluationResults.csv" --figsize "10x8" --dpi 200 --output "BubblePlot.png"
