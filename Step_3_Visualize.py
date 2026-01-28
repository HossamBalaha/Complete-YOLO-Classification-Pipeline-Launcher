from utils.LoggerConfigurator import ConfigureLogger
import numpy as np
from HMB.Initializations import SeedEverything
from utils.Utils import *
from utils.InputValidation import *
from Args import Step3Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step3Args()

  dpi = ValidateDPI(args.dpi)
  csvPath = ValidateCSV(args.csv)
  figWidth, figHeight = ValidateFigureSize(args.figsize)
  figureSize = (int(figWidth), int(figHeight))

  print(f"Generating bubble plot from: {csvPath}")
  outputPath = Path(args.output) if (args.output is not None) else None
  success = Step3PrepareAndPlotBubble(csvPath, outputPath, figureSize, dpi, targetColumn="TestWeighted Average")
  print("\nBubble plot generation " + ("succeeded." if (success) else "failed."))


if __name__ == "__main__":
  main()
