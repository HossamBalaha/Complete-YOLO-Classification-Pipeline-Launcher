import json
import numpy as np
import pandas as pd
from pathlib import Path
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step12Args
from utils.InputValidation import *

# Silence verbose logger output.
ConfigureLogger("ERROR")


def main():
  # Seed for deterministic behaviour.
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step12Args()

  projectDir = ValidateProject(args.project)
  maxSamples = ValidateMaxSamples(args.maxSamples)
  dpi = ValidateDPI(args.dpi)
  valFraction = ValidateValidationFraction(args.valFraction)
  methods = ValidateStep12CalibrationMethod(args.method)

  if (args.predictions is not None):
    curPath = ValidatePredictions(args.predictions)
    if (not curPath.exists() or not curPath.is_file()):
      print(
        f"Warning: provided --predictions does not exist or is not a file: {curPath}. "
        f"Will search project for Predictions CSVs."
      )
    else:
      print(f"Processing model calibration for provided current predictions file: {curPath}")
      storeDir = ValidateCreateStorageDir(projectDir, "ProvidedCurrent", stepName="Step12")

      for method in methods:
        Step12ModelCalibration(
          curPred=curPath,
          method=method,
          storeDir=storeDir,
          maxSamples=maxSamples,
          seed=randomNumber,
          valFraction=valFraction,
          dpi=dpi,
        )
      return

  runs, _ = ValidateRuns(projectDir, None, weightsPath=None, stepName="Step4-MultiTrial")

  for run in runs:
    print("\n" + "=" * 60)
    print(f"Processing model calibration for run: {run}")
    storeDir = ValidateCreateStorageDir(projectDir, run, stepName="Step12-ModelCalibration")

    # Get all CSV files that exist in the run directory and inner folders.
    temp = run
    tempName = str(temp.name).lower().strip()
    while ("weights" in tempName or "training" in tempName):
      temp = temp.parent
      tempName = str(temp.name).lower().strip()
    allCSVFiles = list(temp.rglob("*.csv"))
    print(f"Found {len(allCSVFiles)} CSV file(s) in run directory.")

    filteredFiles = []
    for f in allCSVFiles:
      fname = str(f.name).lower()
      if ("prediction" in fname or "predictions" in fname):
        filteredFiles.append(f)
    print(f"Filtered to {len(filteredFiles)} prediction CSV file(s) based on filename keywords.")

    for curPred in filteredFiles:
      for method in methods:
        Step12ModelCalibration(
          curPred=curPred,
          method=method,
          storeDir=storeDir,
          maxSamples=maxSamples,
          seed=randomNumber,
          valFraction=valFraction,
          dpi=dpi,
        )


if __name__ == "__main__":
  main()
