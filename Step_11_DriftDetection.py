import numpy as np
import pandas as pd
from pathlib import Path
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step11Args
from utils.InputValidation import *

# Silence verbose output.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  stepArgs = Step11Args()

  # Validate project directory early.
  projectDir = ValidateProject(stepArgs.project)

  metric = ValidateStep11Metric(stepArgs.metric)
  maxSamples = ValidateStep11MaxSamples(stepArgs.maxSamples)
  threshold = ValidateStep11Threshold(stepArgs.threshold)
  dpi = ValidateDPI(stepArgs.dpi)
  metrics = [metric] if (metric is not None) else ALL_DRIFT_METRICS
  thresholds = [threshold] if (threshold is not None) else DEFAULT_DRIFT_THRESHOLDS

  # If a baseline was provided, validate existence once; otherwise baseline will be synthesized per-run.
  baselineProvided = None
  if (stepArgs.baseline is not None):
    bPath = Path(stepArgs.baseline)
    if (bPath.exists() and bPath.is_file()):
      baselineProvided = bPath
    else:
      print(
        f"Warning: provided --baseline does not exist or is not a file: {bPath}. "
        f"Will synthesize baseline per-run."
      )
      baselineProvided = None

  if (stepArgs.current is not None):
    curPath = ValidationStep11Current(stepArgs.current)
    if (not curPath.exists() or not curPath.is_file()):
      print(
        f"Warning: provided --current does not exist or is not a file: {curPath}. "
        f"Will search project for Predictions CSVs."
      )
    else:
      print(f"Processing drift detection for provided current predictions file: {curPath}")
      storeDir = ValidateCreateStorageDir(projectDir, "ProvidedCurrent", stepName="Step11")

      for metric in metrics:
        for threshold in thresholds:
          Step11DriftDetection(
            curPred=curPath,
            baselineProvided=baselineProvided,
            metric=metric,
            storeDir=storeDir,
            maxSamples=maxSamples,
            threshold=threshold,
            dpi=dpi,
            seed=randomNumber,
          )
      return

  runs, modelPath = ValidateRuns(projectDir, None, weightsPath=None, stepName="Step4")

  for run in runs:
    print("\n" + "=" * 60)
    print(f"Processing drift detection for run: {run}")
    storeDir = ValidateCreateStorageDir(projectDir, run, stepName="Step11")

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
      for metric in metrics:
        for threshold in thresholds:
          Step11DriftDetection(
            curPred=curPred,
            baselineProvided=baselineProvided,
            metric=metric,
            storeDir=storeDir,
            maxSamples=maxSamples,
            threshold=threshold,
            dpi=dpi,
            seed=randomNumber,
          )


if __name__ == "__main__":
  main()

  # Usage examples for Step_11_DriftDetection.py:
  # python Step_11_DriftDetection.py --project "Test" --current "Test/Step1/Predictions.csv"
  # python Step_11_DriftDetection.py --project "Test" --current "Test/Step1/Predictions.csv" --metric psi --threshold 0.1
  # python Step_11_DriftDetection.py --project "Test" --current "Test/Step1/Predictions.csv" --metric jsd --threshold 0.05 --maxSamples 50
  # python Step_11_DriftDetection.py --project "Test" --current "Test/Step1/Predictions.csv" --metric jsd --threshold 0.05 --maxSamples 50 --dpi 600
  # python Step_11_DriftDetection.py --project "Test" --current "Test/Step1/Predictions.csv" --baseline "Test/Step1/BasePredictions.csv" --metric jsd --threshold 0.05 --maxSamples 50 --dpi 600
