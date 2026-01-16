import sys
import numpy as np
import pandas as pd
from ultralytics import YOLO
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step4Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step4Args()

  datasetPath = Path(args.dataset)

  if (not datasetPath.exists()):
    print(f"ERROR: Dataset path does not exist: {datasetPath}")
    sys.exit(1)

  evalCsvPath = Path(args.evalCsv)
  if (args.evalCsv is None):
    print("ERROR: Evaluation CSV path must be provided via --evalCsv argument.")
    sys.exit(1)

  outputDir = Path(args.output) if (args.output) else None

  if (outputDir is None):
    stepDir = evalCsvPath.parent
    # Check if the parent is named Step2 and adjust accordingly.
    if ("Step2" in str(evalCsvPath.parent.name)):
      stepDir = stepDir.parent
      print(f"Detected Step2 directory: {stepDir}")
    outputDir = stepDir
  # else:
  #   outputDir = outputDir.parent
  print(f"Initial output directory: {outputDir}")

  # Check if the output directory is the parent of Step2.
  if (evalCsvPath.parent.name == "Step2" and outputDir == evalCsvPath.parent.parent):
    outputDir = outputDir / "Step4"
    print(f"Adjusted output directory to: {outputDir}")
  else:
    print(f"Using output directory: {outputDir}")
  outputDir.mkdir(parents=True, exist_ok=True)
  print(f"Output directory: {outputDir}")

  columnsMapping = {
    "metric" : "TestWeighted Average",
    "runName": "runName",
    "model"  : "model",
    "batch"  : "batch",
    "runPath": "runPath",
  }
  modelPath, bestRunDict = Step4GetTop1ModelFromEvaluation(evalCsvPath, columnsMapping)
  print(f"\nTop-1 model selected for multi-trial evaluation:")
  print(f"  - Model path       : {modelPath}")
  for key, value in bestRunDict.items():
    print(f"  - {key:17}: {value}")

  CopyBestCheckpoint(modelPath, outputDir, bestRunDict["name"])
  print(f"Best checkpoint copied to evaluation directory: {outputDir}")

  if (args.reevalOnly):
    print("\nRe-evaluating only the selected top-1 model...")
    Step4ReevaluateOnly(modelPath, datasetPath, outputDir)
    print(f"Re-evaluation completed. Results saved to: {outputDir}")
    sys.exit(0)  # Exit after re-evaluation. 0 means success.

  try:
    if (args.batchSize is not None):
      batchSize = args.batchSize
      print(f"Overriding batch size: {batchSize} -> {args.batchSize}")

    results = Step4PerformMultiTrialEvaluation(
      modelPath=modelPath,
      datasetPath=datasetPath,
      numTrials=args.numTrials,
      outputDir=outputDir,
      trainSplitRatio=args.trainSplit,
      epochs=args.epochs,
      params=bestRunDict,
    )
    print(f"\nResults saved to: {results['output_dir']}")
    print("\nFiles generated:")
    print("  - SummaryStatistics.json      : Overall statistics across trials")
    print("  - TrialResults.json           : Detailed results per trial")
    print("  - TrialResults.csv            : Results in CSV format")
    print("  - WeightedMetrics.csv         : Weighted metrics per trial (Precision, Recall, F1, etc.)")
    print("  - AllPredictions.npy          : Predictions for all trials (numpy)")
    print("  - AllGroundTruths.npy         : Ground truths for all trials (numpy)")
    print("  - AllProbabilities.npy        : Probabilities for all trials (numpy)")
    print("  - CompleteResults.pkl         : Everything in one pickle file")

  except Exception as error:
    print(f"\nERROR: {error}")
    import traceback
    traceback.print_exc()
    sys.exit(1)


if __name__ == "__main__":
  main()

  # Usage examples for Step_4_MultiTrial.py:
  # python Step_4_MultiTrial.py --evalCsv "Test/Step2/EvaluationResults.csv" --dataset "PH2-YOLO"
  # python Step_4_MultiTrial.py --evalCsv "Test/Step2/EvaluationResults.csv" --dataset "PH2-YOLO" --numTrials 3
  # python Step_4_MultiTrial.py --evalCsv "Test/Step2/EvaluationResults.csv" --dataset "PH2-YOLO" --output "Test/Step4" --reevalOnly
  # python Step_4_MultiTrial.py --evalCsv "Test/Step2/EvaluationResults.csv" --dataset "PH2-YOLO" --numTrials 3 --output "Test/Step4"
  # python Step_4_MultiTrial.py --evalCsv "Test/Step2/EvaluationResults.csv" --dataset "PH2-YOLO" --numTrials 3 --output "Test/Step4" --trainSplit 0.8 --epochs 10 --batchSize 16
  # python Step_4_MultiTrial.py --evalCsv "Test/Step2/EvaluationResults.csv" --dataset "PH2-YOLO" --numTrials 3 --output "Test/Step4" --trainSplit 0.8 --epochs 10 --batchSize 16 --reevalOnly
