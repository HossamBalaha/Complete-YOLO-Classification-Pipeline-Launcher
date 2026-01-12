import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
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

  evalCsvPath = Path(args.evalCsv)
  datasetPath = Path(args.dataset)

  outputDir = Path(args.output) if (args.output) else None
  if (outputDir is None):
    stepDir = evalCsvPath.parent
    # Check if the parent is named Step2 and adjust accordingly.
    if (evalCsvPath.parent.name in ("Step2",)):
      stepDir = evalCsvPath.parent
    outputDir = stepDir
  # else:
  #   outputDir = outputDir.parent
  # Check if the output directory is the parent of Step2.
  if (evalCsvPath.parent.name == "Step2" and outputDir == evalCsvPath.parent.parent):
    outputDir = outputDir / "Step4"
    print(f"Adjusted output directory to: {outputDir}", flush=True)
  else:
    print(f"Using output directory: {outputDir}", flush=True)
  outputDir.mkdir(parents=True, exist_ok=True)
  print(f"Output directory: {outputDir}", flush=True)

  if (not evalCsvPath.exists()):
    print(f"ERROR: Evaluation CSV not found: {evalCsvPath}", flush=True)
    sys.exit(1)
  if (args.reevalOnly):
    modelPath, modelArch, batchSize, configName = GetTop1ModelFromEvaluation(evalCsvPath)
    ReevaluateOnly(modelPath, datasetPath, outputDir / "Step4")
    CopyBestCheckpoint(modelPath, evalCsvPath.parent)
    print("\nRe-evaluation completed.", flush=True)
    return
  try:
    modelPath, modelArch, batchSize, configName = GetTop1ModelFromEvaluation(evalCsvPath)
    CopyBestCheckpoint(modelPath, evalCsvPath.parent)
    if (args.batchSize is not None):
      print(f"Overriding batch size: {batchSize} -> {args.batchSize}", flush=True)
      batchSize = args.batchSize
    results = PerformMultiTrialEvaluation(
      modelPath=modelPath,
      datasetPath=datasetPath,
      numTrials=args.numTrials,
      outputDir=outputDir,
      trainSplitRatio=args.trainSplit,
      epochs=args.epochs,
      batchSize=batchSize,
      modelArch=modelArch,
      configName=configName,
      hparamsJsonPath=Path(args.hparams),
    )
    print(f"\nResults saved to: {results['output_dir']}", flush=True)
    print("\nFiles generated:", flush=True)
    print("  - SummaryStatistics.json      : Overall statistics across trials", flush=True)
    print("  - TrialResults.json           : Detailed results per trial", flush=True)
    print("  - TrialResults.csv            : Results in CSV format", flush=True)
    print("  - WeightedMetrics.csv         : Weighted metrics per trial (Precision, Recall, F1, etc.)", flush=True)
    print("  - AllPredictions.npy          : Predictions for all trials (numpy)", flush=True)
    print("  - AllGroundTruths.npy         : Ground truths for all trials (numpy)", flush=True)
    print("  - AllProbabilities.npy        : Probabilities for all trials (numpy)", flush=True)
    print("  - CompleteResults.pkl         : Everything in one pickle file", flush=True)
  except Exception as error:
    print(f"\nERROR: {error}", flush=True)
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
