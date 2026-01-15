import yaml
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step2Args
from HMB.Utils import *

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step2Args()

  projectDir = Path(args.project)
  if (not projectDir.exists()):
    print(f"ERROR: Project directory does not exist: {projectDir}")
    sys.exit(1)

  # Create a step-specific output folder to organize results for Step 2.
  projectStep = projectDir / "Step2"
  projectStep.mkdir(parents=True, exist_ok=True)
  runDirs = DiscoverRunDirs(projectDir, args.subset)

  if (not runDirs):
    print(f"ERROR: No run directories found under {projectDir} (subset='{args.subset}').")
    sys.exit(1)

  print(f"Found {len(runDirs)} run(s) to evaluate under '{projectDir}'. Subset='{args.subset}'.")
  allResults: List[Dict] = []
  failures: List[Tuple[str, str]] = []
  for index, runDir in enumerate(runDirs, 1):
    print(f"[{index}/{len(runDirs)}] Evaluating: {runDir}")
    result, error = Step2EvaluateRun(
      runDir,
      split=args.split,  # "val" or "test".
      figuresDir=args.figuresDir,  # If set, save confusion matrix figure under this folder.
      heavy=args.heavy,  # If True, compute heavy metrics like precision/recall/F1.
      exportFailures=args.exportFailures,  # If True, export misclassified samples to CSV.
      computeEce=args.ece,  # If True, compute Expected Calibration Error (ECE).
    )
    allResults.append(result)
    if (error is not None):
      failures.append((runDir.name, error))
      print(f"  -> WARNING: {runDir.name}: {error}")
      if (args.failFast):
        break
    else:
      print(f"  -> Evaluation completed successfully for: {runDir.name}")

  # Normalize output path so files are written under the Step2 folder by default.
  outputCandidate = Path(args.outputFileName)
  if (outputCandidate.is_absolute()):
    outPath = outputCandidate
  else:
    # If the passed path contains the project directory name (e.g. "Test-Experiments/EvaluationResults.csv"),
    # avoid creating projectStep/ProjectName/... by using only the final filename under projectStep.
    if (projectDir.name in outputCandidate.parts):
      outPath = projectStep / outputCandidate.name
    else:
      outPath = projectStep / outputCandidate

  print(f"\nWriting aggregated results to: {outPath}")
  # Ensure parent directory exists before attempting to write.
  outPath.parent.mkdir(parents=True, exist_ok=True)
  resultsFrame = pd.DataFrame(allResults)
  resultsFrame.to_csv(outPath, index=False)
  print(f"\nAggregated evaluation results saved to: {outPath}")

  summary = {
    "project"       : str(projectDir),
    "subset"        : args.subset,
    "split"         : args.split,
    "count"         : len(allResults),
    "failures"      : [{"run": runName, "error": error} for runName, error in failures],
    "heavy"         : args.heavy,
    "ece"           : args.ece,
    "exportFailures": args.exportFailures,
    "topByTop1"     : (
      resultsFrame.sort_values("Top1Accuracy", ascending=False).head(5).to_dict(orient="records")
      if ("Top1Accuracy" in resultsFrame.columns) else []
    ),
  }
  summaryPath = projectStep / "EvaluationSummary.json"
  DumpJsonFile(str(summaryPath), summary)
  print(f"Summary written to: {summaryPath}")

  if (("Top1Accuracy" in resultsFrame.columns) and ("runName" in resultsFrame.columns)):
    print("\nTop 5 by Top-1 Accuracy:")
    topFive = resultsFrame.sort_values("Top1Accuracy", ascending=False).head(5)
    topFiveList = topFive.to_dict(orient="records")
    for rank, row in enumerate(topFiveList, 1):
      print(f"  {rank}. {row['runName']}: Top-1 Accuracy = {row['Top1Accuracy']:.4f}")
      for key, value in row.items():
        if ("Weighted" in key):
          print(f"       {key}: {value:.4f}")


if __name__ == "__main__":
  main()

  # Usage examples for Step_2_Evaluate.py:
  # python Step_2_Evaluate.py --project "Test"
  # python Step_2_Evaluate.py --project "Test" --subset "tuning"
  # python Step_2_Evaluate.py --project "Test" --subset "tuning" --split "test"
  # python Step_2_Evaluate.py --project "Test" --subset "tuning" --split "test" --figuresDir "Figures"
  # python Step_2_Evaluate.py --project "Test" --subset "tuning" --split "test" --figuresDir "Figures" --heavy
  # python Step_2_Evaluate.py --project "Test" --subset "tuning" --split "test" --figuresDir "Figures" --heavy --ece
  # python Step_2_Evaluate.py --project "Test" --subset "tuning" --split "test" --figuresDir "Figures" --heavy --ece --exportFailures
  # python Step_2_Evaluate.py --project "Test" --subset "tuning" --split "test" --figuresDir "Figures" --heavy --ece --exportFailures --output "EvaluationResults.csv"
