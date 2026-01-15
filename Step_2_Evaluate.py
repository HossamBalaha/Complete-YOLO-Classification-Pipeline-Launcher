import yaml
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step2Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step2Args()

  projectDir = Path(args.project)
  if (not projectDir.exists()):
    print(f"ERROR: Project directory does not exist: {projectDir}", flush=True)
    sys.exit(1)

  # Create a step-specific output folder to organize results for Step 2.
  projectStep = projectDir / "Step2"
  projectStep.mkdir(parents=True, exist_ok=True)
  runDirs = DiscoverRunDirs(projectDir, args.subset)

  if (not runDirs):
    print(f"ERROR: No run directories found under {projectDir} (subset='{args.subset}').", flush=True)
    sys.exit(1)

  print(f"Found {len(runDirs)} run(s) to evaluate under '{projectDir}'. Subset='{args.subset}'.", flush=True)
  allResults: List[Dict] = []
  failures: List[Tuple[str, str]] = []
  for index, runDir in enumerate(runDirs, 1):
    print(f"[{index}/{len(runDirs)}] Evaluating: {runDir}", flush=True)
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
      print(f"  -> WARNING: {runDir.name}: {error}", flush=True)
      if (args.failFast):
        break

  resultsFrame = pd.DataFrame(allResults)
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

  # Ensure parent directory exists before attempting to write.
  outPath.parent.mkdir(parents=True, exist_ok=True)
  resultsFrame.to_csv(outPath, index=False)
  print(f"\nAggregated evaluation results saved to: {outPath}", flush=True)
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
      resultsFrame.sort_values("top1_accuracy", ascending=False).head(5).to_dict(orient="records")
      if ("top1_accuracy" in resultsFrame.columns) else []
    ),
  }
  summaryPath = projectStep / "EvaluationSummary.json"
  with open(summaryPath, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=2)
  print(f"Summary written to: {summaryPath}", flush=True)
  if (("top1_accuracy" in resultsFrame.columns) and ("runName" in resultsFrame.columns)):
    print("\nTop 5 by Top-1 Accuracy:", flush=True)
    topFive = resultsFrame.sort_values("top1_accuracy", ascending=False).head(5)
    topFiveList = topFive.to_dict(orient="records")
    for rank, row in enumerate(topFiveList, 1):
      print(f"  {rank}. {row['runName']}: Top-1 Accuracy = {row['top1_accuracy']:.4f}", flush=True)
      for key, value in row.items():
        if ("Weighted" in key):
          print(f"       {key}: {value:.4f}", flush=True)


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
