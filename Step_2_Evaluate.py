import numpy as np
import pandas as pd
from HMB.Initializations import SeedEverything
from HMB.SerializationHelper import DumpJsonFile
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from utils.InputValidation import *
from Args import Step2Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step2Args()

  projectDir = ValidateProject(args.project)
  runs, _ = ValidateRuns(projectDir, None, weightsPath=None, stepName="Step1-Training")
  print(f"Found {len(runs)} run(s) to evaluate under '{projectDir}'. Subset='{args.subset}'.")
  projectStep = projectDir / "Step2-Evaluation"
  projectStep.mkdir(parents=True, exist_ok=True)

  # ================================================================== #
  allResults: List[Dict] = []
  failures: List[Tuple[str, str]] = []
  for index, runDir in enumerate(runs, 1):
    print(f"[{index}/{len(runs)}] Evaluating: {runDir}")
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
  # ================================================================== #

  # ================================================================== #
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
  # ================================================================== #


if __name__ == "__main__":
  main()
