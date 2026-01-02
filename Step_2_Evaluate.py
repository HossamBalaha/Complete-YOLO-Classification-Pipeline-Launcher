import argparse, json, sys, yaml, logging
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from typing import Dict, List, Optional, Tuple
from utils.LoggerConfigurator import ConfigureLogger
from HMB.PerformanceMetrics import CalculatePerformanceMetrics, PlotConfusionMatrix, PlotROCAUCCurve, PlotPRCCurve

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def DiscoverRunDirs(projectDir: Path, subset: str) -> List[Path]:
  """Discover experiment run directories under the project folder.

  This function is more permissive than before: it will look for runs not only
  at the project root but also inside Step* subfolders (e.g. Step1/RunName)
  and inside Tuning folders at any depth. A run directory is identified by
  the presence of an `args.yaml`, a `weights/` folder or any `.pt` file.
  """

  def IsRunDir(p: Path) -> bool:
    # Helper that determines whether a directory qualifies as an experiment run.
    try:
      if (not p.is_dir()):
        return False
      # if (p.joinpath("args.yaml").exists()):
      #   return True
      if (p.joinpath("weights").exists() and any(p.joinpath("weights").iterdir())):
        return True
      # any top-level .pt files (best.pt/last.pt) directly in the folder
      for _ in p.glob("*.pt"):
        return True
      return False
    except Exception:
      return False

  runSet = []
  seen = set()

  # 1) If subset includes tuning, collect Tuning/* (also inside Step* folders)
  if (subset in ("tuning", "all")):
    # direct Tuning folder
    tuningRoot = projectDir / "Tuning"
    if tuningRoot.exists():
      for entry in sorted(tuningRoot.iterdir()):
        if IsRunDir(entry):
          runSet.append(entry)
    # Tuning folders nested inside Step* subfolders
    for stepFolder in sorted([d for d in projectDir.iterdir() if d.is_dir() and d.name.startswith("Step")]):
      tuning_in_step = stepFolder / "Tuning"
      if tuning_in_step.exists():
        for entry in sorted(tuning_in_step.iterdir()):
          if IsRunDir(entry):
            runSet.append(entry)

  # 2) If subset includes runs, check immediate children and Step* children
  if (subset in ("runs", "all")):
    for entry in sorted(projectDir.iterdir()):
      if (entry.name == "Tuning"):
        continue
      if (IsRunDir(entry)):
        runSet.append(entry)
      # if this is a Step folder, consider its children as potential runs
      if entry.is_dir() and entry.name.startswith("Step"):
        for child in sorted(entry.iterdir()):
          if IsRunDir(child):
            runSet.append(child)

  # 3) Fallback: if none found yet, do a shallow recursive search for run dirs
  if (not runSet):
    for p in sorted(projectDir.rglob("*")):
      if IsRunDir(p):
        runSet.append(p)

  # Deduplicate while preserving order
  results: List[Path] = []
  for p in runSet:
    try:
      rp = p.resolve()
    except Exception:
      rp = p
    if (str(rp) not in seen):
      seen.add(str(rp))
      results.append(p)
  # If projectDir itself is a run (args.yaml or weights) and nothing else found, include it.
  if ((not results) and IsRunDir(projectDir)):
    results.append(projectDir)

  # Filter out non-existing directories (just in case).
  results = [p for p in results if p.exists() and p.is_dir()]

  # Filter out duplicates (same name) keeping only the first occurrence.
  uniqueResults: List[Path] = []
  seenNames = set()
  for p in results:
    if (p.name not in seenNames):
      seenNames.add(p.name)
      uniqueResults.append(p)
  results = uniqueResults

  # Filter out any directories named 'weights' (common mistake).
  results = [p for p in results if (p.name.lower() != "weights")]

  return results


def SelectWeights(runDir: Path) -> Optional[Path]:
  """Pick best.pt if present, else last.pt, else any .pt under weights/."""
  weightsDir = runDir / "weights"
  if (not weightsDir.exists()):
    return None
  bestPath = weightsDir / "best.pt"
  if (bestPath.exists()):
    return bestPath
  lastPath = weightsDir / "last.pt"
  if (lastPath.exists()):
    return lastPath
  ptFiles = list(weightsDir.glob("*.pt"))
  return ptFiles[0] if ptFiles else None


def LoadArgsYaml(runDir: Path) -> Dict:
  """Load Ultralytics args.yaml from the run directory if present."""
  argsPath = runDir / "args.yaml"
  if (not argsPath.exists()):
    return {}
  try:
    with open(argsPath, "r", encoding="utf-8") as file:
      return yaml.safe_load(file) or {}
  except Exception:
    return {}


def ComputeWeightedMetricsFromCM(cm: np.ndarray) -> Dict[str, float]:
  """Compute weighted metrics from a confusion matrix."""
  # Empty confusion matrix.
  if (cm.size == 0):
    return {
      "Weighted Precision"  : 0.0,
      "Weighted Recall"     : 0.0,
      "Weighted F1"         : 0.0,
      "Weighted Accuracy"   : 0.0,
      "Weighted Specificity": 0.0,
      "Weighted BAC"        : 0.0,
      "Weighted Average"    : 0.0,
    }
  metrics = CalculatePerformanceMetrics(cm, eps=1e-10, addWeightedAverage=True, addPerClass=False)
  return {key: float(value) for key, value in metrics.items() if key.startswith("Weighted")}


def ComputeECE(probabilities: np.ndarray, labels: np.ndarray, binCount: int = 15) -> float:
  """Compute Expected Calibration Error (ECE) without external dependencies."""
  if (probabilities.size == 0 or labels.size == 0):
    return 0.0
  confidences = probabilities.max(axis=1)
  predictions = probabilities.argmax(axis=1)
  ece = 0.0
  boundaries = np.linspace(0.0, 1.0, binCount + 1)
  for index in range(binCount):
    binLower, binUpper = boundaries[index], boundaries[index + 1]
    inBin = (confidences > binLower) & (confidences <= binUpper)
    if (not np.any(inBin)):
      continue
    accuracyInBin = np.mean(predictions[inBin] == labels[inBin])
    meanConfInBin = np.mean(confidences[inBin])
    ece += (np.sum(inBin) / len(confidences)) * abs(accuracyInBin - meanConfInBin)
  return float(ece)


def ComputePerClassMetrics(cm: np.ndarray, classNames: List[str]) -> List[Dict[str, float]]:
  """Compute per-class precision, recall, f1, specificity, and support."""

  metrics = CalculatePerformanceMetrics(cm, eps=1e-10, addWeightedAverage=True, addPerClass=True)
  perClassMetrics = cm.shape[0]
  result = {}
  for k, v in metrics.items():
    if ("Class" in k):
      result[k] = v
  return result


def ExportFailureCases(runDir: Path, split: str, failures: List[Tuple[Path, int, int]], classNames: List[str]):
  """Export misclassified samples to a CSV for inspection."""
  if (not failures):
    return None
  rows = []
  for imagePath, groundTruth, prediction in failures:
    rows.append({
      "image"       : str(imagePath),
      "ground_truth": classNames[groundTruth] if (groundTruth < len(classNames)) else str(groundTruth),
      "predicted"   : classNames[prediction] if (prediction < len(classNames)) else str(prediction),
    })
  failureFrame = pd.DataFrame(rows)
  outPath = runDir / f"Failures_{split}.csv"
  failureFrame.to_csv(outPath, index=False)
  return outPath


def EvaluateRun(
  runDir: Path, split: str = "test", figuresDir: str = "EvaluationFigures",
  heavy: bool = False, exportFailures: bool = False, computeEce: bool = False
) -> Tuple[Dict, Optional[str]]:
  """Evaluate a single run directory and return metrics."""
  resultDict: Dict = {
    "run_name": runDir.name,
    "run_path": str(runDir),
    "status"  : "pending",
  }
  argsYaml = LoadArgsYaml(runDir)
  for key in [
    "model", "data", "epochs", "imgsz", "batch", "optimizer",
    "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "patience", "cos_lr",
    "degrees", "translate", "scale", "shear", "hsv_h", "hsv_s", "hsv_v", "flipud", "fliplr", "mosaic", "mixup"
  ]:
    if (key in argsYaml):
      resultDict[key] = argsYaml[key]
  weightsPath = SelectWeights(runDir)
  if (weightsPath is None):
    resultDict["status"] = "failed: missing weights"
    return resultDict, "missing_weights"
  dataPath = argsYaml.get("data")
  if (not dataPath):
    defaultDataset = Path("Dataset-YOLO")
    dataPath = str(defaultDataset) if (defaultDataset.exists()) else None
  if (not dataPath):
    resultDict["status"] = "failed: dataset path unknown"
    return resultDict, "missing_data"
  try:
    model = YOLO(str(weightsPath), task="classify", verbose=False)
    metrics = model.val(data=dataPath, split=split, verbose=False, save=False, save_txt=False, save_conf=False)
    top1 = float(getattr(metrics, "top1", 0.0))
    top5 = float(getattr(metrics, "top5", 0.0))
    try:
      datasetPath = Path(dataPath)
      splitDir = datasetPath / split
      if (not splitDir.exists()):
        raise ValueError(f"Split directory not found: {splitDir}")
      allPreds: List[int] = []
      allPredProbs: List[List[float]] = []
      allGts: List[int] = []
      allGtProbs: List[List[float]] = []
      failureCases: List[Tuple[Path, int, int]] = []
      classDirs = sorted([directory for directory in splitDir.iterdir() if directory.is_dir()])
      for classIndex, classDir in enumerate(classDirs):
        imageFiles = (
          list(classDir.glob("*.jpg")) +
          list(classDir.glob("*.jpeg")) +
          list(classDir.glob("*.png")) +
          list(classDir.glob("*.JPG")) +
          list(classDir.glob("*.JPEG")) +
          list(classDir.glob("*.PNG"))
        )
        for imagePath in imageFiles:
          results = model.predict(str(imagePath), verbose=False)
          if (len(results) > 0 and hasattr(results[0], "probs")):
            predictedClass = int(results[0].probs.top1)
            allPreds.append(predictedClass)
            allGts.append(classIndex)
            if (exportFailures and predictedClass != classIndex):
              failureCases.append((imagePath, classIndex, predictedClass))
            try:
              probsData = results[0].probs.data
              predProbList = probsData.cpu().numpy().tolist()
            except Exception:
              predProbList = []
            allPredProbs.append(predProbList)
            gtProbList = [0.0] * len(predProbList)
            if (classIndex < len(gtProbList)):
              gtProbList[classIndex] = 1.0
            allGtProbs.append(gtProbList)
      if (len(allPreds) > 0 and len(allGts) > 0):
        cm = confusion_matrix(allGts, allPreds)
        weightedMetrics = ComputeWeightedMetricsFromCM(cm)
        classNames = [directory.name for directory in classDirs] if classDirs else [str(index) for index in
                                                                                    range(cm.shape[0])]
        perClassResultsDict = ComputePerClassMetrics(cm, classNames)
        eceValue = None
        if (computeEce and len(allPredProbs) > 0 and len(allPredProbs[0]) > 0):
          probArray = np.array(allPredProbs)
          labelArray = np.array(allGts)
          eceValue = ComputeECE(probArray, labelArray)
        failureCsv = None
        if (exportFailures):
          failureCsv = ExportFailureCases(runDir, split, failureCases, classNames)
        resultDict.update({
          "top1_accuracy": top1,
          "top5_accuracy": top5,
          "status"       : "success",
          **{field: float(value) for field, value in weightedMetrics.items()},
        })
        if (heavy):
          # Append per-class metrics into resultDict.
          resultDict.update({key: float(value) for key, value in perClassResultsDict.items()})
        if (eceValue is not None):
          resultDict["ece"] = float(eceValue)
        if (failureCsv):
          resultDict["failure_cases_csv"] = str(failureCsv)
        if (figuresDir):
          try:
            figsPath = runDir / figuresDir
            figsPath.mkdir(parents=True, exist_ok=True)
            PlotConfusionMatrix(
              cm,
              classNames,
              normalize=False,
              roundDigits=3,
              title="Confusion Matrix",
              cmap=plt.cm.Blues,
              display=False,
              save=True,
              fileName=str(figsPath / f"{split}_CM_{runDir.name}.pdf"),
              fontSize=15,
              annotate=True,
              figSize=(8, 8),
              colorbar=True,
              returnFig=False,
              dpi=720,
            )
            allPredProbsArray = np.array(allPredProbs)
            allGtProbsArray = np.array(allGtProbs)
            gtArgMax = np.argmax(allGtProbsArray, axis=1)
            PlotROCAUCCurve(
              gtArgMax,
              allPredProbsArray,
              classNames,
              areProbabilities=True,
              title="ROC Curve & AUC",
              figSize=(5, 5),
              cmap=None,
              display=False,
              save=heavy,
              fileName=str(figsPath / f"{split}_ROC_AUC_{runDir.name}.pdf"),
              fontSize=15,
              plotDiagonal=True,
              annotateAUC=True,
              showLegend=True,
              returnFig=False,
              dpi=720,
            )
            PlotPRCCurve(
              gtArgMax,
              allPredProbsArray,
              classNames,
              areProbabilities=True,
              title="PRC Curve",
              figSize=(5, 5),
              cmap=None,
              display=False,
              save=heavy,
              fileName=str(figsPath / f"{split}_PRC_{runDir.name}.pdf"),
              fontSize=15,
              annotateAvg=True,
              showLegend=True,
              returnFig=False,
              dpi=720,
            )
          except Exception as figError:
            print(f"  -> WARNING: Failed to save CM/AUC/PRC figures: {figError}", flush=True)
      else:
        print("  -> WARNING: No predictions collected during evaluation.", flush=True)
        resultDict.update({
          "top1_accuracy": top1,
          "top5_accuracy": top5,
          "status"       : "success_no_cm",
        })
    except Exception as cmError:
      print(f"  -> WARNING: Failed to compute confusion matrix: {cmError}", flush=True)
      resultDict.update({
        "top1_accuracy": top1,
        "top5_accuracy": top5,
        "status"       : f"success_no_cm: {cmError}",
      })
    return resultDict, None
  except Exception as error:
    resultDict["status"] = f"failed: {error}"
    return resultDict, str(error)


def main():
  """Main entry point for evaluation."""
  parser = argparse.ArgumentParser(description="Evaluate YOLO11 classification experiments and aggregate metrics.")
  parser.add_argument("--project", type=str, default="Experiments", help="Project directory containing runs.")
  parser.add_argument(
    "--subset", type=str, default="tuning", choices=["tuning", "runs", "all"],
    help="Which runs to evaluate."
  )
  parser.add_argument("--split", type=str, default="test", choices=["test", "val"],
                      help="Dataset split to evaluate on.")
  parser.add_argument(
    "--output", type=str, default="EvaluationResults.csv",
    help="Output CSV filename (written under project)."
  )
  parser.add_argument("--failFast", action="store_true", help="Stop on first failure.")
  parser.add_argument(
    "--figuresDir", type=str, default="EvaluationFigures",
    help="Directory to save CM/AUC/PRC figures (under each run)."
  )
  parser.add_argument(
    "--heavy", action="store_true",
    help="Enable heavy evaluation: per-class metrics, calibration curves, and figure saving."
  )
  parser.add_argument("--exportFailures", action="store_true", help="Export misclassified samples to CSV.")
  parser.add_argument("--ece", action="store_true", help="Compute Expected Calibration Error (ECE).")
  args = parser.parse_args()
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
    result, error = EvaluateRun(
      runDir,
      split=args.split,
      figuresDir=args.figuresDir,
      heavy=args.heavy,
      exportFailures=args.exportFailures,
      computeEce=args.ece,
    )
    allResults.append(result)
    if (error is not None):
      failures.append((runDir.name, error))
      print(f"  -> WARNING: {runDir.name}: {error}", flush=True)
      if (args.failFast):
        break
  resultsFrame = pd.DataFrame(allResults)
  # Normalize output path so files are written under the Step2 folder by default.
  outputCandidate = Path(args.output)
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
    "top_by_top1"   : (
      resultsFrame.sort_values("top1_accuracy", ascending=False).head(5).to_dict(orient="records")
      if ("top1_accuracy" in resultsFrame.columns) else []
    ),
  }
  summaryPath = projectStep / "EvaluationSummary.json"
  with open(summaryPath, "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=2)
  print(f"Summary written to: {summaryPath}", flush=True)
  if (("top1_accuracy" in resultsFrame.columns) and ("run_name" in resultsFrame.columns)):
    print("\nTop 5 by Top-1 Accuracy:", flush=True)
    topFive = resultsFrame.sort_values("top1_accuracy", ascending=False).head(5)
    topFiveList = topFive.to_dict(orient="records")
    for rank, row in enumerate(topFiveList, 1):
      print(f"  {rank}. {row['run_name']}: Top-1 Accuracy = {row['top1_accuracy']:.4f}", flush=True)
      for key, value in row.items():
        if ("Weighted" in key):
          print(f"       {key}: {value:.4f}", flush=True)


if (__name__ == "__main__"):
  main()
