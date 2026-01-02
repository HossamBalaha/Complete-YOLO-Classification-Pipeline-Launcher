import argparse, sys, json, pickle, shutil, os
from utils.LoggerConfigurator import ConfigureLogger

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from ultralytics import YOLO
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import HMB.StatisticalAnalysisHelper as sah
from HMB.PerformanceMetrics import CalculatePerformanceMetrics

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def LoadHyperparameters(hparamsJsonPath: Path, configName: str):
  """Load hyperparameters from hyperparameters.json based on config name."""
  with open(hparamsJsonPath, "r") as file:
    allConfigs = json.load(file)
  for config in allConfigs:
    if (config.get("name") == configName):
      print(f"Loaded hyperparameters for config: {configName}", flush=True)
      return config
  raise ValueError(f"Configuration '{configName}' not found in {hparamsJsonPath}")


def PerformMultiTrialEvaluation(
  modelPath: Path,
  datasetPath: Path,
  numTrials: int = 10,
  outputDir: Path = None,
  seed: int = None,
  trainSplitRatio: float = 0.8,
  epochs: int = 50,
  batchSize: int = None,
  modelArch: str = None,
  configName: str = None,
  hparamsJsonPath: Path = None,
):
  """Perform multiple trials with different random splits of the dataset. For each trial: train a new model on train split, evaluate on test split."""
  # Ensure outputs are stored in an organized Step_4 subdirectory.
  if (outputDir is None):
    outputDir = Path(datasetPath).parent / "Step4"
  else:
    outputDir = Path(outputDir) / "Step4"
  if (seed is None):
    seed = np.random.randint(0, 10000)
  if (modelArch is None):
    try:
      runPath = modelPath.parent.parent.parent
      if (runPath.name and "yolo" in runPath.name.lower()):
        runNameParts = runPath.name.split("_")
        if (len(runNameParts) > 0):
          modelNameCandidate = runNameParts[0]
          if ("yolo" in modelNameCandidate.lower()):
            modelArch = modelNameCandidate + ".pt"
      if (modelArch is None):
        print(f"Detecting model architecture from: {modelPath}", flush=True)
        tempModel = YOLO(str(modelPath), verbose=False)
        modelInfo = str(tempModel.model)
        if ("11l" in modelInfo or "11l" in modelPath.parent.parent.parent.name):
          modelArch = "yolo11l-cls.pt"
        elif ("11m" in modelInfo or "11m" in modelPath.parent.parent.parent.name):
          modelArch = "yolo11m-cls.pt"
        elif ("11s" in modelInfo or "11s" in modelPath.parent.parent.parent.name):
          modelArch = "yolo11s-cls.pt"
        else:
          modelArch = "yolo11s-cls.pt"
    except Exception as error:
      print(f"  Warning: Could not auto-detect model architecture: {error}", flush=True)
      print("  Using default: yolo11s-cls.pt", flush=True)
      modelArch = "yolo11s-cls.pt"
  if (batchSize is None):
    batchSize = 32
  print(f"\n{'=' * 80}", flush=True)
  print("MULTI-TRIAL EVALUATION WITH SEPARATE TRAINING AND TESTING", flush=True)
  print(f"{'=' * 80}\n", flush=True)
  print(f"Reference Model: {modelPath}", flush=True)
  print(f"Dataset: {datasetPath}", flush=True)
  print(f"Number of trials: {numTrials}", flush=True)
  print(f"Train/Test Split Ratio: {trainSplitRatio:.2f}/{1 - trainSplitRatio:.2f}", flush=True)
  print(f"Epochs per trial: {epochs}", flush=True)
  print(f"Batch size: {batchSize}", flush=True)
  print(f"Model architecture: {modelArch}", flush=True)
  print(f"Random seed: {seed}\n", flush=True)
  if (outputDir is None):
    outputDir = Path(datasetPath).parent / "MultiTrialResults_WithTraining"
  outputDir.mkdir(parents=True, exist_ok=True)
  print(f"Results will be saved to: {outputDir}\n", flush=True)
  print("Collecting all images for multi-trial cross-validation...", flush=True)
  allImages = []
  allLabels = []
  classNames = []
  classNameToIdx = {}
  datasetPath = Path(datasetPath)
  trainDir = datasetPath / "train"
  if (not trainDir.exists()):
    raise ValueError(f"Train directory not found: {trainDir}")
  classDirs = sorted([directory for directory in trainDir.iterdir() if directory.is_dir()])
  for classIdx, classDir in enumerate(classDirs):
    classNames.append(classDir.name)
    classNameToIdx[classDir.name] = classIdx
    imageFiles = (
      list(classDir.glob("*.jpg"))
      + list(classDir.glob("*.jpeg"))
      + list(classDir.glob("*.png"))
      + list(classDir.glob("*.JPG"))
      + list(classDir.glob("*.JPEG"))
      + list(classDir.glob("*.PNG"))
    )
    valDir = datasetPath / "val" / classDir.name
    testDir = datasetPath / "test" / classDir.name
    if (valDir.exists()):
      imageFiles.extend(
        list(valDir.glob("*.jpg"))
        + list(valDir.glob("*.jpeg"))
        + list(valDir.glob("*.png"))
        + list(valDir.glob("*.JPG"))
        + list(valDir.glob("*.JPEG"))
        + list(valDir.glob("*.PNG"))
      )
    if (testDir.exists()):
      imageFiles.extend(
        list(testDir.glob("*.jpg"))
        + list(testDir.glob("*.jpeg"))
        + list(testDir.glob("*.png"))
        + list(testDir.glob("*.JPG"))
        + list(testDir.glob("*.JPEG"))
        + list(testDir.glob("*.PNG"))
      )
    for imagePath in imageFiles:
      allImages.append(str(imagePath))
      allLabels.append(classIdx)
  allImages = np.array(allImages)
  allLabels = np.array(allLabels)
  print(f"Found {len(allImages)} total images across {len(classNames)} classes", flush=True)
  print(f"Classes: {classNames}", flush=True)
  print(f"Class distribution: {np.bincount(allLabels)}\n", flush=True)
  allTrialResults = []
  allTrialPredictions = []
  allTrialGroundTruths = []
  allTrialProbabilities = []
  trialModelPaths = []
  np.random.seed(seed)
  for trialIdx in range(numTrials):
    print(f"\n{'-' * 80}", flush=True)
    print(f"TRIAL {trialIdx + 1}/{numTrials}", flush=True)
    print(f"{'-' * 80}\n", flush=True)
    trainIndices, testIndices = train_test_split(
      np.arange(len(allImages)),
      test_size=1 - trainSplitRatio,
      stratify=allLabels,
      random_state=seed + trialIdx,
    )
    trialTrainImages = allImages[trainIndices]
    trialTrainLabels = allLabels[trainIndices]
    trialTestImages = allImages[testIndices]
    trialTestLabels = allLabels[testIndices]
    print(f"Train set: {len(trialTrainImages)} images, {np.bincount(trialTrainLabels)}", flush=True)
    print(f"Test set: {len(trialTestImages)} images, {np.bincount(trialTestLabels)}", flush=True)
    trialDataDir = outputDir / f"Trial_{trialIdx + 1:03d}" / "dataset"
    trialDataDir.mkdir(parents=True, exist_ok=True)
    for splitName in ["train", "val", "test"]:
      for className in classNames:
        (trialDataDir / splitName / className).mkdir(parents=True, exist_ok=True)
    print("\nPreparing training dataset for this trial...", flush=True)
    for imgIdx, (imagePath, label) in enumerate(zip(trialTrainImages, trialTrainLabels)):
      className = classNames[label]
      destination = trialDataDir / "train" / className / Path(imagePath).name
      try:
        shutil.copy(imagePath, destination)
      except Exception as error:
        print(f"  Warning: Could not copy {imagePath}: {error}", flush=True)
    print("Preparing testing dataset for this trial...", flush=True)
    for imgIdx, (imagePath, label) in enumerate(zip(trialTestImages, trialTestLabels)):
      className = classNames[label]
      destination = trialDataDir / "test" / className / Path(imagePath).name
      try:
        shutil.copy(imagePath, destination)
      except Exception as error:
        print(f"  Warning: Could not copy {imagePath}: {error}", flush=True)
    print("Creating validation dataset (copy of train)...", flush=True)
    for className in classNames:
      valSrcDir = trialDataDir / "train" / className
      valDstDir = trialDataDir / "val" / className
      for imageFile in valSrcDir.glob("*"):
        try:
          destination = valDstDir / imageFile.name
          shutil.copy(imageFile, destination)
        except Exception as error:
          print(f"  Warning: Could not copy {imageFile}: {error}", flush=True)
    trialYamlPath = trialDataDir / "dataset.yaml"
    trialYamlContent = f"""path: {trialDataDir}
train: train
val: val
test: test
nc: {len(classNames)}
names: {{{', '.join([f'{index}: {name}' for index, name in enumerate(classNames)])}}}
"""
    with open(trialYamlPath, "w") as file:
      file.write(trialYamlContent)
    print(f"Dataset YAML created: {trialYamlPath}", flush=True)
    print(f"\nTraining model for trial {trialIdx + 1}...", flush=True)
    trialModel = YOLO(modelArch, task="classify", verbose=False)

    hparams = {}

    if (configName and hparamsJsonPath):
      try:
        print(f"Loading hyperparameters for config: {configName}", flush=True)
        hparams = LoadHyperparameters(hparamsJsonPath, configName)
        # Remove metadata keys that are not valid arguments for Ultralytics' `train` API.
        # Hyperparameter entries in the JSON may contain fields like 'name' and 'active' used by the
        # pipeline for bookkeeping; these must not be forwarded to `YOLO.train` via **kwargs.
        for _k in ("name", "active", "description"):
          hparams.pop(_k, None)
        print(f"Hyperparameters loaded: {list(hparams.keys())}", flush=True)
      except Exception as error:
        print(f"  Warning: Could not load hyperparameters: {error}", flush=True)
        print("  Using default hyperparameters", flush=True)
    if (hparams):
      trainKwargs = {
        "data"     : str(trialDataDir),
        "epochs"   : epochs,
        "imgsz"    : 224,
        "project"  : str(outputDir / f"Trial_{trialIdx + 1:03d}"),
        "name"     : "training",
        "verbose"  : False,
        "augment"  : True,
        "optimizer": "AdamW",
        "cache"    : "ram",
        "workers"  : 4,
        "patience" : 20,
        "cos_lr"   : True,
        **hparams,
      }
    else:
      trainKwargs = {
        "data"         : str(trialDataDir),
        "epochs"       : epochs,
        "imgsz"        : 224,
        "batch"        : batchSize,
        "project"      : str(outputDir / f"Trial_{trialIdx + 1:03d}"),
        "name"         : "training",
        "verbose"      : False,
        "augment"      : True,
        "optimizer"    : "AdamW",
        "lr0"          : 0.01,
        "lrf"          : 0.2,
        "momentum"     : 0.937,
        "weight_decay" : 0.0005,
        "warmup_epochs": 3.0,
        "patience"     : 20,
        "cos_lr"       : True,
        "cache"        : "ram",
        "workers"      : 4,
        "degrees"      : 7.0,
        "translate"    : 0.15,
        "scale"        : 0.15,
        "shear"        : 1.0,
        "hsv_h"        : 0.02,
        "hsv_s"        : 0.7,
        "hsv_v"        : 0.4,
        "flipud"       : 0.0,
        "fliplr"       : 0.5,
        "mosaic"       : 0.0,
        "mixup"        : 0.1,
      }
    results = trialModel.train(**trainKwargs)
    print(f"Training completed for trial {trialIdx + 1}", flush=True)
    # Ensure the weights output folder exists where Ultralytics will save training weights.
    # Ultralytics saves to: <project>/<name>/weights, and we call training with project=outputDir/Trial_XXX and name="training".
    trialModelWeightsDir = outputDir / f"Trial_{trialIdx + 1:03d}" / "training" / "weights"
    # trialModelWeightsDir.mkdir(parents=True, exist_ok=True)
    trialBestModelPath = trialModelWeightsDir / "best.pt"
    if (not trialBestModelPath.exists()):
      raise FileNotFoundError(f"Best model not found for trial {trialIdx + 1}: {trialBestModelPath}")
    trialModelPaths.append(str(trialBestModelPath))
    print(f"Best model saved: {trialBestModelPath}", flush=True)
    print(f"\nRunning inference on test set ({len(trialTestImages)} images)...", flush=True)
    trialModel = YOLO(str(trialBestModelPath), task="classify", verbose=False)
    trialPreds = []
    trialGts = []
    trialProbs = []
    for imgIdx, imagePath in enumerate(trialTestImages):
      if ((imgIdx + 1) % 20 == 0 or imgIdx == 0):
        print(f"  Processing image {imgIdx + 1}/{len(trialTestImages)}...", flush=True)
      predictionResults = trialModel.predict(imagePath, verbose=False)
      if ((len(predictionResults) > 0) and hasattr(predictionResults[0], "probs")):
        predictedClass = int(predictionResults[0].probs.top1)
        try:
          probsData = predictionResults[0].probs.data
          predictedProbs = probsData.cpu().numpy().tolist()
        except Exception:
          predictedProbs = [0.0] * len(classNames)
        trialPreds.append(predictedClass)
        trialGts.append(trialTestLabels[imgIdx])
        trialProbs.append(predictedProbs)
    trialPreds = np.array(trialPreds)
    trialGts = np.array(trialGts)
    trialProbs = np.array(trialProbs)
    print(f"\nCompleted predictions for trial {trialIdx + 1}", flush=True)
    print(f"Predictions shape: {trialPreds.shape}", flush=True)
    print(f"Ground truths shape: {trialGts.shape}", flush=True)
    print(f"Probabilities shape: {trialProbs.shape}", flush=True)
    trialAccuracy = accuracy_score(trialGts, trialPreds)
    trialCM = confusion_matrix(trialGts, trialPreds)
    try:
      trialMetrics = CalculatePerformanceMetrics(trialCM, eps=1e-10, addWeightedAverage=True, addPerClass=False)
      weightedMetrics = {key: float(value) for key, value in trialMetrics.items() if key.startswith("Weighted")}
    except Exception:
      weightedMetrics = {}
    trialResult = {
      "trial"           : trialIdx + 1,
      "accuracy"        : float(trialAccuracy),
      "num_samples"     : len(trialPreds),
      "confusion_matrix": trialCM.tolist(),
      **weightedMetrics,
    }
    print(f"\nTrial {trialIdx + 1} Results:", flush=True)
    print(f"  Accuracy: {trialAccuracy:.4f} ({trialAccuracy * 100:.2f}%)", flush=True)
    if ("Weighted Average" in weightedMetrics):
      print(f"  Weighted Average: {weightedMetrics['Weighted Average']:.4f}", flush=True)
    allTrialResults.append(trialResult)
    allTrialPredictions.append(trialPreds)
    allTrialGroundTruths.append(trialGts)
    allTrialProbabilities.append(trialProbs)
  print(f"\n{'=' * 80}", flush=True)
  print("SUMMARY STATISTICS ACROSS ALL TRIALS", flush=True)
  print(f"{'=' * 80}\n", flush=True)
  accuracies = [record["accuracy"] for record in allTrialResults]
  weightedAvgs = [record.get("Weighted Average", 0.0) for record in allTrialResults]
  summaryStats = {
    "num_trials"           : numTrials,
    "num_samples_per_trial": len(allImages),
    "num_classes"          : len(classNames),
    "class_names"          : classNames,
    "seed"                 : seed,
    "accuracy"             : {
      "mean": float(np.mean(accuracies)),
      "std" : float(np.std(accuracies)),
      "min" : float(np.min(accuracies)),
      "max" : float(np.max(accuracies)),
      "all" : accuracies,
    },
    "weighted_average"     : {
      "mean": float(np.mean(weightedAvgs)),
      "std" : float(np.std(weightedAvgs)),
      "min" : float(np.min(weightedAvgs)),
      "max" : float(np.max(weightedAvgs)),
      "all" : weightedAvgs,
    },
  }
  print("Accuracy:", flush=True)
  print(f"  Mean: {summaryStats['accuracy']['mean']:.4f} ({summaryStats['accuracy']['mean'] * 100:.2f}%)", flush=True)
  print(f"  Std:  {summaryStats['accuracy']['std']:.4f}", flush=True)
  print(f"  Min:  {summaryStats['accuracy']['min']:.4f}", flush=True)
  print(f"  Max:  {summaryStats['accuracy']['max']:.4f}", flush=True)
  print("\nWeighted Average:", flush=True)
  print(f"  Mean: {summaryStats['weighted_average']['mean']:.4f}", flush=True)
  print(f"  Std:  {summaryStats['weighted_average']['std']:.4f}", flush=True)
  print(f"  Min:  {summaryStats['weighted_average']['min']:.4f}", flush=True)
  print(f"  Max:  {summaryStats['weighted_average']['max']:.4f}", flush=True)
  print(f"\n{'=' * 80}", flush=True)
  print("SAVING RESULTS", flush=True)
  print(f"{'=' * 80}\n", flush=True)
  summaryPath = outputDir / "SummaryStatistics.json"
  with open(summaryPath, "w") as file:
    json.dump(summaryStats, file, indent=2)
  print(f"\u2713 Summary statistics saved: {summaryPath}", flush=True)
  trialsPath = outputDir / "TrialResults.json"
  with open(trialsPath, "w") as file:
    json.dump(allTrialResults, file, indent=2)
  print(f"\u2713 Trial results saved: {trialsPath}", flush=True)
  predsPath = outputDir / "AllPredictions.npy"
  np.save(predsPath, np.array(allTrialPredictions))
  print(f"\u2713 Predictions saved: {predsPath}", flush=True)
  gtsPath = outputDir / "AllGroundTruths.npy"
  np.save(gtsPath, np.array(allTrialGroundTruths))
  print(f"\u2713 Ground truths saved: {gtsPath}", flush=True)
  probsPath = outputDir / "AllProbabilities.npy"
  np.save(probsPath, np.array(allTrialProbabilities))
  print(f"\u2713 Probabilities saved: {probsPath}", flush=True)
  picklePath = outputDir / "CompleteResults.pkl"
  pickleData = {
    "summary"      : summaryStats,
    "trial_results": allTrialResults,
    "predictions"  : np.array(allTrialPredictions),
    "ground_truths": np.array(allTrialGroundTruths),
    "probabilities": np.array(allTrialProbabilities),
    "model_path"   : str(modelPath),
    "dataset_path" : str(datasetPath),
  }
  with open(picklePath, "wb") as file:
    pickle.dump(pickleData, file)
  print(f"\u2713 Complete results saved: {picklePath}", flush=True)
  summaryDF = pd.DataFrame(allTrialResults)
  csvPath = outputDir / "TrialResults.csv"
  summaryDF.to_csv(csvPath, index=False)
  print(f"\u2713 Trial results CSV saved: {csvPath}", flush=True)
  metricsCSVPath = GenerateWeightedMetricsCSV(allTrialResults, outputDir)
  print(f"\u2713 Weighted metrics CSV saved: {metricsCSVPath}", flush=True)
  dataSah, namesSah, metricsSah = sah.ExtractDataFromSummaryFile(metricsCSVPath)
  print("\nWeighted Metrics Summary Table:", flush=True)
  print("Names:", namesSah, flush=True)
  print("Metrics:", metricsSah, flush=True)
  for record in dataSah:
    print(record, flush=True)
  print("\nGenerating performance plots...", flush=True)
  sah.PlotMetrics(
    dataSah, namesSah, metricsSah,
    factor=4,
    keyword="ModelPerformance",
    dpi=300,
    xTicksRotation=30,
    whichToPlot=[],
    fontSize=12,
    showFigures=False,
    storeInsideNewFolder=True,
    newFolderName=os.path.join(outputDir, "PerformancePlots"),
    noOfPlotsPerRow=3,
    cmap="plasma",
    differentColors=True,
    fixedTicksColors=True,
    fixedTicksColor="black",
    extension=".pdf",
  )
  print("\u2713 Performance plots generated.", flush=True)
  print("\nGenerating statistical analysis report...", flush=True)
  overallReport = []
  for metric in metricsSah:
    for index, data in enumerate(dataSah):
      report = sah.StatisticalAnalysis(
        data[metric]["Trials"],
        hypothesizedMean=data[metric]["Mean"],
        secondMetricList=None,
      )
      report["Type"] = namesSah[index]
      report["Metric"] = metric
      overallReport.append(report)
  reportDF = pd.DataFrame(overallReport)
  reportCsvPath = outputDir / "StatisticalAnalysisReport.csv"
  reportDF.to_csv(reportCsvPath, index=False)
  print(f"\u2713 Statistical analysis report saved: {reportCsvPath}", flush=True)
  print(f"\n{'=' * 80}", flush=True)
  print("MULTI-TRIAL EVALUATION COMPLETE!", flush=True)
  print(f"{'=' * 80}\n", flush=True)
  return {
    "summary"   : summaryStats,
    "results"   : allTrialResults,
    "output_dir": str(outputDir),
  }


def GenerateWeightedMetricsCSV(allTrialResults: list, outputDir: Path):
  """Generate a CSV file containing weighted metrics from all trials."""
  metricColumns = [
    "Weighted Precision",
    "Weighted Recall",
    "Weighted F1",
    "Weighted Accuracy",
    "Weighted Specificity",
    "Weighted Average",
  ]
  columnNames = [col.replace("Weighted ", "") for col in metricColumns]
  csvData = []
  csvData.append(["Metric"] * len(columnNames))
  for trialResult in allTrialResults:
    rowData = []
    for metricCol in metricColumns:
      metricValue = trialResult.get(metricCol, 0.0)
      rowData.append(float(metricValue))
    csvData.append(rowData)
  metricsDF = pd.DataFrame(csvData, columns=columnNames)
  csvPath = outputDir / "WeightedMetrics.csv"
  metricsDF.to_csv(csvPath, index=False)
  print("\nWeighted Metrics Report:", flush=True)
  print(f"{metricsDF.to_string(index=False)}", flush=True)
  return csvPath


def GetTop1ModelFromEvaluation(evaluationCsv: Path):
  """Load evaluation results CSV and extract the top-1 model path, architecture, and batch size."""
  print(f"Loading evaluation results from: {evaluationCsv}", flush=True)
  dataFrame = pd.read_csv(evaluationCsv)
  if ("Weighted Average" not in dataFrame.columns):
    raise ValueError("'Weighted Average' column not found in evaluation results!")
  if ("run_name" not in dataFrame.columns):
    raise ValueError("'run_name' column not found in evaluation results!")
  if ("model" not in dataFrame.columns):
    raise ValueError("'model' column not found in evaluation results!")
  if ("batch" not in dataFrame.columns):
    raise ValueError("'batch' column not found in evaluation results!")
  successfulRuns = dataFrame[dataFrame["status"] == "success"]
  if (len(successfulRuns) == 0):
    raise ValueError("No successful runs found in evaluation results!")
  bestIdx = successfulRuns["Weighted Average"].idxmax()
  bestRun = successfulRuns.loc[bestIdx]
  runName = bestRun["run_name"]
  weightedAvg = bestRun["Weighted Average"]
  top1Acc = bestRun.get("top1_accuracy", 0.0)
  modelArch = bestRun["model"]
  batchSize = int(bestRun["batch"])
  configName = None
  if ("_" in runName):
    configName = runName.split("_", 1)[1]
  print("\nTop-1 Model Found:", flush=True)
  print(f"  Run: {runName}", flush=True)
  print(f"  Config: {configName}", flush=True)
  print(f"  Weighted Average: {weightedAvg:.4f}", flush=True)
  print(f"  Top-1 Accuracy: {top1Acc:.4f}", flush=True)
  print(f"  Model Architecture: {modelArch}", flush=True)
  print(f"  Batch Size: {batchSize}", flush=True)
  # Attempt to robustly locate the run's weights file. Evaluation CSV may be
  # stored under a step-specific folder (e.g., Project/Step2/EvaluationResults.csv),
  # while runs are typically under Step1 or Tuning subfolders. Walk ancestors and
  # look into Step* folders to find the run.
  startDir = evaluationCsv.parent

  def find_weights_for_run(name: str, start: Path, max_ancestors: int = 6) -> Optional[Path]:
    # Walk up the directory tree up to max_ancestors ancestors.
    current = start
    checked = set()
    for depth, ancestor in enumerate([current] + list(current.parents)[:max_ancestors]):
      try:
        # Common locations: ancestor/Tuning/runName/weights/best.pt
        candidates = [ancestor / "Tuning" / name, ancestor / name]
        # Also check Step* subfolders under ancestor
        for stepFolder in [d for d in ancestor.iterdir() if d.is_dir() and d.name.startswith("Step")]:
          candidates.append(stepFolder / "Tuning" / name)
          candidates.append(stepFolder / name)
        for cand in candidates:
          if cand.exists() and cand.is_dir():
            weightsDir = cand / "weights"
            # Prefer best.pt > last.pt > any .pt
            if (weightsDir.exists() and weightsDir.is_dir()):
              best = weightsDir / "best.pt"
              if best.exists():
                return best
              last = weightsDir / "last.pt"
              if last.exists():
                return last
              for p in weightsDir.glob("*.pt"):
                return p
        # As a fallback, search for a matching weights file via rglob in the ancestor
        pattern = f"**/{name}/weights/best.pt"
        for p in ancestor.rglob(pattern):
          return p
        # also accept any .pt under a matching run folder
        pattern_any = f"**/{name}/weights/*.pt"
        for p in ancestor.rglob(pattern_any):
          return p
      except Exception:
        continue
    return None

  modelPath = find_weights_for_run(runName, startDir)
  if (modelPath is None):
    raise FileNotFoundError(f"Model weights not found for run '{runName}' starting from {startDir}")
  print(f"  Model Path: {modelPath}\n", flush=True)
  return modelPath, modelArch, batchSize, configName


def CopyBestCheckpoint(modelPath: Path, projectDir: Path) -> Optional[Path]:
  """Copy best checkpoint to project root for convenience."""
  if (not modelPath.exists()):
    return None
  dest = projectDir / "best.pt"
  try:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(modelPath, dest)
    print(f"Promoted best checkpoint to: {dest}", flush=True)
    return dest
  except Exception as error:
    print(f"Warning: could not copy best checkpoint: {error}", flush=True)
    return None


def ReevaluateOnly(modelPath: Path, datasetPath: Path, outputDir: Path):
  """Skip retraining; just run evaluation on provided weights."""
  print("Re-evaluating existing best weights without retraining...", flush=True)
  model = YOLO(str(modelPath), task="classify", verbose=False)
  metrics = model.val(data=str(datasetPath), split="test", verbose=False)
  top1 = float(getattr(metrics, "top1", 0.0))
  top5 = float(getattr(metrics, "top5", 0.0))
  summary = {"top1": top1, "top5": top5}
  outputDir.mkdir(parents=True, exist_ok=True)
  with open(outputDir / "Reevaluation.json", "w") as file:
    json.dump(summary, file, indent=2)
  print(f"Re-evaluation complete. Top1={top1:.4f}, Top5={top5:.4f}", flush=True)
  return summary


def Main():
  """Perform multiple trials using top-1 model from evaluation results."""
  parser = argparse.ArgumentParser(
    description="Perform multiple trials with different data splits using top-1 model from evaluation results.")
  parser.add_argument(
    "--evalCsv", type=str, default="Experiments/EvaluationResults.csv",
    help="Path to evaluation results CSV file."
  )
  parser.add_argument(
    "--dataset", type=str, default="IQ-OTHNCCD-YOLO",
    help="Path to dataset directory (containing test/ folder)."
  )
  parser.add_argument(
    "--numTrials", type=int, default=10,
    help="Number of trials to perform with different splits (default: 10)."
  )
  parser.add_argument(
    "--output", type=str, default=None,
    help="Output directory for trial results (default: auto-generated under model directory)."
  )
  parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42).")
  parser.add_argument(
    "--trainSplit", type=float, default=0.8,
    help="Ratio of data to use for training (default: 0.8 = 80% train, 20% test)."
  )
  parser.add_argument(
    "--epochs", type=int, default=50,
    help="Number of epochs to train each trial model (default: 50)."
  )
  parser.add_argument(
    "--batchSize", type=int, default=None,
    help="Batch size for training (default: from best evaluation record)."
  )
  parser.add_argument(
    "--hparams", type=str, default="hyperparameters.json",
    help="Path to hyperparameters.json file (default: hyperparameters.json)."
  )
  parser.add_argument(
    "--reevalOnly", action="store_true",
    help="Skip retraining; only re-evaluate existing best weights (fast path)."
  )
  args = parser.parse_args()
  evalCsvPath = Path(args.evalCsv)
  datasetPath = Path(args.dataset)
  outputDir = Path(args.output) if (args.output) else None
  hparamsJsonPath = Path(args.hparams)
  if (not evalCsvPath.exists()):
    print(f"ERROR: Evaluation CSV not found: {evalCsvPath}", flush=True)
    sys.exit(1)
  if (args.reevalOnly):
    modelPath, modelArch, batchSize, configName = GetTop1ModelFromEvaluation(evalCsvPath)
    ReevaluateOnly(modelPath, datasetPath, outputDir or (evalCsvPath.parent / "Reevaluation"))
    CopyBestCheckpoint(modelPath, evalCsvPath.parent)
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
      seed=args.seed,
      trainSplitRatio=args.trainSplit,
      epochs=args.epochs,
      batchSize=batchSize,
      modelArch=modelArch,
      configName=configName,
      hparamsJsonPath=hparamsJsonPath,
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


if (__name__ == "__main__"):
  Main()
