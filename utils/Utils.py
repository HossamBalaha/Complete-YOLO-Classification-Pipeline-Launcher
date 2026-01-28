import json, os, shutil, random, time, yaml, sys, torch, hashlib, pickle, matplotlib, pathlib, re
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
from collections import Counter
from PIL import Image
from datetime import datetime, timezone
from typing import Optional, Dict, List, Tuple, Any
from sklearn.cluster import KMeans
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import torchvision.transforms as T
from torchvision.models import resnet18
from utils.SimpleUtils import *
from HMB.Utils import *
from HMB.YOLOHelper import *
from HMB.ImagesHelper import *
from HMB.PlotsHelper import *
from HMB.PerformanceMetrics import *
import HMB.StatisticalAnalysisHelper as sah

COLORS = [
  "orange", "tab:blue", "tab:green", "tab:red", "tab:purple", "tab:brown",
  "tab:pink", "tab:gray", "tab:olive", "tab:cyan", "gold", "lime", "teal",
  "navy", "maroon", "coral", "darkgreen", "darkblue", "darkred", "darkorange"
]
# Shuffle colors to avoid similar adjacent colors in plots.
random.shuffle(COLORS)


def Step1PerformComprehensiveTuning(
  projectBase: Path,  # Base path for saving tuning results.
  datasetDir,  # Path to dataset directory for training/validation.
  modelsFilePath,  # Optional path to models list file.
  externalHparams=None,  # Optional list of hyperparameter sets to use.
  includeInactive=False,  # Whether to include inactive hyperparameter sets.
  resume=False,  # Whether to resume from previous tuning progress.
  maxExperiments=None,  # Maximum number of experiments to run (random subset).
  tuneEpochs=30,  # Number of epochs to use for each tuning experiment.
  imgsz=640,  # Image size to use for tuning.
  savePredictions=False,  # Whether to save predictions on validation set for each experiment.
  defaultModels=[],  # Default model list kept for backward compatibility.
):
  # Print a visual separator and title for the tuning stage.
  print("\n" + "=" * 80)
  print("COMPREHENSIVE MODEL AND HYPERPARAMETER TUNING")
  print("=" * 80 + "\n")
  modelsToTest = defaultModels

  # Attempt to load models list from file specified by CLI (--modelsFile).
  # If loading fails or file is missing/invalid, fall back to the hard-coded defaults.
  try:
    if (modelsFilePath is not None):
      loadedModels = LoadModelsList(modelsFilePath)
      if (loadedModels and isinstance(loadedModels, list) and (len(loadedModels) > 0)):
        modelsToTest = loadedModels
        print(f"Using models from file: {modelsFilePath} (count={len(modelsToTest)})")
      else:
        print(f"Using default model list (file not usable or empty): {modelsFilePath}")
  except Exception as e:
    print(f"Warning: Could not load models file: {e}. Using defaults.")

  # Determine hyperparameter sets to use for tuning.
  if ((externalHparams is not None) and isinstance(externalHparams, list) and (len(externalHparams) > 0)):
    hyperparameterSets = externalHparams
    print(f"Using external hyperparameters from file. Count: {len(hyperparameterSets)}")
  else:
    hyperparameterSets = [DEFAULT_YOLO_HPARAMS]

  # Filter hyperparameter sets by "active" flag unless user requested to include inactive sets.
  if (includeInactive):
    print("Including inactive hyperparameter sets due to --includeInactive flag.")
  else:
    filteredHparams = []
    for hp in hyperparameterSets:
      try:
        if (bool(hp.get("active", False))):
          filteredHparams.append(hp)
      except Exception:
        continue
    if (len(filteredHparams) == 0):
      # No active hyperparameters found; warn and fall back to using all provided sets.
      print("Warning: No active hyperparameter sets found. Falling back to all sets (none are marked active).")
    else:
      hyperparameterSets = filteredHparams

  allResults = []
  totalPossibleExperiments = len(modelsToTest) * len(hyperparameterSets)
  allCombinations = [(modelName, hparams) for modelName in modelsToTest for hparams in hyperparameterSets]
  projectBase.mkdir(parents=True, exist_ok=True)
  progressPath = projectBase / "TuningProgress.json"
  completedExperiments = set()

  # If resuming, load progress file and populate completed experiments.
  if (resume and progressPath.exists()):
    try:
      with open(progressPath, "r", encoding="utf-8") as file:
        progressData = json.load(file)
      for experiment in progressData.get("experiments", []):
        if (experiment.get("Completed", False)):
          experimentId = f"{experiment['model']}_{experiment['HyperparamsName']}"
          completedExperiments.add(experimentId)
          if ("Result" in experiment):
            allResults.append(experiment["Result"])
      print(f"Resume mode: Loaded {len(completedExperiments)} completed experiments from {progressPath}")
      print("Completed experiments will be skipped.\n")
    except Exception as error:
      print(f"Warning: Could not load progress file: {error}")
      print("Starting fresh tuning run.\n")
      completedExperiments = set()

  # If a limit on experiments was provided, randomly select a subset.
  if ((maxExperiments is not None) and (maxExperiments > 0)):
    maxExperiments = min(maxExperiments, len(allCombinations))
    if (maxExperiments < len(allCombinations)):
      print(f"Limiting experiments: {maxExperiments} out of {len(allCombinations)} possible.")
      selectedIndices = np.random.choice(len(allCombinations), size=maxExperiments, replace=False)
      allCombinations = [allCombinations[index] for index in selectedIndices]
    totalExperimentsToRun = maxExperiments
  else:
    totalExperimentsToRun = len(allCombinations)

  currentExperiment = 0
  skippedExperiments = 0
  print(f"Models to test: {len(modelsToTest)}")
  print(f"Hyperparameter sets: {len(hyperparameterSets)}")
  print(f"Total possible experiments: {totalPossibleExperiments}")
  print(f"Total experiments to run: {totalExperimentsToRun}")
  if (resume and (len(completedExperiments) > 0)):
    print(f"Previously completed experiments: {len(completedExperiments)}")
  print(f"Epochs per experiment: {tuneEpochs}")

  # Print overall separators before starting experiments.
  print("\n" + "=" * 80 + "\n")

  for modelName, hparams in allCombinations:
    currentExperiment += 1
    experimentId = f"{modelName}_{hparams['name']}"
    if (experimentId in completedExperiments):
      skippedExperiments += 1
      print(
        f"Skipping experiment {currentExperiment}/{totalExperimentsToRun} (already completed): {experimentId}",
        flush=True,
      )
      continue

    print("\n" + "-" * 80)
    print(f"Experiment {currentExperiment}/{totalExperimentsToRun}")
    print(f"Model: {modelName}")
    print(f"Hyperparameters: {hparams['name']}")
    print(f"{'-' * 80}\n")
    startTime = time.time()
    try:
      model = YOLO(modelName, task="classify", verbose=False)
      experimentName = f"{modelName.replace('.pt', '')}_{hparams['name']}"
      # IMPORTANT: for classification Ultralytics expects the dataset directory (containing train/val/test), not the YAML file.
      model.train(
        data=datasetDir,
        epochs=tuneEpochs,
        imgsz=imgsz,
        batch=hparams["batch"],
        project=projectBase,
        name=f"Tuning/{experimentName}",
        verbose=False,
        augment=True,
        optimizer=hparams["optimizer"],
        lr0=hparams["lr0"],
        lrf=hparams["lrf"],
        momentum=hparams["momentum"],
        weight_decay=hparams["weight_decay"],
        warmup_epochs=hparams["warmup_epochs"],
        patience=20,
        cos_lr=True,
        cache="ram",
        workers=1,
        degrees=hparams.get("degrees", 0.0),
        translate=hparams.get("translate", 0.0),
        scale=hparams.get("scale", 0.0),
        shear=hparams.get("shear", 0.0),
        hsv_h=hparams.get("hsv_h", 0.0),
        hsv_s=hparams.get("hsv_s", 0.0),
        hsv_v=hparams.get("hsv_v", 0.0),
        flipud=hparams.get("flipud", 0.0),
        fliplr=hparams.get("fliplr", 0.0),
        mosaic=hparams.get("mosaic", 0.0),
        mixup=hparams.get("mixup", 0.0),
      )

      duration = time.time() - startTime
      metrics = model.val(split="test", verbose=False)
      top1Accuracy = float(metrics.top1)
      top5Accuracy = float(metrics.top5)

      storageDir = projectBase / "Tuning" / experimentName

      resultDict = {
        "experiment"     : currentExperiment,
        "model"          : modelName,
        "HyperparamsName": hparams["name"],
        "lr0"            : hparams["lr0"],
        "lrf"            : hparams["lrf"],
        "momentum"       : hparams["momentum"],
        "weight_decay"   : hparams["weight_decay"],
        "warmup_epochs"  : hparams["warmup_epochs"],
        "batch"          : hparams["batch"],
        "Top1Accuracy"   : top1Accuracy,
        "Top5Accuracy"   : top5Accuracy,
        "DurationSeconds": duration,
        "status"         : "success",
        **EvaluatePredictPlotSubset(
          datasetDir, model, subset="test", prefix="Test",
          storageDir=str(storageDir / "TestFigures")
        )[1],
        **EvaluatePredictPlotSubset(
          datasetDir, model, subset="train", prefix="Train",
          storageDir=str(storageDir / "TrainFigures")
        )[1],
        **EvaluatePredictPlotSubset(
          datasetDir, model, subset="val", prefix="Val",
          storageDir=str(storageDir / "ValFigures")
        )[1],
      }

      # Print a result separator.
      print("\n" + "=" * 80)
      print(f"RESULTS - Experiment {currentExperiment}")
      print("=" * 80)
      print(f"Model: {modelName}")
      print(f"Hyperparameters: {hparams['name']}")
      print(f"Top-1 Accuracy: {top1Accuracy:.4f} ({top1Accuracy * 100:.2f}%)")
      print(f"Top-5 Accuracy: {top5Accuracy:.4f} ({top5Accuracy * 100:.2f}%)")
      print(f"Duration: {duration:.1f} seconds ({duration / 60:.1f} minutes)")
      print("=" * 80 + "\n")

      # Create another file to stores the predictions and probabilities for further analysis if needed.
      if (savePredictions):
        # Collect predictions for the whole prepared dataset recursively.
        predictionsDir = projectBase / "Tuning" / experimentName
        predictionsDir.mkdir(parents=True, exist_ok=True)
        EvaluatePredictPlotSubset(
          datasetDir,
          model,
          subset="all",
          prefix="All",
          storageDir=str(predictionsDir),
          eps=1e-10,
        )
        print(f"Predictions saved in: {predictionsDir}")

    except Exception as tuningError:
      duration = time.time() - startTime
      resultDict = {
        "experiment"          : currentExperiment,
        "model"               : modelName,
        "HyperparamsName"     : hparams["name"],
        "lr0"                 : hparams["lr0"],
        "lrf"                 : hparams["lrf"],
        "momentum"            : hparams["momentum"],
        "weight_decay"        : hparams["weight_decay"],
        "warmup_epochs"       : hparams["warmup_epochs"],
        "batch"               : hparams["batch"],
        "Top1Accuracy"        : 0.0,
        "Top5Accuracy"        : 0.0,
        "DurationSeconds"     : duration,
        "status"              : f"failed: {tuningError}",
        "Weighted Precision"  : 0.0,
        "Weighted Recall"     : 0.0,
        "Weighted F1"         : 0.0,
        "Weighted Accuracy"   : 0.0,
        "Weighted Specificity": 0.0,
        "Weighted BAC"        : 0.0,
        "Weighted Average"    : 0.0,
      }
      print(f"\nERROR in experiment {currentExperiment}: {tuningError}\n")
    allResults.append(resultDict)

    try:
      progressData = {
        "LastUpdated"            : time.strftime("%Y-%m-%d %H:%M:%S"),
        "TotalExperimentsPlanned": totalExperimentsToRun,
        "CompletedCount"         : len(allResults),
        "SkippedCount"           : skippedExperiments,
        "experiments"            : [],
      }

      for result in allResults:
        experimentId = f"{result['model']}_{result['HyperparamsName']}"
        progressData["experiments"].append({
          "ExperimentID"   : experimentId,
          "model"          : result["model"],
          "HyperparamsName": result["HyperparamsName"],
          "Completed"      : True,
          "Result"         : result,
        })

      with open(progressPath, "w", encoding="utf-8") as file:
        json.dump(progressData, file, indent=2)
      print(f"Progress saved: {len(allResults)}/{totalExperimentsToRun} experiments completed")
    except Exception as saveError:
      print(f"Warning: Could not save progress: {saveError}")

  resultsFrame = pd.DataFrame(allResults)
  resultsPath = projectBase / "TuningResults.csv"
  resultsFrame.to_csv(resultsPath, index=False)
  print(f"\nResults saved to: {resultsPath}")

  successfulResults = resultsFrame[resultsFrame["status"] == "success"]
  # If we have successful runs, select the best configuration and save it.
  if (len(successfulResults) > 0):
    bestIndex = successfulResults["Top1Accuracy"].idxmax()
    bestResult = successfulResults.loc[bestIndex]
    # Print the best configuration summary.
    print("\n" + "=" * 80)
    print("BEST CONFIGURATION FOUND")
    print("=" * 80)
    print(f"Model: {bestResult['model']}")
    print(f"Hyperparameters: {bestResult['HyperparamsName']}")
    print(f"Top-1 Accuracy: {bestResult['Top1Accuracy']:.4f} ({bestResult['Top1Accuracy'] * 100:.2f}%)")
    print(f"Top-5 Accuracy: {bestResult['Top5Accuracy']:.4f} ({bestResult['Top5Accuracy'] * 100:.2f}%)")
    print(f"Duration: {bestResult['durationSeconds']:.1f} seconds")
    print("\nHyperparameters:")
    print(f"  - Learning Rate (lr0): {bestResult['lr0']}")
    print(f"  - Final LR Fraction (lrf): {bestResult['lrf']}")
    print(f"  - Momentum: {bestResult['momentum']}")
    print(f"  - Weight Decay: {bestResult['weight_decay']}")
    print(f"  - Warmup Epochs: {bestResult['warmup_epochs']}")
    print(f"  - Batch Size: {int(bestResult['batch'])}")
    print(f"  - Degrees: {bestResult.get('degrees', 0.0)}")
    print(f"  - Translate: {bestResult.get('translate', 0.0)}")
    print(f"  - Scale: {bestResult.get('scale', 0.0)}")
    print(f"  - Shear: {bestResult.get('shear', 0.0)}")
    print(f"  - HSV Hue: {bestResult.get('hsv_h', 0.0)}")
    print(f"  - HSV Saturation: {bestResult.get('hsv_s', 0.0)}")
    print(f"  - HSV Value: {bestResult.get('hsv_v', 0.0)}")
    print(f"  - Flip Up-Down: {bestResult.get('flipud', 0.0)}")
    print(f"  - Flip Left-Right: {bestResult.get('fliplr', 0.0)}")
    print(f"  - Mosaic: {bestResult.get('mosaic', 0.0)}")
    print(f"  - Mixup: {bestResult.get('mixup', 0.0)}")
    print("=" * 80 + "\n")

    # Persist the best configuration to a CamelCase filename.
    bestConfigPath = projectBase / "BestConfiguration.json"
    bestConfig = {
      "model"          : bestResult["model"],
      "HyperparamsName": bestResult["HyperparamsName"],
      "Top1Accuracy"   : float(bestResult["Top1Accuracy"]),
      "Top5Accuracy"   : float(bestResult["Top5Accuracy"]),
      "hyperparameters": {
        "lr0"          : float(bestResult["lr0"]),
        "lrf"          : float(bestResult["lrf"]),
        "momentum"     : float(bestResult["momentum"]),
        "weight_decay" : float(bestResult["weight_decay"]),
        "warmup_epochs": float(bestResult["warmup_epochs"]),
        "batch"        : int(bestResult["batch"]),
        "degrees"      : float(bestResult.get("degrees", 0.0)),
        "translate"    : float(bestResult.get("translate", 0.0)),
        "scale"        : float(bestResult.get("scale", 0.0)),
        "shear"        : float(bestResult.get("shear", 0.0)),
        "hsv_h"        : float(bestResult.get("hsv_h", 0.0)),
        "hsv_s"        : float(bestResult.get("hsv_s", 0.0)),
        "hsv_v"        : float(bestResult.get("hsv_v", 0.0)),
        "flipud"       : float(bestResult.get("flipud", 0.0)),
        "fliplr"       : float(bestResult.get("fliplr", 0.0)),
        "mosaic"       : float(bestResult.get("mosaic", 0.0)),
        "mixup"        : float(bestResult.get("mixup", 0.0)),
      },
    }
    with open(bestConfigPath, "w", encoding="utf-8") as file:
      json.dump(bestConfig, file, indent=2)
    print(f"Best configuration saved to: {bestConfigPath}")
    print(f"\n{'=' * 80}")
    print("TOP 5 CONFIGURATIONS")
    print(f"{'=' * 80}")
    topResults = successfulResults.nlargest(5, "Top1Accuracy")
    for rank, (_, row) in enumerate(topResults.iterrows(), 1):
      print(f"\n{rank}. {row['model']} - {row['HyperparamsName']}")
      print(f"   Top-1 Accuracy: {row['Top1Accuracy'] * 100:.2f}%")
      print(f"   Top-5 Accuracy: {row['Top5Accuracy'] * 100:.2f}%")
    print(f"\n{'=' * 80}\n")
    return bestConfig
  else:
    print("\nERROR: No successful experiments completed!")
    return None


def Step2EvaluateRun(
  runDir: Path,
  split: str = "test",
  figuresDir: str = "EvaluationFigures",
  heavy: bool = False,
  exportFailures: bool = False,
  computeEce: bool = False
) -> Tuple[Dict, Optional[str]]:
  '''Evaluate a single run directory and return metrics.'''
  resultDict: Dict = {
    "runName": runDir.name,
    "runPath": str(runDir),
    "status" : "pending",
  }
  argsYaml = LoadArgsYaml(runDir)
  for key in ["model", "data", "epochs", "imgsz", "optimizer", "patience", "cos_lr"] + MAPPING_KEYS:
    if (key in argsYaml):
      resultDict[key] = argsYaml[key]
  weightsPath = SelectWeights(runDir)
  if (weightsPath is None):
    resultDict["status"] = "failed: missing weights"
    return resultDict, "missingWeights"
  dataPath = argsYaml.get("data")
  if (not dataPath):
    defaultDataset = Path("Dataset-YOLO")
    dataPath = str(defaultDataset) if (defaultDataset.exists()) else None
  if (not dataPath):
    resultDict["status"] = "failed: dataset path unknown"
    return resultDict, "missingData"
  if (not os.path.exists(str(dataPath))):
    resultDict["status"] = "failed: dataset path not found"
    return resultDict, "dataPathNotFound"

  try:
    print(f"\nEvaluating run: {runDir.name} on split: {split}")
    print(f"  - Weights: {weightsPath} (is existing: {Path(weightsPath).exists()})")
    model = YOLO(Path(weightsPath), task="classify", verbose=False)
    metrics = model.val(data=str(dataPath), split=split, verbose=False, save=False, save_txt=False, save_conf=False)
    top1 = float(getattr(metrics, "top1", 0.0))
    top5 = float(getattr(metrics, "top5", 0.0))
    try:
      os.makedirs(runDir / figuresDir, exist_ok=True)
      (storageFilePath, weightedMetrics, allPredsIndices,
       allGtsIndices, allPredsProbs, allPredsConfidences,
       predictionsRecords, classNames, cm) = EvaluatePredictPlotSubset(
        str(dataPath),
        model,
        subset=split,
        prefix=split.capitalize(),
        storageDir=str(runDir / figuresDir),
        heavy=heavy,
        computeECE=computeEce,
        exportFailureCases=exportFailures,
        eps=1e-10,
      )

      resultDict.update({
        "Top1Accuracy": top1,
        "Top5Accuracy": top5,
        **weightedMetrics,
        "status"      : "success",
      })
    except Exception as cmError:
      print(f"  -> WARNING: Failed to compute confusion matrix: {cmError}")
      resultDict.update({
        "Top1Accuracy": top1,
        "Top5Accuracy": top5,
        "status"      : f"success_no_cm: {cmError}",
      })
    return resultDict, None
  except Exception as error:
    resultDict["status"] = f"failed: {error}"
    return resultDict, str(error)


def Step3PrepareAndPlotBubble(
  evaluationCsv: Path,
  outputPath: Optional[Path] = None,
  figureSize: Tuple[int, int] = (12, 12),
  dpiValue: int = 300,
  targetColumn: str = "Weighted Average",
) -> bool:
  r'''
  Step 3: Load evaluation results, extract metadata, and generate a bubble plot.

  This function prepares the data by extracting model size and config name from 'runName',
  then delegates plotting to GenerateGenericBubblePlot.

  Parameters:
    evaluationCsv (Path): Path to the evaluation CSV file.
    outputPath (Path|None): Optional override for output plot path.
    figureSize (tuple): Figure dimensions.
    dpiValue (int): DPI for output images.
    targetColumn (str): Column to use for x-axis (performance metric).

  Returns:
    bool: True if successful, False otherwise.
  '''

  # Load data.
  df = pd.read_csv(evaluationCsv)
  if (targetColumn not in df.columns):
    print(f"ERROR: '{targetColumn}' column not found in CSV.")
    print("Available columns:", df.columns.tolist())
    return False

  # Extract derived fields.
  df["ModelSize"] = df["runName"].apply(ExtractYOLOModelSize)
  df["ConfigName"] = df["runName"].apply(ExtractConfigName)

  # Determine output path.
  if (outputPath is None):
    parentDir = evaluationCsv.parent
    if (parentDir.name == "Step2-Evaluation"):
      stepDir = parentDir.parent / "Step3-Bubble"
    else:
      stepDir = parentDir / "Step3-Bubble"
    outputPath = stepDir / "BubblePlot.png"

  # Call generic plotter.
  success = GenerateGenericBubblePlot(
    data=df,
    xColumn=targetColumn,
    yColumn="ModelSize",
    sizeColumn="Top1Accuracy",  # Assumed to exist or default handled upstream.
    colorColumn="ConfigName",
    outputPath=outputPath,
    figureSize=figureSize,
    dpiValue=dpiValue,
    title="Model Performance Analysis\n(Bubble Size = Top-1 Accuracy | Color = Config | Zones = Performance Tiers)",
    xlabel="Weighted Average Metric",
    ylabel="Model Size",
    performanceZones=True,
    concentrationPeak=True,
  )

  return success


# def Step3GenerateBubblePlot(
#   evaluationCsv: Path,
#   outputPath: Path = None,
#   figureSize: tuple = (12, 12),
#   dpiValue: int = 300,
#   targetColumn: str = "Weighted Average",
# ):
#   '''Generate a bubble plot showing model size vs weighted average with config coloring.'''
#   # Load evaluation CSV and validate required columns.
#   dataFrame = pd.read_csv(evaluationCsv)
#   if (targetColumn not in dataFrame.columns):
#     print(f"ERROR: '{targetColumn}' column not found in CSV.")
#     print("Available columns:", dataFrame.columns.tolist())
#     return False
#   dataFrame["ModelSize"] = dataFrame["runName"].apply(ExtractYOLOModelSize)
#   dataFrame["ConfigName"] = dataFrame["runName"].apply(ExtractConfigName)
#   uniqueModels = sorted(dataFrame["ModelSize"].unique())
#   uniqueConfigs = sorted(dataFrame["ConfigName"].unique())
#   print(f"Found {len(uniqueModels)} unique models: {uniqueModels}")
#   print(f"Found {len(uniqueConfigs)} unique configs: {uniqueConfigs}")
#   figure, axis = plt.subplots(figsize=figureSize)
#   colors = plt.cm.tab20(np.linspace(0, 1, len(uniqueConfigs)))
#   colorMap = {config: colors[index] for index, config in enumerate(uniqueConfigs)}
#   for _, row in dataFrame.iterrows():
#     weightedAvg = float(row[targetColumn])
#     modelIndex = uniqueModels.index(row["ModelSize"])
#     top1Accuracy = float(row.get("Top1Accuracy", 0.5))
#     bubbleSize = 800 + (top1Accuracy * 1700)
#     bubbleColor = colorMap[row["ConfigName"]]
#     axis.scatter(weightedAvg, modelIndex, s=bubbleSize, c=[bubbleColor], alpha=0.7, edgecolors="black", linewidth=2)
#   for lineIndex in range(1, len(uniqueModels)):
#     axis.axhline(y=lineIndex - 0.5, color="gray", linestyle="-", linewidth=0.8, alpha=0.4)
#   xLimits = axis.get_xlim()
#   xMin, xMax = xLimits[0], xLimits[1]
#   xRange = xMax - xMin
#   lowThreshold = xMin + (xRange * 0.33)
#   highThreshold = xMin + (xRange * 0.66)
#   axis.axvspan(xMin, lowThreshold, alpha=0.03, color="red", label="Low Performance Zone")
#   axis.axvspan(lowThreshold, highThreshold, alpha=0.03, color="yellow", label="Medium Performance Zone")
#   axis.axvspan(highThreshold, xMax, alpha=0.03, color="green", label="High Performance Zone")
#   weightedAvgs = dataFrame[targetColumn].values
#   bins = np.linspace(weightedAvgs.min(), weightedAvgs.max(), 4)
#   binCounts = np.histogram(weightedAvgs, bins=bins)[0]
#   maxBinIndex = np.argmax(binCounts)
#   densestStart = bins[maxBinIndex]
#   densestEnd = bins[maxBinIndex + 1]
#   axis.axvspan(
#     densestStart, densestEnd, alpha=0.15, facecolor="gold", edgecolor="orange", linestyle="--",
#     label="Concentration Peak"
#   )
#   axis.set_yticks(range(len(uniqueModels)))
#   axis.set_yticklabels(uniqueModels, fontsize=12, fontweight="bold")
#   minAvg = dataFrame[targetColumn].min()
#   maxAvg = dataFrame[targetColumn].max()
#   padding = (maxAvg - minAvg) * 0.05
#   xMin = max(0, minAvg - padding)
#   xMax = min(1.0, maxAvg + padding)
#   if ((xMax - xMin) < 0.1):
#     xMax = min(1.0, xMin + 0.1)
#   axis.set_xlim(xMin, xMax)
#   tickInterval = 0.05 if ((xMax - xMin) > 0.2) else 0.02
#   axis.set_xticks(np.arange(int(xMin * 100) / 100, xMax + tickInterval, tickInterval))
#   axis.set_xlabel("Weighted Average Metric", fontsize=14, fontweight="bold")
#   axis.set_ylabel("Model Size", fontsize=14, fontweight="bold")
#   axis.set_title(
#     "Model Performance Analysis\n(Bubble Size = Top-1 Accuracy | Color = Config | Zones = Performance Tiers)",
#     fontsize=16, fontweight="bold"
#   )
#   axis.grid(True, alpha=0.3, linestyle="--", axis="x")
#   legendElements = [Patch(facecolor=colorMap[config], edgecolor="black", label=config) for config in uniqueConfigs]
#   legendElements.append(Patch(facecolor="red", alpha=0.2, edgecolor="none", label="Low Performance Zone"))
#   legendElements.append(Patch(facecolor="yellow", alpha=0.2, edgecolor="none", label="Medium Performance Zone"))
#   legendElements.append(Patch(facecolor="green", alpha=0.2, edgecolor="none", label="High Performance Zone"))
#   legendElements.append(
#     Patch(facecolor="gold", alpha=0.5, edgecolor="orange", linestyle="--", label="Concentration Peak")
#   )
#   axis.legend(
#     handles=legendElements, loc="upper left",
#     bbox_to_anchor=(1.02, 1), fontsize=10, title="Legend",
#     title_fontsize=12, frameon=True, fancybox=True
#   )
#   plt.tight_layout()
#   if (outputPath is None):
#     stepDir = evaluationCsv.parent
#     # Check if the parent is named Step2 and adjust accordingly.
#     if (evaluationCsv.parent.name in ("Step2-Evaluation",)):
#       stepDir = evaluationCsv.parent.parent
#     stepDir = stepDir / "Step3"
#   else:
#     stepDir = outputPath.parent
#   stepDir.mkdir(parents=True, exist_ok=True)
#   outputPath = stepDir / "BubblePlot.png"
#   figure.savefig(outputPath, dpi=dpiValue, bbox_inches="tight")
#   pdfOutputPath = outputPath.with_suffix(".pdf")
#   figure.savefig(pdfOutputPath, dpi=dpiValue, bbox_inches="tight")
#   print(f"\nBubble plot saved to: {outputPath}")
#   plt.close(figure)
#   return True


def Step4GetTop1ModelFromEvaluation(evaluationCsv: Path, columnsMapping: dict):
  '''Load evaluation results CSV and extract the top-1 model path, architecture, and batch size.'''
  print(f"Loading evaluation results from: {evaluationCsv}")
  dataFrame = pd.read_csv(evaluationCsv)
  for k, v in columnsMapping.items():
    if (columnsMapping[k] not in dataFrame.columns):
      raise ValueError(f"'{columnsMapping[k]}' column not found in evaluation results!")

  successfulRuns = dataFrame[dataFrame["status"] == "success"]
  if (len(successfulRuns) == 0):
    raise ValueError("No successful runs found in evaluation results!")
  bestIdx = successfulRuns[columnsMapping["metric"]].idxmax()
  bestRun = successfulRuns.loc[bestIdx]
  bestRunDict = bestRun.to_dict()

  # Attempt to robustly locate the run's weights file. Evaluation CSV may be
  # stored under a step-specific folder (e.g., Project/Step2/EvaluationResults.csv),
  # while runs are typically under Step1 or Tuning subfolders. Walk ancestors and
  # look into Step* folders to find the run.
  startDir = evaluationCsv.parent
  runName = bestRunDict[columnsMapping["runName"]]
  modelPath = FindWeightsForRun(runName, startDir)
  if (modelPath is None):
    raise FileNotFoundError(f"Model weights not found for run '{runName}' starting from {startDir}")
  print(f"  Model Path: {modelPath}\n")
  return modelPath, bestRunDict


def Step4ReevaluateOnly(modelPath: Path, datasetPath: Path, outputDir: Path):
  '''Skip retraining; just run evaluation on provided weights.'''
  print("Re-evaluating existing best weights without retraining...")
  model = YOLO(str(modelPath), task="classify", verbose=False)
  metrics = model.val(data=str(datasetPath), split="test", verbose=False)
  top1 = float(getattr(metrics, "top1", 0.0))
  top5 = float(getattr(metrics, "top5", 0.0))
  summary = {"top1": top1, "top5": top5}
  outputDir.mkdir(parents=True, exist_ok=True)
  DumpJsonFile(str(outputDir / "Reevaluation.json"), summary)
  print(f"Re-evaluation complete. Top1={top1:.4f}, Top5={top5:.4f}")
  return summary


def Step4PerformMultiTrialEvaluation(
  modelPath: Path,
  datasetPath: Path,
  numTrials: int = 10,
  outputDir: Path = None,
  trainSplitRatio: float = 0.8,
  epochs: int = 50,
  params: dict = None,
):
  '''Perform multiple trials with different random splits of the dataset. For each trial: train a new model on train split, evaluate on test split.'''

  # Try to infer model architecture from the model path when not provided.
  if (params is None):
    print("Model parameters not provided; will stop...")
    raise ValueError("Model parameters must be provided for multi-trial evaluation.")

  modelArch = params.get("model")
  batchSize = params.get("batch")

  if (modelArch is None):
    print("Model architecture not provided; will stop...")
    raise ValueError("Model architecture must be provided for multi-trial evaluation.")

  # Ensure outputs are stored in an organized Step_4 subdirectory.
  if (outputDir is None):
    outputDir = Path(datasetPath).parent / "Step4"
  else:
    outputDir = Path(outputDir)
  print(f"Multi-trial evaluation output directory: {outputDir}")

  # Ensure a sensible default batch size when not provided.
  if (batchSize is None):
    batchSize = 32

  # Print human-friendly header for the multi-trial stage.
  print("\n" + "=" * 80)
  print("MULTI-TRIAL EVALUATION WITH SEPARATE TRAINING AND TESTING")
  print("=" * 80 + "\n")

  # Print configuration summary for the run.
  print(f"Reference Model: {modelPath}")
  print(f"Dataset: {datasetPath}")
  print(f"Number of trials: {numTrials}")
  print(f"Train/Test Split Ratio: {trainSplitRatio:.2f}/{1 - trainSplitRatio:.2f}")
  print(f"Epochs per trial: {epochs}")
  print(f"Batch size: {batchSize}")
  print(f"Model architecture: {modelArch}")

  # Ensure output directory exists and inform the user.
  if (outputDir is None):
    outputDir = Path(datasetPath).parent / "MultiTrialResultsWithTraining"
  outputDir.mkdir(parents=True, exist_ok=True)
  print(f"Results will be saved to: {outputDir}\n")

  # Announce image collection step.
  print("Collecting all images for multi-trial cross-validation...")
  allImages = []
  allLabels = []
  classNames = []
  classNameToIdx = {}

  splitDirs = [Path(datasetPath) / split for split in ("train", "val", "test")]
  for splitDir in splitDirs:
    if (not splitDir.exists()):
      print(f"Warning: Split directory does not exist, skipping: {splitDir}")
      continue
    classDirs = sorted([directory for directory in splitDir.iterdir() if directory.is_dir()])
    if (len(classNames) == 0):
      classNames = [directory.name for directory in classDirs]
    for trueClassIndex, classDir in enumerate(classDirs):
      imageFiles = [
        p
        for p in classDir.iterdir()
        if (p.is_file() and (p.suffix.lower() in IMAGE_SUFFIXES))
      ]
      if (len(imageFiles) == 0):
        print(f"Warning: No image files found in class directory, skipping: {classDir}")
        continue
      classIdx = classNames.index(classDir.name)
      classNameToIdx[classDir.name] = classIdx
      for imagePath in imageFiles:
        allImages.append(str(imagePath))
        allLabels.append(classIdx)
  allImages = np.array(allImages)
  allLabels = np.array(allLabels)
  print(f"Found {len(allImages)} total images across {len(classNames)} classes")
  print(f"Classes: {classNames}")
  print(f"Class to index mapping: {classNameToIdx}")
  print(f"Class distribution: {np.bincount(allLabels)}\n")

  allTrialResults = []
  allTrialPredictions = []
  allTrialGroundTruths = []
  allTrialProbabilities = []
  trialModelPaths = []

  for trialIdx in range(numTrials):
    print(f"\n{'-' * 80}")
    print(f"TRIAL {trialIdx + 1}/{numTrials}")
    print(f"{'-' * 80}\n")

    testSplitRatio = 1.0 - trainSplitRatio  # Example: 0.2 for an 80/20 train/test split.
    valSplitRatio = testSplitRatio * trainSplitRatio  # Example: 0.16 for an 80/20 train/test split.
    effectiveTrainSplit = trainSplitRatio - valSplitRatio  # Example: 0.64 for an 80/20 train/test split.
    print(f"Splitting dataset: {effectiveTrainSplit:.2f} train, {valSplitRatio:.2f} val, {testSplitRatio:.2f} test")

    remainingIndices, testIndices = train_test_split(
      np.arange(len(allImages)),
      test_size=testSplitRatio,
      stratify=allLabels,
      random_state=trialIdx + np.random.randint(0, 10000),
    )
    trialRemainingImages = allImages[remainingIndices]
    trialRemainingLabels = allLabels[remainingIndices]
    trialTestImages = allImages[testIndices]
    trialTestLabels = allLabels[testIndices]

    trainIndices, valIndices = train_test_split(
      np.arange(len(trialRemainingImages)),
      test_size=valSplitRatio / (valSplitRatio + effectiveTrainSplit),
      stratify=trialRemainingLabels,
      random_state=trialIdx + np.random.randint(0, 10000),
    )
    trialTrainImages = trialRemainingImages[trainIndices]
    trialTrainLabels = trialRemainingLabels[trainIndices]
    trialValImages = trialRemainingImages[valIndices]
    trialValLabels = trialRemainingLabels[valIndices]

    print(f"Train set: {len(trialTrainImages)} images, {np.bincount(trialTrainLabels)}")
    print(f"Test set: {len(trialTestImages)} images, {np.bincount(trialTestLabels)}")
    print(f"Validation set: {len(trialValImages)} images, {np.bincount(trialValLabels)}\n")

    # Prepare dataset directory structure for this trial.
    datasetDir = outputDir / f"Trial_{trialIdx + 1:03d}" / "Dataset"
    if (datasetDir.exists()):
      shutil.rmtree(datasetDir)
    datasetDir.mkdir(parents=True, exist_ok=True)
    print(f"Preparing dataset directories for trial {trialIdx + 1} at: {datasetDir}")

    # Create train, val, and test subdirectories with class subfolders.
    for splitName in ["train", "val", "test"]:
      for className in classNames:
        (datasetDir / splitName / className).mkdir(parents=True, exist_ok=True)
        print(f"  Created directory: {datasetDir / splitName / className}")

      if (splitName == "val"):
        X, y = trialValImages, trialValLabels
      elif (splitName == "test"):
        X, y = trialTestImages, trialTestLabels
      else:  # train
        X, y = trialTrainImages, trialTrainLabels

      for imgIdx, (imagePath, label) in enumerate(zip(X, y)):
        className = classNames[label]
        destination = datasetDir / splitName / className / Path(imagePath).name
        try:
          shutil.copy(imagePath, destination)
        except Exception as error:
          print(f"  Warning: Could not copy {imagePath}: {error}")
    print(f"Dataset prepared for trial {trialIdx + 1}")

    trialYamlPath = datasetDir / "Dataset.yaml"
    trialYamlContent = f'''path: {datasetDir}
train: train
val: val
test: test
nc: {len(classNames)}
names: {{{', '.join([f'{index}: {name}' for index, name in enumerate(classNames)])}}}'''

    SaveYaml(str(trialYamlPath), trialYamlContent)
    print(f"Dataset YAML created: {trialYamlPath}")

    print(f"\nTraining model for trial {trialIdx + 1}...")
    trialModel = YOLO(modelArch, task="classify", verbose=False)

    # Clean previous training outputs if they exist.
    nameDir = outputDir / f"Trial_{trialIdx + 1:03d}" / "Training"
    if (nameDir.exists()):
      shutil.rmtree(nameDir)

    results = trialModel.train(
      data=str(datasetDir),
      epochs=epochs,
      imgsz=params["imgsz"],
      batch=params["batch"],
      project=str(outputDir / f"Trial_{trialIdx + 1:03d}"),
      name="Training",
      verbose=False,
      augment=True,
      optimizer=params["optimizer"],
      lr0=params["lr0"],
      lrf=params["lrf"],
      momentum=params["momentum"],
      weight_decay=params["weight_decay"],
      warmup_epochs=params["warmup_epochs"],
      patience=20,
      cos_lr=True,
      cache="ram",
      workers=1,
      degrees=params.get("degrees", 0.0),
      translate=params.get("translate", 0.0),
      scale=params.get("scale", 0.0),
      shear=params.get("shear", 0.0),
      hsv_h=params.get("hsv_h", 0.0),
      hsv_s=params.get("hsv_s", 0.0),
      hsv_v=params.get("hsv_v", 0.0),
      flipud=params.get("flipud", 0.0),
      fliplr=params.get("fliplr", 0.0),
      mosaic=params.get("mosaic", 0.0),
      mixup=params.get("mixup", 0.0),
    )
    print(f"Training completed for trial {trialIdx + 1}")

    # Ensure the weights output folder exists where Ultralytics will save training weights.
    # Ultralytics saves to: <project>/<name>/weights, and we call training with project=outputDir/Trial_XXX and name="Training".
    trialModelWeightsDir = outputDir / f"Trial_{trialIdx + 1:03d}" / "Training" / "weights"
    # trialModelWeightsDir.mkdir(parents=True, exist_ok=True)
    trialBestModelPath = trialModelWeightsDir / "best.pt"
    if (not trialBestModelPath.exists()):
      raise FileNotFoundError(f"Best model not found for trial {trialIdx + 1}: {trialBestModelPath}")
    trialModelPaths.append(str(trialBestModelPath))
    print(f"Best model saved: {trialBestModelPath}")
    print(f"\nRunning inference on test set ({len(trialTestImages)} images)...")
    trialModel = YOLO(str(trialBestModelPath), task="classify", verbose=False)

    targetResults = None
    for split in ["test", "val", "train", "all"]:
      splitCap = split.capitalize()
      storageDir = outputDir / f"Trial_{trialIdx + 1:03d}" / f"{splitCap}Evaluation"
      (
        _storageFilePath, _weightedMetrics, _allPredsIndices,
        _allGtsIndices, _allPredsProbs, _allPredsConfidences,
        _predictionsRecords, _classNames, _cm
      ) = EvaluatePredictPlotSubset(
        str(datasetDir),
        trialModel,
        subset=split,
        prefix=splitCap,
        storageDir=str(storageDir),
      )
      print(f"  {splitCap} evaluation completed and results saved to: {storageDir}")
      if (split == "all"):
        targetResults = (
          _storageFilePath, _weightedMetrics, _allPredsIndices,
          _allGtsIndices, _allPredsProbs, _allPredsConfidences,
          _predictionsRecords, _classNames, _cm
        )

    # Append trial results and predictions to the overall lists.
    if (targetResults is not None):
      (
        _storageFilePath, _weightedMetrics, _allPredsIndices,
        _allGtsIndices, _allPredsProbs, _allPredsConfidences,
        _predictionsRecords, _classNames, _cm
      ) = targetResults
      trialResult = {
        "TrialIndex"          : trialIdx + 1,
        "ModelArch"           : modelArch,
        "BatchSize"           : batchSize,
        "TrainSplit"          : effectiveTrainSplit,
        "ValSplit"            : valSplitRatio,
        "TestSplit"           : testSplitRatio,
        "NumEpochs"           : epochs,
        "ModelPath"           : str(trialBestModelPath),
        "Weighted Accuracy"   : _weightedMetrics.get("AllWeighted Accuracy", 0.0),
        "Weighted Average"    : _weightedMetrics.get("AllWeighted Average", 0.0),
        "Weighted Precision"  : _weightedMetrics.get("AllWeighted Precision", 0.0),
        "Weighted Recall"     : _weightedMetrics.get("AllWeighted Recall", 0.0),
        "Weighted F1"         : _weightedMetrics.get("AllWeighted F1", 0.0),
        "Weighted Specificity": _weightedMetrics.get("AllWeighted Specificity", 0.0),
        **_weightedMetrics,
      }
      allTrialResults.append(trialResult)
      allTrialPredictions.append(_allPredsIndices)
      allTrialGroundTruths.append(_allGtsIndices)
      allTrialProbabilities.append(_allPredsProbs)

      # Store artifacts for this trial by dumping predictions and ground truths as NumPy arrays.
      trialOutputDir = outputDir / f"Trial_{trialIdx + 1:03d}"
      trialArtifactsDir = trialOutputDir / "Artifacts"
      trialArtifactsDir.mkdir(parents=True, exist_ok=True)
      predsPath = trialArtifactsDir / "Predictions.npy"
      np.save(predsPath, np.array(_allPredsIndices))
      gtsPath = trialArtifactsDir / "GroundTruths.npy"
      np.save(gtsPath, np.array(_allGtsIndices))
      probsPath = trialArtifactsDir / "Probabilities.npy"
      np.save(probsPath, np.array(_allPredsProbs))
      confPath = trialArtifactsDir / "Confidences.npy"
      np.save(confPath, np.array(_allPredsConfidences))
      print(f"  \u2713 Artifacts saved to: {trialArtifactsDir}")
    else:
      print(f"  ERROR: No results found for trial {trialIdx + 1}; skipping artifact storage.")

  # After all trials, compute and display summary statistics.
  print(f"\n{'=' * 80}")
  print("SUMMARY STATISTICS ACROSS ALL TRIALS")
  print(f"{'=' * 80}\n")
  accuracies = [record["Weighted Accuracy"] for record in allTrialResults]
  weightedAvgs = [record.get("Weighted Average", 0.0) for record in allTrialResults]
  summaryStats = {
    "NumTrials"         : numTrials,
    "NumSamplesPerTrial": len(allImages),
    "NumClasses"        : len(classNames),
    "ClassNames"        : classNames,
    "Weighted Accuracy" : {
      "mean": float(np.mean(accuracies)),
      "std" : float(np.std(accuracies)),
      "min" : float(np.min(accuracies)),
      "max" : float(np.max(accuracies)),
      "all" : accuracies,
    },
    "Weighted Average"  : {
      "mean": float(np.mean(weightedAvgs)),
      "std" : float(np.std(weightedAvgs)),
      "min" : float(np.min(weightedAvgs)),
      "max" : float(np.max(weightedAvgs)),
      "all" : weightedAvgs,
    },
  }
  print("Weighted Accuracy:")
  print(
    f"  Mean: {summaryStats['Weighted Accuracy']['mean']:.4f} ({summaryStats['Weighted Accuracy']['mean'] * 100:.2f}%)")
  print(f"  Std:  {summaryStats['Weighted Accuracy']['std']:.4f}")
  print(f"  Min:  {summaryStats['Weighted Accuracy']['min']:.4f}")
  print(f"  Max:  {summaryStats['Weighted Accuracy']['max']:.4f}")
  print("\nWeighted Average:")
  print(f"  Mean: {summaryStats['Weighted Average']['mean']:.4f}")
  print(f"  Std:  {summaryStats['Weighted Average']['std']:.4f}")
  print(f"  Min:  {summaryStats['Weighted Average']['min']:.4f}")
  print(f"  Max:  {summaryStats['Weighted Average']['max']:.4f}")
  print(f"\n{'=' * 80}")
  print("SAVING RESULTS")
  print(f"{'=' * 80}\n")
  summaryPath = outputDir / "SummaryStatistics.json"
  # with open(summaryPath, "w") as file:
  #   json.dump(summaryStats, file, indent=2)
  DumpJsonFile(str(summaryPath), summaryStats)
  print(f"\u2713 Summary statistics saved: {summaryPath}")
  trialsPath = outputDir / "TrialResults.json"
  # with open(trialsPath, "w") as file:
  #   json.dump(allTrialResults, file, indent=2)
  DumpJsonFile(str(trialsPath), allTrialResults)
  print(f"\u2713 Trial results saved: {trialsPath}")

  predsPath = outputDir / "AllPredictions.npy"
  np.save(predsPath, np.array(allTrialPredictions))
  print(f"\u2713 Predictions saved: {predsPath}")
  gtsPath = outputDir / "AllGroundTruths.npy"
  np.save(gtsPath, np.array(allTrialGroundTruths))
  print(f"\u2713 Ground truths saved: {gtsPath}")
  probsPath = outputDir / "AllProbabilities.npy"
  np.save(probsPath, np.array(allTrialProbabilities))
  print(f"\u2713 Probabilities saved: {probsPath}")
  picklePath = outputDir / "CompleteResults.pkl"
  pickleData = {
    "Summary"      : summaryStats,
    "TrialResults" : allTrialResults,
    "Predictions"  : np.array(allTrialPredictions),
    "GroundTruths" : np.array(allTrialGroundTruths),
    "Probabilities": np.array(allTrialProbabilities),
    "ModelPath"    : str(modelPath),
    "DatasetPath"  : str(datasetPath),
  }
  # with open(picklePath, "wb") as file:
  #   pickle.dump(pickleData, file)
  WritePickleFile(str(picklePath), pickleData)
  print(f"\u2713 Complete results saved: {picklePath}")

  summaryDF = pd.DataFrame(allTrialResults)
  csvPath = outputDir / "TrialResults.csv"
  summaryDF.to_csv(csvPath, index=False)
  print(f"\u2713 Trial results CSV saved: {csvPath}")

  metricsCSVPath = GenerateWeightedMetricsCSV(allTrialResults, outputDir)
  print(f"\u2713 Weighted metrics CSV saved: {metricsCSVPath}")

  dataSah, namesSah, metricsSah = sah.ExtractDataFromSummaryFile(metricsCSVPath)
  print("\nWeighted Metrics Summary Table:")
  print("Names:", namesSah)
  print("Metrics:", metricsSah)
  for record in dataSah:
    print(record)

  print("\nGenerating performance plots...")
  sah.PlotMetrics(
    dataSah, namesSah, metricsSah,
    factor=4,
    keyword="ModelPerformance",
    dpi=720,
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
  print("\u2713 Performance plots generated.")
  print("\nGenerating statistical analysis report...")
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
  print(f"\u2713 Statistical analysis report saved: {reportCsvPath}")
  print(f"\n{'=' * 80}")
  print("MULTI-TRIAL EVALUATION COMPLETE!")
  print(f"{'=' * 80}\n")
  return {
    "summary"   : summaryStats,
    "results"   : allTrialResults,
    "output_dir": str(outputDir),
  }


def Step5LoadTrainedModelClassNames(runDir, yoloModel):
  '''Load class id->name mapping from args.yaml or model metadata.'''
  # Load class names from the YAML args file or directly from the YOLO model metadata.
  classNames = {}
  if (runDir):
    args = LoadArgsYaml(runDir)
    names = args.get("names") or args.get("dataset_names")
    if (isinstance(names, dict)):
      classNames = {int(key): value for key, value in names.items()}
    # Alternative approach (commented out):
    # try:
    #   argsYamlPath = runDir / "args.yaml"
    #   if (argsYamlPath.exists()):
    #     with open(argsYamlPath, "r", encoding="utf-8") as file:
    #       argsYaml = yaml.safe_load(file) or {}
    #     names = argsYaml.get("names") or argsYaml.get("dataset_names")
    #     if (isinstance(names, dict)):
    #       classNames = {int(key): value for key, value in names.items()}
    # except Exception:
    #   pass
  if ((not classNames) and hasattr(yoloModel, "names")):
    classNames = {int(key): value for key, value in yoloModel.names.items()}
  if ((not classNames) and hasattr(yoloModel.model, "names")):
    names = yoloModel.model.names
    if (isinstance(names, dict)):
      classNames = {int(key): value for key, value in names.items()}
    elif (isinstance(names, list)):
      classNames = {index: value for index, value in enumerate(names)}
  return classNames


def Step5SaveTopNSummary(topNSummaryFile: Path, uncertaintyHeap, confidenceHeap, topN: int) -> Path:
  '''Save Top-N uncertainty/confidence summary to a CamelCase filename and return path.

  The function accepts heaps or lists of tuples (score, Path) and writes
  TopNSummary.json in the outputBase directory.
  '''
  try:
    uncertaintySorted = sorted(uncertaintyHeap, key=lambda item: item[0])
  except Exception:
    uncertaintySorted = list(uncertaintyHeap)
  try:
    confidenceSorted = sorted(confidenceHeap, key=lambda item: item[0])
  except Exception:
    confidenceSorted = list(confidenceHeap)

  # Respect topN if provided and positive; otherwise include all entries.
  try:
    n = int(topN) if (topN is not None) else None
  except Exception:
    n = None
  if ((n is not None) and (n > 0)):
    uncertaintySorted = uncertaintySorted[:n]
    confidenceSorted = confidenceSorted[:n]

  summaryTop = {
    "topUncertain": [
      {"confidence": float(confVal), "image": str(pathVal)}
      for confVal, pathVal in uncertaintySorted
    ],
    "topConfident": [
      {"confidence": float(-confVal), "image": str(pathVal)}
      for confVal, pathVal in confidenceSorted
    ],
  }
  try:
    DumpJsonFile(str(topNSummaryFile), summaryTop, indent=2)
  except Exception:
    # Fall back to a simple write attempt without formatting.
    try:
      with open(topNSummaryFile, "w", encoding="utf-8") as f:
        f.write(json.dumps(summaryTop))
    except Exception:
      pass
  return topNSummaryFile


def Step6EvaluateOnPerturbations(
  run: Path,
  datasetDir: Path,
  modelPath: str,
  storeDir: Path,
  perturbations: List[str],
  levels: List[float],
  maxSamples: int = 200,
  dpi: int = 300,
):
  # Build results dictionary using CamelCase keys.
  results = {
    "Dataset"      : str(datasetDir),
    "Model"        : modelPath,
    "ClassNames"   : [],
    "Perturbations": []
  }
  testDir = datasetDir / "test"
  if (not testDir.exists()):
    raise FileNotFoundError(f"Test split not found: {testDir}")

  try:
    model = YOLO(modelPath, task="classify", verbose=False)
    print("Model loaded successfully for evaluation.")
    print("Loaded from:", modelPath)
  except Exception:
    model = None
  if (model is None):
    print("Warning: Could not load model; returning without evaluation.")
    return None

  (
    predsCsvPath,
    weightedMetrics,
    allPredsIndices,
    allGtsIndices,
    allPredsProbs,
    allPredsConfs,
    predictionsRecords,
    classNames,
    cm
  ) = EvaluatePredictPlotSubset(
    datasetDir=str(testDir.parent),
    model=model,
    subset="test",
    prefix="",
    storageDir=str(storeDir),
    heavy=False,
    computeECE=True,
    saveArtifacts=False,
    exportFailureCases=False,
    eps=1e-10,
    maxSamples=maxSamples,
    preprocessFn=None,
  )

  results["ClassNames"] = classNames
  baselineAcc = weightedMetrics["Weighted Accuracy"]
  baselineEce = weightedMetrics["ECE"]  # kept .get here only because ECE may be absent
  duration = weightedMetrics["Total Evaluation Time (s)"]

  confmat = cm.tolist() if isinstance(cm, np.ndarray) else cm

  baselineEntry = {
    "Perturbation": "baseline",
    "Levels"      : [
      {
        "Level"          : "baseline",
        "Accuracy"       : baselineAcc,
        "Samples"        : len(allGtsIndices),
        "DurationSeconds": duration,
        "ECE"            : baselineEce,
        "ConfusionMatrix": confmat,
        "Confidences"    : allPredsConfs,
        "Correctness"    : [el["correctness"] for el in predictionsRecords],
        # "MeanConfidence" : float(np.mean(allPredsConfs)) if allPredsConfs else None,
        "MeanConfidence" : float(np.mean(allPredsConfs)) if allPredsConfs else None,
        "Brier"          : ComputeBrierScore(allPredsConfs, [el["correctness"] for el in predictionsRecords]),
        "ConfAccGap"     : (float(np.mean(allPredsConfs)) - baselineAcc) if allPredsConfs else None,
        "ClasswiseAcc"   : {},  # Will be filled below if needed.
      }
    ]
  }

  results["Perturbations"].insert(0, baselineEntry)
  # Fill baseline ClasswiseAcc.
  if (allGtsIndices and allPredsIndices):
    correctByClass = Counter()
    totalByClass = Counter()
    for gt, pred in zip(allGtsIndices, allPredsIndices):
      totalByClass[gt] += 1
      if (gt == pred):
        correctByClass[gt] += 1
    baselineClasswise = {
      str(cls): correctByClass[cls] / totalByClass[cls]
      for cls in totalByClass
    }
    results["Perturbations"][0]["Levels"][0]["ClasswiseAcc"] = baselineClasswise

  print(f"Baseline accuracy: {baselineAcc:.4f} over {len(allGtsIndices)} samples.")

  for perturb in perturbations:
    print(f"Evaluating perturbation: {perturb}")
    perturbResults = {"Perturbation": perturb, "Levels": []}
    for level in levels:
      print(f"    Level: {level}")
      handler = PERTURBATION_MAP.get(perturb)
      seed = int(hashlib.sha1(str(perturb).encode("utf-8")).hexdigest()[:8], 16)
      print(f"    Using seed: {seed}")
      preprocessFn = lambda img, h=handler, l=level, s=seed: (h(img, l, s) if h is not None else img)
      (
        _predsCsvPath,
        _weightedMetrics,
        _allPredsIndices,
        _allGtsIndices,
        _allPredsProbs,
        _allPredsConfs,
        _predictionsRecords,
        _classNames,
        _cm
      ) = EvaluatePredictPlotSubset(
        datasetDir=str(testDir.parent),
        model=model,
        subset="test",
        prefix="",
        storageDir=str(storeDir),
        heavy=False,
        computeECE=True,
        saveArtifacts=False,
        exportFailureCases=False,
        eps=1e-10,
        maxSamples=maxSamples,
        preprocessFn=preprocessFn,
      )

      accuracy = _weightedMetrics["Weighted Accuracy"]
      duration = _weightedMetrics["Total Evaluation Time (s)"]
      ece = _weightedMetrics["ECE"]
      confmat = _cm.tolist() if isinstance(_cm, np.ndarray) else _cm

      # Compute per-level auxiliary metrics.
      confidencesLevel = _allPredsConfs
      correctnessLevel = [el["correctness"] for el in _predictionsRecords]
      meanConfLevel = float(np.mean(confidencesLevel)) if (confidencesLevel) else None
      brierLevel = ComputeBrierScore(confidencesLevel, correctnessLevel)
      confAccGap = (meanConfLevel - accuracy) if (meanConfLevel is not None) else None

      # Classwise accuracy (optional, lightweight).
      classwiseAcc = {}
      if (_allGtsIndices and _allPredsIndices):
        try:
          totalByClass = Counter()
          correctByClass = Counter()
          for gt, pred in zip(_allGtsIndices, _allPredsIndices):
            totalByClass[gt] += 1
            if (gt == pred):
              correctByClass[gt] += 1
          classwiseAcc = {
            str(cls): correctByClass[cls] / totalByClass[cls]
            for cls in totalByClass
          }
        except Exception:
          classwiseAcc = {}

      perturbResults["Levels"].append({
        "Level"          : level,
        "Accuracy"       : accuracy,
        "Samples"        : len(_allGtsIndices),
        "DurationSeconds": duration,
        "ECE"            : ece,
        "ConfusionMatrix": confmat,
        "Confidences"    : confidencesLevel,
        "Correctness"    : correctnessLevel,
        "MeanConfidence" : meanConfLevel,
        "Brier"          : brierLevel,
        "ConfAccGap"     : confAccGap,  # positive = overconfident.
        "ClasswiseAcc"   : classwiseAcc,
      })
    results["Perturbations"].append(perturbResults)

  # # Save initial robustness report
  reportPath = storeDir / "RobustnessReport.json"
  # DumpJsonFile(str(reportPath), results)
  # print(f"Robustness report saved to: {reportPath}")
  # report = ReadJsonFile(str(reportPath))

  perturbList = results["Perturbations"]
  overallAccs = []
  perturbSummaries = []

  for perturbEntry in perturbList:
    perturbName = perturbEntry["Perturbation"]
    levelAccs, levelDetails = [], []
    levelsReported = perturbEntry["Levels"]

    for levelEntry in levelsReported:
      acc = levelEntry["Accuracy"] if levelEntry["Accuracy"] is not None else 0.0
      samples = levelEntry["Samples"] if levelEntry["Samples"] is not None else 0
      ece = levelEntry["ECE"] if levelEntry["ECE"] is not None else 0.0

      levelAccs.append(float(acc))
      levelDetails.append({
        "Level"          : levelEntry["Level"],
        "Accuracy"       : float(acc),
        "Samples"        : int(samples),
        "ECE"            : ece,
        "Confidences"    : levelEntry["Confidences"],
        "MeanConfidence" : levelEntry["MeanConfidence"],
        "DurationSeconds": levelEntry["DurationSeconds"],
        "ConfAccGap"     : levelEntry["ConfAccGap"],
        "ClasswiseAcc"   : levelEntry["ClasswiseAcc"],
      })

    if (levelAccs):
      meanAcc = sum(levelAccs) / len(levelAccs)
      bestAcc = max(levelAccs)
      worstAcc = min(levelAccs)
      perturbSummaries.append((perturbName, meanAcc, bestAcc, worstAcc, levelDetails))
      overallAccs.extend(levelAccs)

  # Compute baseline, average, worst
  baseline = avg = worst = 0.0
  if (overallAccs):
    baseline = None
    try:
      for p in perturbList:
        if (str(p["Perturbation"]).lower() == "baseline"):
          lvl0 = p["Levels"][0]
          bacc = lvl0["Accuracy"]
          if bacc is not None:
            baseline = float(bacc)
            break
    except Exception:
      pass
    if (baseline is None):
      baseline = max(overallAccs)
    avg = sum(overallAccs) / len(overallAccs)
    worst = min(overallAccs)

  extendedMetrics = {}
  perPerturbMetrics = []
  baselineConfidences = []

  for (pname, meanAcc, bestAcc, worstAcc, details) in perturbSummaries:
    sevAcc = [
      (float(d["Level"]) if ((d["Level"] is not None) and (d["Level"] != "baseline")) else i, float(d["Accuracy"]))
      for i, d in enumerate(details)
    ]
    sevAcc = sorted(sevAcc, key=lambda x: x[0])
    sev = [s for s, _ in sevAcc]
    accs = [a for _, a in sevAcc]

    # Aggregate confidence-accuracy gap.
    gaps = [d["ConfAccGap"] for d in details if (d["ConfAccGap"] is not None)]
    meanConfAccGap = float(np.mean(gaps)) if gaps else None

    # Compute classwise drops vs baseline
    classwiseDrops = {}
    if ("ClasswiseAcc" in details[0] and baselineClasswise):
      for cls in baselineClasswise:
        drops = []
        for d in details:
          accDict = d.get("ClasswiseAcc", {})
          if (cls in accDict):
            drop = baselineClasswise[cls] - accDict[cls]
            drops.append(drop)
        if (drops):
          classwiseDrops[cls] = float(np.mean(drops))

    if (len(sev) >= 2):
      auc = float(np.trapz(accs, x=sev))
      maxArea = (max(sev) - min(sev)) * (baseline if (baseline > 0) else 1.0)
      normAuc = auc / maxArea if maxArea > 0 else 0.0
    else:
      auc = accs[0] if accs else 0.0
      normAuc = (auc / (baseline if (baseline > 0) else 1.0)) if (baseline > 0) else 0.0

    mceP = 0.0
    if (baseline > 0):
      relErrs = [max(0.0, (baseline - a) / baseline) for a in accs]
      mceP = float(np.mean(relErrs)) if relErrs else 0.0

    meanConfs = [d["MeanConfidence"] for d in details if (d["MeanConfidence"] is not None)]
    meanConf = float(np.mean(meanConfs)) if (meanConfs) else None
    if (meanConf is not None):
      baselineConfidences.append(meanConf)

    eces = [d["ECE"] for d in details if d["ECE"] is not None]
    meanEce = float(np.mean([float(e) for e in eces])) if eces else None

    latencies = [d["DurationSeconds"] for d in details if (d["DurationSeconds"] is not None)]
    meanLatency = float(np.mean(latencies)) if (latencies) else None

    perPerturbMetrics.append({
      "Perturbation"       : pname,
      "MeanAcc"            : meanAcc,
      "BestAcc"            : bestAcc,
      "WorstAcc"           : worstAcc,
      "MceLike"            : mceP,
      "AUC"                : auc,
      "NormAUC"            : normAuc,
      "MeanECE"            : meanEce,
      "MeanConfidence"     : meanConf,
      "MeanDurationSeconds": meanLatency,
      "MeanConfAccGap"     : meanConfAccGap,
      "ClasswiseDrops"     : classwiseDrops,
    })

  mceVals = [p["MceLike"] for p in perPerturbMetrics if (p["MceLike"] is not None)]
  overallMce = float(np.mean(mceVals)) if mceVals else None
  baselineConf = max(baselineConfidences) if baselineConfidences else None

  extendedMetrics.update({
    "PerPerturbMetrics"  : perPerturbMetrics,
    "OverallMce"         : overallMce,
    "BaselineConfidence" : baselineConf,
    "RelativeDropOverall": {
      "BaselineMinusWorst": float(baseline - worst),
      "BaselineMinusMean" : float(baseline - avg)
    }
  })

  results["RobustnessMetrics"] = extendedMetrics

  perturbSummariesDicts = []
  for (pname, meanAcc, bestAcc, worstAcc, details) in perturbSummaries:
    perturbSummariesDicts.append({
      "Perturbation": pname,
      "MeanAcc"     : float(meanAcc) if (meanAcc is not None) else None,
      "BestAcc"     : float(bestAcc) if (bestAcc is not None) else None,
      "WorstAcc"    : float(worstAcc) if (worstAcc is not None) else None,
      "Details"     : details,
    })
  results.update({
    "BaselineAccuracy": float(baseline) if (baseline is not None) else None,
    "AverageAccuracy" : float(avg) if (avg is not None) else None,
    "WorstAccuracy"   : float(worst) if (worst is not None) else None,
    "PerturbSummaries": perturbSummariesDicts,
  })

  DumpJsonFile(str(reportPath), results)  # Overwrite original with extended metrics.

  perLevelRows = []
  perLevelHeader = ["Perturbation", "Level", "Accuracy", "Samples", "ECE"]
  for pEntry in perturbList:
    pName = pEntry["Perturbation"]
    levelsReported = pEntry["Levels"]
    for lvl in levelsReported:
      lvlLabel = lvl["Level"]
      accVal = lvl["Accuracy"]
      samplesVal = lvl["Samples"]
      eceVal = lvl["ECE"]
      perLevelRows.append([pName, lvlLabel, accVal, samplesVal, eceVal])

  if (perLevelRows):
    csvPath = storeDir / "RobustnessResults.csv"
    AppendOrCreateNewCSV(str(csvPath), perLevelRows, header=perLevelHeader, mode="w")
    print(f"Per-level robustness results CSV saved to: {csvPath}")

  summaryRows = []
  summaryHeader = [
    "Perturbation", "MeanAcc", "BestAcc", "WorstAcc", "MceLike", "AUC",
    "NormAUC", "MeanECE", "MeanConfidence", "MeanDurationSeconds",
    "MeanConfAccGap", "ClasswiseDrops"
  ]
  for rec in extendedMetrics["PerPerturbMetrics"]:
    summaryRows.append([
      rec["Perturbation"], rec["MeanAcc"], rec["BestAcc"], rec["WorstAcc"],
      rec["MceLike"], rec["AUC"], rec["NormAUC"], rec["MeanECE"],
      rec["MeanConfidence"], rec["MeanDurationSeconds"],
      rec["MeanConfAccGap"], json.dumps(rec["ClasswiseDrops"])
    ])
  if (summaryRows):
    summaryCsv = storeDir / "RobustnessSummary.csv"
    AppendOrCreateNewCSV(str(summaryCsv), summaryRows, header=summaryHeader, mode="w")
    print(f"Per-perturbation summary CSV saved to: {summaryCsv}")

  perturbNames = [p[0] for p in perturbSummaries] if (perturbSummaries) else [p["Perturbation"] for p in perturbList]
  orderedLevelLabels = []
  if (perLevelRows):
    orderedLevelLabels = sorted({str(r[1]) for r in perLevelRows}, key=lambda x: (x != "baseline", x))

  heatMat = np.full((len(perturbNames), len(orderedLevelLabels)), np.nan, dtype=float)
  for row in perLevelRows:
    pName, lvlLabel, accVal, _, _ = row
    if (pName in perturbNames and str(lvlLabel) in orderedLevelLabels):
      i = perturbNames.index(pName)
      j = orderedLevelLabels.index(str(lvlLabel))
      heatMat[i, j] = float(accVal) if accVal is not None else np.nan

  PlotHeatmap(
    data=heatMat,
    rowLabels=perturbNames,
    colLabels=orderedLevelLabels,
    title="Accuracy Heatmap (Top-1) by Perturbation and Level",
    xlabel="Level",
    ylabel="Perturbation",
    cmap="viridis",
    vmin=0.0,
    vmax=1.0,
    valueFormat="{:.2f}",
    savePath=storeDir / "AccuracyHeatmap.png",
    dpi=dpi,
    save=True,
    display=False,
  )

  # mCE Bar Chart.
  mceVals = [rec["MceLike"] for rec in extendedMetrics["PerPerturbMetrics"]]
  names = [rec["Perturbation"] for rec in extendedMetrics["PerPerturbMetrics"]]
  if (names and any(v is not None for v in mceVals)):
    mcePath = storeDir / "McePerPerturbation.png"
    PlotBarChart(
      values=mceVals,
      labels=names,
      title="mCE-like Metric by Perturbation",
      ylabel="Mean relative error (mCE-like)",
      savePath=mcePath,
      color="tab:orange",
      alpha=0.9,
      dpi=dpi,
      display=False,
      save=True,
      annotate=True,
    )

  # ECE Heatmap.
  if (perLevelRows and perturbNames and orderedLevelLabels):
    eceMat = np.full((len(perturbNames), len(orderedLevelLabels)), np.nan, dtype=float)
    for row in perLevelRows:
      pName, lvlLabel, _, _, eceVal = row
      if (pName in perturbNames and str(lvlLabel) in orderedLevelLabels):
        i = perturbNames.index(pName)
        j = orderedLevelLabels.index(str(lvlLabel))
        eceMat[i, j] = float(eceVal) if eceVal is not None else np.nan

    figEce, axEce = plt.subplots(
      figsize=(max(6, len(orderedLevelLabels) * 0.6), max(4, len(perturbNames) * 0.4))
    )
    cax2 = axEce.imshow(eceMat, aspect="auto", interpolation="nearest", cmap="magma")
    axEce.set_yticks(range(len(perturbNames)))
    axEce.set_yticklabels(perturbNames)
    axEce.set_xticks(range(len(orderedLevelLabels)))
    axEce.set_xticklabels(orderedLevelLabels, rotation=45, ha="right")
    axEce.set_xlabel("Level")
    axEce.set_ylabel("Perturbation")
    axEce.set_title("ECE Heatmap by Perturbation and Level")
    figEce.colorbar(cax2, ax=axEce, label="ECE")
    for i in range(eceMat.shape[0]):
      for j in range(eceMat.shape[1]):
        val = eceMat[i, j]
        if (not np.isnan(val)):
          axEce.text(j, i, f"{val:.3f}", ha="center", va="center", color="white", fontsize=7)
    ecePath = storeDir / "EceHeatmap.png"
    figEce.tight_layout()
    figEce.savefig(str(ecePath), dpi=dpi, bbox_inches="tight")
    plt.close(figEce)
    print(f"ECE heatmap saved to: {ecePath}")

  # Per-level diagnostics.
  reportClassNames = results["ClassNames"]
  for pEntry in perturbList:
    pName = pEntry["Perturbation"]
    levelsReported = pEntry["Levels"]
    for lvl in levelsReported:
      lvlLabel = lvl["Level"]
      cmRaw = lvl["ConfusionMatrix"]
      if (cmRaw is not None):
        cmArr = np.array(cmRaw)
        if reportClassNames and len(reportClassNames) == cmArr.shape[0]:
          classNamesForCm = list(reportClassNames)
        else:
          classNamesForCm = [str(i) for i in range(cmArr.shape[0])]
        (storeDir / "CMs").mkdir(parents=True, exist_ok=True)
        PlotConfusionMatrix(
          cmArr,
          classNamesForCm,
          normalize=False,
          roundDigits=3,
          title=f"Confusion Matrix - {pName} - Level {lvlLabel}",
          cmap=plt.cm.Blues,
          display=False,
          save=True,
          fileName=str(storeDir / "CMs" / f"{pName}_{lvlLabel}_ConfusionMatrix.pdf"),
          fontSize=10,
          annotate=True,
          figSize=(6, 6),
          colorbar=True,
          returnFig=False,
          dpi=dpi,
        )
        print(f"Confusion matrix saved for {pName} level {lvlLabel}")

      confidences = lvl["Confidences"]
      correctness = lvl["Correctness"]
      (storeDir / "Reliability").mkdir(parents=True, exist_ok=True)
      if (confidences is not None and correctness is not None and len(confidences) == len(correctness)):
        try:
          confArr = np.array(confidences, dtype=float)
          corrArr = np.array(correctness, dtype=float)
          if (corrArr.ndim == 1 and not set(np.unique(corrArr)).issubset({0.0, 1.0})):
            pass
          else:
            bins = np.linspace(0, 1, 11)
            binAcc, binConf = [], []
            for i in range(len(bins) - 1):
              lo, hi = bins[i], bins[i + 1]
              mask = (confArr >= lo) & (confArr <= hi) if i == 0 else (confArr > lo) & (confArr <= hi)
              if (np.sum(mask) == 0):
                binAcc.append(np.nan)
                binConf.append(np.nan)
              else:
                binAcc.append(float(np.mean(corrArr[mask])))
                binConf.append(float(np.mean(confArr[mask])))
            x = [b for b in binConf if not np.isnan(b)]
            y = [a for a in binAcc if not np.isnan(a)]
            if (x):
              figRel, axRel = plt.subplots(figsize=(6, 6))
              axRel.plot([0, 1], [0, 1], "--", color="gray")
              axRel.plot(x, y, "o-", color="blue", label="Model")
              axRel.set_xlim(0, 1)
              axRel.set_ylim(0, 1)
              axRel.set_xlabel("Mean Confidence")
              axRel.set_ylabel("Accuracy")
              axRel.set_title(f"Reliability Diagram - {pName} - Level {lvlLabel}")
              relPath = storeDir / "Reliability" / f"{pName}_{lvlLabel}_Reliability.png"
              figRel.tight_layout()
              figRel.savefig(str(relPath), dpi=dpi, bbox_inches="tight")
              plt.close(figRel)
              print(f"Reliability diagram saved for {pName} level {lvlLabel}")
        except Exception as relEx:
          print(f"Warning: Failed to generate reliability diagram for {pName} level {lvlLabel}: {relEx}")
      else:
        print(f"Skipping reliability diagram for {pName} level {lvlLabel} due to missing data.")

  for perturbEntry in perturbList:
    try:
      # Robustly extract perturbation name and levels (support multiple key variants)
      pname = perturbEntry["Perturbation"]
      levelsReported = perturbEntry["Levels"]
      if not levelsReported:
        continue

      # Build tuples (numericCandidate, labelStr, accuracy) to allow numeric sorting when possible
      levelTuples = []
      for lvl in levelsReported:
        rawLabel = lvl["Level"]
        accVal = lvl["Accuracy"]
        try:
          num = float(rawLabel)
        except Exception:
          num = 0
        levelTuples.append((num, str(rawLabel), float(accVal)))

      # Sort by numeric severity when available, otherwise by label
      levelTuples = sorted(levelTuples, key=lambda x: (x[0] is None, x[0] if x[0] is not None else 0.0, x[1]))

      xLabels = [t[1] for t in levelTuples]
      yAccs = [t[2] for t in levelTuples]

      # Filename-safe perturbation name
      pertName = (pname[0].upper() + pname[1:]) if (isinstance(pname, str) and pname) else "Perturbation"
      safeName = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in pertName)
      (storeDir / "BarCharts").mkdir(parents=True, exist_ok=True)
      figPath = storeDir / "BarCharts" / f"{safeName}_Accuracy.png"

      # Call the project's PlotBarChart with the same style/params as the existing call.
      PlotBarChart(
        values=yAccs,
        labels=xLabels,
        title=f"Robustness Accuracy by Level - {pertName}",
        ylabel="Top-1 Accuracy",
        savePath=figPath,
        colors=COLORS,
        alpha=0.85,
        dpi=dpi,
        display=False,
        save=True,
        annotate=True,
      )
      print(f"Interpretation figure written to: {figPath}")
    except Exception as perr:
      pname_log = perturbEntry.get("perturbation") or perturbEntry.get("Perturbation") or "unknown"
      print(f"WARNING: Could not create figure for perturbation '{pname_log}'. Reason: {perr}")

      # Announce where the robustness report was saved.
      # Show where the report was saved.
      print(f"Robustness report saved to: {reportPath}")
      report = ReadJsonFile(str(reportPath))

      perturbations = report["Perturbations"]
      baselineRecord = [p for p in perturbations if (p["Perturbation"] == "baseline")]
      if (not baselineRecord):
        raise ValueError("Baseline record not found in robustness report.")
      baselineRecord = baselineRecord[0]["Levels"][0]
      baselineAcc = baselineRecord["Accuracy"]
      robustnessMetrics = report["RobustnessMetrics"]
      overallMCE = robustnessMetrics["OverallMce"]
      relativeDropOverall = robustnessMetrics["RelativeDropOverall"]
      perPerturbMetrics = robustnessMetrics["PerPerturbMetrics"]
      baselineMinusWorst = relativeDropOverall["BaselineMinusWorst"]
      baselineMinusMean = relativeDropOverall["BaselineMinusMean"]
      avg = report["AverageAccuracy"]
      worst = report["WorstAccuracy"]
      perturbSummaries = report["PerturbSummaries"]

      # Build a detailed interpretation report with per-perturbation analysis and actionable guidance.
      lines = [
        "Robustness Interpretation",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",  # UTC timestamp.
        f"Dataset: {report['Dataset']}",  # Dataset name.
        f"Model run: {run.name} | Weights: {str(weights)}",  # Model run and weights.
        "",
        "This report summarizes the robustness evaluation results of the model "
        "across various perturbations and severity levels. It highlights key metrics, "
        "identifies potential weaknesses, and provides actionable recommendations "
        "to improve model robustness.",
        "",
        "Overall summary:",
        f"- Best observed accuracy (baseline): {baselineAcc:.3f}",
        f"- Average accuracy across all perturbations/levels: {avg:.3f}",
        f"- Worst observed accuracy: {worst:.3f}",
        f"- mean Corruption Error (mCE-like): {overallMCE} (fraction of baseline)",
        "- Lower mCE values indicate better robustness; aim for mCE < 0.5 for good robustness.",
        f"- Relative drops: baseline-worst={baselineMinusWorst}, baseline-mean={baselineMinusMean}",
        "",
        "Per-perturbation details:"
      ]

      # Iterate through the earlier-built perturbation summaries.
      for dictRecord in perturbSummaries:
        # Extract perturbation name and level summary details.
        pname = dictRecord["Perturbation"]
        meanAcc = dictRecord["MeanAcc"]
        bestAcc = dictRecord["BestAcc"]
        worstAcc = dictRecord["WorstAcc"]
        details = dictRecord["Details"]
        # Compute drop from baseline for this perturbation's worst level.
        dropFromBaseline = baselineAcc - worstAcc
        # Append header for this perturbation.
        lines.extend([
          f"\n{pname}:",
          f"  - mean accuracy: {meanAcc:.3f} | best: {bestAcc:.3f} | worst: {worstAcc:.3f}",
          f"  - max drop from baseline: {dropFromBaseline * 100:.1f}%"
        ])
        # Level-by-level breakdown when details are present.
        for detail in details:
          # Extract level, accuracy, samples and ECE from the level detail dictionary.
          levelVal = detail["Level"]
          acc = detail["Accuracy"]
          samples = detail["Samples"]
          ece = detail["ECE"]
          # Decide whether to add a low-sample warning.
          sampleNote = "" if (samples >= 30) else " (low sample count - interpret with caution)"
          # Build an ECE note string based on available types.
          eceNote = (
            f" | ECE={ece:.3f}"
            if (isinstance(ece, (int, float)))
            else (f" | ECE={ece}" if (ece is not None) else "")
          )
          # Append a line describing this severity level's accuracy and sample count.
          lines.append(f"    - Level {levelVal}: acc={acc:.3f}, samples={samples}{sampleNote}{eceNote}")

        # Add compact per-perturbation metrics if available from extended metrics.
        perpm = next((p for p in perPerturbMetrics if (p["Perturbation"] == pname)), None)
        # Append computed metrics to the interpretation when available.
        if (perpm is not None):
          try:
            # Append AUC and normalized AUC lines.
            lines.append(
              f"  - AUC (accuracy vs severity): {perpm['AUC']:.4f} | normalized AUC: {perpm['NormAUC']:.4f}"
            )
            # Append mean ECE when present.
            # if (perpm.get("MeanECE") is not None):
            lines.append(f"  - mean ECE across levels: {perpm['MeanEce']:.4f}")
            # Append mean confidence when present.
            #             if (perpm["MeanConfidence"] is not None):
            lines.append(f"  - mean confidence: {perpm['MeanConfidence']:.4f}")
            # Append mean latency when present.
            #             if (perpm.get("MeanDurationSeconds") is not None):
            latencyMs = perpm["MeanDurationSeconds"] * 1000
            lines.append(f"  - mean latency: {latencyMs:.2f} ms")
          except Exception:
            # Ignore errors while formatting per-perturbation metrics.
            pass

        # Actionable recommendation for this perturbation based on drop magnitude.
        if (dropFromBaseline > 0.15):
          lines.append(
            "  => Recommendation: Large drop observed. Strongly consider adding this perturbation "
            "to training augmentation, use adversarial/robust training, monitor calibration, or ensemble models."
          )
        elif (dropFromBaseline > 0.05):
          lines.append(
            "  => Recommendation: Moderate degradation. Try targeted augmentation, "
            "temperature scaling for calibration, or collect more data at problematic levels."
          )
        else:
          lines.append(
            "  => Recommendation: Model performs reasonably; validate on larger sample sizes "
            "and consider expanding perturbation types."
          )

      # High-level recommendations and next steps.
      lines.append("")
      lines.append("High-level recommendations:")
      # Add tiered advice based on the worst-case drop across perturbations.
      if ((baselineAcc - worst) > 0.15):
        lines.append(
          "- Significant robustness issues detected across tested perturbations (>15% drop). "
          "Prioritize: augmentation with specific perturbations, adversarial/robust training, "
          "evaluation on holdout sets, and model ensembling where appropriate."
        )
      elif ((baselineAcc - worst) > 0.05):
        lines.append(
          "- Moderate robustness variation detected. Consider targeted augmentations, "
          "calibration (e.g., temperature scaling or label smoothing), and gathering "
          "more evaluation samples for weak conditions."
        )
      else:
        lines.append(
          "- Minimal robustness degradation observed. Confirm findings by increasing "
          "sample sizes and testing additional perturbation types (e.g., occlusion, blur, domain shifts)."
        )

      # Confidence Calibration Insights
      lines.append("")
      lines.append("Confidence Calibration Insights:")
      # Compute average confidence-accuracy gap across non-baseline perturbations
      nonBaselineMetrics = [p for p in perPerturbMetrics if p["Perturbation"] != "baseline"]
      gaps = [p["MeanConfAccGap"] for p in nonBaselineMetrics if (p["MeanConfAccGap"] is not None)]
      if (gaps):
        avgGap = float(np.mean(gaps))
        if (avgGap > 0.05):
          lines.append(
            f"- Model is overconfident under perturbation (mean confidence exceeds accuracy by {avgGap:.3f}).")
          lines.append("  => Consider temperature scaling or recalibration to align confidence with accuracy.")
        elif (avgGap < -0.05):
          lines.append(
            f"- Model is underconfident under perturbation (accuracy exceeds mean confidence by {-avgGap:.3f})."
          )
          lines.append(
            "  => May indicate conservative predictions; consider confidence recalibration or threshold tuning."
          )
        else:
          lines.append(f"- Confidence is well-aligned with accuracy (mean gap: {avgGap:.3f}).")
      else:
        lines.append("- Confidence–accuracy gap data not available.")

      # Brier score insight (if available).
      brierScores = []
      for p in perturbations:
        if (p["Perturbation"] == "baseline"):
          continue
        for lvl in p["Levels"]:
          if "Brier" in lvl and lvl["Brier"] is not None:
            brierScores.append(lvl["Brier"])
      if (brierScores):
        avgBrier = np.mean(brierScores)
        lines.append(f"- Average Brier score across perturbed levels: {avgBrier:.4f} (lower is better).")

      # Classwise Robustness Analysis.
      lines.append("")
      lines.append("Classwise Robustness Analysis:")
      allClassDrops = {}
      for p in nonBaselineMetrics:
        drops = p["ClasswiseDrops"]
        for cls, drop_val in drops.items():
          if (cls not in allClassDrops):
            allClassDrops[cls] = []
          allClassDrops[cls].append(drop_val)

      if (allClassDrops):
        # Compute mean drop per class
        meanDrops = {cls: np.mean(drops) for cls, drops in allClassDrops.items()}
        # Sort by drop (largest first)
        topFragile = sorted(meanDrops.items(), key=lambda x: x[1], reverse=True)[:5]
        lines.append("- Top fragile classes (mean accuracy drop under perturbation):")
        for cls, drop in topFragile:
          lines.append(f"  - Class '{cls}': -{drop:.1%}")
        # Suggest action
        lines.append(
          "  => Recommendation: Inspect misclassifications for these classes, augment training data with "
          "perturbed examples of these classes, or use class-balanced robust training."
        )
      else:
        lines.append("- Classwise robustness data not available (requires per-class predictions).")

      # Notes and cautions to help interpret the results.
      lines.extend([
        # Notes and cautions to help interpret the results.
        "",
        "Notes and cautions:",
        "- ECE (expected calibration error) values, when present, "
        "indicate how well model confidences match accuracy; high ECE suggests recalibration is needed.",
        "- Small sample sizes per level reduce confidence in the measured accuracy; ",
        "aim for >=30 samples per level when possible.",
        "- If making deployment decisions, always re-evaluate accuracy on ",
        "your target environment and downstream tasks.",
        # Add an explanatory section describing the step and benefits.
        "",
        "Interpretation Help:",
        "- What this step does: Evaluates how model accuracy and calibration change under controlled data ",
        "perturbations (for example: noise, brightness shifts, JPEG compression). This helps quantify model ",
        "sensitivity to input degradations.",
        "- Why it matters: Understanding robustness highlights failure modes that may occur in deployment ",
        "(poor lighting, compression artifacts, sensor noise). Addressing these can reduce unexpected model failures.",
        "- Practical next steps: If large drops are observed for a perturbation, augment training data with ",
        "that perturbation, consider robust/adversarial training, or apply calibration techniques like ",
        "temperature scaling. Validate any mitigation on a held-out test set before deployment.",
        "- How to use results: Use the per-perturbation and per-level breakdown to prioritize which corruptions ",
        "to simulate during training and which to collect more real-world data for.",
        # Additional decision-oriented guidance and ranking.
        "",
        "Decision guide and ranking:",
        "- Quick decision thresholds (example): <5% worst-drop=OK for deployment, "
        "5-15%=Moderate (fix before high-risk ",
        "deployments), >15%=High risk (mitigate before deployment). ",
        "Adjust thresholds to your business risk.",
      ])

      # Build a simple ranking of perturbations by max drop from baseline for human prioritization.
      # ranked = sorted(perturbSummaries, key=lambda x: (baselineAcc - x[3]), reverse=True)
      # ranked = sorted(perturbSummaries, key=lambda x: (baselineAcc - (x["WorstAcc"] or 0.0)), reverse=True)
      # Build a simple ranking of perturbations by max drop from baseline.
      ranked = sorted(
        perturbSummaries,
        key=lambda x: baselineAcc - (x["WorstAcc"] if (x["WorstAcc"] is not None) else 0.0),
        reverse=True
      )
      # Append ranking header.
      lines.append("- Ranked perturbations by worst-case impact (largest drop first):")
      # Append each perturbation's worst-case information to the interpretation.
      for dictRecord in ranked:
        # Extract perturbation name and worst accuracy.
        pname = dictRecord["Perturbation"]
        worstAcc = dictRecord["WorstAcc"]
        # Compute the drop from baseline for reporting.
        drop = baselineAcc - worstAcc
        # Append a line describing the worst-case impact for this perturbation.
        lines.append(f"  - {pname}: worst acc={worstAcc:.3f}, dropFromBaseline={drop * 100:.1f}%")
      # Add a short recommendation on how to prioritize fixes using this ranking.
      lines.append("")
      lines.append("- Prioritization advice:")
      lines.append(
        " 1) Focus on perturbations at the top of the ranking with large drops and reasonable sample counts. "
        " 2) For moderate drops, prototype lightweight augmentations and recalibrate confidence. "
        " 3) For large drops, prefer stronger interventions (robust training or collecting targeted data)."
      )

      # Save interpretation file.
      interpTxt = storeDir / "Interpretation.txt"
      with open(interpTxt, "w", encoding="utf-8") as f:
        # Write the joined interpretation lines to disk.
        f.write("\n".join(lines))
      # Announce that the interpretation file was written.
      # Show where the interpretation file was written.
      print(f"Interpretation written to: {interpTxt}")


def Step8SelectUncertainSamples(
  modelPath: str,
  unlabeledPool: List[str],
  k: int = 10,
  batchSize: int = 8
):
  '''Select k most uncertain samples deterministically when model missing.

  Returns list of selected paths.
  '''
  # Try model-based entropy.
  try:
    model = YOLO(modelPath, task="classify", verbose=False)
    entropies = []
    # Process in small batches to avoid per-image overhead.
    for i in range(0, len(unlabeledPool), batchSize):
      batch = unlabeledPool[i:i + batchSize]
      try:
        preds = model.predict(batch, verbose=False)
      except Exception:
        preds = [None] * len(batch)
      for pth, res in zip(batch, preds):
        ent = 0.0
        try:
          if (res is not None) and hasattr(res, "probs"):
            p = res.probs
            # Convert to list if possible.
            probs = None
            if (hasattr(p, "data")):
              try:
                probs = p.data.cpu().numpy().tolist()
              except Exception:
                probs = None
            elif (hasattr(p, "numpy")):
              try:
                probs = p.numpy().tolist()
              except Exception:
                probs = None
            elif (hasattr(p, "tolist")):
              try:
                probs = p.tolist()
              except Exception:
                probs = None
            if (probs and len(probs) > 0):
              ent = EntropyFromProbs(probs)
        except Exception:
          ent = 0.0
        entropies.append((ent, pth))
    # Sort by uncertainty (ascending) and return top k.
    entropies.sort(key=lambda x: x[0])
    selected = [pth for _, pth in entropies[:k]]
    print(f"Selected {len(selected)} uncertain samples using model entropy.")
    return selected
  except Exception:
    pass
  # Fallback: use deterministic hash-based selection.
  scored = [(HashScore(p), p) for p in unlabeledPool]
  scored.sort(key=lambda x: x[0], reverse=True)
  return [p for _, p in scored[:k]]


def Step8ComputeEmbedding(imagePath):
  """Compute an embedding vector for an image.

  Attempts to use a pretrained ResNet18 for semantic embeddings. If ResNet18
  cannot be used for any reason, falls back to a compact normalized grayscale
  vector which is padded or truncated to a stable feature dimension.
  """
  try:
    # Initialize model singleton and related attributes if not already cached.
    if (not hasattr(Step8ComputeEmbedding, "_model")):
      device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
      # Load a small pretrained ResNet for semantic features.
      model = resnet18(pretrained=True)
      # Replace classification head with identity to extract features.
      model.fc = torch.nn.Identity()
      model.to(device)
      model.eval()
      # Standard ImageNet preprocessing transform.
      transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
      ])
      # Cache model, transform, device, and expected feature dimension.
      Step8ComputeEmbedding._model = model
      Step8ComputeEmbedding._transform = transform
      Step8ComputeEmbedding._device = device
      # ResNet18 feature dimension after removing head is 512.
      Step8ComputeEmbedding._featDim = 512

    # Local references to cached objects.
    model = Step8ComputeEmbedding._model
    transform = Step8ComputeEmbedding._transform
    device = Step8ComputeEmbedding._device

    # Open image and build input tensor.
    img = Image.open(imagePath).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    # Run forward pass without computing gradients and return flattened vector.
    with torch.no_grad():
      feat = model(tensor)
    if (isinstance(feat, torch.Tensor)):
      featArr = feat.cpu().numpy().flatten()
    else:
      featArr = np.asarray(feat).flatten()

    # Ensure a stable length by truncating or padding to _featDim.
    featDim = getattr(Step8ComputeEmbedding, "_featDim", featArr.size)
    if (featArr.size < featDim):
      padded = np.zeros((featDim,), dtype=float)
      padded[: featArr.size] = featArr
      featArr = padded
    else:
      featArr = featArr[:featDim]

    return featArr.tolist()

  except Exception as e:
    # Fallback: compute a compact grayscale downsampled vector if ResNet fails.
    print(f"Warning: Using fallback embedding method for image: {imagePath}. Error: {e}")
    try:
      img = Image.open(imagePath).convert("L")
      img = img.resize((32, 32))
      arr = np.asarray(img, dtype=np.float32).flatten()
      # Normalize values to [0,1] range if possible.
      if (arr.max() > 0):
        arr = arr / 255.0

      # Pad or truncate to the cached feature dimension for consistency.
      featDim = getattr(Step8ComputeEmbedding, "_featDim", 32 * 32)
      if (arr.size < featDim):
        padded = np.zeros((featDim,), dtype=float)
        padded[: arr.size] = arr
        arr = padded
      else:
        arr = arr[:featDim]
      return arr.tolist()
    except Exception:
      # As a last resort, return a zero vector of stable length.
      return [0.0] * getattr(Step8ComputeEmbedding, "_featDim", (32 * 32))


def Step8ClusterCoverage(selectedPaths, allEmbeddings, nClusters=10):
  """Return fraction of clusters covered by selectedPaths.

  allEmbeddings: dict path->embedding
  selectedPaths: list of paths
  """

  # Build an array of embeddings in deterministic order and pad/truncate to uniform length.
  paths = list(allEmbeddings.keys())
  # Collect embeddings, compute max length.
  embeddingsList = [allEmbeddings[p] for p in paths]
  lengths = [len(e) for e in embeddingsList]
  maxLen = max(lengths) if lengths else 0
  # Create a 2D array with shape (n_samples, maxLen) and fill with zeros.
  X = np.zeros((len(embeddingsList), maxLen), dtype=float)
  for i, e in enumerate(embeddingsList):
    eArr = np.asarray(e, dtype=float)
    if (eArr.size >= maxLen):
      X[i, :] = eArr[:maxLen]
    else:
      X[i, : eArr.size] = eArr
  # Choose number of clusters proportional to sqrt of pool size but cap.
  k = min(max(2, int(np.sqrt(len(paths)))), nClusters)
  try:
    kmeans = KMeans(n_clusters=k, random_state=0)
    labels = kmeans.fit_predict(X)
  except Exception:
    labels = np.zeros(len(paths), dtype=int)

  pathToLabel = {p: int(l) for p, l in zip(paths, labels)}
  selectedLabels = set()
  for s in selectedPaths:
    # selectedPaths may be string paths; ensure we compare string keys.
    key = str(s)
    if (key in pathToLabel):
      selectedLabels.add(pathToLabel[key])
  coverage = (len(selectedLabels) / float(k)) if k > 0 else 0.0
  return coverage, int(k), len(selectedLabels)


def Step9DeterministicBaseAcc(targetPath: str) -> float:
  h = hashlib.sha1(targetPath.encode("utf-8")).hexdigest()
  val = (int(h[:8], 16) % 1000) / 1000.0
  # Map into a reasonable base accuracy range [0.55, 0.85].
  return 0.55 + 0.3 * val


def Step9EvaluateModelOnTestSplit(model, testDir: Path, maxSamples: int = 500) -> float:
  # Iterate images in testDir/classX and run model.predict, compute top1 accuracy.
  images = []
  classDirs = sorted([d for d in testDir.iterdir() if d.is_dir()])
  classNameToIdx = {d.name: idx for idx, d in enumerate(classDirs)}
  for d in classDirs:
    for p in d.rglob("*.png"):
      images.append((p, classNameToIdx[d.name]))
    for p in d.rglob("*.jpg"):
      images.append((p, classNameToIdx[d.name]))
  if (len(images) == 0):
    raise FileNotFoundError(f"No images found under test split: {testDir}")
  images = images[:maxSamples]
  correct = 0
  total = 0
  for p, gt in images:
    try:
      preds = model.predict(str(p), verbose=False)
      if ((len(preds) > 0) and hasattr(preds[0], "probs")):
        probs = None
        pvec = preds[0].probs
        try:
          if hasattr(pvec, "data"):
            maybe = pvec.data
            try:
              probs = maybe.cpu().numpy().tolist()
            except Exception:
              try:
                probs = maybe.numpy().tolist()
              except Exception:
                probs = None
          elif hasattr(pvec, "numpy"):
            try:
              probs = pvec.numpy().tolist()
            except Exception:
              probs = None
          elif hasattr(pvec, "tolist"):
            try:
              probs = pvec.tolist()
            except Exception:
              probs = None
        except Exception:
          probs = None
        if (probs is not None and len(probs) > 0):
          predIdx = int(max(range(len(probs)), key=lambda i: probs[i]))
          if (predIdx == int(gt)):
            correct += 1
    except Exception:
      pass
    total += 1
  return (correct / total) if total > 0 else 0.0


def Step10DeterministicGroupMetrics(
  predictionsPath: Optional[str],
  groups: Optional[List[str]] = None
) -> Optional[Dict[str, Any]]:
  '''
  Return per-group accuracy and counts based on a predictions CSV file.

  The CSV must contain:
    - A 'group' column identifying subgroup membership. For example,
      this could be demographic groups like 'male', 'female', etc.
    - A 'true' column with ground-truth labels (integers or missing).
    - Sufficient information to derive predicted class indices
      (via internal parsing logic in ExtractClassIndexAndConf).

  If `predictionsPath` is None, or if the file is missing, malformed,
  or lacks required columns, the function returns None.

  If `groups` is None, all unique non-null values in the 'group' column
  are used (sorted lexicographically). Otherwise, metrics are computed
  only for the specified groups (missing groups yield count=0, accuracy=None).

  Returns:
      A dictionary with:
        - 'Groups': mapping from group name to {'Accuracy': float | None, 'Count': int}
        - 'Disparity': max(accuracies) - min(accuracies) over groups with valid accuracy,
                       or 0.0 if no group has valid accuracy.
      Returns None if metrics cannot be computed.
  '''
  # Check if predictions path is provided.
  if (predictionsPath is None):
    print("Warning: No predictions path provided for group metrics.")
    return None

  # Attempt to load and process the predictions CSV.
  try:
    # Load the predictions CSV into a DataFrame.
    df = LoadPredictionsCSV(predictionsPath)
    # Validate that DataFrame is not None and not empty.
    if (df is None or df.empty):
      print("Warning: Predictions CSV is missing or empty for group metrics.")
      return None

    # Ensure the 'group' column exists in the DataFrame.
    if ("group" not in df.columns):
      print("Warning: 'group' column missing in predictions CSV for group metrics.")
      return None

    # Determine the list of groups to report on.
    if (groups is None):
      # Extract unique non-null group values and sort them as strings.
      try:
        groups = sorted([str(x) for x in df["group"].dropna().unique().tolist()])
      except Exception:
        # Return None if group extraction fails.
        return None
    else:
      # Convert all provided groups to strings for consistent comparison.
      groups = [str(g) for g in groups]

    # Extract predicted class indices from the DataFrame.
    try:
      predIdxList, _, _ = ExtractClassIndexAndConf(df)
    except Exception:
      # Return None if prediction extraction fails.
      return None

    # Validate that prediction list matches DataFrame length.
    if (len(predIdxList) != len(df)):
      return None

    # Initialize true label list as None.
    trueList = None
    # Check if 'true' column exists for ground truth labels.
    if ("true" in df.columns):
      # Initialize an empty list for true labels.
      trueList = []
      # Iterate over each value in the 'true' column.
      for v in df["true"].tolist():
        # Attempt to convert value to integer.
        try:
          trueList.append(int(v))
        except (TypeError, ValueError):
          # Append None for invalid or missing labels.
          trueList.append(None)
      # Validate that true label list matches DataFrame length.
      if (len(trueList) != len(df)):
        return None

    # Initialize the report dictionary with a "Groups" key.
    report: Dict[str, Any] = {"Groups": {}}
    # Iterate over each group to compute metrics.
    for g in groups:
      # Create a boolean mask for rows belonging to the current group.
      try:
        mask = (df["group"].astype(str) == str(g)).tolist()
      except Exception:
        # Default to all-false mask if comparison fails.
        mask = [False] * len(df)
      # Collect indices where mask is True.
      indices = [i for i, m in enumerate(mask) if m]
      # Count the number of samples in this group.
      cnt = len(indices)

      # Handle empty groups.
      if (cnt == 0):
        # Record zero count and undefined accuracy for empty groups.
        report["Groups"][g] = {"Accuracy": None, "Count": 0}
      else:
        # Initialize counters for correct and valid predictions.
        correct = 0
        valid = 0
        # Compute accuracy only if true labels are available.
        if (trueList is not None):
          # Iterate over indices belonging to this group.
          for i in indices:
            # Retrieve true label and predicted index.
            t = trueList[i]
            p = predIdxList[i] if (i < len(predIdxList)) else None
            # Skip if either label or prediction is missing.
            if (t is None or p is None):
              continue
            # Compare true and predicted labels as integers.
            try:
              if (int(p) == int(t)):
                correct += 1
              valid += 1
            except (TypeError, ValueError):
              # Skip invalid comparisons.
              continue
          # Compute accuracy if there are valid comparisons.
          acc = (correct / valid) if (valid > 0) else None
        else:
          # Set accuracy to None if no true labels exist.
          acc = None
        # Store rounded accuracy (if defined) and count in the report.
        report["Groups"][g] = {
          "Accuracy": round(acc, 3) if (acc is not None) else None,
          "Count"   : cnt
        }

    # Collect all valid (non-None) accuracies for disparity calculation.
    validAccuracies = [
      report["Groups"][g]["Accuracy"]
      for g in groups
      if (report["Groups"][g]["Accuracy"] is not None)
    ]
    # Compute disparity as the range of valid accuracies.
    report["Disparity"] = (
      round(max(validAccuracies) - min(validAccuracies), 3)
      if (validAccuracies)
      else 0.0
    )

    # Return the completed report.
    return report

  except Exception as ex:
    print(f"Warning: Unexpected error during group metrics computation: {ex}")
    # Return None on any unexpected error during processing.
    return None


def Step11DriftDetection(
  curPred: Path,
  baselineProvided: Optional[Path],
  metric: str,
  storeDir: Path,
  maxSamples: int,
  threshold: float,
  dpi: int,
  seed: int = 42,
) -> None:
  '''
  Perform distributional drift detection between baseline and current predictions.

  Supports PSI (Population Stability Index) on class frequencies and JSD (Jensen-Shannon Divergence)
  on per-class confidence distributions. Designed for research use with interpretable outputs.
  '''

  try:
    fileName = str(curPred.name)
    postfixFile = fileName.replace(".csv", "") + f"_{metric}_{threshold}"
    storeDir = Path(storeDir) / f"Drift_{postfixFile}"
    storeDir.mkdir(parents=True, exist_ok=True)
    print(f"\nProcessing drift detection for file: {curPred} and metric: {metric} with threshold: {threshold}")

    # Load current predictions CSV using utility.
    currentDf = LoadPredictionsCSV(str(curPred), maxSamples=maxSamples, seed=seed)
    # Validate successful loading.
    if (currentDf is None):
      print(f"Warning: Failed to load current predictions: {curPred}. Skipping this file.")
      return

    # Load baseline predictions if provided; otherwise synthesize from current.
    if (baselineProvided is not None):
      # Attempt to load user-provided baseline.
      baselineDf = LoadPredictionsCSV(str(baselineProvided), maxSamples=maxSamples, seed=seed)
      # Fall back to synthetic baseline if loading fails.
      if (baselineDf is None):
        print(
          f"Warning: Could not load baseline predictions: {baselineProvided}. "
          f"Proceeding with synthetic baseline for this run."
        )
        baselineDf = None
    else:
      # No baseline provided; initialize as None.
      baselineDf = None

    # Extract predicted indices, confidences, and probability arrays for current data.
    currentIdxs, currentConfs, currentProbs = ExtractClassIndexAndConf(currentDf)
    # Store extracted fields in DataFrame for consistency.
    currentDf["_predIdx"] = currentIdxs
    currentDf["_predConf"] = currentConfs
    currentDf["_probsArr"] = currentProbs

    # Class index to labels mapping (if available).
    classIdxToLabel = {}
    if ("true_name" in currentDf.columns):
      print("Mapping class indices to labels from 'true_name' column.")
      trueNames = currentDf["true_name"].tolist()
      predIdxs = currentDf["true"].tolist()
      for idx, name in zip(predIdxs, trueNames):
        if (idx is not None and name is not None and not np.isnan(idx)):
          classIdxToLabel[str(idx)] = str(name)
    print(f"Discovered {len(classIdxToLabel)} class index to label mappings.")

    # Synthesize baseline if not provided.
    if (baselineDf is None):
      # Create synthetic baseline by random subsampling of current data.
      print("Synthesizing baseline from current predictions (no --baseline provided)")
      baselineDf = currentDf.sample(frac=0.5, random_state=seed).reset_index(drop=True)

    # Extract predicted indices, confidences, and probability arrays for baseline.
    baselineIdxs, baselineConfs, baselineProbs = ExtractClassIndexAndConf(baselineDf)
    # Store extracted fields in baseline DataFrame.
    baselineDf["_predIdx"] = baselineIdxs
    baselineDf["_predConf"] = baselineConfs
    baselineDf["_probsArr"] = baselineProbs

    # Determine number of classes from available data.
    allProbs = [p for p in currentDf["_probsArr"].tolist() if (p is not None)]
    numClasses = 0
    # Prefer probability vector length to infer class count.
    if (len(allProbs) > 0):
      numClasses = int(max([len(p) for p in allProbs]))
    else:
      # Fallback to max predicted index + 1.
      preds = [p for p in currentDf["_predIdx"].tolist() if (p is not None)]
      if (len(preds) > 0):
        numClasses = int(max(preds) + 1)
    # Abort if class count cannot be determined.
    if (numClasses == 0):
      print(f"Warning: Could not determine number of classes from predictions for file {curPred}. Skipping.")
      return

    # Define default thresholds for common metrics.
    metricDefaults = {
      "psi": {"watch": 0.1, "action": 0.25},
      "jsd": {"watch": 0.05, "action": 0.15},
      "kl" : {"watch": 0.02, "action": 0.05},
    }

    # Initialize threshold values based on user input or defaults.
    userActionThreshold = float(threshold)
    watchThreshold = userActionThreshold * 0.5
    actionThreshold = userActionThreshold

    # Override with metric-specific defaults if user used a default value.
    try:
      defaultPair = metricDefaults.get(metric, None)
      if (defaultPair is not None and float(threshold) == defaultPair.get("watch", threshold)):
        watchThreshold = defaultPair.get("watch")
        actionThreshold = defaultPair.get("action")
    except Exception:
      pass

    # Compute global class frequency histograms for PSI (if applicable).
    if (metric == "psi"):
      # Build class count histograms for baseline and current.
      baseHist = np.bincount(
        [int(x) for x in baselineIdxs if (x is not None and not np.isnan(x))],
        minlength=numClasses
      )
      currHist = np.bincount(
        [int(x) for x in currentIdxs if (x is not None and not np.isnan(x))],
        minlength=numClasses
      )
      # Compute global PSI once (for overall shift).
      globalPsi = ComputePSI(baseHist, currHist, buckets=numClasses)
    else:
      globalPsi = None

    # Initialize per-class metrics dictionary.
    perClassMetrics = {}
    # Iterate over each class to compute drift metric.
    for classIdx in range(numClasses):
      metricVal = float("nan")
      baseCount = 0
      currentCount = 0
      # Compute metric based on selected type.
      if (metric == "psi"):
        # For PSI, we use global histogram; per-class PSI is not standard.
        # Instead, report class frequency change as supplementary info.
        baseCount = int(baseHist[classIdx]) if (baseHist is not None) else 0
        currentCount = int(currHist[classIdx]) if (currHist is not None) else 0
        # Use normalized frequency difference as proxy for per-class impact.
        baseFreq = baseCount / (np.sum(baseHist) + 1e-8)
        currFreq = currentCount / (np.sum(currHist) + 1e-8)
        # Absolute frequency shift (not PSI) — more interpretable per class.
        metricVal = abs(currFreq - baseFreq)
      elif (metric == "jsd"):
        # Extract confidence scores for this class from probability vectors.
        baseConf = []
        for p in baselineDf["_probsArr"].tolist():
          if (p is None) or (len(p) <= classIdx):
            baseConf.append(0.0)
          else:
            baseConf.append(float(p[classIdx]))
        currConf = []
        for p in currentDf["_probsArr"].tolist():
          if (p is None) or (len(p) <= classIdx):
            currConf.append(0.0)
          else:
            currConf.append(float(p[classIdx]))
        # Compute histograms of confidence scores.
        try:
          histBase, _ = np.histogram(baseConf, bins=20, range=(0.0, 1.0))
          histCurr, _ = np.histogram(currConf, bins=20, range=(0.0, 1.0))
          # Add small epsilon to avoid log(0) in JSD.
          histBase = histBase.astype(float) + 1e-8
          histCurr = histCurr.astype(float) + 1e-8
          metricVal = ComputeJSD(histBase, histCurr)
          baseCount = len(baseConf)
          currentCount = len(currConf)
        except Exception:
          metricVal = float("nan")
      elif (metric == "kl"):
        # Extract confidence scores for this class (same as JSD).
        baseConf = []
        for p in baselineDf["_probsArr"].tolist():
          if (p is None) or (len(p) <= classIdx):
            baseConf.append(0.0)
          else:
            baseConf.append(float(p[classIdx]))
        currConf = []
        for p in currentDf["_probsArr"].tolist():
          if (p is None) or (len(p) <= classIdx):
            currConf.append(0.0)
          else:
            currConf.append(float(p[classIdx]))
        # Compute histograms.
        try:
          histBase, _ = np.histogram(baseConf, bins=20, range=(0.0, 1.0))
          histCurr, _ = np.histogram(currConf, bins=20, range=(0.0, 1.0))
          # Smooth to avoid zeros.
          histBase = histBase.astype(float) + 1e-8
          histCurr = histCurr.astype(float) + 1e-8
          # Compute KL(current || baseline)
          metricVal = ComputeKL(histCurr, histBase)
          baseCount = len(baseConf)
          currentCount = len(currConf)
        except Exception:
          metricVal = float("nan")
      else:
        # Truly unsupported metric.
        metricVal = float("nan")

      # Determine judgement based on thresholds.
      judgement = "Unknown"
      try:
        if (not np.isfinite(metricVal)) or (metricVal is None):
          judgement = "Unknown"
        else:
          if (float(metricVal) >= actionThreshold):
            judgement = "Action"
          elif (float(metricVal) >= watchThreshold):
            judgement = "Watch"
          else:
            judgement = "Safe"
      except Exception:
        judgement = "Unknown"

      # Store per-class result.
      perClassMetrics[str(classIdx)] = {
        "Metric"      : (float(metricVal) if np.isfinite(metricVal) else None),
        "BaseCount"   : baseCount,
        "CurrentCount": currentCount,
        "Judgement"   : judgement,
      }

    # Compute global summary metric.
    metricValues = [v["Metric"] for v in perClassMetrics.values() if (v["Metric"] is not None)]
    globalMetric = float(np.mean(metricValues)) if (len(metricValues) > 0) else None
    # Also support global PSI as alternative global metric.
    if (metric == "psi") and (globalPsi is not None):
      globalMetric = float(globalPsi)

    # Identify classes requiring immediate action.
    alertedClasses = [
      int(k) for k, v in perClassMetrics.items()
      if (v.get("Judgement") == "Action")
    ]

    # Assemble final drift report.
    driftReport = {
      "UsedConfig"      : {
        "Current"   : str(curPred),
        "Baseline"  : (str(baselineProvided) if (baselineProvided) else "Synthetic"),
        "Metric"    : metric,
        "Thresholds": {"Watch": float(watchThreshold), "Action": float(actionThreshold)},
      },
      "NumClasses"      : int(numClasses),
      "PerClass"        : perClassMetrics,
      "GlobalMetricMean": globalMetric,
      "AlertedClasses"  : alertedClasses,
    }

    # Save JSON report.
    outPath = storeDir / f"DriftReport_{postfixFile}.json"
    DumpJsonFile(str(outPath), driftReport)
    print(f"Drift report saved to: {outPath}")

    # Save per-class CSV for external analysis.
    perClassRows = []
    for clsKey, stats in perClassMetrics.items():
      perClassRows.append({
        "ClassIndex"  : int(clsKey),
        "Metric"      : stats.get("Metric"),
        "BaseCount"   : stats.get("BaseCount"),
        "CurrentCount": stats.get("CurrentCount"),
        "Judgement"   : stats.get("Judgement"),
      })
    perClassDf = pd.DataFrame(perClassRows)
    perClassCsv = storeDir / f"PerClassDrift_{postfixFile}.csv"
    perClassDf.to_csv(perClassCsv, index=False)
    print(f"Per-class drift CSV saved to: {perClassCsv}")

    # Generate human-readable interpretation.
    interp = storeDir / f"DriftInterpretation_{postfixFile}.txt"
    lines = []
    lines.append(f"Drift analysis for current predictions: {str(curPred)}.")
    lines.append("")
    if (globalMetric is None):
      lines.append("No numeric drift metric could be computed. Ensure probabilities or predicted indices are present.")
    else:
      lines.append(f"Global {metric.upper()} (mean across classes): {globalMetric:.4f}.")
      lines.append("")
      lines.append(f"Thresholds used: Watch >= {watchThreshold} , Action >= {actionThreshold}.")
      lines.append("")
      lines.append("Judgement glossary:")
      lines.append("  - SAFE: Metric below Watch threshold. Continue routine monitoring.")
      lines.append("  - WATCH: Metric between Watch and Action thresholds. Investigate and monitor closely.")
      lines.append("  - ACTION: Metric above Action threshold. Immediate investigation recommended.")
      lines.append("")
      lines.append("Metric explanations:")
      if (metric == "psi"):
        lines.append(
          "  - PSI (Population Stability Index): Measures shift in class frequency distribution. "
          "Computed globally; per-class values show absolute frequency difference. "
          "Heuristics: <0.1 (safe), 0.1-0.25 (watch), >0.25 (action)."
        )
      elif (metric == "jsd"):
        lines.append(
          "  - JSD (Jensen-Shannon Divergence): Symmetric divergence between confidence distributions per class. "
          "Range [0,1]; higher = more shift. Heuristics: <0.05 (safe), 0.05-0.15 (watch), >0.15 (action)."
        )
      else:
        lines.append("  - Custom or unsupported metric. Interpret with caution.")
      lines.append("")
      lines.append("What is reported per class:")
      lines.append("  - Metric: Drift score (higher = more shift).")
      lines.append("  - BaseCount / CurrentCount: Sample sizes (low counts reduce reliability).")
      lines.append("  - Judgement: Actionability based on thresholds.")
      lines.append("")

      # Per-class breakdown.
      anyAlert = False
      for clsKey, stats in perClassMetrics.items():
        val = stats.get("Metric")
        if (val is None):
          lines.append(f"  - Class {clsKey}: metric=Unknown -> {stats.get('Judgement')}")
          continue
        if (stats.get("Judgement") == "Action"):
          anyAlert = True
          lines.append(
            f"  - Class {clsKey}: metric={val:.4f} (BASE={stats.get('BaseCount')}, "
            f"CURR={stats.get('CurrentCount')}) -> ACTION."
          )
          lines.append("      Suggested diagnostics:")
          lines.append("        1) Inspect input preprocessing and labeling for this class.")
          lines.append("        2) Check for upstream data source or pipeline changes.")
          lines.append("        3) Consider targeted data collection or reweighting.")
        elif (stats.get("Judgement") == "Watch"):
          lines.append(
            f"  - Class {clsKey}: metric={val:.4f} (BASE={stats.get('BaseCount')}, "
            f"CURR={stats.get('CurrentCount')}) -> WATCH."
          )
          lines.append("      Suggested diagnostics:")
          lines.append("        1) Increase monitoring frequency.")
          lines.append("        2) Collect additional validation samples for spot checks.")
        else:
          lines.append(
            f"  - Class {clsKey}: metric={val:.4f} (BASE={stats.get('BaseCount')}, "
            f"CURR={stats.get('CurrentCount')}) -> SAFE."
          )

      lines.append("")
      if (anyAlert):
        lines.append("Global recommendations:")
        lines.append("  - Prioritize ACTION classes for investigation.")
        lines.append("  - Validate data pipeline integrity and label quality.")
        lines.append("  - Consider model fine-tuning or importance weighting if drift is persistent.")
      else:
        lines.append("No significant drift detected. Continue routine monitoring.")

      lines.append("")
      lines.append("Caveats:")
      lines.append("  - Small sample sizes (<30) reduce metric reliability.")
      lines.append("  - Metrics summarize distribution-level shifts; may miss localized failures.")
      lines.append("  - Thresholds are heuristics; adapt to your risk tolerance and domain.")

    # Write interpretation file.
    with open(interp, "w", encoding="utf-8") as f:
      f.write("\n".join(lines))
    print(f"Interpretation written to: {interp}")

    # Print machine-readable summary.
    print(f"DRIFT_SUMMARY: metric={metric}; global={globalMetric}; alerted={len(alertedClasses)}")

    # Generate enhanced bar plot of per-class drift metrics with class names.
    labels = list(perClassMetrics.keys())
    labelsNames = [
      str(k) + ":" + classIdxToLabel.get(k, f"Class_{k}")
      for k in labels
    ]

    # Extract metric values, defaulting to 0.0 for missing entries.
    values = [perClassMetrics[k]["Metric"] if (perClassMetrics[k]["Metric"] is not None) else 0.0 for k in labels]

    # Determine figure dimensions based on number of classes.
    figWidth = max(6, len(labels) * 0.5)
    figHeight = 3.5
    # Create a new figure and axis for the plot.
    fig, ax = plt.subplots(figsize=(figWidth, figHeight))

    # Create colored bars based on the judgement category.
    bars = ax.bar(labelsNames, values)
    for i, bar in enumerate(bars):
      # Retrieve the judgement for the current class index.
      judgement = perClassMetrics[labels[i]]["Judgement"]
      # Assign color and transparency based on judgement.
      if (judgement == "Action"):
        bar.set_color("red")
        bar.set_alpha(0.85)
      elif (judgement == "Watch"):
        bar.set_color("gold")
        bar.set_alpha(0.85)
      else:
        bar.set_color("green")
        bar.set_alpha(0.85)

    # Add horizontal threshold lines with descriptive labels.
    ax.axhline(y=actionThreshold, color="red", linestyle="--", linewidth=1.2, label=f"Action ≥ {actionThreshold}")
    ax.axhline(y=watchThreshold, color="orange", linestyle=":", linewidth=1.2, label=f"Watch ≥ {watchThreshold}")

    # Set y-axis limits with padding for annotations.
    yMax = max(values) if values else 0.0
    yUpper = max(0.2, yMax * 1.3) if yMax > 0 else 0.2
    ax.set_ylim(0, yUpper)

    # Annotate each bar with its numeric metric value.
    for i, v in enumerate(values):
      # Format value to three decimal places; handle edge cases.
      textVal = f"{v:.3f}" if (v is not None and not np.isnan(v)) else "–"
      # Position text slightly above the top of the bar.
      ax.text(i, v + (yUpper * 0.02), textVal, ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Label axes and set plot title.
    ax.set_xlabel("Class", fontsize=10)
    ax.set_ylabel(f"{metric.upper()} Metric", fontsize=10)
    ax.set_title("Per-Class Drift Analysis", fontsize=11, fontweight="bold")

    # Add a compact legend in the upper right corner.
    ax.legend(loc="upper right", fontsize=8, frameon=True, fancybox=True, shadow=False)

    # Rotate x-axis labels if there are many classes to prevent overlap.
    if (len(labelsNames) > 10):
      plt.xticks(rotation=45, ha="right")
    else:
      plt.xticks(rotation=0)

    # Add subtle horizontal grid lines for easier value estimation.
    ax.grid(axis="y", linestyle="-", linewidth=0.5, alpha=0.3)

    # Adjust layout to prevent clipping of labels or titles.
    plt.tight_layout()

    # Save the final figure to disk with specified DPI.
    figPath = storeDir / f"DriftPlot_{postfixFile}.png"
    plt.savefig(figPath, dpi=dpi, bbox_inches="tight")
    # Close the plot to free memory.
    plt.close()
    # Print confirmation message.
    print(f"Drift plot saved to: {figPath}")

    print("Done for file: ", curPred)

  except Exception as e:
    print(f"Unexpected error processing {curPred}: {e}")


def Step12FitTemperatureScaling(probsList, labelsList, maxIter: int = 200):
  '''Fit scalar temperature by minimizing negative log-likelihood.

  Uses a coarse grid search for robustness and returns a float temperature.
  '''
  try:
    stacked = np.stack([np.array(p, dtype=float) for p in probsList if p is not None])
    labelsArr = np.array(labelsList, dtype=int)
    N, C = stacked.shape
    if (N == 0):
      return 1.0
    eps = 1e-12
    logits = np.log(np.clip(stacked, eps, 1.0 - eps))

    def nllForTemp(t):
      tVal = max(t, 1e-6)
      scaled = logits / tVal
      a = scaled - np.max(scaled, axis=1, keepdims=True)
      expa = np.exp(a)
      probsScaled = expa / np.sum(expa, axis=1, keepdims=True)
      idx = labelsArr
      nll = -np.mean(np.log(np.clip(probsScaled[np.arange(N), idx], eps, 1.0)))
      return nll

    grid = np.concatenate((np.linspace(0.05, 1.0, 20), np.linspace(1.1, 10.0, 20)))
    bestT = 1.0
    bestNll = nllForTemp(1.0)
    for t in grid:
      val = nllForTemp(t)
      if (val < bestNll):
        bestNll = val
        bestT = float(t)
    return float(bestT)
  except Exception:
    return 1.0


def Step12ApplyTemperatureScaling(probsList, temperature: float):
  '''Apply temperature scaling to a list of probability vectors and return a list of scaled vectors.

  Returns a list with the same length as the input where None entries are preserved.
  '''
  try:
    tempVal = max(1e-6, float(temperature))
    outList = []
    eps = 1e-12
    for p in probsList:
      if (p is None):
        outList.append(None)
        continue
      arr = np.array(p, dtype=float)
      logits = np.log(np.clip(arr, eps, 1.0 - eps))
      scaled = logits / tempVal
      a = scaled - np.max(scaled)
      expa = np.exp(a)
      probsScaled = expa / np.sum(expa)
      outList.append(probsScaled)
    return outList
  except Exception:
    return list(probsList)


def Step12FitIsotonicCalibration(predProbs: np.ndarray, trueLabels: np.ndarray):
  '''Fit a one-vs-rest isotonic regressor per class.

  predProbs is (N, C) and trueLabels is (N,).
  Returns a list of fitted IsotonicRegression objects.
  '''
  nSamples, nClasses = predProbs.shape
  isotonicList = []
  for c in range(nClasses):
    # Prepare target: 1 if sample belongs to class c, else 0.
    y = (trueLabels == c).astype(float)
    x = predProbs[:, c]
    # Fit isotonic with out_of_bounds='clip' to keep predictions in [min, max].
    iso = IsotonicRegression(out_of_bounds="clip")
    try:
      iso.fit(x, y)
    except Exception:
      # Fallback: create a trivial regressor that returns input.
      iso = None
    isotonicList.append(iso)
  return isotonicList


def Step12ApplyIsotonicCalibration(predProbs: np.ndarray, isotonicList: List[IsotonicRegression]):
  '''Apply per-class isotonic regressors to probability matrix and renormalize.

  Returns calibrated probabilities as numpy array of shape (N, C).
  '''
  calibrated = np.zeros_like(predProbs, dtype=float)
  nSamples, nClasses = predProbs.shape
  for c in range(nClasses):
    iso = isotonicList[c]
    col = predProbs[:, c]
    if (iso is None):
      calibrated[:, c] = col
    else:
      try:
        calibrated[:, c] = iso.transform(col)
      except Exception:
        # Transform may fail for constant arrays; fallback to identity.
        calibrated[:, c] = col
  # Ensure non-negative and renormalize per sample.
  calibrated = np.clip(calibrated, 0.0, None)
  rowSums = calibrated.sum(axis=1, keepdims=True)
  # Avoid division by zero by replacing zeros with 1.0 before division.
  rowSums[rowSums == 0.0] = 1.0
  calibrated = calibrated / rowSums
  return calibrated


def Step12ComputeReliability(probs: np.ndarray, labelsArr: np.ndarray, bins: int = 15) -> Any:
  confidences = np.max(probs, axis=1)
  preds = np.argmax(probs, axis=1)
  correct = (preds == labelsArr).astype(float)
  boundaries = np.linspace(0.0, 1.0, bins + 1)
  binAcc = []
  binConf = []
  binCounts = []
  for i in range(bins):
    lo, hi = boundaries[i], boundaries[i + 1]
    if (i == 0):
      inBin = (confidences >= lo) & (confidences <= hi)
    else:
      inBin = (confidences > lo) & (confidences <= hi)
    cnt = int(np.sum(inBin))
    if (cnt == 0):
      binAcc.append(0.0)
      binConf.append(0.0)
      binCounts.append(0)
    else:
      binAcc.append(float(np.mean(correct[inBin])))
      binConf.append(float(np.mean(confidences[inBin])))
      binCounts.append(cnt)
  return {"binAcc": binAcc, "binConf": binConf, "binCounts": binCounts}


def Step12ApplyHistogramBinning(
  probsTrain,
  labelsTrain,
  probsTest,
  nBins=10
):
  """
  Apply histogram binning calibration to multiclass probabilities.

  Args:
      probsTrain: Training probability matrix (N x C).
      labelsTrain: True labels for training set (N,).
      probsTest: Test probability matrix to calibrate (M x C).
      nBins: Number of confidence bins (default: 10).

  Returns:
      Calibrated probability matrix (M x C).
  """
  # Extract top confidence and correctness on training set.
  confTrain = np.max(probsTrain, axis=1)
  predTrain = np.argmax(probsTrain, axis=1)
  correctTrain = (predTrain == labelsTrain).astype(int)

  # Define bin edges (equal-width bins from 0 to 1).
  binEdges = np.linspace(0.0, 1.0, nBins + 1)
  binIndices = np.digitize(confTrain, binEdges) - 1
  # Clip indices to valid range [0, nBins - 1].
  binIndices = np.clip(binIndices, 0, nBins - 1)

  # Compute empirical accuracy per bin.
  binAccuracies = np.zeros(nBins)
  binCounts = np.zeros(nBins, dtype=int)
  for i in range(nBins):
    mask = (binIndices == i)
    if (np.any(mask)):
      binAccuracies[i] = np.mean(correctTrain[mask])
      binCounts[i] = np.sum(mask)
    else:
      # If empty, use identity (no change).
      binAccuracies[i] = (binEdges[i] + binEdges[i + 1]) / 2.0

  # Apply calibration to test confidences.
  confTest = np.max(probsTest, axis=1)
  predTest = np.argmax(probsTest, axis=1)
  binIndicesTest = np.digitize(confTest, binEdges) - 1
  binIndicesTest = np.clip(binIndicesTest, 0, nBins - 1)
  calibratedConf = binAccuracies[binIndicesTest]

  # Clip to valid probability range.
  calibratedConf = np.clip(calibratedConf, 1e-6, 1.0 - 1e-6)

  # Reconstruct full probability vectors.
  calibratedProbs = np.copy(probsTest)
  for i in range(len(probsTest)):
    idx = predTest[i]
    oldConf = confTest[i]
    newConf = calibratedConf[i]

    if (oldConf > 1e-8):
      # Redistribute non-top mass proportionally.
      others = np.arange(probsTest.shape[1]) != idx
      restSum = np.sum(calibratedProbs[i, others])
      if (restSum > 1e-8):
        calibratedProbs[i, others] *= (1.0 - newConf) / restSum
      else:
        calibratedProbs[i, others] = (1.0 - newConf) / (probsTest.shape[1] - 1)
    else:
      # Uniform fallback if original confidence was zero.
      calibratedProbs[i] = np.full(probsTest.shape[1], 1.0 / probsTest.shape[1])

    calibratedProbs[i, idx] = newConf

  # Final renormalization for numerical stability.
  rowSums = calibratedProbs.sum(axis=1, keepdims=True)
  rowSums[rowSums == 0] = 1.0
  calibratedProbs = calibratedProbs / rowSums

  return calibratedProbs


def Step12PlotCorrectIncorrectPerClass(
  labels,
  labelsNames,
  probsBefore,
  probsAfter,
  storeDir,
  method,
  dpi=300
):
  # Get predicted class indices from probability arrays.
  predBefore = np.argmax(probsBefore, axis=1)
  predAfter = np.argmax(probsAfter, axis=1)

  # Determine number of classes from the probability array shape.
  nClasses = probsBefore.shape[1]
  classes = np.arange(nClasses)

  # Initialize count arrays for correct and incorrect predictions per class.
  correctBefore = np.zeros(nClasses, dtype=int)
  incorrectBefore = np.zeros(nClasses, dtype=int)
  correctAfter = np.zeros(nClasses, dtype=int)
  incorrectAfter = np.zeros(nClasses, dtype=int)

  # Iterate over each class to compute correct/incorrect counts for both before and after calibration.
  for c in classes:
    mask = (labels == c)
    if (not np.any(mask)):
      continue
    correctBefore[c] = np.sum(predBefore[mask] == c)
    incorrectBefore[c] = np.sum(predBefore[mask] != c)
    correctAfter[c] = np.sum(predAfter[mask] == c)
    incorrectAfter[c] = np.sum(predAfter[mask] != c)

  # Set up bar positions: 4 bars per class (correct/incorrect × before/after).
  barWidth = 0.2
  index = np.arange(nClasses)

  # Create figure and axis for the grouped bar plot.
  fig, ax = plt.subplots(figsize=(9, 5))

  # Define x positions for each group.
  xCorrectBefore = index - 1.5 * barWidth
  xIncorrectBefore = index - 0.5 * barWidth
  xCorrectAfter = index + 0.5 * barWidth
  xIncorrectAfter = index + 1.5 * barWidth

  # Plot bars with distinct colors.
  bar1 = ax.bar(xCorrectBefore, correctBefore, barWidth, label="Correct (Before)", color="tab:blue", alpha=0.85)
  bar2 = ax.bar(xIncorrectBefore, incorrectBefore, barWidth, label="Incorrect (Before)", color="lightcoral", alpha=0.85)
  bar3 = ax.bar(xCorrectAfter, correctAfter, barWidth, label="Correct (After)", color="tab:green", alpha=0.85)
  bar4 = ax.bar(xIncorrectAfter, incorrectAfter, barWidth, label="Incorrect (After)", color="orange", alpha=0.85)

  # Add value labels in the center of each bar.
  def addBarLabels(bars, values):
    for bar, value in zip(bars, values):
      height = bar.get_height()
      ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        height / 2.0,
        str(int(value)),
        ha="center",
        va="center",
        fontsize=8,
        color="white" if height > 5 else "black",
        fontweight="bold"
      )

  # Apply label annotation to all bar groups.
  addBarLabels(bar1, correctBefore)
  addBarLabels(bar2, incorrectBefore)
  addBarLabels(bar3, correctAfter)
  addBarLabels(bar4, incorrectAfter)

  # Set axis labels, title, tick marks, and legend.
  ax.set_xlabel("Class", fontsize=10)
  ax.set_ylabel("Number of Predictions", fontsize=10)
  ax.set_title(
    f"Correct vs Incorrect Predictions per Class\n(Before vs After {method.capitalize()} Calibration)",
    fontsize=11, fontweight="bold"
  )
  ax.set_xticks(index)
  ax.set_xticklabels(labelsNames)
  ax.legend(loc="upper right", fontsize=9, frameon=True, fancybox=True, shadow=False)
  ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
  ax.set_axisbelow(True)

  # Adjust layout and save the plot.
  plt.tight_layout()
  plotPath = storeDir / f"CorrectIncorrectPerClass_{method.capitalize()}.png"
  fig.savefig(plotPath, dpi=dpi, bbox_inches="tight")
  plt.close(fig)


def Step12ModelCalibration(
  curPred: Path,
  method: str,
  storeDir: Path,
  maxSamples: int,
  valFraction: float = 0.2,
  dpi: int = 300,
  seed: int = 42,
  eps: float = 1e-6,
) -> None:
  # try:
  fileName = str(curPred.name)
  postfixFile = fileName.replace(".csv", "")
  storeDir = Path(storeDir) / f"Calibration_{postfixFile}_{method}"
  storeDir.mkdir(parents=True, exist_ok=True)
  print(f"\nProcessing model calibration for file: {curPred}.")

  # Load current predictions CSV using utility.
  df = LoadPredictionsCSV(str(curPred), maxSamples=maxSamples, seed=seed)
  # Validate successful loading.
  if (df is None):
    print(f"Warning: Failed to load current predictions: {curPred}. Skipping this file.")
    return

  # Extract probability vectors and true labels.
  probList = []
  for _, row in df.iterrows():
    p = None
    if ("probs_parsed" in row and row["probs_parsed"] is not None):
      p = row["probs_parsed"]
    elif ("probs" in row and isinstance(row["probs"], str)):
      try:
        p = np.array(json.loads(row["probs"]))
      except Exception:
        p = None
    elif ("probabilities" in row and isinstance(row["probabilities"], str)):
      try:
        p = np.array(json.loads(row["probabilities"]))
      except Exception:
        p = None
    probList.append(None if (p is None) else np.array(p, dtype=float))

  # Collect indices with valid probability vectors.
  validIdx = [i for i, p in enumerate(probList) if (p is not None)]

  # If no valid probability vectors, attempt to synthesize one-hot using predicted index and confidence.
  if (len(validIdx) == 0):
    print("No explicit probability vectors found, attempting to synthesize from predicted indices.")

    # Determine target number of classes from any available signal: existing prob lengths, true labels, or predicted indices.
    maxProbLen = 0
    try:
      existingLens = [len(p) for p in probList if (p is not None)]
      if (len(existingLens) > 0):
        maxProbLen = int(max(existingLens))
    except Exception:
      maxProbLen = 0

    maxTrue = -1
    try:
      if ("true" in df.columns):
        vals = pd.to_numeric(df["true"], errors="coerce")
        if (vals.notna().any()):
          maxTrue = int(np.nanmax(vals))
      if ("trueClassIndex" in df.columns):
        vals2 = pd.to_numeric(df["trueClassIndex"], errors="coerce")
        if (vals2.notna().any()):
          maxTrue = max(maxTrue, int(np.nanmax(vals2)))
    except Exception:
      maxTrue = maxTrue

    maxPred = -1
    try:
      if ("pred" in df.columns):
        predsSeries = df["pred"].apply(lambda x: float(x) if (pd.notna(x)) else np.nan)
        if (predsSeries.notna().any()):
          maxPred = int(np.nanmax(predsSeries))
      if ("predictedClassIndex" in df.columns):
        preds2 = df["predictedClassIndex"].apply(lambda x: float(x) if (pd.notna(x)) else np.nan)
        if (preds2.notna().any()):
          maxPred = max(maxPred, int(np.nanmax(preds2)))
    except Exception:
      maxPred = maxPred

    # Compute number of classes as maximum signal + 1, at least 1.
    inferredNumClasses = max(
      1, max(
        maxProbLen,
        (maxTrue + 1) if (maxTrue >= 0) else 0,
        (maxPred + 1) if (maxPred >= 0) else 0
      )
    )

    # Use a fixed number of classes for all synthesized vectors to avoid shape mismatch.
    numClasses = inferredNumClasses

    synthList = []
    for _, row in df.iterrows():
      predVal = None
      if ("pred" in row and row["pred"] is not None):
        predVal = row["pred"]
      elif ("predictedClassIndex" in row and row["predictedClassIndex"] is not None):
        predVal = row["predictedClassIndex"]
      conf = None
      if ("predictedConfidence" in row and row["predictedConfidence"] is not None):
        try:
          conf = float(row["predictedConfidence"])
        except Exception:
          conf = None
      if (conf is not None):
        conf = np.clip(float(conf), eps, 1.0 - eps)
      try:
        if (predVal is None):
          synthList.append(None)
        else:
          idx = int(float(predVal))
          # If a predicted index exceeds the inferred class count, grow numClasses and adjust previously created vectors.
          if (idx >= numClasses):
            # Grow existing synthList elements to accommodate the larger index.
            oldNum = numClasses
            numClasses = idx + 1
            for i, v in enumerate(synthList):
              if (v is None):
                continue
              newv = np.ones(numClasses, dtype=float) * 1e-6
              newv[:oldNum] = v * (1.0 - (numClasses - oldNum) * 1e-6) if (oldNum > 0) else newv
              synthList[i] = SafeNormalize(newv)
          eps = 1e-6
          vec = np.ones(numClasses, dtype=float) * eps
          if (conf is None):
            vec[idx] = 1.0 - (numClasses - 1) * eps
          else:
            vec[idx] = float(conf)
          vec = SafeNormalize(vec)
          synthList.append(vec)
      except Exception:
        synthList.append(None)
    probList = synthList
    validIdx = [i for i, p in enumerate(probList) if (p is not None)]

  if (len(validIdx) == 0):
    print("ERROR: No valid probability vectors available in predictions or could be synthesized.")
    return

  # Ensure all probability vectors have the same length by padding shorter ones
  # with a small epsilon and renormalizing.
  maxLen = max([len(probList[i]) for i in validIdx])
  for i in validIdx:
    p = probList[i]
    if (p is None):
      continue
    if (len(p) < maxLen):
      newp = np.ones(maxLen, dtype=float) * eps
      newp[: len(p)] = p
      probList[i] = SafeNormalize(newp)
    else:
      # ensure numeric dtype and normalization.
      probList[i] = SafeNormalize(np.array(p, dtype=float))
  probsArray = np.stack([probList[i] for i in validIdx])

  # Sanitize probability matrix: replace NaN/inf, clip negatives, and renormalize rows.
  nanOrInfMask = ~np.isfinite(probsArray)
  numBad = int(np.sum(nanOrInfMask))
  if (numBad > 0):
    print(
      f"Warning: Detected {numBad} NaN/inf entries in probability matrix; "
      f"replacing with eps and renormalizing."
    )
  probsArray = np.nan_to_num(probsArray, nan=eps, posinf=eps, neginf=eps)
  # Clip small/negative values and ensure non-negative.
  probsArray[probsArray < 0.0] = eps
  # Renormalize rows to sum to 1.
  rowSums = probsArray.sum(axis=1, keepdims=True)
  rowSums[rowSums == 0.0] = 1.0
  probsArray = probsArray / rowSums

  # Resolve true labels column.
  if ("true" in df.columns):
    labels = np.array([int(df.loc[i, "true"]) for i in validIdx], dtype=int)
  elif ("trueClassIndex" in df.columns):
    labels = np.array([int(df.loc[i, "trueClassIndex"]) for i in validIdx], dtype=int)
  else:
    print("ERROR: Could not find true labels in CSV. Please include a 'true' column or 'trueClassIndex'.")
    return

  nSamples, nClasses = probsArray.shape
  print(f"Loaded {nSamples} samples with {nClasses} classes for calibration.")

  # Split into train/val for calibrator fitting when requested.
  if (valFraction is None):
    trainIdx = np.arange(nSamples)
    valIdx = np.array([], dtype=int)
  else:
    trainIdx, valIdx = train_test_split(
      np.arange(nSamples),
      test_size=valFraction,
      stratify=labels,
      random_state=seed,
    )
  print(f"Using {len(trainIdx)} samples for training calibrator and {len(valIdx)} for validation.")

  report: dict = {"input": str(curPred), "method": method, "samples": int(nSamples)}
  results: dict = {}

  # Heuristics for accepting a calibration method based on relative improvement thresholds.
  acceptCriteria = {
    "minRelativeLogLossImprovement": 0.01,  # 1% relative improvement.
    "minAbsoluteEceImprovement"    : 0.002,  # 0.2 percentage points absolute improvement in ECE.
  }

  print(f"Running calibration method: {method}")
  if (method == "temperature"):
    # Fit temperature scaling on training subset when available.
    fitProbs = probsArray[trainIdx] if (len(valIdx) > 0) else probsArray
    fitLabels = labels[trainIdx] if (len(valIdx) > 0) else labels
    temperature = Step12FitTemperatureScaling([p for p in fitProbs], fitLabels.tolist())
    calibratedList = Step12ApplyTemperatureScaling([p for p in probsArray], temperature)
    calibratedArray = np.stack([np.array(p, dtype=float) for p in calibratedList])
    # Save calibrator.
    calibPath = storeDir / f"Calibrator_{method.capitalize()}.pkl"
    with open(calibPath, "wb") as f:
      pickle.dump({"temperature": float(temperature)}, f)
    results[method] = {"temperature": float(temperature), "calibrator_path": str(calibPath)}
  elif (method == "platt"):
    # Multiclass Platt using multinomial logistic regression on probability vectors.
    # clf = LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=2000)
    clf = LogisticRegression(solver="lbfgs", max_iter=2000)
    xTrain = probsArray[trainIdx]
    yTrain = labels[trainIdx]
    clf.fit(xTrain, yTrain)
    calibratedArray = clf.predict_proba(probsArray)
    # Save calibrator.
    calibPath = storeDir / f"Calibrator_{method.capitalize()}.pkl"
    with open(calibPath, "wb") as f:
      pickle.dump(clf, f)
    results[method] = {"PlattCoeffShape": clf.coef_.shape, "calibrator_path": str(calibPath)}
  elif (method == "isotonic"):
    isoList = Step12FitIsotonicCalibration(
      probsArray[trainIdx] if (len(valIdx) > 0) else probsArray,
      labels[trainIdx] if (len(valIdx) > 0) else labels
    )
    calibratedArray = Step12ApplyIsotonicCalibration(probsArray, isoList)
    nonTrivial = sum(1 for iso in isoList if (iso is not None))
    # Save list of isotonic regressors.
    calibPath = storeDir / f"Calibrator_{method.capitalize()}.pkl"
    with open(calibPath, "wb") as f:
      pickle.dump(isoList, f)
    results[method] = {"NontrivialIsotonic": int(nonTrivial), "calibrator_path": str(calibPath)}
  elif (method == "histogram"):
    # Apply custom histogram binning calibration using empirical bin accuracy.
    fitProbs = probsArray[trainIdx] if (len(valIdx) > 0) else probsArray
    fitLabels = labels[trainIdx] if (len(valIdx) > 0) else labels
    calibratedArray = Step12ApplyHistogramBinning(
      probsTrain=fitProbs,
      labelsTrain=fitLabels,
      probsTest=probsArray,
      nBins=10
    )
    # Save bin edges and accuracies
    confTrain = np.max(fitProbs, axis=1)
    predTrain = np.argmax(fitProbs, axis=1)
    correctTrain = (predTrain == fitLabels).astype(int)
    binEdges = np.linspace(0.0, 1.0, 11)
    binIndices = np.digitize(confTrain, binEdges) - 1
    binIndices = np.clip(binIndices, 0, 9)
    binAcc = np.array([
      np.mean(correctTrain[binIndices == i]) if np.any(binIndices == i) else (binEdges[i] + binEdges[i + 1]) / 2
      for i in range(10)
    ])

    calibPath = storeDir / f"Calibrator_{method.capitalize()}.pkl"
    with open(calibPath, "wb") as f:
      pickle.dump({"bin_edges": binEdges, "bin_accuracies": binAcc}, f)

    results[method] = {"HistogramBins": 10, "calibrator_path": str(calibPath)}
  elif (method == "beta"):
    # Beta calibration applied to top-label confidence (max probability).
    try:
      from betacal import BetaCalibration
    except ImportError:
      print("Warning: 'betacal' not installed. Skipping beta calibration.")
      results[method] = {"error": "betacal library not found"}
      calibratedArray = probsArray  # fallback
      # Still save a placeholder
      calibPath = storeDir / f"Calibrator_{method.capitalize()}.pkl"
      with open(calibPath, "wb") as f:
        pickle.dump({"error": "betacal not available"}, f)
      results[method]["calibrator_path"] = str(calibPath)
    else:
      # Extract top confidence and correctness.
      confidences = np.max(probsArray, axis=1)
      predictions = np.argmax(probsArray, axis=1)
      correct = (predictions == labels).astype(int)

      # Fit on training subset.
      if (len(valIdx) > 0):
        trainConf = confidences[trainIdx]
        trainCorrect = correct[trainIdx]
      else:
        trainConf = confidences
        trainCorrect = correct

      bc = BetaCalibration(parameters="abm")
      bc.fit(trainConf, trainCorrect)

      # Apply to all.
      calibratedConf = bc.predict(confidences)

      # Reconstruct full probabilities (as before).
      calibratedArray = np.copy(probsArray)
      for i in range(len(probsArray)):
        oldConf = confidences[i]
        newConf = min(max(calibratedConf[i], 1e-6), 1.0 - 1e-6)
        idx = predictions[i]
        calibratedArray[i, idx] = newConf
        others = np.arange(len(probsArray[i])) != idx
        restSum = np.sum(calibratedArray[i, others])
        if (restSum > 1e-8):
          calibratedArray[i, others] *= (1.0 - newConf) / restSum
        else:
          calibratedArray[i, others] = (1.0 - newConf) / (len(probsArray[i]) - 1)

      # >>> SAVE BETA CALIBRATOR <<<
      calibPath = storeDir / f"Calibrator_{method.capitalize()}.pkl"
      with open(calibPath, "wb") as f:
        pickle.dump({
          "method"  : "beta",
          "params"  : bc.params_.tolist() if hasattr(bc, 'params_') else None,
          "nClasses": nClasses  # needed for reconstruction
        }, f)

      results[method] = {
        "BetaParams"     : bc.params_.tolist() if hasattr(bc, 'params_') else None,
        "calibrator_path": str(calibPath)
      }
  elif (method == "none"):
    # No calibration: identity mapping (baseline for comparison).
    calibratedArray = probsArray.copy()
    # No calibrator needed, but save identity for consistency.
    calibPath = storeDir / "Calibrator_None.pkl"
    with open(calibPath, "wb") as f:
      pickle.dump({"method": "none"}, f)
    results[method] = {"note": "No calibration applied (baseline)", "calibrator_path": str(calibPath)}
  else:
    print(f"Unknown method: {method}")
    return

  # Evaluate metrics before and after.
  try:
    beforeMetrics = {
      "log_loss": float(log_loss(labels, probsArray)),
      "ece"     : float(ComputeECE(probsArray, labels, binCount=15)),
    }
  except Exception:
    beforeMetrics = {"log_loss": None, "ece": None}
  try:
    afterMetrics = {
      "log_loss": float(log_loss(labels, calibratedArray)),
      "ece"     : float(ComputeECE(calibratedArray, labels, binCount=15)),
    }
  except Exception:
    afterMetrics = {"log_loss": None, "ece": None}

  results[method]["metrics_before"] = beforeMetrics
  results[method]["metrics_after"] = afterMetrics

  # Decide accept/reject using heuristics.
  judgement = "ManualReview"
  try:
    bl = beforeMetrics.get("log_loss")
    al = afterMetrics.get("log_loss")
    be = beforeMetrics.get("ece")
    ae = afterMetrics.get("ece")
    if ((bl is not None) and (al is not None) and (bl > 0)):
      rel = (bl - al) / bl
    else:
      rel = None
    absEceDelta = (be - ae) if ((be is not None) and (ae is not None)) else None
    # Accept when relative log loss improvement >= threshold OR abs ECE improvement >= threshold.
    if (
      (rel is not None and rel >= acceptCriteria["minRelativeLogLossImprovement"]) or
      (absEceDelta is not None and absEceDelta >= acceptCriteria["minAbsoluteEceImprovement"])
    ):
      judgement = "Accept"
    else:
      judgement = "Reject" if ((rel is not None) or (absEceDelta is not None)) else "ManualReview"
  except Exception:
    judgement = "ManualReview"

  results[method]["judgement"] = judgement

  # Save calibrated CSV for this method using CamelCase filename.
  outCsv = storeDir / f"Calibrated_{method.capitalize()}.csv"
  dfOut = df.copy()
  # Fill new column aligned to original rows.
  calibratedFull = [None] * len(df)
  for pos, idxOrig in enumerate(validIdx):
    calibratedFull[idxOrig] = calibratedArray[pos]

  # Build probsJson safely to avoid static-analysis warnings.
  probsJson = []
  for c in calibratedFull:
    if (c is None):
      probsJson.append(None)
    else:
      try:
        probsJson.append(json.dumps(c.tolist()))
      except Exception:
        # Fallback: convert to Python list then dump.
        probsJson.append(json.dumps(list(map(float, c))))

  dfOut["probs_calibrated"] = probsJson
  dfOut["predictedClassIndex_calibrated"] = np.argmax(calibratedArray, axis=1)
  dfOut.to_csv(outCsv, index=False)
  results[method]["calibrated_csv"] = str(outCsv)

  classIdxToLabel = {}
  if ("true_name" in df.columns):
    print("Mapping class indices to labels from 'true_name' column.")
    trueNames = df["true_name"].tolist()
    predIdxs = df["true"].tolist()
    for idx, name in zip(predIdxs, trueNames):
      if (idx is not None and name is not None and not np.isnan(idx)):
        classIdxToLabel[str(idx)] = str(name)
  print(f"Discovered {len(classIdxToLabel)} class index to label mappings.")
  print(f"Class index to label mapping: {classIdxToLabel}")
  labelsNames = [
    str(k) + ":" + classIdxToLabel.get(k, f"Class_{k}")
    for k in classIdxToLabel
  ]
  print(f"Class labels for CM: {labelsNames}")

  # Save a reliability plot comparing before/after aggregated calibration.
  try:
    relBefore = Step12ComputeReliability(probsArray, labels, bins=15)
    relAfter = Step12ComputeReliability(calibratedArray, labels, bins=15)

    # Create figure with improved styling.
    fig, ax = plt.subplots(figsize=(6, 4.5))

    # Plot reliability curves with markers and line styles.
    ax.plot(
      relBefore["binConf"], relBefore["binAcc"],
      marker="o", linestyle="-", color="tab:blue", label="Before", linewidth=1.8, markersize=5
    )
    ax.plot(
      relAfter["binConf"], relAfter["binAcc"],
      marker="s", linestyle="--", color="tab:red", label="After", linewidth=1.8, markersize=5
    )

    # Add ideal calibration diagonal.
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray", linewidth=1.2, label="Perfect Calibration")

    # Improve axis labels and title.
    ax.set_xlabel("Mean Predicted Confidence", fontsize=10)
    ax.set_ylabel("Observed Accuracy", fontsize=10)
    ax.set_title(f"Reliability Diagram ({method.capitalize()})", fontsize=11, fontweight="bold")

    # Set axis limits and grid.
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="-", linewidth=0.5, alpha=0.3)

    # Add legend for visibility.
    ax.legend(loc="lower right", fontsize=9, frameon=True, fancybox=True, shadow=False)

    # Annotate ECE values near the curves (optional but informative).
    eceBefore = beforeMetrics.get("ece")
    eceAfter = afterMetrics.get("ece")
    if (eceBefore is not None) and (eceAfter is not None):
      ax.text(
        0.02, 0.92,
        f"ECE: {eceBefore:.3f} → {eceAfter:.3f}",
        transform=ax.transAxes,
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
      )

    # Ensure tight layout to prevent clipping.
    plt.tight_layout()

    # Save with high DPI and proper filename.
    plotPath = storeDir / f"CalibrationPlot_{method.capitalize()}.png"
    fig.savefig(plotPath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    results[method]["plot"] = str(plotPath)
  except Exception as plotErr:
    print(f"Warning: Failed to generate reliability plot: {plotErr}")
    pass

  # Generate bar plot showing correct/incorrect predictions per class before and after calibration.
  Step12PlotCorrectIncorrectPerClass(
    labels=labels,
    labelsNames=labelsNames,
    probsBefore=probsArray,
    probsAfter=calibratedArray,
    storeDir=storeDir,
    method=method,
    dpi=dpi
  )

  # Compute predicted class indices before and after calibration.
  predBefore = np.argmax(probsArray, axis=1)
  predAfter = np.argmax(calibratedArray, axis=1)

  # Generate class names for CM (e.g., ["Class 0", "Class 1", ...]).
  classNamesForCm = labelsNames  # [f"Class {i}" for i in range(nClasses)]

  # --- Confusion Matrix: Before ---
  cmBefore = np.zeros((nClasses, nClasses), dtype=int)
  for true, pred in zip(labels, predBefore):
    cmBefore[true, pred] += 1

  # --- Confusion Matrix: After ---
  cmAfter = np.zeros((nClasses, nClasses), dtype=int)
  for true, pred in zip(labels, predAfter):
    cmAfter[true, pred] += 1

  # Save confusion matrix plots.
  cmDir = storeDir / "CMs"
  cmDir.mkdir(exist_ok=True)

  PlotConfusionMatrix(
    cmBefore,
    classNamesForCm,
    normalize=False,
    roundDigits=3,
    title=f"Confusion Matrix - Before Calibration",
    cmap=plt.cm.Blues,
    display=False,
    save=True,
    fileName=str(cmDir / f"CM_Before_{method.capitalize()}.pdf"),
    fontSize=10,
    annotate=True,
    figSize=(6, 6),
    colorbar=True,
    returnFig=False,
    dpi=dpi,
  )

  PlotConfusionMatrix(
    cmAfter,
    classNamesForCm,
    normalize=False,
    roundDigits=3,
    title=f"Confusion Matrix - After {method.capitalize()} Calibration",
    cmap=plt.cm.Blues,
    display=False,
    save=True,
    fileName=str(cmDir / f"CM_After_{method.capitalize()}.pdf"),
    fontSize=10,
    annotate=True,
    figSize=(6, 6),
    colorbar=True,
    returnFig=False,
    dpi=dpi,
  )

  # --- Compute performance metrics before and after ---
  metricsBefore = CalculatePerformanceMetrics(
    cmBefore, eps=1e-10, addWeightedAverage=True, addPerClass=True
  )
  metricsAfter = CalculatePerformanceMetrics(
    cmAfter, eps=1e-10, addWeightedAverage=True, addPerClass=True
  )

  # Prepare a CSV-friendly comparison of metrics before and after calibration.
  metricsCsvPath = storeDir / f"MetricsComparison_{method.capitalize()}.csv"

  # Initialize rows for CSV.
  csvRows = []

  for k, v in metricsBefore.items():
    row = {"Metric": k, "Before": v, "After": metricsAfter.get(k, None)}
    csvRows.append(row)

  # Convert to DataFrame and save.
  metricsDf = pd.DataFrame(csvRows)
  metricsDf.to_csv(metricsCsvPath, index=False, float_format="%.6f")
  results[method]["metrics_comparison_csv"] = str(metricsCsvPath)

  # Store metrics in results dict.
  results[method]["metrics_before"] = {
    **beforeMetrics,  # log_loss, ECE
    "classification_metrics": metricsBefore
  }
  results[method]["metrics_after"] = {
    **afterMetrics,
    "classification_metrics": metricsAfter
  }

  # Persist report JSON with CamelCase name.
  reportPath = storeDir / f"CalibrationReport.json"
  # DumpJsonFile(str(reportPath), {"summary": report, "results": results})
  # Sanitize all NumPy types before JSON serialization.
  safeReport = JsonSafeConvert({"summary": report, "results": results})
  DumpJsonFile(str(reportPath), safeReport)

  # Short human-readable interpretation.
  interp = storeDir / f"CalibrationInterpretation.txt"
  lines = []
  lines.append(f"Calibration run for: {curPred}.")
  lines.append("")
  # Detailed method and metric explanations.
  lines.append("Overview:")
  lines.append(
    "  This step evaluates and applies probability calibration to model outputs. "
    "Calibration methods adjust predicted probability distributions so that "
    "reported confidences better reflect true empirical accuracy."
  )
  lines.append("")
  lines.append("Methods covered:")
  lines.append(
    "  - temperature: Scalar temperature scaling applied to logits (simple, low-risk). "
    "Good when model is systematically over- or under-confident."
  )
  lines.append(
    "  - platt: Multiclass Platt scaling implemented via multinomial LogisticRegression "
    "trained on predicted probability vectors. Can correct complex systematic "
    "miscalibrations but needs sufficient data and no NaNs."
  )
  lines.append(
    "  - isotonic: Per-class isotonic regression (non-parametric). "
    "Flexible but can overfit when data per-class is small."
  )
  lines.append("")
  lines.append("Metrics reported:")
  lines.append(
    "  - log_loss: Negative log-likelihood; lower is better and more sensitive to "
    "confidence calibration across classes."
  )
  lines.append(
    "  - ECE: Expected Calibration Error; measures the average absolute gap between "
    "confidence and accuracy across confidence bins. Lower is better."
  )
  lines.append("")
  for method, info in results.items():
    lines.append(f"Method: {method}.")
    if ("metrics_before" in info and info["metrics_before"] is not None):
      mb = info["metrics_before"]
      ma = info.get("metrics_after")
      lines.append(f"  - Before log_loss: {mb.get('log_loss')}")
      lines.append(f"  - Before ECE: {mb.get('ece')}")
      if (ma is not None):
        lines.append(f"  - After log_loss: {ma.get('log_loss')}")
        lines.append(f"  - After ECE: {ma.get('ece')}")
      lines.append(f"  - Judgement: {info.get('judgement')}")
      # Interpret the judgement meaning and suggested actions.
      if (info.get("judgement") == "Accept"):
        lines.append(
          "    Interpretation: This calibrator produced a meaningful improvement by our heuristics. "
          "Consider adopting the calibrated probabilities in downstream systems."
        )
        lines.append(
          "    Suggested action: Replace model output probabilities with calibrated versions, "
          "re-run downstream validation, and monitor for regressions."
        )
      elif (info.get("judgement") == "Reject"):
        lines.append("    Interpretation: This calibrator did not improve calibration according to our heuristics.")
        lines.append(
          "    Suggested action: Do not apply automatically. Investigate whether more data, "
          "alternative methods, or preprocessing fixes are needed."
        )
      else:
        lines.append("    Interpretation: Mixed or inconclusive results; manual review recommended.")
        lines.append(
          "    Suggested action: Inspect reliability diagrams, per-bin sample counts, "
          "and class-level calibration statistics. Consider more data or simpler "
          "methods like temperature scaling."
        )
    else:
      lines.append("  - No metrics available or method failed.")
    lines.append("")

  # Additional notes.
  lines.append("Notes and caveats:")
  lines.append(
    "  - Platt (LogisticRegression) requires no NaNs in the input feature matrix. "
    "We sanitize NaN/inf values by replacing them with a tiny epsilon and renormalizing; "
    "however, heavy sanitization can reduce effectiveness."
  )
  lines.append(
    "  - Isotonic calibration can overfit when per-class sample counts are low; "
    "check NontrivialIsotonic count in the report to see how many classes were fit."
  )
  lines.append(
    "  - Temperature scaling is simple and low-variance; it is often a good first "
    "choice when model is globally miscalibrated."
  )
  lines.append(
    "  - Always validate any calibrated probabilities on a held-out set or in a "
    "controlled canary before deploying to production."
  )
  lines.append("")

  # --- Decision guide for accepting calibrators ---
  lines.append("Decision guide and acceptance policy:")
  lines.append("- Acceptance heuristics used in this run:")
  lines.append(
    f"  * Min relative log-loss improvement: "
    f"{acceptCriteria['minRelativeLogLossImprovement'] * 100:.1f}%"
  )
  lines.append(
    f"  * Min absolute ECE improvement: {acceptCriteria['minAbsoluteEceImprovement']:.3f}"
  )
  lines.append("")
  lines.append("- Quick policy:")
  lines.append(
    "  1) If a method is ACCEPTED, prefer temperature/platt if model-level stability is required; "
    "isotonic only with ample data."
  )
  lines.append(
    "  2) If multiple methods are ACCEPTED, choose the one with simplest deployment "
    "and smallest variance across multi-trial fits."
  )
  lines.append(
    "  3) If none are ACCEPTED, collect more labeled validation data or "
    "try regularization/simpler methods."
  )

  lines.append("")
  # Practical next steps.
  lines.append("Practical next steps:")
  lines.append(
    "  1) If a method is ACCEPTED, use the supplied calibrated CSV for downstream "
    "tasks and archive the original probabilities."
  )
  lines.append(
    "  2) If none of the methods are ACCEPTED, gather more labeled validation data "
    "and retry calibration, or try regularization/simpler methods."
  )
  lines.append("  3) Add monitoring for log_loss and ECE over time to detect re-emergence of miscalibration.")
  lines.append("")
  with open(interp, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

  print(f"Calibration report saved to: {reportPath}")

  # Generate human-readable guide for using the calibrator in future inference.
  howToPath = storeDir / "HowToUseCalibrator.txt"
  with open(howToPath, "w", encoding="utf-8") as f:
    f.write("HOW TO USE THIS CALIBRATOR IN FUTURE INFERENCE\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Calibration Method: {method.capitalize()}\n")
    f.write(f"Saved Calibrator File: Calibrator_{method.capitalize()}.pkl\n\n")

    f.write("General Workflow:\n")
    f.write("  1. Load your trained model (e.g., YOLOv8 classifier).\n")
    f.write("  2. For each new input, obtain raw probabilities (or logits).\n")
    f.write("  3. Load this calibrator and apply it to the raw probabilities.\n")
    f.write("  4. Use the calibrated probabilities for decision-making.\n\n")

    if (method == "temperature"):
      f.write("Example (Python):\n")
      f.write("```python\n")
      f.write("import pickle\n")
      f.write("import numpy as np\n\n")
      f.write("# Load calibrator\n")
      f.write(f"with open('Calibrator_Temperature.pkl', 'rb') as f:\n")
      f.write("  calib = pickle.load(f)\n\n")
      f.write("# During inference:\n")
      f.write("logits = model(input)  # shape: (C,) or (N, C)\n")
      f.write("temperature = calib['temperature']\n")
      f.write("calibratedProbs = np.exp(logits / temperature)\n")
      f.write("calibratedProbs /= calibratedProbs.sum(axis=-1, keepdims=True)\n")
      f.write("```\n")

    elif (method == "platt"):
      f.write("Example (Python):\n")
      f.write("```python\n")
      f.write("import pickle\n\n")
      f.write("# Load calibrator\n")
      f.write(f"with open('Calibrator_Platt.pkl', 'rb') as f:\n")
      f.write("  clf = pickle.load(f)\n\n")
      f.write("# During inference:\n")
      f.write("rawProbs = model.predict_proba(input)  # shape: (N, C)\n")
      f.write("calibratedProbs = clf.predict_proba(rawProbs)\n")
      f.write("```\n")
      f.write("\nNote: Requires scikit-learn at inference time.\n")

    elif (method == "isotonic"):
      f.write("Example (Python):\n")
      f.write("```python\n")
      f.write("import pickle\n")
      f.write("import numpy as np\n\n")
      f.write("# Load calibrator\n")
      f.write(f"with open('Calibrator_Isotonic.pkl', 'rb') as f:\n")
      f.write("  isoList = pickle.load(f)\n\n")
      f.write("# During inference:\n")
      f.write("rawProbs = model.predict_proba(input)  # shape: (N, C)\n")
      f.write("calibratedProbs = np.copy(rawProbs)\n")
      f.write("for i, iso in enumerate(isoList):\n")
      f.write("  if iso is not None:\n")
      f.write("    calibratedProbs[:, i] = iso.transform(rawProbs[:, i])\n")
      f.write("# Renormalize if needed\n")
      f.write("calibratedProbs /= calibratedProbs.sum(axis=1, keepdims=True)\n")
      f.write("```\n")

    elif (method == "histogram"):
      f.write("Example (Python):\n")
      f.write("```python\n")
      f.write("import pickle\n")
      f.write("import numpy as np\n\n")
      f.write("# Load calibrator\n")
      f.write(f"with open('Calibrator_Histogram.pkl', 'rb') as f:\n")
      f.write("  calib = pickle.load(f)\n\n")
      f.write("# During inference:\n")
      f.write("raw_probs = model.predict_proba(input)\n")
      f.write("conf = np.max(raw_probs, axis=1)\n")
      f.write("pred = np.argmax(raw_probs, axis=1)\n")
      f.write("binIdx = np.digitize(conf, calib['bin_edges']) - 1\n")
      f.write("binIdx = np.clip(binIdx, 0, len(calib['bin_accuracies']) - 1)\n")
      f.write("calConf = calib['bin_accuracies'][binIdx]\n\n")
      f.write("# Reconstruct full vector (simplified)\n")
      f.write("calibrated_probs = np.copy(rawProbs)\n")
      f.write("for i in range(len(rawProbs)):\n")
      f.write("  idx = pred[i]\n")
      f.write("  calibratedProbs[i, idx] = calConf[i]\n")
      f.write("  # Redistribute rest proportionally or uniformly\n")
      f.write("```\n")

    elif (method == "beta"):
      f.write("Example (Python):\n")
      f.write("```python\n")
      f.write("import pickle\n")
      f.write("import numpy as np\n\n")
      f.write("# Option A: With betacal installed\n")
      f.write("from betacal import BetaCalibration\n")
      f.write("with open('Calibrator_Beta.pkl', 'rb') as f:\n")
      f.write("  calib = pickle.load(f)\n")
      f.write("bc = BetaCalibration(parameters='abm')\n")
      f.write("bc.params_ = np.array(calib['params'])\n\n")
      f.write("# During inference:\n")
      f.write("rawProbs = model.predict_proba(input)\n")
      f.write("conf = np.max(rawProbs, axis=1)\n")
      f.write("calConf = bc.predict(conf)\n")
      f.write("# Then reconstruct full probability vector as done during training.\n\n")
      f.write("# Option B: Without betacal (use saved params directly)\n")
      f.write("# The Beta CDF mapping is: calibrated = sigmoid(a * logit(conf) + b) + m\n")
      f.write("# But for simplicity, use the stored params with a custom function.\n")
      f.write("```\n")

    else:  # none
      f.write("No calibration applied. Use raw model outputs.\n")

    f.write("\n⚠️ Important Notes:\n")
    f.write("- Always validate calibrated outputs on a hold-out set before deployment.\n")
    f.write("- Calibration is sensitive to data distribution; re-calibrate if data drifts.\n")
    f.write("- This guide assumes you have access to raw model probabilities (not just predicted class).\n")

  print(f"How-to-use guide saved to: {howToPath}")

  print("Done.")
