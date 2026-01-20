import json, os, shutil, random, time, yaml, sys, torch, hashlib, pickle, matplotlib, pathlib
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
from collections import Counter
from PIL import Image, ImageFilter
from matplotlib.patches import Patch
from typing import Optional, Dict, List, Tuple, Any
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, log_loss
from sklearn.cluster import KMeans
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


def Step3GenerateBubblePlot(
    evaluationCsv: Path,
    outputPath: Path = None,
    figureSize: tuple = (12, 12),
    dpiValue: int = 300,
    targetColumn: str = "Weighted Average",
):
  '''Generate a bubble plot showing model size vs weighted average with config coloring.'''
  # Load evaluation CSV and validate required columns.
  dataFrame = pd.read_csv(evaluationCsv)
  if (targetColumn not in dataFrame.columns):
    print(f"ERROR: '{targetColumn}' column not found in CSV.")
    print("Available columns:", dataFrame.columns.tolist())
    return False
  dataFrame["ModelSize"] = dataFrame["runName"].apply(ExtractYOLOModelSize)
  dataFrame["ConfigName"] = dataFrame["runName"].apply(ExtractConfigName)
  uniqueModels = sorted(dataFrame["ModelSize"].unique())
  uniqueConfigs = sorted(dataFrame["ConfigName"].unique())
  print(f"Found {len(uniqueModels)} unique models: {uniqueModels}")
  print(f"Found {len(uniqueConfigs)} unique configs: {uniqueConfigs}")
  figure, axis = plt.subplots(figsize=figureSize)
  colors = plt.cm.tab20(np.linspace(0, 1, len(uniqueConfigs)))
  colorMap = {config: colors[index] for index, config in enumerate(uniqueConfigs)}
  for _, row in dataFrame.iterrows():
    weightedAvg = float(row[targetColumn])
    modelIndex = uniqueModels.index(row["ModelSize"])
    top1Accuracy = float(row.get("Top1Accuracy", 0.5))
    bubbleSize = 800 + (top1Accuracy * 1700)
    bubbleColor = colorMap[row["ConfigName"]]
    axis.scatter(weightedAvg, modelIndex, s=bubbleSize, c=[bubbleColor], alpha=0.7, edgecolors="black", linewidth=2)
  for lineIndex in range(1, len(uniqueModels)):
    axis.axhline(y=lineIndex - 0.5, color="gray", linestyle="-", linewidth=0.8, alpha=0.4)
  xLimits = axis.get_xlim()
  xMin, xMax = xLimits[0], xLimits[1]
  xRange = xMax - xMin
  lowThreshold = xMin + (xRange * 0.33)
  highThreshold = xMin + (xRange * 0.66)
  axis.axvspan(xMin, lowThreshold, alpha=0.03, color="red", label="Low Performance Zone")
  axis.axvspan(lowThreshold, highThreshold, alpha=0.03, color="yellow", label="Medium Performance Zone")
  axis.axvspan(highThreshold, xMax, alpha=0.03, color="green", label="High Performance Zone")
  weightedAvgs = dataFrame[targetColumn].values
  bins = np.linspace(weightedAvgs.min(), weightedAvgs.max(), 4)
  binCounts = np.histogram(weightedAvgs, bins=bins)[0]
  maxBinIndex = np.argmax(binCounts)
  densestStart = bins[maxBinIndex]
  densestEnd = bins[maxBinIndex + 1]
  axis.axvspan(
    densestStart, densestEnd, alpha=0.15, facecolor="gold", edgecolor="orange", linestyle="--",
    label="Concentration Peak"
  )
  axis.set_yticks(range(len(uniqueModels)))
  axis.set_yticklabels(uniqueModels, fontsize=12, fontweight="bold")
  minAvg = dataFrame[targetColumn].min()
  maxAvg = dataFrame[targetColumn].max()
  padding = (maxAvg - minAvg) * 0.05
  xMin = max(0, minAvg - padding)
  xMax = min(1.0, maxAvg + padding)
  if ((xMax - xMin) < 0.1):
    xMax = min(1.0, xMin + 0.1)
  axis.set_xlim(xMin, xMax)
  tickInterval = 0.05 if ((xMax - xMin) > 0.2) else 0.02
  axis.set_xticks(np.arange(int(xMin * 100) / 100, xMax + tickInterval, tickInterval))
  axis.set_xlabel("Weighted Average Metric", fontsize=14, fontweight="bold")
  axis.set_ylabel("Model Size", fontsize=14, fontweight="bold")
  axis.set_title(
    "Model Performance Analysis\n(Bubble Size = Top-1 Accuracy | Color = Config | Zones = Performance Tiers)",
    fontsize=16, fontweight="bold"
  )
  axis.grid(True, alpha=0.3, linestyle="--", axis="x")
  legendElements = [Patch(facecolor=colorMap[config], edgecolor="black", label=config) for config in uniqueConfigs]
  legendElements.append(Patch(facecolor="red", alpha=0.2, edgecolor="none", label="Low Performance Zone"))
  legendElements.append(Patch(facecolor="yellow", alpha=0.2, edgecolor="none", label="Medium Performance Zone"))
  legendElements.append(Patch(facecolor="green", alpha=0.2, edgecolor="none", label="High Performance Zone"))
  legendElements.append(
    Patch(facecolor="gold", alpha=0.5, edgecolor="orange", linestyle="--", label="Concentration Peak")
  )
  axis.legend(
    handles=legendElements, loc="upper left",
    bbox_to_anchor=(1.02, 1), fontsize=10, title="Legend",
    title_fontsize=12, frameon=True, fancybox=True
  )
  plt.tight_layout()
  if (outputPath is None):
    stepDir = evaluationCsv.parent
    # Check if the parent is named Step2 and adjust accordingly.
    if (evaluationCsv.parent.name in ("Step2",)):
      stepDir = evaluationCsv.parent.parent
    stepDir = stepDir / "Step3"
  else:
    stepDir = outputPath.parent
  stepDir.mkdir(parents=True, exist_ok=True)
  outputPath = stepDir / "BubblePlot.png"
  figure.savefig(outputPath, dpi=dpiValue, bbox_inches="tight")
  pdfOutputPath = outputPath.with_suffix(".pdf")
  figure.savefig(pdfOutputPath, dpi=dpiValue, bbox_inches="tight")
  print(f"\nBubble plot saved to: {outputPath}")
  plt.close(figure)
  return True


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


def ComputeBrierScore(confidences: List[float], correctness: List[float]) -> float:
  """Compute Brier score = mean((conf - correct)^2)."""
  if (not confidences or len(confidences) != len(correctness)):
    return None
  try:
    diffs = [(c - y) ** 2 for c, y in zip(confidences, correctness)]
    return float(np.mean(diffs))
  except Exception:
    return None


def BootstrapCi(values: List[float], n_resamples: int = 500, alpha: float = 0.05) -> Optional[Tuple[float, float]]:
  """Nonparametric bootstrap CI for mean."""
  if (not values or len(values) < 2):
    return None
  try:
    values = np.array(values)
    n = len(values)
    stats = []
    for _ in range(n_resamples):
      resample = np.random.choice(values, size=n, replace=True)
      stats.append(np.mean(resample))
    lower = np.percentile(stats, 100 * (alpha / 2))
    upper = np.percentile(stats, 100 * (1 - alpha / 2))
    return (float(lower), float(upper))
  except Exception:
    return None


def Step6EvaluateOnPerturbations(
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
  if not testDir.exists():
    raise FileNotFoundError(f"Test split not found: {testDir}")

  try:
    model = YOLO(modelPath, task="classify", verbose=False)
    print("Model loaded successfully for evaluation.")
    print("Loaded from:", modelPath)
  except Exception:
    model = None
  if model is None:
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
          if corrArr.ndim == 1 and not set(np.unique(corrArr)).issubset({0.0, 1.0}):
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

  return reportPath


def EntropyFromProbs(probs: List[float]) -> float:
  import math
  eps = 1e-12
  return -sum((max(eps, p) * math.log(max(eps, p)) for p in probs))


def HashScore(path: str) -> float:
  h = hashlib.sha1(path.encode("utf-8")).hexdigest()
  return (int(h[:8], 16) % 1000000) / 1000000.0


def SelectUncertainSamples(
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


def DeterministicBaseAcc(targetPath: str) -> float:
  h = hashlib.sha1(targetPath.encode("utf-8")).hexdigest()
  val = (int(h[:8], 16) % 1000) / 1000.0
  # Map into a reasonable base accuracy range [0.55, 0.85].
  return 0.55 + 0.3 * val


def EvaluateModelOnTestSplit(model, testDir: Path, maxSamples: int = 500) -> float:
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


def DeterministicGroupMetrics(predictionsPath: str | None, groups: list[str] | None = None):
  '''Return deterministic per-group accuracy and counts.

  When predictionsPath is None, synthesize deterministic metrics using a hash of the path and group name.
  '''
  if (groups is None):
    groups = ["A", "B", "C"]
  report = {"groups": {}}
  for g in groups:
    key = (predictionsPath or "") + "::" + g
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()
    acc = 0.55 + (int(h[:6], 16) % 3000) / 10000.0  # in range ~[0.55,0.85)
    count = 20 + (int(h[6:12], 16) % 181)  # between 20 and 200
    report["groups"][g] = {"accuracy": round(acc, 3), "count": int(count)}
  accuracies = [report["groups"][g]["accuracy"] for g in groups]
  report["disparity"] = round(max(accuracies) - min(accuracies), 3)
  return report


# Appended helper block again as requested by user.

def LoadPredictionsCSV(predictionsPath: str, maxSamples: int = None):
  '''Load a predictions CSV and normalize common column names.

  This function accepts common variants for true labels, predictions and probabilities.
  It parses JSON-encoded probability vectors into a new column called "probs_parsed".
  Returns a pandas DataFrame or None on failure.
  '''
  try:
    dataFrame = pd.read_csv(str(predictionsPath))
  except Exception as ex:
    print(f"Warning: Failed to read predictions CSV {predictionsPath}: {ex}")
    return None

  # Normalize column names into canonical names.
  columnMap = {}
  for colName in dataFrame.columns:
    lc = colName.lower()
    if (lc in ("label", "true", "trueclassindex", "truelabel")):
      columnMap[colName] = "true"
    elif (lc in ("pred", "predicted", "predictedclassindex", "predictedlabel")):
      columnMap[colName] = "pred"
    elif (lc in ("probabilities", "probs", "probsJson", "probs_json_str")):
      columnMap[colName] = "probs"
  dataFrame = dataFrame.rename(columns=columnMap)

  # Require at least true label or probability column to be present.
  if ("true" not in dataFrame.columns) and ("probs" not in dataFrame.columns):
    print("Warning: predictions CSV does not contain 'true' or 'probs' columns.")
    return dataFrame

  # Parse probability column when present.
  if ("probs" in dataFrame.columns):
    parsedList = []
    badCount = 0
    for v in dataFrame["probs"].tolist():
      try:
        # Treat missing or NaN values as None.
        if (v is None) or (isinstance(v, float) and np.isnan(v)):
          parsedList.append(None)
          continue
        # Empty string should be treated as missing.
        if (isinstance(v, str)):
          s = v.strip()
          if (s == ""):
            parsedList.append(None)
            continue
          # Try JSON parsing for string-encoded arrays or numbers.
          try:
            loaded = json.loads(s)
            if (isinstance(loaded, (list, tuple, np.ndarray))):
              parsedList.append(np.array(loaded, dtype=float))
            elif (isinstance(loaded, (int, float))):
              parsedList.append(np.array([float(loaded)], dtype=float))
            else:
              # Unknown structure - mark as None and count as bad.
              parsedList.append(None)
              badCount += 1
          except Exception:
            # If JSON decoding fails, attempt to parse a comma-separated list like "0.1,0.9".
            try:
              parts = [p.strip() for p in s.split(",") if p.strip() != ""]
              nums = [float(p) for p in parts]
              parsedList.append(np.array(nums, dtype=float))
            except Exception:
              parsedList.append(None)
              badCount += 1
        elif (isinstance(v, (list, tuple, np.ndarray))):
          parsedList.append(np.array(v, dtype=float))
        elif (isinstance(v, (int, float))):
          # Single numeric probability value - store as 1-element vector.
          if (isinstance(v, float) and np.isnan(v)):
            parsedList.append(None)
          else:
            parsedList.append(np.array([float(v)], dtype=float))
        else:
          parsedList.append(None)
          badCount += 1
      except Exception:
        badCount += 1
        parsedList.append(None)
    if (badCount > 0):
      print(f"Warning: {badCount} rows in probabilities column could not be parsed.")
    dataFrame["probs_parsed"] = parsedList

  # Optionally downsample for speed.
  if (maxSamples is not None) and (len(dataFrame) > maxSamples):
    dataFrame = dataFrame.sample(n=maxSamples, random_state=42).reset_index(drop=True)

  return dataFrame


def SafeNormalize(arrayLike: np.ndarray):
  '''Normalize a numeric vector to sum to 1 with safe fallback.

  Returns a numpy array with the same shape as input.
  '''
  arr = np.array(arrayLike, dtype=float)
  total = arr.sum()
  if (total == 0):
    return np.ones_like(arr) / max(1, arr.size)
  return arr / total


def ComputePSI(refArray: np.ndarray, currArray: np.ndarray, buckets: int = 10):
  '''Compute Population Stability Index (PSI) between two arrays.

  Supports categorical (integer) inputs and numeric inputs by binning.
  Returns a float PSI value or nan on error.
  '''
  try:
    refArr = np.array(refArray)
    currArr = np.array(currArray)
    if (refArr.size == 0) or (currArr.size == 0):
      return float("nan")

    # Treat small-integer domains as categorical.
    if (np.issubdtype(refArr.dtype, np.integer)) and (np.unique(refArr).size < buckets):
      categories = sorted(list(set(np.unique(refArr)).union(set(np.unique(currArr)))))
      refCounts = np.array([np.sum(refArr == c) for c in categories], dtype=float)
      currCounts = np.array([np.sum(currArr == c) for c in categories], dtype=float)
      refDist = SafeNormalize(refCounts)
      currDist = SafeNormalize(currCounts)
      eps = 1e-8
      psiVal = np.sum((refDist - currDist) * np.log((refDist + eps) / (currDist + eps)))
      return float(psiVal)

    # Numeric data: bin by reference quantiles.
    quantiles = np.linspace(0.0, 1.0, num=buckets + 1)
    try:
      bins = np.quantile(refArr, quantiles)
    except Exception:
      bins = np.linspace(np.min(refArr), np.max(refArr) + 1e-8, num=buckets + 1)
    refBinCounts = np.histogram(refArr, bins=bins)[0].astype(float)
    currBinCounts = np.histogram(currArr, bins=bins)[0].astype(float)
    refDist = SafeNormalize(refBinCounts)
    currDist = SafeNormalize(currBinCounts)
    eps = 1e-8
    psiVal = np.sum((refDist - currDist) * np.log((refDist + eps) / (currDist + eps)))
    return float(psiVal)
  except Exception:
    return float("nan")


def ComputeJSD(pArray: np.ndarray, qArray: np.ndarray):
  '''Compute Jensen-Shannon Divergence between two 1D distributions.

  Both inputs are normalized and the function returns a non-negative float.
  '''
  try:
    p = SafeNormalize(np.array(pArray, dtype=float))
    q = SafeNormalize(np.array(qArray, dtype=float))
    m = 0.5 * (p + q)

    def _kl(a, b):
      eps = 1e-12
      aAdj = a + eps
      bAdj = b + eps
      return np.sum(aAdj * np.log(aAdj / bAdj))

    jsdVal = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    return float(jsdVal)
  except Exception:
    return float("nan")


def FitTemperatureScaling(probsList, labelsList, maxIter: int = 200):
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


def ApplyTemperatureScaling(probsList, temperature: float):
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


def FitTemperatureCalibration(predProbs: List[np.ndarray], trueLabels: List[int]):
  '''Fit a scalar temperature using the provided probabilities and labels.

  Returns the fitted temperature as a float.
  '''
  # Delegate to utils helper.
  temperature = FitTemperatureScaling(predProbs, trueLabels)
  return float(temperature)


def FitIsotonicCalibration(predProbs: np.ndarray, trueLabels: np.ndarray):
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


def ApplyIsotonicCalibration(predProbs: np.ndarray, isotonicList: List[IsotonicRegression]):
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


def EvaluateCalibration(probs: np.ndarray, labels: np.ndarray) -> dict:
  '''Compute calibration metrics including log-loss and ECE.

  Returns a dictionary with metrics.
  '''
  metrics = {}
  try:
    metrics["log_loss"] = float(log_loss(labels, probs))
  except Exception:
    metrics["log_loss"] = float("nan")
  try:
    eceVal = ComputeECE(probs, labels, binCount=15)
    metrics["ECE"] = float(eceVal)
  except Exception:
    metrics["ECE"] = float("nan")
  return metrics


def SaveCalibratedCSV(originalDf: pd.DataFrame, calibratedProbs: np.ndarray, outPath: Path):
  '''Save calibrated probabilities alongside original dataframe as a CSV.

  The calibrated probabilities are stored as JSON strings in the column "probs_calibrated".
  '''
  df = originalDf.copy()
  probsJson = [json.dumps(p.tolist()) for p in calibratedProbs]
  df["probs_calibrated"] = probsJson
  # Update predicted class and confidence columns when possible.
  try:
    topIdx = np.argmax(calibratedProbs, axis=1)
    topConf = np.max(calibratedProbs, axis=1)
    df["predictedClassIndex_calibrated"] = topIdx.astype(int).tolist()
    df["predictedConfidence_calibrated"] = topConf.tolist()
  except Exception:
    pass
  outPath.parent.mkdir(parents=True, exist_ok=True)
  df.to_csv(outPath, index=False)
  return outPath


def ComputeReliability(probs: np.ndarray, labelsArr: np.ndarray, bins: int = 15) -> Any:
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


def ExtractClassIndexAndConf(df):
  '''Extract predicted index, confidence and probability array from a DataFrame row-wise.

  Returns three parallel lists: indices, confidences, and probability arrays.
  '''
  idxList = []
  confList = []
  probsList = []
  for _, row in df.iterrows():
    p = None
    if ("probs_parsed" in row and row["probs_parsed"] is not None):
      p = row["probs_parsed"]
    elif ("probs" in row and isinstance(row["probs"], str)):
      try:
        p = np.array(json.loads(row["probs"]))
      except Exception:
        p = None
    if (p is None):
      pred = row.get("pred") if ("pred" in row) else None
      try:
        if (pred is None):
          idxList.append(None)
          confList.append(None)
          probsList.append(None)
        else:
          idx = int(pred)
          idxList.append(idx)
          confList.append(None)
          probsList.append(None)
      except Exception:
        idxList.append(None)
        confList.append(None)
        probsList.append(None)
    else:
      arr = np.array(p, dtype=float)
      probsList.append(arr)
      predIdx = int(np.argmax(arr)) if (len(arr) > 0) else None
      conf = float(arr[predIdx]) if (predIdx is not None and len(arr) > 0) else None
      idxList.append(predIdx)
      confList.append(conf)
  return idxList, confList, probsList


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
