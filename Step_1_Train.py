# Import seed and warning utilities from HMB package.
from HMB.Initializations import SeedEverything

import argparse, sys, shutil, time, json, torch, yaml, logging
import numpy as np
import pandas as pd
from typing import List
from pathlib import Path
from ultralytics import YOLO
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from HMB.PerformanceMetrics import CalculatePerformanceMetrics
from GenericDatasetHandler import GenericDatasetHandler

# Reduce verbosity from Ultralytics and other noisy libraries.
logging.getLogger("ultralytics").setLevel(logging.ERROR)
logging.getLogger("matplotlib").setLevel(logging.ERROR)
logging.getLogger("PIL").setLevel(logging.ERROR)


def PerformComprehensiveTuning(outputDir: Path, args, externalHparams=None):
  """Test multiple models and hyperparameter combinations to find the best configuration."""
  print(f"\n{'=' * 80}", flush=True)
  print("COMPREHENSIVE MODEL AND HYPERPARAMETER TUNING", flush=True)
  print(f"{'=' * 80}\n", flush=True)
  modelsToTest = ["yolo11n-cls.pt", "yolo11s-cls.pt", "yolo11m-cls.pt", "yolo11l-cls.pt", "yolo11x-cls.pt"]
  if ((externalHparams is not None) and isinstance(externalHparams, list) and (len(externalHparams) > 0)):
    hyperparameterSets = externalHparams
    print(f"Using external hyperparameters from file. Count: {len(hyperparameterSets)}", flush=True)
  else:
    hyperparameterSets = [{
      "name"         : "Default",
      "lr0"          : 0.01,
      "lrf"          : 0.2,
      "momentum"     : 0.937,
      "weight_decay" : 0.0005,
      "warmup_epochs": 3.0,
      "batch"        : 16,
      "degrees"      : 5.0,
      "translate"    : 0.1,
      "scale"        : 0.1,
      "shear"        : 0.0,
      "hsv_h"        : 0.015,
      "hsv_s"        : 0.7,
      "hsv_v"        : 0.4,
      "flipud"       : 0.0,
      "fliplr"       : 0.5,
      "mosaic"       : 0.0,
      "mixup"        : 0.0,
    }]
  allResults = []
  totalPossibleExperiments = len(modelsToTest) * len(hyperparameterSets)
  allCombinations = [(modelName, hparams) for modelName in modelsToTest for hparams in hyperparameterSets]
  progressPath = Path(args.project) / "Tuning_Progress.json"
  completedExperiments = set()
  if (args.resume and progressPath.exists()):
    try:
      with open(progressPath, "r", encoding="utf-8") as file:
        progressData = json.load(file)
      for experiment in progressData.get("experiments", []):
        if (experiment.get("completed", False)):
          experimentId = f"{experiment['model']}_{experiment['hyperparams_name']}"
          completedExperiments.add(experimentId)
          if ("result" in experiment):
            allResults.append(experiment["result"])
      print(f"Resume mode: Loaded {len(completedExperiments)} completed experiments from {progressPath}", flush=True)
      print("Completed experiments will be skipped.\n", flush=True)
    except Exception as error:
      print(f"Warning: Could not load progress file: {error}", flush=True)
      print("Starting fresh tuning run.\n", flush=True)
      completedExperiments = set()
  if ((args.maxExperiments is not None) and (args.maxExperiments > 0)):
    maxExperiments = min(args.maxExperiments, len(allCombinations))
    if (maxExperiments < len(allCombinations)):
      print(f"Limiting experiments: {maxExperiments} out of {len(allCombinations)} possible.", flush=True)
      selectedIndices = np.random.choice(len(allCombinations), size=maxExperiments, replace=False)
      allCombinations = [allCombinations[index] for index in selectedIndices]
    totalExperimentsToRun = maxExperiments
  else:
    totalExperimentsToRun = len(allCombinations)
  currentExperiment = 0
  skippedExperiments = 0
  print(f"Models to test: {len(modelsToTest)}", flush=True)
  print(f"Hyperparameter sets: {len(hyperparameterSets)}", flush=True)
  print(f"Total possible experiments: {totalPossibleExperiments}", flush=True)
  print(f"Total experiments to run: {totalExperimentsToRun}", flush=True)
  if (args.resume and (len(completedExperiments) > 0)):
    print(f"Previously completed experiments: {len(completedExperiments)}", flush=True)
  print(f"Epochs per experiment: {args.tuneEpochs}", flush=True)
  print(f"\n{'=' * 80}\n", flush=True)
  for modelName, hparams in allCombinations:
    currentExperiment += 1
    experimentId = f"{modelName}_{hparams['name']}"
    if (experimentId in completedExperiments):
      skippedExperiments += 1
      print(f"Skipping experiment {currentExperiment}/{totalExperimentsToRun} (already completed): {experimentId}",
            flush=True)
      continue
    print(f"\n{'-' * 80}", flush=True)
    print(f"Experiment {currentExperiment}/{totalExperimentsToRun}", flush=True)
    print(f"Model: {modelName}", flush=True)
    print(f"Hyperparameters: {hparams['name']}", flush=True)
    print(f"{'-' * 80}\n", flush=True)
    startTime = time.time()
    try:
      model = YOLO(modelName, task="classify", verbose=False)
      experimentName = f"{modelName.replace('.pt', '')}_{hparams['name']}"
      model.train(
        data=str(outputDir),
        epochs=args.tuneEpochs,
        imgsz=args.imgsz,
        batch=hparams["batch"],
        project=args.project,
        name=f"Tuning/{experimentName}",
        verbose=False,
        augment=True,
        optimizer="AdamW",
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
      try:
        testSplitDir = Path(outputDir) / "test"
        if (not testSplitDir.exists()):
          raise ValueError(f"Test split directory not found: {testSplitDir}")
        allPreds: List[int] = []
        allGts: List[int] = []
        classDirs = sorted([directory for directory in testSplitDir.iterdir() if directory.is_dir()])
        for classIndex, classDir in enumerate(classDirs):
          imageFiles = list(classDir.glob("*.jpg")) + list(classDir.glob("*.jpeg")) + list(classDir.glob("*.png")) + \
                       list(classDir.glob("*.JPG")) + list(classDir.glob("*.JPEG")) + list(classDir.glob("*.PNG"))
          for imagePath in imageFiles:
            predictionResults = model.predict(str(imagePath), verbose=False)
            if ((len(predictionResults) > 0) and hasattr(predictionResults[0], "probs")):
              predictedClass = int(predictionResults[0].probs.top1)
              allPreds.append(predictedClass)
              allGts.append(classIndex)
        if ((len(allPreds) > 0) and (len(allGts) > 0)):
          confusion = confusion_matrix(allGts, allPreds)
          metricResults = CalculatePerformanceMetrics(confusion, eps=1e-10, addWeightedAverage=True, addPerClass=False)
          weightedMetrics = {key: value for key, value in metricResults.items() if key.startswith("Weighted")}
        else:
          weightedMetrics = {}
      except Exception as predictionError:
        weightedMetrics = {}
        print(f"Warning: Could not collect predictions for confusion matrix: {predictionError}", flush=True)
      resultDict = {
        "experiment"      : currentExperiment,
        "model"           : modelName,
        "hyperparams_name": hparams["name"],
        "lr0"             : hparams["lr0"],
        "lrf"             : hparams["lrf"],
        "momentum"        : hparams["momentum"],
        "weight_decay"    : hparams["weight_decay"],
        "warmup_epochs"   : hparams["warmup_epochs"],
        "batch"           : hparams["batch"],
        "top1_accuracy"   : top1Accuracy,
        "top5_accuracy"   : top5Accuracy,
        "duration_seconds": duration,
        "status"          : "success",
        **weightedMetrics,
      }
      print(f"\n{'=' * 80}", flush=True)
      print(f"RESULTS - Experiment {currentExperiment}", flush=True)
      print(f"{'=' * 80}", flush=True)
      print(f"Model: {modelName}", flush=True)
      print(f"Hyperparameters: {hparams['name']}", flush=True)
      print(f"Top-1 Accuracy: {top1Accuracy:.4f} ({top1Accuracy * 100:.2f}%)", flush=True)
      print(f"Top-5 Accuracy: {top5Accuracy:.4f} ({top5Accuracy * 100:.2f}%)", flush=True)
      print(f"Duration: {duration:.1f} seconds ({duration / 60:.1f} minutes)", flush=True)
      print(f"{'=' * 80}\n", flush=True)
    except Exception as tuningError:
      duration = time.time() - startTime
      resultDict = {
        "experiment"          : currentExperiment,
        "model"               : modelName,
        "hyperparams_name"    : hparams["name"],
        "lr0"                 : hparams["lr0"],
        "lrf"                 : hparams["lrf"],
        "momentum"            : hparams["momentum"],
        "weight_decay"        : hparams["weight_decay"],
        "warmup_epochs"       : hparams["warmup_epochs"],
        "batch"               : hparams["batch"],
        "top1_accuracy"       : 0.0,
        "top5_accuracy"       : 0.0,
        "duration_seconds"    : duration,
        "status"              : f"failed: {tuningError}",
        "Weighted Precision"  : 0.0,
        "Weighted Recall"     : 0.0,
        "Weighted F1"         : 0.0,
        "Weighted Accuracy"   : 0.0,
        "Weighted Specificity": 0.0,
        "Weighted BAC"        : 0.0,
        "Weighted Average"    : 0.0,
      }
      print(f"\nERROR in experiment {currentExperiment}: {tuningError}\n", flush=True)
    allResults.append(resultDict)
    try:
      progressData = {
        "last_updated"             : time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_experiments_planned": totalExperimentsToRun,
        "completed_count"          : len(allResults),
        "skipped_count"            : skippedExperiments,
        "experiments"              : [],
      }
      for result in allResults:
        experimentId = f"{result['model']}_{result['hyperparams_name']}"
        progressData["experiments"].append({
          "experiment_id"   : experimentId,
          "model"           : result["model"],
          "hyperparams_name": result["hyperparams_name"],
          "completed"       : True,
          "result"          : result,
        })
      with open(progressPath, "w", encoding="utf-8") as file:
        json.dump(progressData, file, indent=2)
      print(f"Progress saved: {len(allResults)}/{totalExperimentsToRun} experiments completed", flush=True)
    except Exception as saveError:
      print(f"Warning: Could not save progress: {saveError}", flush=True)
  resultsFrame = pd.DataFrame(allResults)
  resultsPath = Path(args.project) / "Tuning_Results.csv"
  resultsFrame.to_csv(resultsPath, index=False)
  print(f"\nResults saved to: {resultsPath}", flush=True)
  successfulResults = resultsFrame[resultsFrame["status"] == "success"]
  if (len(successfulResults) > 0):
    bestIndex = successfulResults["top1_accuracy"].idxmax()
    bestResult = successfulResults.loc[bestIndex]
    print(f"\n{'=' * 80}", flush=True)
    print("BEST CONFIGURATION FOUND", flush=True)
    print(f"{'=' * 80}", flush=True)
    print(f"Model: {bestResult['model']}", flush=True)
    print(f"Hyperparameters: {bestResult['hyperparams_name']}", flush=True)
    print(f"Top-1 Accuracy: {bestResult['top1_accuracy']:.4f} ({bestResult['top1_accuracy'] * 100:.2f}%)", flush=True)
    print(f"Top-5 Accuracy: {bestResult['top5_accuracy']:.4f} ({bestResult['top5_accuracy'] * 100:.2f}%)", flush=True)
    print(f"Duration: {bestResult['duration_seconds']:.1f} seconds", flush=True)
    print("\nHyperparameters:", flush=True)
    print(f"  - Learning Rate (lr0): {bestResult['lr0']}", flush=True)
    print(f"  - Final LR Fraction (lrf): {bestResult['lrf']}", flush=True)
    print(f"  - Momentum: {bestResult['momentum']}", flush=True)
    print(f"  - Weight Decay: {bestResult['weight_decay']}", flush=True)
    print(f"  - Warmup Epochs: {bestResult['warmup_epochs']}", flush=True)
    print(f"  - Batch Size: {int(bestResult['batch'])}", flush=True)
    print(f"  - Degrees: {bestResult.get('degrees', 0.0)}", flush=True)
    print(f"  - Translate: {bestResult.get('translate', 0.0)}", flush=True)
    print(f"  - Scale: {bestResult.get('scale', 0.0)}", flush=True)
    print(f"  - Shear: {bestResult.get('shear', 0.0)}", flush=True)
    print(f"  - HSV Hue: {bestResult.get('hsv_h', 0.0)}", flush=True)
    print(f"  - HSV Saturation: {bestResult.get('hsv_s', 0.0)}", flush=True)
    print(f"  - HSV Value: {bestResult.get('hsv_v', 0.0)}", flush=True)
    print(f"  - Flip Up-Down: {bestResult.get('flipud', 0.0)}", flush=True)
    print(f"  - Flip Left-Right: {bestResult.get('fliplr', 0.0)}", flush=True)
    print(f"  - Mosaic: {bestResult.get('mosaic', 0.0)}", flush=True)
    print(f"  - Mixup: {bestResult.get('mixup', 0.0)}", flush=True)
    print(f"{'=' * 80}\n", flush=True)
    bestConfigPath = Path(args.project) / "BestConfiguration.json"
    bestConfig = {
      "model"           : bestResult["model"],
      "hyperparams_name": bestResult["hyperparams_name"],
      "top1_accuracy"   : float(bestResult["top1_accuracy"]),
      "top5_accuracy"   : float(bestResult["top5_accuracy"]),
      "hyperparameters" : {
        "lr0"          : float(bestResult["lr0"]),
        "lrf"          : float(bestResult["lrf"]),
        "momentum"     : float(bestResult["momentum"]),
        "weight_decay" : float(bestResult["weight_decay"]),
        "warmup_epochs" : float(bestResult["warmup_epochs"]),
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
    print(f"Best configuration saved to: {bestConfigPath}", flush=True)
    print(f"\n{'=' * 80}", flush=True)
    print("TOP 5 CONFIGURATIONS", flush=True)
    print(f"{'=' * 80}", flush=True)
    topResults = successfulResults.nlargest(5, "top1_accuracy")
    for rank, (_, row) in enumerate(topResults.iterrows(), 1):
      print(f"\n{rank}. {row['model']} - {row['hyperparams_name']}", flush=True)
      print(f"   Top-1 Accuracy: {row['top1_accuracy'] * 100:.2f}%", flush=True)
      print(f"   Top-5 Accuracy: {row['top5_accuracy'] * 100:.2f}%", flush=True)
    print(f"\n{'=' * 80}\n", flush=True)
    return bestConfig
  else:
    print("\nERROR: No successful experiments completed!", flush=True)
    return None


if (__name__ == "__main__"):
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  parser = argparse.ArgumentParser(description="Train YOLO11 classification model on any image classification dataset")
  parser.add_argument("--dataset", type=str, default=None,
                      help="Path to image classification dataset (auto-detects class structure). Supports nested folders, flat structure, and custom formats.")
  parser.add_argument("--datasetConfig", type=str, default=None,
                      help="Optional: Path to DatasetConfig.json for custom dataset configurations.")
  parser.add_argument("--outputDir", type=str, default=None,
                      help="Output directory for prepared dataset (auto-generated if not specified).")
  parser.add_argument("--model", type=str, default="yolo11n-cls.pt",
                      help="YOLO classification model (e.g. yolo11n-cls.pt, yolo11s-cls.pt, yolo11m-cls.pt).")
  parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
  parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
  parser.add_argument("--batch", type=int, default=16, help="Batch size.")
  parser.add_argument("--project", type=str, default="Experiments", help="Project folder name.")
  parser.add_argument("--name", type=str, default="Classification-Experiment", help="Experiment name.")
  parser.add_argument("--valSplit", type=float, default=0.2, help="Validation split ratio (default: 0.2).")
  parser.add_argument("--testSplit", type=float, default=0.1, help="Test split ratio (default: 0.1).")
  parser.add_argument("--tune", action="store_true", help="Enable comprehensive model and hyperparameter tuning.")
  parser.add_argument("--tuneEpochs", type=int, default=30,
                      help="Number of epochs for each tuning experiment (default: 30).")
  parser.add_argument("--resume", action="store_true",
                      help="Resume tuning from previous progress (loads Tuning_Progress.json and skips completed experiments).")
  parser.add_argument("--clean", action="store_true",
                      help="Remove existing project directory before starting (clean start). Warning: deletes all previous experiments!")
  parser.add_argument("--hparamsFile", type=str,
                      default=str((Path(__file__).parent / "hyperparameters.json").resolve()),
                      help="Path to JSON/YAML file containing hyperparameter sets for tuning.")
  parser.add_argument("--maxExperiments", type=int, default=None,
                      help="Maximum number of experiments to run. If less than total possible experiments, random subset will be selected.")
  args = parser.parse_args()
  if (args.clean):
    projectPath = Path(args.project)
    if (projectPath.exists()):
      print(f"\nClean mode enabled. Removing existing project directory: {projectPath}", flush=True)
      try:
        shutil.rmtree(projectPath)
        print(f"Successfully removed: {projectPath}", flush=True)
      except Exception as removalError:
        print(f"Warning: Failed to remove directory: {removalError}", flush=True)
    else:
      print(f"Clean mode enabled, but directory does not exist: {projectPath}", flush=True)
  print(f"\nProject directory: {args.project}", flush=True)
  loadedHparams = None
  if (args.tune):
    hparamsPath = Path(args.hparamsFile)
    if (not hparamsPath.exists()):
      print(f"ERROR: hyperparameters file not found: {hparamsPath}", flush=True)
      sys.exit(1)
    try:
      with open(hparamsPath, "r", encoding="utf-8") as file:
        loadedHparams = json.load(file)
      if (not isinstance(loadedHparams, list)):
        raise ValueError("Hyperparameters file must contain a JSON array of objects.")
    except Exception as jsonError:
      try:
        with open(hparamsPath, "r", encoding="utf-8") as file:
          loadedHparams = yaml.safe_load(file)
        if (not isinstance(loadedHparams, list)):
          raise ValueError("Hyperparameters YAML must be a list of mappings.")
      except Exception as yamlError:
        print(f"ERROR: Failed to parse hyperparameters file as JSON or YAML: {jsonError} | {yamlError}", flush=True)
        sys.exit(1)
    requiredKeys = ["name", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "batch"]
    for index, hyperparameters in enumerate(loadedHparams):
      missingKeys = [key for key in requiredKeys if key not in hyperparameters]
      if (missingKeys):
        print(f"ERROR: Hyperparameters entry #{index} missing required keys: {missingKeys}", flush=True)
        sys.exit(1)
  try:
    if (not torch.cuda.is_available()):
      print("ERROR: CUDA is not available. A GPU is required for training.", flush=True)
      sys.exit(1)
  except Exception:
    print("ERROR: PyTorch is not installed or failed to import.", flush=True)
    sys.exit(1)
  if (args.dataset):
    sourceDir = Path(args.dataset)
    datasetConfig = Path(args.datasetConfig) if (args.datasetConfig) else None
    # Resolve base output directory for prepared dataset.
    if (args.outputDir is None):
      baseOutput = Path(f"{sourceDir.name}-YOLO")
    else:
      baseOutput = Path(args.outputDir)
    # Use a step-specific subdirectory to store prepared dataset files.
    outputDir = baseOutput / "Step1"
    outputDir.mkdir(parents=True, exist_ok=True)

    # Ensure YOLO project outputs also go into a step-specific subdirectory under the project.
    projectBase = Path(args.project)
    projectStep = projectBase / "Step1"
    projectStep.mkdir(parents=True, exist_ok=True)
    # Redirect args.project so code and helper functions saving under args.project use the step dir.
    args.project = str(projectStep)

    print(f"\nUsing generic dataset handler for: {sourceDir}", flush=True)
    try:
      handler = GenericDatasetHandler(sourceDir, datasetConfig)
      handler.PrintSummary()
      datasetYaml = handler.Prepare(outputDir, valSplit=args.valSplit, testSplit=args.testSplit)
      manifestPath = outputDir / "dataset_manifest.json"
      print("Dataset prepared successfully using GenericDatasetHandler!", flush=True)
      print(f"Manifest: {manifestPath}", flush=True)
    except ImportError:
      print("ERROR: GenericDatasetHandler.py not found. Please ensure it exists.", flush=True)
      sys.exit(1)
    except Exception as datasetError:
      print(f"ERROR: Failed to prepare dataset: {datasetError}", flush=True)
      sys.exit(1)
  else:
    print("ERROR: Please provide --dataset argument", flush=True)
    print("\nUsage:", flush=True)
    print("  Recommended:  python Step_1_Train.py --dataset path/to/dataset", flush=True)
    sys.exit(1)
  try:
    print(f"\nDataset prepared successfully!", flush=True)
    print(f"Training will use: {datasetYaml}", flush=True)
    print(f"Dataset manifest: {manifestPath}", flush=True)
    if (args.tune):
      print("\nStarting comprehensive model and hyperparameter tuning...", flush=True)
      if (loadedHparams is None):
        bestConfig = PerformComprehensiveTuning(outputDir, args)
      else:
        bestConfig = PerformComprehensiveTuning(outputDir, args, loadedHparams)
    else:
      print("\nStarting training with Ultralytics YOLO...", flush=True)
      model = YOLO(args.model, task="classify", verbose=False)
      model.train(
        data=str(outputDir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        verbose=False,
        augment=True,
        optimizer="AdamW",
        lr0=0.01,
        lrf=0.2,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        patience=50,
        cos_lr=True,
        cache="ram",
        workers=8,
        degrees=7.0,
        translate=0.15,
        scale=0.15,
        shear=1.0,
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.0,
        mixup=0.1,
      )
      print("Training finished successfully!", flush=True)
  except Exception as trainingError:
    print(f"ERROR: {trainingError}", flush=True)
    import traceback

    traceback.print_exc()
    sys.exit(1)
