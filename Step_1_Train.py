import argparse, sys, shutil, time, json, torch, yaml
from utils.LoggerConfigurator import ConfigureLogger
import numpy as np
import pandas as pd
from typing import List
from pathlib import Path
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from HMB.Initializations import SeedEverything
from HMB.PerformanceMetrics import CalculatePerformanceMetrics
from HMB.DatasetsHelper import GenericImagesDatasetHandler

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def LoadModelsList(filePath: str):
  """Load a list of model names from a JSON or YAML file.
  Supports these shapes:
    - ["yolo11n-cls.pt", "yolo11s-cls.pt"]
    - {"models": [ ... ]}.
    - [{"model": "yolo11n-cls.pt"}, {"name": "yolo11s-cls.pt"}].
  Returns a list of strings or None if loading failed.
  """
  # Return None when no file path was provided.
  if (filePath is None):
    return None
  filePath = Path(filePath)
  # Warn and return when the file does not exist.
  if (not filePath.exists()):
    print(f"Warning: models file not found: {filePath}", flush=True)
    return None
  try:
    with open(filePath, "r", encoding="utf-8") as f:
      try:
        data = json.load(f)
      except Exception:
        # Reset file pointer and try YAML parsing as a fallback.
        f.seek(0)
        data = yaml.safe_load(f)
  except Exception as err:
    # Warn on file read failures and return None.
    print(f"Warning: Failed to read models file {filePath}: {err}", flush=True)
    return None

  # Normalize the parsed content into a simple list of string model paths.
  models = None
  if isinstance(data, list):
    models = []
    for entry in data:
      if isinstance(entry, str):
        models.append(entry)
      elif isinstance(entry, dict):
        # Try common keys to extract the model string.
        for key in ("model", "name", "path"):
          if (key in entry) and isinstance(entry[key], str):
            models.append(entry[key])
            break
    # If we couldn't extract any valid strings, mark as unusable.
    if (len(models) == 0):
      models = None
  elif isinstance(data, dict):
    # If the file contains a mapping with a "models" key, accept that list.
    if ("models" in data and isinstance(data["models"], list)):
      # Return only the string entries from the models list.
      return [m for m in data["models"] if isinstance(m, str)]
    # If the dict maps model name -> details, take the keys as model names.
    elif (all(isinstance(k, str) for k in data.keys())):
      models = list(data.keys())
  # If we still don't have a usable list, warn and return None.
  if (models is None):
    print(f"Warning: Models file parsed but did not contain a usable list of strings: {filePath}", flush=True)
    return None
  # Deduplicate while preserving order.
  seen = set()
  uniqueModels = []
  for m in models:
    if (m not in seen):
      seen.add(m)
      uniqueModels.append(m)
  return uniqueModels


def PerformComprehensiveTuning(outputDir: Path, args, externalHparams=None):
  """Test multiple models and hyperparameter combinations to find the best configuration."""
  # Print a visual separator and title for the tuning stage.
  print("\n" + "=" * 80, flush=True)
  print("COMPREHENSIVE MODEL AND HYPERPARAMETER TUNING", flush=True)
  print("=" * 80 + "\n", flush=True)
  # Default model list kept for backward compatibility.
  defaultModels = ["yolo11n-cls.pt", "yolo11s-cls.pt", "yolo11m-cls.pt", "yolo11l-cls.pt", "yolo11x-cls.pt"]
  modelsToTest = defaultModels

  # Attempt to load models list from file specified by CLI (--modelsFile).
  # If loading fails or file is missing/invalid, fall back to the hard-coded defaults.
  try:
    modelsFilePath = getattr(args, "modelsFile", None)
    if (modelsFilePath is not None):
      loadedModels = LoadModelsList(modelsFilePath)
      if (loadedModels and isinstance(loadedModels, list) and (len(loadedModels) > 0)):
        modelsToTest = loadedModels
        print(f"Using models from file: {modelsFilePath} (count={len(modelsToTest)})", flush=True)
      else:
        print(f"Using default model list (file not usable or empty): {modelsFilePath}", flush=True)
  except Exception as e:
    print(f"Warning: Could not load models file: {e}. Using defaults.", flush=True)

  # Determine hyperparameter sets to use for tuning.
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
  progressPath = Path(args.project) / "TuningProgress.json"
  completedExperiments = set()

  # If resuming, load progress file and populate completed experiments.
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

  # If a limit on experiments was provided, randomly select a subset.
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

  # Print overall separators before starting experiments.
  print("\n" + "=" * 80 + "\n", flush=True)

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

    # Print a per-experiment separator.
    print("\n" + "-" * 80, flush=True)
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

      # Print a results separator.
      print("\n" + "=" * 80, flush=True)
      print(f"RESULTS - Experiment {currentExperiment}", flush=True)
      print("=" * 80, flush=True)
      print(f"Model: {modelName}", flush=True)
      print(f"Hyperparameters: {hparams['name']}", flush=True)
      print(f"Top-1 Accuracy: {top1Accuracy:.4f} ({top1Accuracy * 100:.2f}%)", flush=True)
      print(f"Top-5 Accuracy: {top5Accuracy:.4f} ({top5Accuracy * 100:.2f}%)", flush=True)
      print(f"Duration: {duration:.1f} seconds ({duration / 60:.1f} minutes)", flush=True)
      print("=" * 80 + "\n", flush=True)

      # Create another file to stores the predictions and probabilities for further analysis if needed.
      if (args.savePredictions):
        try:
          # Collect predictions for the whole prepared dataset recursively.
          predictionsRecords = []
          predictionsDir = Path(args.project) / "Tuning" / experimentName
          predictionsDir.mkdir(parents=True, exist_ok=True)
          predictionsCsv = predictionsDir / "Predictions.csv"

          # Define supported image suffixes.
          imageSuffixes = {".jpg", ".jpeg", ".png"}

          # Gather all image files under the output directory recursively.
          allImagePaths = [p for p in outputDir.rglob("*") if (p.is_file() and (p.suffix.lower() in imageSuffixes))]

          # Determine candidate class directories by checking parent folders that contain images.
          candidateClassDirs = set([p.parent for p in allImagePaths])
          classNameList = sorted({d.name for d in candidateClassDirs})
          classNameToIndex = {name: idx for idx, name in enumerate(classNameList)}

          # Iterate images and predict using the trained model.
          for imagePath in allImagePaths:
            try:
              # Run prediction for the image using the model.
              predictionResults = model.predict(str(imagePath), verbose=False)
              # Resolve true class by searching ancestors for a matching class directory name.
              trueClassName = None
              trueClassIndex = None
              for ancestor in imagePath.parents:
                if (ancestor == outputDir.parent):
                  break
                if (ancestor.name in classNameToIndex):
                  trueClassName = ancestor.name
                  trueClassIndex = classNameToIndex[trueClassName]
                  break

              if ((len(predictionResults) > 0) and hasattr(predictionResults[0], "probs")):
                res = predictionResults[0]
                # Try primary access pattern for predicted class index.
                try:
                  predictedClassIndex = int(res.probs.top1)
                except Exception:
                  try:
                    # Fallback to argmax using torch if available.
                    predictedClassIndex = int(torch.argmax(res.probs).item())
                  except Exception:
                    predictedClassIndex = None

                # Convert probability vector to a Python list if possible.
                probsVec = None
                try:
                  if (hasattr(res.probs, "numpy")):
                    probsVec = res.probs.numpy().tolist()
                  elif (hasattr(res.probs, "tolist")):
                    probsVec = res.probs.tolist()
                  else:
                    maybeTensor = getattr(res.probs, "detach", lambda: res.probs)()
                    try:
                      probsVec = maybeTensor.cpu().numpy().tolist()
                    except Exception:
                      try:
                        probsVec = list(maybeTensor)
                      except Exception:
                        probsVec = None
                except Exception:
                  probsVec = None

                # Compute predicted class name if mapping exists.
                predictedClassName = None
                if ((predictedClassIndex is not None) and (predictedClassIndex < len(classNameList))):
                  predictedClassName = classNameList[predictedClassIndex]

                # Compute confidence for the predicted class if available.
                predictedConfidence = None
                if ((probsVec is not None) and (predictedClassIndex is not None) and (
                  predictedClassIndex < len(probsVec))):
                  try:
                    predictedConfidence = float(probsVec[predictedClassIndex])
                  except Exception:
                    predictedConfidence = None

                # Append the record for this image.
                predictionsRecords.append({
                  "image"              : str(imagePath),
                  "trueClassIndex"     : (int(trueClassIndex) if (trueClassIndex is not None) else None),
                  "trueClassName"      : trueClassName,
                  "predictedClassIndex": (int(predictedClassIndex) if (predictedClassIndex is not None) else None),
                  "predictedClassName" : predictedClassName,
                  "predictedConfidence": predictedConfidence,
                  "probabilities"      : (json.dumps(probsVec) if (probsVec is not None) else None),
                })
              else:
                # No probability information available in prediction result.
                predictionsRecords.append({
                  "image"              : str(imagePath),
                  "trueClassIndex"     : (int(trueClassIndex) if (trueClassIndex is not None) else None),
                  "trueClassName"      : trueClassName,
                  "predictedClassIndex": None,
                  "predictedClassName" : None,
                  "predictedConfidence": None,
                  "probabilities"      : None,
                })
            except Exception as perr:
              # Record prediction error for traceability.
              predictionsRecords.append({
                "image": str(imagePath),
                "error": str(perr),
              })

          # Save predictions CSV if any records were collected.
          if (len(predictionsRecords) > 0):
            try:
              dfPreds = pd.DataFrame(predictionsRecords)
              dfPreds.to_csv(predictionsCsv, index=False)
              print(f"Predictions saved to: {predictionsCsv}", flush=True)
            except Exception as saveErr:
              print(f"Warning: Could not save predictions CSV: {saveErr}", flush=True)
        except Exception as predsError:
          print(f"Warning: Could not collect/save per-image predictions: {predsError}", flush=True)
      else:
        print(f"Skipping per-image predictions because --savePredictions was not enabled.", flush=True)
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
  resultsPath = Path(args.project) / "TuningResults.csv"
  resultsFrame.to_csv(resultsPath, index=False)
  print(f"\nResults saved to: {resultsPath}", flush=True)
  successfulResults = resultsFrame[resultsFrame["status"] == "success"]
  # If we have successful runs, select the best configuration and save it.
  if (len(successfulResults) > 0):
    bestIndex = successfulResults["top1_accuracy"].idxmax()
    bestResult = successfulResults.loc[bestIndex]
    # Print the best configuration summary.
    print("\n" + "=" * 80, flush=True)
    print("BEST CONFIGURATION FOUND", flush=True)
    print("=" * 80, flush=True)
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
    print("=" * 80 + "\n", flush=True)

    # Persist the best configuration to a CamelCase filename.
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
  parser = argparse.ArgumentParser(
    description="Train YOLO11 classification model on any image classification dataset"
  )
  parser.add_argument(
    "--dataset", type=str, default=None,
    help="Path to image classification dataset (auto-detects class structure). Supports nested folders, flat structure, and custom formats."
  )
  parser.add_argument(
    "--datasetConfig", type=str, default=None,
    help="Optional: Path to DatasetConfig.json for custom dataset configurations."
  )
  parser.add_argument(
    "--outputDir", type=str, default=None,
    help="Output directory for prepared dataset (auto-generated if not specified)."
  )
  parser.add_argument(
    "--model", type=str, default="yolo11n-cls.pt",
    help="YOLO classification model (e.g. yolo11n-cls.pt, yolo11s-cls.pt, yolo11m-cls.pt)."
  )
  parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
  parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
  parser.add_argument("--batch", type=int, default=16, help="Batch size.")
  parser.add_argument("--project", type=str, default="Experiments", help="Project folder name.")
  parser.add_argument("--name", type=str, default="Classification-Experiment", help="Experiment name.")
  parser.add_argument("--valSplit", type=float, default=0.2, help="Validation split ratio (default: 0.2).")
  parser.add_argument("--testSplit", type=float, default=0.1, help="Test split ratio (default: 0.1).")
  parser.add_argument(
    "--tune", action="store_true", help="Enable comprehensive model and hyperparameter tuning."
  )
  parser.add_argument(
    "--tuneEpochs", type=int, default=30,
    help="Number of epochs for each tuning experiment (default: 30)."
  )
  parser.add_argument(
    "--resume", action="store_true",
    help="Resume tuning from previous progress (loads Tuning_Progress.json and skips completed experiments).")
  parser.add_argument(
    "--clean", action="store_true",
    help="Remove existing project directory before starting (clean start). Warning: deletes all previous experiments!")
  parser.add_argument(
    "--hparamsFile", type=str,
    default=str((Path(__file__).parent / "hyperparameters.json").resolve()),
    help="Path to JSON/YAML file containing hyperparameter sets for tuning."
  )
  parser.add_argument(
    "--maxExperiments", type=int, default=None,
    help="Maximum number of experiments to run. If less than total possible experiments, random subset will be selected."
  )
  parser.add_argument(
    "--savePredictions", action="store_true",
    help="Save per-image predictions and probabilities to Predictions.csv for the entire dataset."
  )
  parser.add_argument(
    "--modelsFile", type=str, default=str((Path(__file__).parent / "ModelsToTest.json").resolve()),
    help="Optional: Path to JSON/YAML file containing list of models to test during tuning."
  )
  parser.add_argument(
    "--listModels", action="store_true",
    help="Print the parsed models from the models file and exit."
  )
  args = parser.parse_args()

  # If user only wants to list models, parse the models file and print them then exit.
  if (args.listModels):
    modelsList = LoadModelsList(args.modelsFile)
    if (modelsList is None):
      print(f"No usable models found in: {args.modelsFile}", flush=True)
      sys.exit(1)
    print("Parsed models:", flush=True)
    for idx, modelName in enumerate(modelsList, start=1):
      print(f"  {idx}. {modelName}", flush=True)
    # Exit after listing models so launcher or user scripts can consume this output.
    sys.exit(0)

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
      outputDir = Path(f"{sourceDir.name}-YOLO")
    else:
      outputDir = Path(args.outputDir)

    # Ensure YOLO project outputs also go into a step-specific subdirectory under the project.
    projectBase = Path(args.project) / "Step1"
    # Redirect args.project so code and helper functions saving under args.project use the step dir.
    args.project = str(projectBase)

    print(f"\nUsing generic dataset handler for: {sourceDir}", flush=True)
    try:
      handler = GenericImagesDatasetHandler(sourceDir, datasetConfig)
      handler.PrintSummary()
      datasetYaml = handler.Prepare(outputDir, valSplit=args.valSplit, testSplit=args.testSplit)
      manifestPath = outputDir / "dataset_manifest.json"
      print("Dataset prepared successfully using GenericImagesDatasetHandler!", flush=True)
      print(f"Manifest: {manifestPath}", flush=True)
    except ImportError:
      print("ERROR: `GenericImagesDatasetHandler` not found. Please ensure it exists.", flush=True)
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

  # Perform the comprehensive tuning.
  PerformComprehensiveTuning(Path(args.project) / "data", args)

  print("\nAll done!", flush=True)
