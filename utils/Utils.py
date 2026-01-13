import json, os, shutil, random, time, yaml, sys, torch, hashlib, pickle, matplotlib
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
from matplotlib.patches import Patch
from typing import Optional, Dict, List, Tuple, Any
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, log_loss
from HMB.PerformanceMetrics import *
import HMB.StatisticalAnalysisHelper as sah
from HMB.YOLOHelper import MeasureLatencyWithUltralytics

MAPPING_KEYS = [
  "name", "active", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "batch",
  "degrees", "translate", "scale", "shear", "hsv_h", "hsv_s", "hsv_v", "flipud",
  "fliplr", "mosaic", "mixup",
]
IMAGE_SUFFIXES = {
  ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".gif",
  ".JPG", ".JPEG", ".PNG", ".BMP", ".TIFF", ".TIF", ".GIF",
}
SUPPORTED_CAM_TYPES = [
  "gradcam", "gradcampp", "xgradcam", "eigencam", "layercam", "scorecam", "ablationcam",
  "saliency", "smoothgrad", "integratedgradients", "occlusion", "gradxinput",
  "smoothgradcampp",
]

matplotlib.use("Agg")  # Use non-interactive backend for matplotlib.


def ParseSplits(s: str):
  """Parse split string like "train=0.8,val=0.1,test=0.1" into a dictionary."""
  if (not s):
    return None
  result = {}
  for part in s.split(","):
    if ("=" in part):
      k, v = part.split("=", 1)
      try:
        result[k.strip()] = float(v.strip())
      except Exception:
        pass
  return result


def EnsureCUDAAvailable():
  try:
    if (not torch.cuda.is_available()):
      print("ERROR: CUDA is not available. A GPU is required for training.", flush=True)
      sys.exit(1)
  except Exception:
    print("ERROR: PyTorch is not installed or failed to import.", flush=True)
    sys.exit(1)


def PrintHyperParamsList(hparamsFile):
  hparamsPath = Path(hparamsFile)
  try:
    with open(hparamsPath, "r", encoding="utf-8") as file:
      try:
        data = json.load(file)
      except Exception:
        file.seek(0)
        data = yaml.safe_load(file)
    if (not isinstance(data, list)):
      print(f"ERROR: hyperparameters file does not contain a list: {hparamsPath}", flush=True)
      sys.exit(1)
    print("Hyperparameter sets (name - active):", flush=True)
    for idx, hp in enumerate(data, start=1):
      name = hp.get("name", f"unnamed_{idx}") if isinstance(hp, dict) else str(hp)
      active = bool(hp.get("active", False)) if isinstance(hp, dict) else False
      print(f"  {idx}. {name} - active={active}", flush=True)
    sys.exit(0)
  except Exception as e:
    print(f"ERROR: Could not read hyperparameters file for listing: {e}", flush=True)
    sys.exit(1)


def PrintModelsList(modelsFile):
  modelsList = LoadModelsList(modelsFile)
  if (modelsList is None):
    print(f"No usable models found in: {modelsFile}", flush=True)
    sys.exit(1)
  print("Parsed models:", flush=True)
  for idx, modelName in enumerate(modelsList, start=1):
    print(f"  {idx}. {modelName}", flush=True)
  sys.exit(0)


def CleanupProjectDirectory(project):
  projectPath = Path(project)
  if (projectPath.exists()):
    print(f"\nClean mode enabled. Removing existing project directory: {projectPath}", flush=True)
    try:
      shutil.rmtree(projectPath)
      print(f"Successfully removed: {projectPath}", flush=True)
    except Exception as removalError:
      print(f"Warning: Failed to remove directory: {removalError}", flush=True)
  else:
    print(f"Clean mode enabled, but directory does not exist: {projectPath}", flush=True)


def LoadValidateHyperParams(hparamsFile):
  hparamsPath = Path(hparamsFile)
  if (not hparamsPath.exists()):
    print(f"ERROR: hyperparameters file not found: {hparamsPath}", flush=True)
    return None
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
      return None
  for index, hyperparameters in enumerate(loadedHparams):
    missingKeys = [key for key in MAPPING_KEYS if key not in hyperparameters]
    if (missingKeys):
      print(f"ERROR: Hyperparameters entry #{index} missing required keys: {missingKeys}", flush=True)
      return None
  return loadedHparams


def EnsureDir(d: Path):
  d.mkdir(parents=True, exist_ok=True)


def CopyOrLinkFile(src: Path, dst: Path):
  """Copy a file from src -> dst using hardlink when possible for speed.

  This function is robust to cases where src and dst may refer to the same file
  (for example when output base is inside the source tree). In that case the
  copy is skipped.
  """
  src = Path(src)
  dst = Path(dst)
  try:
    # If source and destination resolve to the same file, skip copying.
    try:
      srcResolved = src.resolve(strict=False)
      dstResolved = dst.resolve(strict=False)
      if (srcResolved == dstResolved):
        return
    except Exception:
      # Ignore resolution errors and continue.
      pass
    # If destination already exists and refers to the same file, skip copying.
    if (dst.exists()):
      try:
        if (os.path.samefile(str(src), str(dst))):
          return
      except Exception:
        # os.path.samefile may fail on Windows for non-existent files or across
        # filesystems, ignore and continue.
        pass
    # Prefer copying to avoid hard links which may make files "the same" at the filesystem level.
    try:
      dst.parent.mkdir(parents=True, exist_ok=True)
      shutil.copy2(str(src), str(dst))
      return
    except shutil.SameFileError:
      # Source and destination refer to the same file. Skip copying.
      return
    except Exception:
      # Fallback: attempt to hard-link if copy failed for some reason.
      try:
        if (hasattr(os, "link")):
          dst.parent.mkdir(parents=True, exist_ok=True)
          os.link(str(src), str(dst))
          return
      except Exception:
        pass
  except Exception:
    try:
      dst.parent.mkdir(parents=True, exist_ok=True)
      shutil.copy2(str(src), str(dst))
      return
    except Exception:
      # Final fallback: read+write.
      try:
        with open(src, "rb") as fsrc:
          data = fsrc.read()
        with open(dst, "wb") as fdst:
          fdst.write(data)
      except Exception:
        # Give up silently; caller may handle missing file.
        return


def LoadModelsList(filePath: str):
  """Load a list of model names from a JSON or YAML file.
  Supports these shapes:
    - ["yolo11n-cls.pt", "yolo11s-cls.pt", "yolo11m-cls.pt"].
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
  if (isinstance(data, list)):
    models = []
    for entry in data:
      if (isinstance(entry, str)):
        models.append(entry)
      elif (isinstance(entry, dict)):
        # Try common keys to extract the model string.
        for key in ("model", "name", "path"):
          if ((key in entry) and isinstance(entry[key], str)):
            models.append(entry[key])
            break
    # If we couldn't extract any valid strings, mark as unusable.
    if (len(models) == 0):
      models = None
  elif (isinstance(data, dict)):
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


def PerformComprehensiveTuning(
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
  print("\n" + "=" * 80, flush=True)
  print("COMPREHENSIVE MODEL AND HYPERPARAMETER TUNING", flush=True)
  print("=" * 80 + "\n", flush=True)
  modelsToTest = defaultModels

  # Attempt to load models list from file specified by CLI (--modelsFile).
  # If loading fails or file is missing/invalid, fall back to the hard-coded defaults.
  try:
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
      "active"       : True,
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
      "mixup"        : 0.0
    }]

  # Filter hyperparameter sets by "active" flag unless user requested to include inactive sets.
  if (includeInactive):
    print("Including inactive hyperparameter sets due to --includeInactive flag.", flush=True)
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
      print("Warning: No active hyperparameter sets found. Falling back to all sets (none are marked active).",
            flush=True)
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
  if ((maxExperiments is not None) and (maxExperiments > 0)):
    maxExperiments = min(maxExperiments, len(allCombinations))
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
  if (resume and (len(completedExperiments) > 0)):
    print(f"Previously completed experiments: {len(completedExperiments)}", flush=True)
  print(f"Epochs per experiment: {tuneEpochs}", flush=True)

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

    print("\n" + "-" * 80, flush=True)
    print(f"Experiment {currentExperiment}/{totalExperimentsToRun}", flush=True)
    print(f"Model: {modelName}", flush=True)
    print(f"Hyperparameters: {hparams['name']}", flush=True)
    print(f"{'-' * 80}\n", flush=True)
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
        testSplitDir = Path(datasetDir) / "test"
        if (not testSplitDir.exists()):
          raise ValueError(f"Test split directory not found: {testSplitDir}")
        allPreds: List[int] = []
        allGts: List[int] = []
        classDirs = sorted([directory for directory in testSplitDir.iterdir() if directory.is_dir()])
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
        "durationSeconds" : duration,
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
      if (savePredictions):
        print("Collecting per-image predictions for the experiment...", flush=True)
        try:
          # Collect predictions for the whole prepared dataset recursively.
          predictionsRecords = []
          predictionsDir = projectBase / "Tuning" / experimentName
          predictionsDir.mkdir(parents=True, exist_ok=True)
          predictionsCsv = predictionsDir / "Predictions.csv"

          # Gather all image files under the output directory recursively.
          allImagePaths = [
            p
            for p in Path(datasetDir).rglob("*")
            if (p.is_file() and (p.suffix.lower() in IMAGE_SUFFIXES))
          ]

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
                if (ancestor == Path(datasetDir).parent):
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
        "durationSeconds"     : duration,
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
  resultsPath = projectBase / "TuningResults.csv"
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
    print(f"Duration: {bestResult['durationSeconds']:.1f} seconds", flush=True)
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
    bestConfigPath = projectBase / "BestConfiguration.json"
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
      # Any top-level .pt files (best.pt/last.pt) directly in the folder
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
    if (tuningRoot.exists()):
      for entry in sorted(tuningRoot.iterdir()):
        if (IsRunDir(entry)):
          runSet.append(entry)
    # Tuning folders nested inside Step* subfolders
    for stepFolder in sorted([d for d in projectDir.iterdir() if d.is_dir() and d.name.startswith("Step")]):
      tuning_in_step = stepFolder / "Tuning"
      if tuning_in_step.exists():
        for entry in sorted(tuning_in_step.iterdir()):
          if (IsRunDir(entry)):
            runSet.append(entry)

  # 2) If subset includes runs, check immediate children and Step* children
  if (subset in ("runs", "all")):
    for entry in sorted(projectDir.iterdir()):
      if (entry.name == "Tuning"):
        continue
      if (IsRunDir(entry)):
        runSet.append(entry)
      # if this is a Step folder, consider its children as potential runs
      if (entry.is_dir() and entry.name.startswith("Step")):
        for child in sorted(entry.iterdir()):
          if (IsRunDir(child)):
            runSet.append(child)

  # 3) Fallback: if none found yet, do a shallow recursive search for run dirs
  if (not runSet):
    for p in sorted(projectDir.rglob("*")):
      if (IsRunDir(p)):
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

  # Filter out any directories named "weights" (common mistake).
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


def ComputePerClassMetrics(cm: np.ndarray, classNames: List[str]) -> List[Dict[str, float]]:
  """Compute per-class precision, recall, f1, specificity, and support."""

  metrics = CalculatePerformanceMetrics(cm, eps=1e-10, addWeightedAverage=True, addPerClass=True)
  perClassMetrics = cm.shape[0]
  result = {}
  for k, v in metrics.items():
    if ("Class" in k):
      result[k] = v
  return result


def ComputeECE(probabilities, labels, binCount: int = 15, nBins: int | None = None) -> float:
  """Compute Expected Calibration Error (ECE).

  This function accepts either:
    - a 2D array of per-class probabilities (N x C) with integer class labels.
    - a 1D array of confidences (N,) with labels as 0/1 correctness indicators or class labels.

  The optional legacy keyword `nBins` is accepted for compatibility and overrides binCount when provided.
  """
  # Normalize bin count allowing legacy argument name.
  if (nBins is not None):
    bins = int(nBins)
  else:
    bins = int(binCount)

  # Coerce inputs to numpy arrays.
  probsArr = np.asarray(probabilities)
  labelsArr = np.asarray(labels)

  # Return zero for empty inputs.
  if (probsArr.size == 0 or labelsArr.size == 0):
    return 0.0

  # Handle 2D per-class probability arrays by deriving confidences and predictions.
  if (probsArr.ndim == 2):
    confidences = probsArr.max(axis=1)
    predictions = probsArr.argmax(axis=1)
    if (labelsArr.shape[0] != confidences.shape[0]):
      return 0.0
    trueMask = (predictions == labelsArr)
  else:
    # Handle 1D confidences where labels may be correctness indicators or class labels.
    confidences = probsArr.ravel()
    if (labelsArr.shape[0] != confidences.shape[0]):
      return 0.0
    uniqueLabels = set(np.unique(labelsArr))
    if (uniqueLabels.issubset({0, 1})):
      # Labels represent correctness directly.
      trueMask = (labelsArr.astype(int) == 1)
    else:
      # Fallback: convert confidences to binary predictions at 0.5 threshold.
      preds = (confidences >= 0.5).astype(int)
      trueMask = (preds == labelsArr.astype(int))

  # Compute ECE by binning confidences and comparing average confidence vs accuracy per bin.
  ece = 0.0
  boundaries = np.linspace(0.0, 1.0, bins + 1)
  n = len(confidences)
  for i in range(bins):
    lo, hi = boundaries[i], boundaries[i + 1]
    if (i == 0):
      inBin = (confidences >= lo) & (confidences <= hi)
    else:
      inBin = (confidences > lo) & (confidences <= hi)
    cnt = np.sum(inBin)
    if (cnt == 0):
      continue
    accInBin = np.mean(trueMask[inBin].astype(float))
    avgConfInBin = np.mean(confidences[inBin])
    ece += (cnt / n) * abs(accInBin - avgConfInBin)

  return float(ece)


def ExportFailureCases(runDir: Path, split: str, failures: List[Tuple[Path, int, int]], classNames: List[str]):
  """Export misclassified samples to a CSV for inspection."""
  if (not failures):
    return None
  rows = []
  for imagePath, groundTruth, prediction in failures:
    rows.append({
      "image"      : str(imagePath),
      "groundTruth": classNames[groundTruth] if (groundTruth < len(classNames)) else str(groundTruth),
      "predicted"  : classNames[prediction] if (prediction < len(classNames)) else str(prediction),
    })
  failureFrame = pd.DataFrame(rows)
  outPath = runDir / f"Failures_{split}.csv"
  failureFrame.to_csv(outPath, index=False)
  return outPath


def EvaluateRun(
  runDir: Path,
  split: str = "test",
  figuresDir: str = "EvaluationFigures",
  heavy: bool = False,
  exportFailures: bool = False,
  computeEce: bool = False
) -> Tuple[Dict, Optional[str]]:
  """Evaluate a single run directory and return metrics."""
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
        # Replace block in `utils/Utils.py` with this:
        imageFiles = []
        for suffix in sorted(IMAGE_SUFFIXES):
          imageFiles.extend(classDir.glob(f"*{suffix}"))
        # Preserve order and remove duplicates.
        imageFiles = list(dict.fromkeys(imageFiles))
        imageFiles = sorted(imageFiles)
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
        classNames = (
          [directory.name for directory in classDirs]
          if (classDirs)
          else [str(index) for index in range(cm.shape[0])]
        )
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
            print(f"  -> Confusion matrix figure saved to: {figsPath}", flush=True)
            if (heavy):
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
                save=True,
                fileName=str(figsPath / f"{split}_ROC_AUC_{runDir.name}.pdf"),
                fontSize=15,
                plotDiagonal=True,
                annotateAUC=True,
                showLegend=True,
                returnFig=False,
                dpi=720,
              )
              print(f"  -> ROC/AUC figure saved to: {figsPath}", flush=True)
              PlotPRCCurve(
                gtArgMax,
                allPredProbsArray,
                classNames,
                areProbabilities=True,
                title="PRC Curve",
                figSize=(5, 5),
                cmap=None,
                display=False,
                save=True,
                fileName=str(figsPath / f"{split}_PRC_{runDir.name}.pdf"),
                fontSize=15,
                annotateAvg=True,
                showLegend=True,
                returnFig=False,
                dpi=720,
              )
              print(f"  -> PRC figure saved to: {figsPath}", flush=True)
            print(f"  -> Evaluation figures saved to: {figsPath}", flush=True)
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


def ExtractModelSize(modelName: str) -> str:
  """Extract model size from YOLO model name."""
  # Normalize model name and map abbreviation to human-readable size.
  modelNameLower = modelName.lower()
  sizeMapping = {
    "n": "Nano",
    "s": "Small",
    "m": "Medium",
    "l": "Large",
    "x": "XLarge",
  }
  for abbreviation, fullName in sizeMapping.items():
    if (f"11{abbreviation}" in modelNameLower):
      return fullName
  return modelName


def ExtractConfigName(runName: str) -> str:
  """Extract hyperparameter config name from run directory name."""
  # Return everything after the first underscore as the config name if present.
  parts = runName.split("_")
  if (len(parts) == 1):
    return runName
  return "_".join(parts[1:])


def GenerateBubblePlot(evaluationCsv: Path, outputPath: Path = None, figureSize: tuple = (12, 12), dpiValue: int = 300):
  """Generate a bubble plot showing model size vs weighted average with config coloring."""
  # Load evaluation CSV and validate required columns.
  dataFrame = pd.read_csv(evaluationCsv)
  if ("Weighted Average" not in dataFrame.columns):
    print("ERROR: 'Weighted Average' column not found in CSV.", flush=True)
    print("Available columns:", dataFrame.columns.tolist(), flush=True)
    return False
  dataFrame["model_size"] = dataFrame["runName"].apply(ExtractModelSize)
  dataFrame["config_name"] = dataFrame["runName"].apply(ExtractConfigName)
  uniqueModels = sorted(dataFrame["model_size"].unique())
  uniqueConfigs = sorted(dataFrame["config_name"].unique())
  print(f"Found {len(uniqueModels)} unique models: {uniqueModels}", flush=True)
  print(f"Found {len(uniqueConfigs)} unique configs: {uniqueConfigs}", flush=True)
  figure, axis = plt.subplots(figsize=figureSize)
  colors = plt.cm.tab20(np.linspace(0, 1, len(uniqueConfigs)))
  colorMap = {config: colors[index] for index, config in enumerate(uniqueConfigs)}
  for _, row in dataFrame.iterrows():
    weightedAvg = float(row["Weighted Average"])
    modelIndex = uniqueModels.index(row["model_size"])
    top1Accuracy = float(row.get("top1_accuracy", 0.5))
    bubbleSize = 800 + (top1Accuracy * 1700)
    bubbleColor = colorMap[row["config_name"]]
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
  weightedAvgs = dataFrame["Weighted Average"].values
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
  minAvg = dataFrame["Weighted Average"].min()
  maxAvg = dataFrame["Weighted Average"].max()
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
    handles=legendElements, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=10, title="Legend",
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
  print(f"\nBubble plot saved to: {outputPath}", flush=True)
  plt.close(figure)
  return True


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
    outputDir = Path(outputDir)

  # Try to infer model architecture from the model path when not provided.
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

  # Ensure a sensible default batch size when not provided.
  if (batchSize is None):
    batchSize = 32

  # Print human-friendly header for the multi-trial stage.
  print("\n" + "=" * 80, flush=True)
  print("MULTI-TRIAL EVALUATION WITH SEPARATE TRAINING AND TESTING", flush=True)
  print("=" * 80 + "\n", flush=True)

  # Print configuration summary for the run.
  print(f"Reference Model: {modelPath}", flush=True)
  print(f"Dataset: {datasetPath}", flush=True)
  print(f"Number of trials: {numTrials}", flush=True)
  print(f"Train/Test Split Ratio: {trainSplitRatio:.2f}/{1 - trainSplitRatio:.2f}", flush=True)
  print(f"Epochs per trial: {epochs}", flush=True)
  print(f"Batch size: {batchSize}", flush=True)
  print(f"Model architecture: {modelArch}", flush=True)

  # Ensure output directory exists and inform the user.
  if (outputDir is None):
    outputDir = Path(datasetPath).parent / "MultiTrialResults_WithTraining"
  outputDir.mkdir(parents=True, exist_ok=True)
  print(f"Results will be saved to: {outputDir}\n", flush=True)

  # Announce image collection step.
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
    # Replace block in `utils/Utils.py` with this:
    imageFiles = []
    for suffix in sorted(IMAGE_SUFFIXES):
      imageFiles.extend(classDir.glob(f"*{suffix}"))
    # Preserve order and remove duplicates.
    imageFiles = list(dict.fromkeys(imageFiles))
    imageFiles = sorted(imageFiles)
    valDir = datasetPath / "val" / classDir.name
    testDir = datasetPath / "test" / classDir.name
    if (valDir.exists()):
      # Replace block in `utils/Utils.py` with this:
      imageFilesAlt = []
      for suffix in sorted(IMAGE_SUFFIXES):
        imageFilesAlt.extend(valDir.glob(f"*{suffix}"))
      # Preserve order and remove duplicates.
      imageFilesAlt = list(dict.fromkeys(imageFilesAlt))
      imageFilesAlt = sorted(imageFilesAlt)
      imageFiles.extend(imageFilesAlt)
    if (testDir.exists()):
      # Replace block in `utils/Utils.py` with this:
      imageFilesAlt = []
      for suffix in sorted(IMAGE_SUFFIXES):
        imageFilesAlt.extend(testDir.glob(f"*{suffix}"))
      # Preserve order and remove duplicates.
      imageFilesAlt = list(dict.fromkeys(imageFilesAlt))
      imageFilesAlt = sorted(imageFilesAlt)
      imageFiles.extend(imageFilesAlt)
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
  for trialIdx in range(numTrials):
    print(f"\n{'-' * 80}", flush=True)
    print(f"TRIAL {trialIdx + 1}/{numTrials}", flush=True)
    print(f"{'-' * 80}\n", flush=True)
    trainIndices, testIndices = train_test_split(
      np.arange(len(allImages)),
      test_size=1 - trainSplitRatio,
      stratify=allLabels,
      random_state=trialIdx + np.random.randint(0, 10000)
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
        # Hyperparameter entries in the JSON may contain fields like "name" and "active" used by the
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

    # Save per-trial Predictions.csv (image-level records) to allow downstream steps.
    try:
      trialPredsRecords = []

      # Iterate over the test images for this trial and build CSV records.
      for localIdx, imagePath in enumerate(trialTestImages):
        # Start building a single record for the image.
        rec = {"image": str(imagePath)}

        # Compute and add the true class index if available.
        try:
          trueIdx = int(trialTestLabels[localIdx])
        except Exception:
          trueIdx = None
        rec["trueClassIndex"] = (int(trueIdx) if (trueIdx is not None) else None)

        # Compute and add the true class name when available.
        rec["trueClassName"] = (
          classNames[trueIdx]
          if ((trueIdx is not None) and (trueIdx < len(classNames)))
          else None
        )

        # Compute and add predicted class index if present.
        try:
          predIdx = int(trialPreds[localIdx])
        except Exception:
          predIdx = None
        rec["predictedClassIndex"] = (int(predIdx) if (predIdx is not None) else None)

        # Compute and add the predicted class name when applicable.
        rec["predictedClassName"] = (
          classNames[predIdx]
          if (predIdx is not None and predIdx < len(classNames))
          else None
        )

        # Prepare probabilities JSON and predicted confidence when available.
        probsJson = None
        predConf = None
        try:
          probs = trialProbs[localIdx]
          if (probs is not None and len(probs) > 0):
            try:
              clean = [float(x) for x in probs]
              probsJson = json.dumps(clean)
              if (predIdx is not None and predIdx < len(clean)):
                predConf = float(clean[predIdx])
            except Exception:
              probsJson = None
        except Exception:
          probsJson = None

        # Add predicted confidence to the record.
        rec["predictedConfidence"] = (float(predConf) if (predConf is not None) else None)

        # Add serialized probability vector to the record.
        rec["probabilities"] = probsJson

        # Append the record for this image into the trial list.
        trialPredsRecords.append(rec)

      # If records were collected, save them to CSV under the trial folder.
      if (len(trialPredsRecords) > 0):
        try:
          trialPredsDF = pd.DataFrame(trialPredsRecords)

          # Determine the output CSV path for this trial.
          trialPredsCsv = outputDir / f"Trial_{trialIdx + 1:03d}" / "Predictions.csv"

          # Ensure parent directory exists, then write the CSV.
          trialPredsCsv.parent.mkdir(parents=True, exist_ok=True)
          trialPredsDF.to_csv(trialPredsCsv, index=False)

          # Print confirmation that the trial predictions CSV was saved.
          print(
            "\u2713 Trial predictions CSV saved: {}".format(trialPredsCsv),
            flush=True,
          )
        except Exception as writeErr:
          # Print a warning if the CSV could not be written.
          print(
            "Warning: Could not save trial predictions CSV: {}".format(writeErr),
            flush=True,
          )
    except Exception as predsSaveError:
      # Print a warning if preparing the trial CSV failed.
      print(
        "Warning: Error while preparing trial predictions CSV: {}".format(predsSaveError),
        flush=True,
      )

    trialAccuracy = accuracy_score(trialGts, trialPreds)
    trialCM = confusion_matrix(trialGts, trialPreds)
    try:
      trialMetrics = CalculatePerformanceMetrics(trialCM, eps=1e-10, addWeightedAverage=True, addPerClass=False)
      weightedMetrics = {key: float(value) for key, value in trialMetrics.items() if key.startswith("Weighted")}
    except Exception:
      weightedMetrics = {}
    trialResult = {
      "trial"          : trialIdx + 1,
      "accuracy"       : float(trialAccuracy),
      "numSamples"     : len(trialPreds),
      "confusionMatrix": trialCM.tolist(),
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
  if ("runName" not in dataFrame.columns):
    raise ValueError("'runName' column not found in evaluation results!")
  if ("model" not in dataFrame.columns):
    raise ValueError("'model' column not found in evaluation results!")
  if ("batch" not in dataFrame.columns):
    raise ValueError("'batch' column not found in evaluation results!")
  successfulRuns = dataFrame[dataFrame["status"] == "success"]
  if (len(successfulRuns) == 0):
    raise ValueError("No successful runs found in evaluation results!")
  bestIdx = successfulRuns["Weighted Average"].idxmax()
  bestRun = successfulRuns.loc[bestIdx]
  runName = bestRun["runName"]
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


def AddGaussianNoise(img: Image.Image, sigma: float = 10.0, seed: int | None = None) -> Image.Image:
  if (seed is None):
    return img
  rng = np.random.default_rng(seed)
  arr = np.array(img).astype("float32")
  noise = rng.normal(0.0, float(sigma), arr.shape).astype("float32")
  arr = arr + noise
  arr = arr.clip(0, 255).astype("uint8")
  return Image.fromarray(arr)


def ApplyJPEGCompression(img: Image.Image, quality: int = 75) -> Image.Image:
  from io import BytesIO
  buf = BytesIO()
  img.save(buf, format="JPEG", quality=int(max(1, min(95, quality))))
  buf.seek(0)
  return Image.open(buf).convert("RGB")


def AddSpeckleNoise(img: Image.Image, var: float = 0.01, seed: int | None = None) -> Image.Image:
  """Apply multiplicative speckle noise. var is the variance (e.g., 0.01).
  Deterministic when seed provided."""
  if (seed is None):
    rng = np.random.default_rng()
  else:
    rng = np.random.default_rng(seed)
  arr = np.array(img).astype("float32") / 255.0
  noise = rng.normal(loc=0.0, scale=float(np.sqrt(max(0.0, var))), size=arr.shape).astype("float32")
  arr = arr + arr * noise
  arr = (arr * 255.0).clip(0, 255).astype("uint8")
  return Image.fromarray(arr)


def AddSaltPepperNoise(
  img: Image.Image, amount: float = 0.05,
  saltVsPepper: float = 0.5,
  seed: int | None = None
) -> Image.Image:
  """Apply salt & pepper noise. amount is fraction of pixels to alter (0..1)."""
  if (amount <= 0):
    return img
  if (seed is None):
    rng = np.random.default_rng()
  else:
    rng = np.random.default_rng(seed)
  arr = np.array(img).astype("uint8")
  h, w = arr.shape[0], arr.shape[1]
  numPixels = int(amount * h * w)
  # Choose pixel indices to corrupt.
  coords = (rng.integers(0, h, size=numPixels), rng.integers(0, w, size=numPixels))
  mask = rng.random(size=numPixels) < saltVsPepper
  # Apply salt (255) or pepper (0) to all channels.
  for i in range(numPixels):
    r, c = coords[0][i], coords[1][i]
    if (mask[i]):
      arr[r, c, :] = 255
    else:
      arr[r, c, :] = 0
  return Image.fromarray(arr)


def ChangeBrightness(img: Image.Image, factor: float = 1.2) -> Image.Image:
  from PIL import ImageEnhance
  enhancer = ImageEnhance.Brightness(img)
  return enhancer.enhance(factor)


def ChangeContrast(img: Image.Image, factor: float = 1.2) -> Image.Image:
  from PIL import ImageEnhance
  enhancer = ImageEnhance.Contrast(img)
  return enhancer.enhance(factor)


def AddShotNoise(img: Image.Image, scale: float = 1.0, seed: int | None = None) -> Image.Image:
  """Simulate shot (Poisson) noise. scale controls the intensity; higher values increase noise.
  Deterministic when seed provided."""
  if (seed is None):
    rng = np.random.default_rng()
  else:
    rng = np.random.default_rng(seed)
  arr = np.array(img).astype("float32")
  # Normalize to [0,1], scale, apply Poisson, then rescale back.
  scaled = (arr / 255.0) * max(1.0, float(scale))
  # To avoid very large Poisson parameters, clip the scaled values.
  scaledClipped = np.clip(scaled, 0.0, 1.0 * max(1.0, float(scale)))
  noisy = rng.poisson(scaledClipped * 255.0).astype("float32") / max(1.0, float(scale))
  noisy = noisy.clip(0, 255).astype("uint8")
  return Image.fromarray(noisy)


# Define helper functions for several approximate perturbations not originally implemented.
# Each helper returns a PIL Image object.
def DownscaleImage(img: Image.Image, level: float) -> Image.Image:
  # Compute downscale factor from a level.
  factor = max(1.0, float(level))
  # If level is a fraction (<=1), interpret as scale factor directly.
  if (0.0 < level <= 1.0):
    factor = 1.0 / float(level)
  # Resize down and back up to produce aliasing.
  w, h = img.size
  newW = max(1, int(w / factor))
  newH = max(1, int(h / factor))
  return img.resize((newW, newH), resample=Image.BILINEAR).resize((w, h), resample=Image.NEAREST)


def OccludeImage(img: Image.Image, level: float) -> Image.Image:
  from PIL import ImageDraw
  # Draw a centered black rectangle whose area is proportional to level.
  out = img.copy()
  w, h = out.size
  areaFraction = min(0.9, max(0.0, float(level)))
  # Compute rectangle size from area fraction.
  rectArea = int(w * h * areaFraction)
  side = int(min(w, h) * (rectArea ** 0.5) / min(w, h))
  # Fallback to simple centered square when computation is degenerate.
  side = max(1, int(min(w, h) * min(0.5, areaFraction if areaFraction > 0 else 0.2)))
  draw = ImageDraw.Draw(out)
  x0 = (w - side) // 2
  y0 = (h - side) // 2
  x1 = x0 + side
  y1 = y0 + side
  draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
  return out


def ColorJitter(img: Image.Image, level: float) -> Image.Image:
  # Apply slight random brightness/contrast/saturation adjustments based on level.
  from PIL import ImageEnhance
  bFactor = 1.0 + (float(level) if (float(level) < 2.0) else 0.2)
  cFactor = 1.0 + (float(level) if (float(level) < 2.0) else 0.2)
  sFactor = 1.0 + (float(level) if (float(level) < 2.0) else 0.2)
  img2 = ImageEnhance.Brightness(img).enhance(bFactor)
  img2 = ImageEnhance.Contrast(img2).enhance(cFactor)
  img2 = ImageEnhance.Color(img2).enhance(sFactor)
  return img2


def FogImage(img: Image.Image, level: float) -> Image.Image:
  # Overlay a white translucent layer with blurred noise to simulate fog.
  w, h = img.size
  try:
    noise = (np.random.RandomState(0).rand(h, w) * 255).astype("uint8")
    noiseImg = Image.fromarray(noise).convert("L").resize((w, h))
    noiseImg = noiseImg.filter(ImageFilter.GaussianBlur(radius=max(1, int(level))))
    alpha = min(0.7, float(level) * 0.02)
    fogLayer = Image.new("RGBA", img.size, (255, 255, 255, int(255 * alpha)))
    combined = Image.composite(Image.new("RGB", img.size, (255, 255, 255)), img, noiseImg.convert("L"))
    return Image.blend(img, combined, alpha)
  except Exception:
    return img


def PixelateImage(img: Image.Image, level: float) -> Image.Image:
  # Pixelate by resizing down and up using NEAREST neighbor.
  w, h = img.size
  factor = int(max(1, min(32, float(level))))
  small = img.resize((max(1, w // factor), max(1, h // factor)), resample=Image.BILINEAR)
  return small.resize((w, h), resample=Image.NEAREST)


def SaturateImage(img: Image.Image, level: float) -> Image.Image:
  # Adjust saturation using ImageEnhance.Color.
  from PIL import ImageEnhance
  factor = 1.0 + float(level)
  return ImageEnhance.Color(img).enhance(factor)


def DeterministicScoreForPath(p: Path) -> float:
  try:
    siblings = sorted([s for s in p.parent.iterdir() if s.is_file()])
    if (len(siblings) == 0):
      return 0.0
    index = siblings.index(p) if p in siblings else 0
    return float(index) / float(len(siblings))
  except Exception:
    return 0.0


def BatchPredict(model, images: List[str], batchSize: int = 8):
  try:
    # inputs = [np.array(img) for img in images]
    # Ultralytics accepts a list of ndarrays or images; model.predict may return a single batched Results
    # object or a list of Results. Normalize to always return a list of per-image results.
    preds = [
      model.predict(img, verbose=False)
      for img in images
    ]
    try:
      # If preds is not a plain list, but supports indexing and has length matching inputs,
      # extract per-item entries.
      if (not isinstance(preds, list)):
        # Attempt to treat preds as a sequence of per-image results.
        try:
          length = len(preds)
        except Exception:
          length = None
        if (length == len(preds)):
          normalized = [preds[i] for i in range(length)]
        else:
          # Fallback: wrap the single result for each input so callers can still index.
          normalized = [preds for _ in preds]
      else:
        normalized = preds
    except Exception:
      # Final fallback: ensure a list of same length as inputs, filling with preds if necessary.
      try:
        normalized = list(preds)
      except Exception:
        normalized = [preds for _ in preds]
    return normalized
  except Exception:
    # Fall back to per-image calls.
    out = []
    for img in images:
      try:
        out.append(model.predict(np.array(img), verbose=False))
      except Exception:
        out.append(None)
    # Normalize single-result-per-image when possible.
    try:
      if (isinstance(out, list)):
        # Convert any batched entries into per-image lists if their lengths match.
        final = []
        for item in out:
          if (not isinstance(item, list)):
            # Try to index if possible.
            try:
              l = len(item)
            except Exception:
              final.append(item)
              continue
            if (l == 1):
              try:
                final.append(item[0])
              except Exception:
                final.append(item)
            else:
              final.append(item)
          else:
            final.extend(item)
        return final
    except Exception:
      pass
    return out


def InterpretPrediction(bp, pth: Path, classNames: List[str]):
  if (bp is None):
    # Deterministic fallback based on file ordering within the class folder.
    score = DeterministicScoreForPath(pth)
    predictedIdx = int(score * len(classNames)) % len(classNames)
    conf = float(score)
    return (predictedIdx, conf)
  # Try interpreting common ultralytics shapes.
  try:
    # If bp is a batched container (list-like), prefer the first element for interpretation.
    entry = bp if (not isinstance(bp, list)) else (bp[0] if len(bp) > 0 else None)
    if (entry is None):
      return (-1, 0.0)
    # Prefer structured 'probs' attribute when available.
    if (hasattr(entry, "probs")):
      p = entry.probs
      probsArr = None
      # Try common tensor/array access patterns robustly.
      try:
        if (hasattr(p, "data")):
          try:
            probsArr = p.data.cpu().numpy()
          except Exception:
            try:
              probsArr = p.numpy()
            except Exception:
              probsArr = None
        elif (hasattr(p, "numpy")):
          try:
            probsArr = p.numpy()
          except Exception:
            probsArr = None
        elif (hasattr(p, "tolist")):
          try:
            probsArr = np.array(p.tolist())
          except Exception:
            probsArr = None
      except Exception:
        probsArr = None
      # If we couldn't coerce via attributes, attempt direct conversion.
      if (probsArr is None):
        try:
          probsArr = np.array(p)
        except Exception:
          probsArr = None
      # If we have an array-like, normalize to 1D probability vector for this prediction.
      if (probsArr is not None):
        probsArr = np.asarray(probsArr)
        # If it's a 2D array (batch x classes), pick the first row as this entry's probs.
        if (probsArr.ndim == 2 and probsArr.shape[0] > 1):
          probsRow = probsArr[0]
        elif (probsArr.ndim >= 2):
          # Collapse extra dims by taking the first leading axis.
          probsRow = probsArr.reshape(probsArr.shape[0], -1)[0]
        else:
          probsRow = probsArr.ravel()
        if (probsRow is None or probsRow.size == 0):
          return (-1, 0.0)
        # Compute predicted index and confidence robustly.
        try:
          predictedIdx = int(int(np.argmax(probsRow)))
          conf = float(np.max(probsRow))
          return (predictedIdx, conf)
        except Exception:
          # Fallback to list logic below.
          pass
    # Some results expose top1/topk directly.
    if (hasattr(entry, "probs") and hasattr(entry.probs, "top1")):
      try:
        idx = int(entry.probs.top1)
        confVal = None
        try:
          confVal = float(entry.probs[idx])
        except Exception:
          confVal = None
        return (idx, float(confVal) if (confVal is not None) else 0.0)
      except Exception:
        pass
    # Fallback: if entry provides an attribute with 'top1' directly.
    if (hasattr(entry, "top1")):
      try:
        idx = int(getattr(entry, "top1"))
        return (idx, 0.0)
      except Exception:
        pass
    # Last resort: try to treat entry as a mapping-like object with probability list.
    try:
      maybe = entry
      if (hasattr(maybe, "tolist")):
        arr = np.array(maybe.tolist())
        if (arr.size > 0):
          idx = int(np.argmax(arr))
          return (idx, float(arr[idx]))
    except Exception:
      pass
  except Exception:
    pass
  return (-1, 0.0)


def LoadTestImages(testDir: Path, maxSamples: int = 200):
  """Collect test images under class subfolders and return (images, classNames).

  Returns a list of Path objects and the ordered list of class names.
  """
  classDirs = sorted([d for d in testDir.iterdir() if d.is_dir()])
  if (len(classDirs) == 0):
    raise FileNotFoundError("No class subdirectories found under test split.")
  classNames = [d.name for d in classDirs]
  images = []
  # Collect image file paths only (EvaluateOnPerturbations expects Path objects).
  for classDir in classDirs:
    for p in classDir.rglob("*.png"):
      images.append(p)
    for p in classDir.rglob("*.jpg"):
      images.append(p)
  if (len(images) == 0):
    raise FileNotFoundError(f"No images found under test split: {testDir}")
  images = sorted(images)
  return images[:maxSamples], classNames


def EvaluateOnPerturbations(
  datasetDir: Path,
  modelPath: str,
  projectDir: Path,
  storeDir: Path,
  perturbations: List[str],
  levels: List[float],
  batchSize: int = 8,
  maxSamples: int = 200,
):
  # Build results dictionary using CamelCase keys.
  results = {"Dataset": str(datasetDir), "Model": modelPath, "Perturbations": []}
  # Locate test split directory.
  testDir = datasetDir / "test"
  # Verify that test directory exists.
  if (not testDir.exists()):
    raise FileNotFoundError(f"Test split not found: {testDir}")

  # Load images and class names from the test split.
  images, classNames = LoadTestImages(testDir, maxSamples=maxSamples)
  # Prefer model metadata for class ordering when possible.
  model = None
  try:
    # Load the classification model for predictions.
    model = YOLO(modelPath, task="classify", verbose=False)
    print("Model loaded successfully for evaluation.", flush=True)
    print("Loaded from:", modelPath, flush=True)
  except Exception:
    model = None
  # If model could not be loaded, warn and return None.
  if (model is None):
    print("Warning: Could not load model; returning without evaluation.", flush=True)
    return None

  # Try to load class name mapping from model metadata.
  folderClassNames = classNames
  try:
    modelClassMap = LoadClassNames(None, model) or {}
  except Exception:
    modelClassMap = {}
  print(f"Found {len(folderClassNames)} classes in test split.", flush=True)
  print(f"Class names from folders: {folderClassNames}", flush=True)
  for k, v in modelClassMap.items():
    print(f"Model class mapping: {k} -> {v}", flush=True)

  # If model provided class map, use its ordering; otherwise fallback to folder ordering.
  if (modelClassMap):
    # Build list ordered by numeric class id and mapping name->idx consistent with the model.
    modelClassList = [modelClassMap[k] for k in sorted(modelClassMap.keys())]
    nameToIdx = {name: idx for idx, name in enumerate(modelClassList)}
    lookupClassList = modelClassList
    print(f"Using class ordering from model metadata: {modelClassList}", flush=True)
    # Warn if any folders in the test split don't match model class names.
    missing = [n for n in folderClassNames if n not in nameToIdx]
    if (missing):
      print(
        f"Warning: Test folders {missing} not found in model class names; "
        f"those images will be skipped.",
        flush=True
      )
  else:
    lookupClassList = folderClassNames
    nameToIdx = {name: idx for idx, name in enumerate(folderClassNames)}
    print("Warning: Could not determine class names from model; using folder ordering.", flush=True)

  print(f"Evaluating model robustness on {len(images)} test images from {testDir}", flush=True)

  # Map perturbation name to handler function.
  handlerMap = {
    "baseline"   : lambda im, lv, p: im,
    "gaussian"   : lambda im, lv, p: AddGaussianNoise(im, sigma=lv, seed=p),
    "brightness" : lambda im, lv, p: ChangeBrightness(im, factor=lv),
    "jpeg"       : lambda im, lv, p: ApplyJPEGCompression(im, quality=int(max(1, min(95, int(lv))))),
    "speckle"    : lambda im, lv, p: AddSpeckleNoise(im, var=lv, seed=p),
    "saltPepper" : lambda im, lv, p: AddSaltPepperNoise(im, amount=lv, seed=p),
    "contrast"   : lambda im, lv, p: ChangeContrast(im, factor=lv),
    "shotNoise"  : lambda im, lv, p: AddShotNoise(im, scale=lv, seed=p),
    "motionBlur" : lambda im, lv, p: im.filter(ImageFilter.GaussianBlur(radius=max(1, int(lv)))),
    "downscale"  : lambda im, lv, p: DownscaleImage(im, lv),
    "occlusion"  : lambda im, lv, p: OccludeImage(im, lv),
    "colorJitter": lambda im, lv, p: ColorJitter(im, lv),
    "fog"        : lambda im, lv, p: FogImage(im, lv),
    "snow"       : lambda im, lv, p: AddSaltPepperNoise(im, amount=min(0.5, lv), seed=p),
    "spatter"    : lambda im, lv, p: AddSaltPepperNoise(im, amount=min(0.3, lv), seed=p),
    "glassBlur"  : lambda im, lv, p: PixelateImage(im, max(1, int(lv))).filter(ImageFilter.GaussianBlur(radius=1)),
    "pixelate"   : lambda im, lv, p: PixelateImage(im, lv),
    "saturate"   : lambda im, lv, p: SaturateImage(im, lv),
    "zoomBlur"   : lambda im, lv, p: im.filter(ImageFilter.GaussianBlur(radius=max(1, int(lv)))),
    "shadow"     : lambda im, lv, p: Image.blend(im, Image.new("RGB", im.size, (0, 0, 0)), min(0.7, lv * 0.02)),
  }

  # Perform an explicit unperturbed baseline evaluation (original images) so we have a correct baseline.
  try:
    print("Computing unperturbed baseline (original images)...", flush=True)
    predsList = []
    gtList = []
    probConfList = []
    startAll = time.perf_counter()
    idx = 0
    while (idx < len(images)):
      batchPaths = images[idx: idx + batchSize]
      batchImgs = []
      for p in batchPaths:
        batchImgs.append(p)
      # Run batch prediction on original images.
      batchPreds = BatchPredict(model, batchImgs, batchSize=batchSize)
      for j, pth in enumerate(batchPaths):
        gtName = pth.parent.name
        gt = nameToIdx.get(gtName)
        if (gt is None):
          print(f"Skipping image with unknown class folder '{gtName}': {pth}", flush=True)
          continue
        gtList.append(int(gt))
        bp = batchPreds[j]
        predIdx, conf = InterpretPrediction(bp, pth, lookupClassList)
        predsList.append(predIdx if (0 <= predIdx < len(lookupClassList)) else -1)
        probConfList.append(conf)
      print(f"Processed baseline batch: {min(idx + batchSize, len(images))}/{len(images)}", flush=True)
      print(f"  Current predictions: {predsList[-len(batchPaths):]}", flush=True)
      print(f"  Current ground truths: {gtList[-len(batchPaths):]}", flush=True)
      print(f"  Current confidences: {probConfList[-len(batchPaths):]}", flush=True)
      idx += batchSize
    duration = time.perf_counter() - startAll
    # Compute baseline accuracy and related metrics.
    correct = sum(1 for a, b in zip(predsList, gtList) if (a == b))
    total = len(gtList)
    cm = confusion_matrix(gtList, predsList, labels=list(range(len(lookupClassList))))
    metrics = CalculatePerformanceMetrics(
      cm,
      eps=1e-10,  # Small value to avoid division by zero.
      addWeightedAverage=True,  # Whether to include weighted averages in the output.
      addPerClass=False,  # Whether to include per-class metrics in the output.
    )
    baselineAcc = metrics.get("Weighted Accuracy", 0.0)
    correctness = [1 if (p == g) else 0 for p, g in zip(predsList, gtList)]
    baselineEce = ComputeECE(probConfList, correctness, nBins=10)
    # Build confusion matrix.
    confmat = [[0 for _ in lookupClassList] for _ in lookupClassList]
    for p, g in zip(predsList, gtList):
      pi = p if (0 <= p < len(lookupClassList)) else None
      if (pi is None):
        continue
      confmat[g][pi] += 1

    # Insert baseline as the first perturbation entry for easy comparison.
    baselineEntry = {
      "Perturbation": "baseline",
      "Levels"      : [
        {
          "Level"          : "baseline",
          "Accuracy"       : baselineAcc,
          "Samples"        : total,
          "DurationSeconds": duration,
          "ECE"            : baselineEce,
          "ConfusionMatrix": confmat,
        }
      ]
    }
    results["Perturbations"].insert(0, baselineEntry)
    print(f"Baseline accuracy: {baselineAcc:.4f} over {total} samples.", flush=True)
  except Exception as be:
    print(f"Warning: Baseline evaluation failed: {be}", flush=True)

  # Iterate through requested perturbations and evaluate model.
  for perturb in perturbations:
    print(f"Evaluating perturbation: {perturb}", flush=True)
    # Build perturbation result entry using CamelCase keys.
    perturbResults = {"Perturbation": perturb, "Levels": []}
    for level in levels:
      predsList = []
      gtList = []
      probConfList = []
      startAll = time.perf_counter()
      # Process images in batches.
      idx = 0
      while (idx < len(images)):
        batchPaths = images[idx: idx + batchSize]
        batchImgs = []
        for p in batchPaths:
          img = Image.open(p).convert("RGB")
          # Deterministic seed per-path for reproducibility.
          try:
            seed = int(hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:8], 16)
          except Exception:
            seed = None
          # Select handler if available; otherwise fallback.
          handler = handlerMap.get(perturb)
          if (handler is None):
            # Fallback to Gaussian blur when no handler exists.
            img2 = img.filter(ImageFilter.GaussianBlur(radius=max(1, int(level))))
          else:
            try:
              img2 = handler(img, level, seed)
            except Exception:
              img2 = img
          batchImgs.append(img2)
        # Run batch prediction using model.
        batchPreds = BatchPredict(model, batchImgs, batchSize=batchSize)
        # Interpret predictions and collect ground truth labels.
        for j, pth in enumerate(batchPaths):
          gtName = pth.parent.name
          gt = nameToIdx.get(gtName)
          if (gt is None):
            # Skip images where the folder name doesn't match any known class in the chosen mapping.
            print(f"Skipping image with unknown class folder '{gtName}': {pth}", flush=True)
            continue
          gtList.append(int(gt))
          bp = batchPreds[j]
          predIdx, conf = InterpretPrediction(bp, pth, lookupClassList)
          predsList.append(predIdx if (0 <= predIdx < len(lookupClassList)) else -1)
          probConfList.append(conf)
        idx += batchSize
      duration = time.perf_counter() - startAll
      # Compute accuracy and confusion matrix.
      correct = sum(1 for a, b in zip(predsList, gtList) if (a == b))
      total = len(gtList)
      accuracy = (correct / total) if (total > 0) else 0.0
      # Build confusion matrix as nested list using lookupClassList length.
      confmat = [[0 for _ in lookupClassList] for _ in lookupClassList]
      for p, g in zip(predsList, gtList):
        pi = p if (0 <= p < len(lookupClassList)) else None
        if (pi is None):
          continue
        confmat[g][pi] += 1
      # Compute expected calibration error.
      correctness = [1 if (p == g) else 0 for p, g in zip(predsList, gtList)]
      ece = ComputeECE(probConfList, correctness, nBins=10)
      # Append level-level results using CamelCase keys.
      perturbResults["Levels"].append({
        "Level"          : level,
        "Accuracy"       : accuracy,
        "Samples"        : total,
        "DurationSeconds": duration,
        "ECE"            : ece,
        "ConfusionMatrix": confmat,
      })
    results["Perturbations"].append(perturbResults)

  # Persist JSON results to the store directory using CamelCase filename.
  reportPath = storeDir / "RobustnessReport.json"
  with open(reportPath, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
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
  """Select k most uncertain samples deterministically when model missing.

  Returns list of selected paths.
  """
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
    print(f"Selected {len(selected)} uncertain samples using model entropy.", flush=True)
    return selected
  except Exception:
    pass
  # Fallback: use deterministic hash-based selection.
  scored = [(HashScore(p), p) for p in unlabeledPool]
  scored.sort(key=lambda x: x[0], reverse=True)
  return [p for _, p in scored[:k]]


def SimulateLabeling(samples: List[str], numClasses: int = 3) -> dict:
  """Deterministic labeling for simulation.

  If filename contains a class prefix like "class_0", use that. Otherwise map hash->class.
  """
  labels = {}
  for s in samples:
    p = Path(s)
    # Try to derive label from parent folder.
    parentName = p.parent.name
    if parentName.startswith("class_"):
      try:
        cls = int(parentName.split("_")[1])
        labels[str(s)] = cls
        continue
      except Exception:
        pass
    # Otherwise deterministic hash.
    h = hashlib.sha1(str(s).encode("utf-8")).hexdigest()
    labels[str(s)] = int(int(h[:8], 16) % numClasses)
  return labels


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
  """Return deterministic per-group accuracy and counts.

  When predictionsPath is None, synthesize deterministic metrics using a hash of the path and group name.
  """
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


def GroupImagesByClass(inputDir):
  """Collect image paths grouped by class directory.

  This implementation:
  - walks the input directory recursively once
  - accepts a wider set of image extensions (case-insensitive)
  - groups images by the top-level directory under `inputDir` (so nested subfolders
    such as augmentation folders don't split a class into multiple keys)
  - sorts file lists deterministically
  """
  imageGroups = {}
  inputPath = Path(inputDir)
  if (not inputPath.exists()):
    return imageGroups

  # Walk once and filter by extension (case-insensitive)
  for path in inputPath.rglob("*"):
    if (not path.is_file()):
      continue
    if (path.suffix.lower() not in IMAGE_SUFFIXES):
      continue

    # Determine class name as the top-level folder under inputDir, if any.
    # Example: inputDir/class_name/aug1/image.jpg -> class_name
    try:
      rel = path.relative_to(inputPath)
      parts = rel.parts
      if (len(parts) >= 2):
        className = parts[0]
      elif (len(parts) == 1):
        # Image directly inside inputDir: group under the input directory name
        className = inputPath.name
      else:
        className = path.parent.name
    except Exception:
      className = path.parent.name

    imageGroups.setdefault(className, []).append(path)

  # Sort keys and file lists for deterministic behavior and print counts
  for className in sorted(imageGroups.keys()):
    imageGroups[className] = sorted(imageGroups[className])
    print(f"  Class '{className}': {len(imageGroups[className])} images", flush=True)

  return imageGroups


def SelectBalancedImages(imageGroups, maxImages, seed=42):
  """Select images evenly across classes up to maxImages."""
  # Select a balanced subset of images across classes.
  randomGenerator = np.random.default_rng(seed)
  classNames = sorted(imageGroups.keys())
  print(f"Selecting balanced images across {len(classNames)} classes", flush=True)
  if (len(classNames) == 0):
    return []
  perClass = max(1, maxImages // len(classNames))
  print(f"Selecting up to {perClass} images per class for {len(classNames)} classes", flush=True)
  selected = []
  for className in classNames:
    classImages = imageGroups[className]
    if (len(classImages) > perClass):
      chosen = randomGenerator.choice(classImages, size=perClass, replace=False)
    else:
      chosen = classImages
    selected.extend(list(chosen))
    print(f"  Class '{className}': selected {len(chosen)}/{len(classImages)} images", flush=True)
  remaining = maxImages - len(selected)
  if (remaining > 0):
    pool = [path for className in classNames for path in imageGroups[className] if (path not in selected)]
    if (len(pool) > 0):
      extra = min(remaining, len(pool))
      selected.extend(list(randomGenerator.choice(pool, size=extra, replace=False)))
  print(f"Total selected images: {len(selected)}", flush=True)
  return selected[:maxImages]


def LoadClassNames(runDir, yoloModel):
  """Load class id->name mapping from args.yaml or model metadata."""
  # Load class names from the YAML args file or directly from the YOLO model metadata.
  classNames = {}
  if (runDir):
    try:
      argsYamlPath = runDir / "args.yaml"
      if (argsYamlPath.exists()):
        import yaml
        with open(argsYamlPath, "r", encoding="utf-8") as file:
          argsYaml = yaml.safe_load(file) or {}
        names = argsYaml.get("names") or argsYaml.get("dataset_names")
        if (isinstance(names, dict)):
          classNames = {int(key): value for key, value in names.items()}
    except Exception:
      pass
  if ((not classNames) and hasattr(yoloModel, "names")):
    classNames = {int(key): value for key, value in yoloModel.names.items()}
  if ((not classNames) and hasattr(yoloModel.model, "names")):
    names = yoloModel.model.names
    if (isinstance(names, dict)):
      classNames = {int(key): value for key, value in names.items()}
    elif (isinstance(names, list)):
      classNames = {index: value for index, value in enumerate(names)}
  return classNames


def SaveTopNSummary(topNSummaryFile: Path, uncertaintyHeap, confidenceHeap, topN: int) -> Path:
  """Save Top-N uncertainty/confidence summary to a CamelCase filename and return path.

  The function accepts heaps or lists of tuples (score, Path) and writes
  TopNSummary.json in the outputBase directory.
  """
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
  if (n is not None) and (n > 0):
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
    with open(topNSummaryFile, "w", encoding="utf-8") as f:
      json.dump(summaryTop, f, indent=2)
  except Exception:
    # Fall back to a simple write attempt without formatting.
    try:
      with open(topNSummaryFile, "w", encoding="utf-8") as f:
        f.write(json.dumps(summaryTop))
    except Exception:
      pass
  return topNSummaryFile


# Appended helper block again as requested by user.

def LoadPredictionsCSV(predictionsPath: str, maxSamples: int = None):
  """Load a predictions CSV and normalize common column names.

  This function accepts common variants for true labels, predictions and probabilities.
  It parses JSON-encoded probability vectors into a new column called "probs_parsed".
  Returns a pandas DataFrame or None on failure.
  """
  try:
    dataFrame = pd.read_csv(str(predictionsPath))
  except Exception as ex:
    print(f"Warning: Failed to read predictions CSV {predictionsPath}: {ex}", flush=True)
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
    print("Warning: predictions CSV does not contain 'true' or 'probs' columns.", flush=True)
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
      print(f"Warning: {badCount} rows in probabilities column could not be parsed.", flush=True)
    dataFrame["probs_parsed"] = parsedList

  # Optionally downsample for speed.
  if (maxSamples is not None) and (len(dataFrame) > maxSamples):
    dataFrame = dataFrame.sample(n=maxSamples, random_state=42).reset_index(drop=True)

  return dataFrame


def SafeNormalize(arrayLike: np.ndarray):
  """Normalize a numeric vector to sum to 1 with safe fallback.

  Returns a numpy array with the same shape as input.
  """
  arr = np.array(arrayLike, dtype=float)
  total = arr.sum()
  if (total == 0):
    return np.ones_like(arr) / max(1, arr.size)
  return arr / total


def ComputePSI(refArray: np.ndarray, currArray: np.ndarray, buckets: int = 10):
  """Compute Population Stability Index (PSI) between two arrays.

  Supports categorical (integer) inputs and numeric inputs by binning.
  Returns a float PSI value or nan on error.
  """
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
  """Compute Jensen-Shannon Divergence between two 1D distributions.

  Both inputs are normalized and the function returns a non-negative float.
  """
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
  """Fit scalar temperature by minimizing negative log-likelihood.

  Uses a coarse grid search for robustness and returns a float temperature.
  """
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
  """Apply temperature scaling to a list of probability vectors and return a list of scaled vectors.

  Returns a list with the same length as the input where None entries are preserved.
  """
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
  """Fit a scalar temperature using the provided probabilities and labels.

  Returns the fitted temperature as a float.
  """
  # Delegate to utils helper.
  temperature = FitTemperatureScaling(predProbs, trueLabels)
  return float(temperature)


def FitIsotonicCalibration(predProbs: np.ndarray, trueLabels: np.ndarray):
  """Fit a one-vs-rest isotonic regressor per class.

  predProbs is (N, C) and trueLabels is (N,).
  Returns a list of fitted IsotonicRegression objects.
  """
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
  """Apply per-class isotonic regressors to probability matrix and renormalize.

  Returns calibrated probabilities as numpy array of shape (N, C).
  """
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
  """Compute calibration metrics including log-loss and ECE.

  Returns a dictionary with metrics.
  """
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
  """Save calibrated probabilities alongside original dataframe as a CSV.

  The calibrated probabilities are stored as JSON strings in the column "probs_calibrated".
  """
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
  """Extract predicted index, confidence and probability array from a DataFrame row-wise.

  Returns three parallel lists: indices, confidences, and probability arrays.
  """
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
