import json, os, shutil, random, time, yaml, sys, torch, hashlib, pickle, matplotlib, logging, pathlib

matplotlib.use("Agg")  # Use non-interactive backend for matplotlib.
# https://github.com/ultralytics/yolov5/issues/13625
sys.modules["pathlib._local"] = pathlib
if (os.name == "nt"):
  pathlib.PosixPath = pathlib.WindowsPath
else:
  pathlib.WindowsPath = pathlib.PosixPath

import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
from matplotlib.patches import Patch
from typing import Optional, Dict, List, Tuple, Any
from HMB.YOLOHelper import *
from HMB.PerformanceMetrics import *
import HMB.StatisticalAnalysisHelper as sah
from HMB.GPUHelper import EnsureCUDAAvailable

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
][:7]  # Limit to first 7 for faster processing.

DEFAULT_YOLO_HPARAMS = {
  "name"         : "Default",
  "active"       : True,
  "optimizer"    : "AdamW",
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
}

DEFAULT_YOLO_MODELS_CLASSIFICATION = [
  "yolo26n-cls.pt",
  "yolo26s-cls.pt",
  "yolo26m-cls.pt",
  "yolo26l-cls.pt",
  "yolo26x-cls.pt",
]

# Registry of every classification-capable model generation, mirroring the Ultralytics asset catalog (ultralytics/utils/downloads.py GITHUB_ASSETS_NAMES).
# PretrainedWeights: ImageNet-pretrained .pt checkpoints download automatically on first use.
# ScratchYamlOnly: the generation builds a classifier from its .yaml config but ships no pretrained classification weights.
YOLO_CLASSIFICATION_MODEL_REGISTRY = {
  "YOLO26": {
    "PretrainedWeights": ["yolo26n-cls.pt", "yolo26s-cls.pt", "yolo26m-cls.pt", "yolo26l-cls.pt", "yolo26x-cls.pt"],
    "ScratchYamlOnly"  : [],
  },
  "YOLO11": {
    "PretrainedWeights": ["yolo11n-cls.pt", "yolo11s-cls.pt", "yolo11m-cls.pt", "yolo11l-cls.pt", "yolo11x-cls.pt"],
    "ScratchYamlOnly"  : [],
  },
  "YOLO12": {
    "PretrainedWeights": [],
    "ScratchYamlOnly"  : ["yolo12n-cls.yaml", "yolo12s-cls.yaml", "yolo12m-cls.yaml", "yolo12l-cls.yaml",
                          "yolo12x-cls.yaml"],
  },
  "YOLOv8": {
    "PretrainedWeights": ["yolov8n-cls.pt", "yolov8s-cls.pt", "yolov8m-cls.pt", "yolov8l-cls.pt", "yolov8x-cls.pt"],
    "ScratchYamlOnly"  : [],
  },
}

# The default tuning sweep: every pretrained classification checkpoint across the supported generations.
DEFAULT_YOLO_MODELS_SWEEP = [
  *YOLO_CLASSIFICATION_MODEL_REGISTRY["YOLO26"]["PretrainedWeights"],
  *YOLO_CLASSIFICATION_MODEL_REGISTRY["YOLO11"]["PretrainedWeights"],
  *YOLO_CLASSIFICATION_MODEL_REGISTRY["YOLOv8"]["PretrainedWeights"],
]


# Resolve a model identifier into a trainable classification model reference, keeping a full path or a local file untouched.
def ResolveClassificationModel(modelName: str) -> str:
  '''Normalize a user-supplied model identifier to the ultralytics classification naming contract.

  Rules:
    - Existing file paths and identifiers already carrying an extension pass through unchanged.
    - Bare ultralytics stems resolve by appending the -cls suffix and .pt extension (yolo26n -> yolo26n-cls.pt).
    - Scratch-yaml requests (an explicit .yaml) and non-YOLO torchvision backbone names pass through unchanged.
  '''
  # Guard against non-string identifiers by delegating to the built-in string conversion.
  modelText = str(modelName)
  # Pass through any identifier that already carries an extension (a .pt checkpoint, a .yaml config, or a user file path).
  if ("." in Path(modelText).name):
    return modelText
  # Pass through known non-YOLO torchvision backbone identifiers (resnet18, mobilenet_v3_small, efficientnet_b0, ...) untouched.
  if ((not modelText.lower().startswith("yolo"))):
    return modelText
  # Map a bare YOLO stem such as yolo26n or yolov8s onto the classification naming contract.
  return f"{modelText}-cls.pt"


# Validate a model identifier against the classification capability contract and return a diagnostic verdict.
def ValidateClassificationModel(modelName: str) -> bool:
  '''Return True when the identifier is usable as a classification model seed.

  Usable means: an existing local file, a registry-listed pretrained weight, a registry-listed scratch -cls.yaml config,
  a torchvision backbone name, or a bare YOLO stem that ResolveClassificationModel will normalize. A .pt or .yaml name
  outside the catalog is rejected so an unknown generation (yolo13n-cls.pt) fails loudly instead of dying inside
  Ultralytics with an opaque download error.
  '''
  # Guard against non-string identifiers by delegating to the built-in string conversion.
  modelText = str(modelName)
  # Accept any identifier that resolves to an existing local file (a user checkpoint or exported weight).
  if (Path(modelText).exists()):
    return True
  # Non-YOLO identifiers without an extension are torchvision backbone names delegated to the classifier builder.
  if ((not modelText.lower().startswith("yolo")) and ("." not in Path(modelText).name)):
    return True
  # Compare the identifier (or its resolved form) against the registry catalog.
  resolvedName = ResolveClassificationModel(modelText) if ("." not in Path(modelText).name) else modelText
  for generation in YOLO_CLASSIFICATION_MODEL_REGISTRY.values():
    if (resolvedName in generation["PretrainedWeights"]):
      return True
    if (resolvedName in generation["ScratchYamlOnly"]):
      return True
    if (resolvedName.replace(".pt", ".yaml") in generation["ScratchYamlOnly"]):
      return True
  # Reject identifiers the catalog does not know.
  return False


# Ensure all prints flush by default to make logs appear promptly.
# Save the original built-in print function for delegation.
_original_print = print


# Define a wrapper that sets flush=True when not explicitly provided.
def print(*args, **kwargs):
  # Ensure flush is True by default when not provided.
  if ("flush" not in kwargs):
    kwargs["flush"] = True
  # Delegate to the original print implementation.
  return _original_print(*args, **kwargs)


def ParseSplits(s: str):
  '''Parse split string like "train=0.8,val=0.1,test=0.1" into a dictionary.'''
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


def PrintModelsList(modelsFile):
  modelsList = LoadModelsList(modelsFile)
  if (modelsList is None):
    print(f"No usable models found in: {modelsFile}")
    sys.exit(1)
  print("Parsed models:")
  for idx, modelName in enumerate(modelsList, start=1):
    print(f"  {idx}. {modelName}")
  sys.exit(0)


def PrintHyperParamsList(hparamsFile):
  '''Load the hyperparameter sets file, print each set's name and active flag, then exit.

  The listing path powers the launcher's LIST_HPARAMS inspection mode: it prints every set with its active state
  so a run's tuning sweep can be previewed without executing any training.
  '''
  # Load and validate the hyperparameter sets from the JSON or YAML file.
  hparamsList = LoadValidateHyperParams(hparamsFile)
  if (hparamsList is None):
    print(f"No usable hyperparameters found in: {hparamsFile}")
    sys.exit(1)
  print("Parsed hyperparameter sets:")
  for idx, hparams in enumerate(hparamsList, start=1):
    activeFlag = "active" if (hparams.get("active", False)) else "inactive"
    print(f"  {idx}. {hparams.get('name', 'Unnamed')} [{activeFlag}]")
  sys.exit(0)


def CleanupProjectDirectory(project, datasetDir):
  projectPath = Path(project)
  if (projectPath.exists()):
    print(f"\nClean mode enabled. Removing existing project directory: {projectPath}")
    try:
      shutil.rmtree(projectPath)
      print(f"Successfully removed: {projectPath}")
    except Exception as removalError:
      print(f"Warning: Failed to remove directory: {removalError}")
  else:
    print(f"Clean mode enabled, but directory does not exist: {projectPath}")

  datasetPath = Path(datasetDir)
  if (datasetPath.exists()):
    print(f"\nClean mode enabled. Removing existing dataset directory: {datasetPath}")
    try:
      shutil.rmtree(datasetPath)
      print(f"Successfully removed: {datasetPath}")
    except Exception as removalError:
      print(f"Warning: Failed to remove dataset directory: {removalError}")
  else:
    print(f"Clean mode enabled, but dataset directory does not exist: {datasetPath}")


def LoadValidateHyperParams(hparamsFile):
  hparamsPath = Path(hparamsFile)
  if (not hparamsPath.exists()):
    print(f"ERROR: hyperparameters file not found: {hparamsPath}")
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
      print(f"ERROR: Failed to parse hyperparameters file as JSON or YAML: {jsonError} | {yamlError}")
      return None
  for index, hyperparameters in enumerate(loadedHparams):
    missingKeys = [key for key in MAPPING_KEYS if key not in hyperparameters]
    if (missingKeys):
      print(f"ERROR: Hyperparameters entry #{index} missing required keys: {missingKeys}")
      return None
  return loadedHparams


def LoadModelsList(filePath: str):
  '''Load a list of model names from a JSON or YAML file.
  Supports these shapes:
    - ["yolo26n-cls.pt", "yolo26s-cls.pt", "yolo26m-cls.pt"].
    - {"models": [ ... ]}.
    - [{"model": "yolo26n-cls.pt"}, {"name": "yolo26s-cls.pt"}].
  Returns a list of strings or None if loading failed.
  '''
  # Return None when no file path was provided.
  if (filePath is None):
    return None
  filePath = Path(filePath)
  # Warn and return when the file does not exist.
  if (not filePath.exists()):
    print(f"Warning: models file not found: {filePath}")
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
    print(f"Warning: Failed to read models file {filePath}: {err}")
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
    print(f"Warning: Models file parsed but did not contain a usable list of strings: {filePath}")
    return None
  # Deduplicate while preserving order.
  seen = set()
  uniqueModels = []
  for m in models:
    if (m not in seen):
      seen.add(m)
      uniqueModels.append(m)
  # Resolve every bare stem onto the classification naming contract (yolo26n -> yolo26n-cls.pt) before returning.
  resolvedModels = [ResolveClassificationModel(m) for m in uniqueModels]
  # Warn about entries the classification catalog cannot seed so a typo fails loudly at load time, not mid-training.
  invalidModels = [original for original, resolved in zip(uniqueModels, resolvedModels) if
                   (not ValidateClassificationModel(resolved))]
  if (invalidModels):
    print(f"Warning: Models file contains identifiers outside the supported classification catalog: {invalidModels}")
  return resolvedModels


def DiscoverRunDirs(projectDir: Path, subset: str = "all") -> List[Path]:
  '''
  Discover experiment run directories under the project folder.
  This function is more permissive than before: it will look for runs not only
  at the project root but also inside Step* subfolders (e.g. Step1/RunName)
  and inside Tuning folders at any depth. A run directory is identified by
  the presence of an `args.yaml`, a `weights/` folder or any `.pt` file.
  The subset parameter selects the discovery scope: "all" scans every surface,
  "tuning" scans the Tuning tree only, and "runs" scans the step-root runs only.
  '''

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
  # Normalize the requested discovery scope so unknown values degrade to the full scan.
  subsetMode = str(subset).lower() if (subset is not None) else "all"

  # If subset includes tuning, collect Tuning/* (also inside Step* folders).
  tuningRoot = projectDir / "Tuning"
  if ((subsetMode in ("all", "tuning")) and (not tuningRoot.exists())):
    tuningRoot = projectDir
  elif (subsetMode == "runs"):
    tuningRoot = None

  if (tuningRoot is not None):
    print(f"Searching for tuning runs under: {tuningRoot}")
    if (tuningRoot.exists()):
      for entry in sorted(tuningRoot.iterdir()):
        if (IsRunDir(entry)):
          runSet.append(entry)
        elif (IsRunDir(entry / "Training")):
          runSet.append(entry / "Training")
    print(f"Discovered {len(runSet)} tuning run directories under: {tuningRoot}")

  # Fallback: if none found yet, do a shallow recursive search for run dirs.
  if ((not runSet) and (subsetMode != "tuning")):
    for p in sorted(projectDir.rglob("*")):
      if (IsRunDir(p)):
        runSet.append(p)
      elif (IsRunDir(p / "Training")):
        runSet.append(p / "Training")

  # # Tuning folders nested inside Step* subfolders
  # for stepFolder in sorted([d for d in projectDir.iterdir() if d.is_dir() and d.name.startswith("Step")]):
  #   tuningInStep = stepFolder / "Tuning"
  #   if (tuningInStep.exists()):
  #     for entry in sorted(tuningInStep.iterdir()):
  #       if (IsRunDir(entry)):
  #         runSet.append(entry)
  # print(f"Found {len(runSet)} tuning runs including Step* subfolders.")

  # # 2) If subset includes runs, check immediate children and Step* children
  # if (subset in ("runs", "all")):
  #   for entry in sorted(projectDir.iterdir()):
  #     if (entry.name == "Tuning"):
  #       continue
  #     if (IsRunDir(entry)):
  #       runSet.append(entry)
  #     # if this is a Step folder, consider its children as potential runs
  #     if (entry.is_dir() and entry.name.startswith("Step")):
  #       for child in sorted(entry.iterdir()):
  #         if (IsRunDir(child)):
  #           runSet.append(child)
  #
  # print(f"Discovered {len(runSet)} run directories under project: {projectDir}")

  # # Deduplicate while preserving order.
  # seen = set()
  # results: List[Path] = []
  # for p in runSet:
  #   try:
  #     rp = p.resolve()
  #   except Exception:
  #     rp = p
  #   if (str(rp) not in seen):
  #     seen.add(str(rp))
  #     results.append(p)
  # # If projectDir itself is a run (args.yaml or weights) and nothing else found, include it.
  # if ((not results) and IsRunDir(projectDir)):
  #   results.append(projectDir)

  # Filter out non-existing directories (just in case).
  results = [p for p in runSet if (p.exists() and p.is_dir())]
  print(f"Discovered {len(results)} run directories under project: {projectDir}")

  # The tuning-root walk only covered Tuning/*; when the requested scope is "all" or "runs" the step-root
  # runs (projectDir/RunRoot, projectDir/Step1/RunStep) must join the discovery set here.
  if (subsetMode in ("all", "runs")):
    for entry in sorted(projectDir.iterdir()):
      # Skip the Tuning tree already walked above.
      if (entry.name == "Tuning"):
        continue
      # A direct child that qualifies as a run directory.
      if (IsRunDir(entry)):
        results.append(entry)
      # A Step* child holds nested runs one level down.
      if (entry.is_dir() and entry.name.startswith("Step")):
        for child in sorted(entry.iterdir()):
          if (IsRunDir(child)):
            results.append(child)

  # Deduplicate the merged discovery set while preserving the first occurrence.
  seenPaths = set()
  uniqueResults: List[Path] = []
  for p in results:
    resolvedKey = str(p)
    if (resolvedKey not in seenPaths):
      seenPaths.add(resolvedKey)
      uniqueResults.append(p)
  results = uniqueResults
  print(f"Discovered {len(results)} run directories after merging step-root runs and deduplicating.")

  # # Filter out duplicates (same name) keeping only the first occurrence.
  # uniqueResults: List[Path] = []
  # seenNames = set()
  # for p in results:
  #   if (p.name not in seenNames):
  #     seenNames.add(p.name)
  #     uniqueResults.append(p)
  # results = uniqueResults
  # print(f"{len(results)} unique run directories after filtering duplicates by name.")

  # Filter out any directories named "weights" (common mistake).
  results = [
    p for p in results
    if (p.name.lower() != "weights")
  ]
  print(f"{len(results)} run directories after filtering out 'weights' folders.")

  return results


def SelectWeights(runDir: Path) -> Optional[Path]:
  '''Pick best.pt if present, else last.pt, else any .pt under weights/.'''
  # Construct path to weights directory using CamelCase constant.
  weightsDir = runDir / "weights"
  # Check if weights directory exists.
  if (not weightsDir.exists()):
    # Return None if weights directory is missing.
    return None
  # Construct path to best checkpoint file.
  bestPath = weightsDir / "best.pt"
  # Check if best checkpoint exists.
  if (bestPath.exists()):
    # Return best checkpoint path.
    return bestPath
  # Construct path to last checkpoint file.
  lastPath = weightsDir / "last.pt"
  # Check if last checkpoint exists.
  if (lastPath.exists()):
    # Return last checkpoint path.
    return lastPath
  # Collect all .pt files in weights directory.
  ptFiles = list(weightsDir.glob("*.pt"))
  # Return first .pt file if any exist, otherwise None.
  return ptFiles[0] if ptFiles else None


def FindWeightsForRun(name: str, start: Path, maxAncestors: int = 6) -> Optional[Path]:
  '''Search upward and in Step* folders for a run directory matching name, then select weights.'''
  # Initialize current path as start location.
  current = start
  # Iterate over current directory and up to maxAncestors parent directories.
  for ancestor in [current] + list(current.parents)[:maxAncestors]:
    try:
      # Build initial candidate run directories using CamelCase constants.
      candidates = [
        ancestor / "Tuning" / name,
        ancestor / name,
      ]
      # Discover Step* subdirectories in current ancestor.
      stepFolders = [d for d in ancestor.iterdir() if d.is_dir() and d.name.startswith("Step")]
      # Extend candidates with paths inside each Step* folder.
      for stepFolder in stepFolders:
        candidates.append(stepFolder / "Tuning" / name)
        candidates.append(stepFolder / name)
      # Evaluate each candidate directory.
      for cand in candidates:
        # Check if candidate is a valid directory.
        if (cand.is_dir()):
          # Delegate weight selection to SelectWeights function.
          weightPath = SelectWeights(cand)
          # If valid weight file found, return it immediately.
          if (weightPath is not None):
            return weightPath
    except Exception:
      # Skip this ancestor on any error (e.g., permission denied).
      continue
  # Return None if no valid weights found in any candidate.
  return None


def LoadArgsYaml(runDir: Path) -> Dict:
  '''Load Ultralytics args.yaml from the run directory if present.'''
  argsPath = Path(runDir) / "args.yaml"
  if (not argsPath.exists()):
    return {}
  try:
    with open(argsPath, "r", encoding="utf-8") as file:
      return yaml.safe_load(file) or {}
  except Exception:
    return {}


def ComputeWeightedMetricsFromCM(cm: np.ndarray) -> Dict[str, float]:
  '''Compute weighted metrics from a confusion matrix.'''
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
  '''Compute per-class precision, recall, f1, specificity, and support.'''

  metrics = CalculatePerformanceMetrics(cm, eps=1e-10, addWeightedAverage=True, addPerClass=True)
  perClassMetrics = cm.shape[0]
  result = {}
  for k, v in metrics.items():
    if ("Class" in k):
      result[k] = v
  return result


def ExtractConfigName(runName: str) -> str:
  '''Extract hyperparameter config name from run directory name.'''
  # Return everything after the first underscore as the config name if present.
  parts = runName.split("_")
  if (len(parts) == 1):
    return runName
  return "_".join(parts[1:])


def LoadHyperparameters(hparamsJsonPath: Path, configName: str):
  '''Load hyperparameters from hyperparameters-yolo.json based on config name.'''
  with open(hparamsJsonPath, "r") as file:
    allConfigs = json.load(file)
  for config in allConfigs:
    if (config.get("name") == configName):
      print(f"Loaded hyperparameters for config: {configName}")
      return config
  raise ValueError(f"Configuration '{configName}' not found in {hparamsJsonPath}")


def LoadTestImages(testDir: Path, maxSamples: int = 200):
  '''Collect test images under class subfolders and return (images, classNames).

  Returns a list of Path objects and the ordered list of class names.
  '''
  classDirs = sorted([d for d in testDir.iterdir() if d.is_dir()])
  if (len(classDirs) == 0):
    raise FileNotFoundError("No class subdirectories found under test split.")
  classNames = [d.name for d in classDirs]
  images = []
  # Collect image file paths only (EvaluateOnPerturbations expects Path objects).
  for classDir in classDirs:
    classImages = sorted([
      p for p in classDir.iterdir()
      if (p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    ])
    images.extend(classImages)

  if (len(images) == 0):
    raise FileNotFoundError(f"No images found under test split: {testDir}")
  images = sorted(images)
  return images[:maxSamples], classNames


def BatchPredict(model, images, batchSize: int = 8):
  '''Predict over a list of images in chunks, preserving the input-to-output alignment.

  Each chunk of up to batchSize images is passed to model.predict as a list (the Ultralytics batch contract).
  When the model rejects a list input, the fallback predicts one image at a time through its numpy conversion and
  returns exactly one entry per image (None when that conversion also fails).
  '''
  # Collect chunk results in order so concatenation preserves the input order.
  collected = []
  try:
    # Walk the image list in chunks of batchSize (the final chunk carries the remainder).
    for start in range(0, len(images), batchSize):
      chunk = images[start:start + batchSize]
      # Predict over the whole chunk at once through the batch-capable signature.
      chunkPreds = model.predict(chunk, verbose=False)
      # Guard the chunk result's length against the chunk size to preserve alignment.
      if ((hasattr(chunkPreds, "__len__")) and (len(chunkPreds) == len(chunk))):
        collected.extend(chunkPreds)
      elif (hasattr(chunkPreds, "__len__")):
        # A flat result carries one entry per input; slice to the expected length.
        collected.extend(list(chunkPreds)[:len(chunk)])
      else:
        # A scalar result means one prediction for the whole chunk; replicate it per image.
        collected.extend([chunkPreds] * len(chunk))
    return collected
  except Exception:
    # Fallback: one image at a time through the numpy conversion, one entry per image.
    out = []
    for img in images:
      try:
        out.append(model.predict(np.array(img), verbose=False))
      except Exception:
        # Record a missing prediction instead of shifting the input/output alignment.
        out.append(None)
    return out


def GenerateWeightedMetricsCSV(allTrialResults: list, outputDir: Path):
  '''Generate a CSV file containing weighted metrics from all trials.'''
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
  print("\nWeighted Metrics Report:")
  print(f"{metricsDF.to_string(index=False)}")
  return csvPath


def CopyBestCheckpoint(modelPath: Path, projectDir: Path, name: str = None) -> Optional[Path]:
  '''Copy best checkpoint to project root for convenience.'''
  if (not modelPath.exists()):
    return None
  if (name is not None):
    dest = projectDir / f"{name}_Best.pt"
  else:
    dest = projectDir / "Best.pt"
  try:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(modelPath, dest)
    print(f"Promoted best checkpoint to: {dest}")
    return dest
  except Exception as error:
    print(f"Warning: could not copy best checkpoint: {error}")
    return None


def EntropyFromProbs(probs: List[float]) -> float:
  import math
  eps = 1e-12
  return -sum((max(eps, p) * math.log(max(eps, p)) for p in probs))


def HashScore(path: str) -> float:
  h = hashlib.sha1(path.encode("utf-8")).hexdigest()
  return (int(h[:8], 16) % 1000000) / 1000000.0


def LoadPredictionsCSV(predictionsPath: str, maxSamples: int = None, seed: int = 42) -> Optional[pd.DataFrame]:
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
    elif (lc in ["trueclassname", "truelabelname", "true_label_name"]):
      columnMap[colName] = "true_name"
    elif (lc in ["predictedclassname", "predictedlabelname", "predicted_label_name"]):
      columnMap[colName] = "pred_name"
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
  if ((maxSamples is not None) and (len(dataFrame) > maxSamples)):
    dataFrame = dataFrame.sample(n=maxSamples, random_state=seed).reset_index(drop=True)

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


def ComputeKL(currentDist: np.ndarray, baselineDist: np.ndarray) -> float:
  '''
  Compute Kullback-Leibler Divergence KL(P || Q) between two 1D distributions.

  Inputs are normalized to sum to 1. Returns non-negative float.
  Note: KL is asymmetric; P=current, Q=baseline.
  '''
  try:
    p = SafeNormalize(np.array(currentDist, dtype=float))
    q = SafeNormalize(np.array(baselineDist, dtype=float))
    if (p.shape != q.shape):
      return float("nan")
    eps = 1e-12
    pAdj = p + eps
    qAdj = q + eps
    klVal = np.sum(pAdj * np.log(pAdj / qAdj))
    return float(klVal)
  except Exception:
    return float("nan")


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
      psiVal = np.sum((currDist - refDist) * np.log((currDist + eps) / (refDist + eps)))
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
    psiVal = np.sum((currDist - refDist) * np.log((currDist + eps) / (refDist + eps)))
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


def ExtractClassificationScale(modelName: str) -> str:
  '''Extract the scale tier (Nano/Small/Medium/Large/XLarge) from a YOLO classification model name.

  The scale letter is matched as a standalone token against the model stem after stripping the -cls task suffix
  and the file extension — a substring scan over the full name (the HMB helper's approach) misclassifies names like
  yolo11m-cls.pt because the "-cls" suffix itself contains the letters s and l.
  '''
  # Guard against non-string identifiers by delegating to the built-in string conversion.
  modelText = str(modelName)
  # Strip the file extension and the -cls task suffix to isolate the architecture stem.
  stem = modelText.lower().split(".")[0]
  if (stem.endswith("-cls")):
    stem = stem[:-4]
  # Strip the leading generation digits and separators to find the scale-letter token (yolo11m -> m, yolo26n -> n).
  import re as reModule
  match = reModule.search(r"([nsm lx])$", stem.replace(" ", ""))
  if (match):
    scaleMapping = {"n": "Nano", "s": "Small", "m": "Medium", "l": "Large", "x": "XLarge"}
    return scaleMapping[match.group(1)]
  # Return the original name when no scale letter closes the stem.
  return modelText


def InterpretPrediction(results, imagePath=None, classNames=None):
  '''Interpret a prediction result into (classIndex, confidence).

  Accepts None (a deterministic fallback returns index 0), a result object exposing probs with a tolist()
  conversion, or a probs attribute chain of .data.cpu().numpy().tolist(). The imagePath and classNames
  parameters are accepted for caller compatibility and logged when the fallback engages.
  '''
  # Fallback: no results means a deterministic index-0 prediction with full confidence budget.
  if (results is None):
    print(f"InterpretPrediction fallback: no result for '{imagePath}'; predicting class index 0.")
    return 0, 1.0
  # Take the first result when a list of results was supplied.
  res = results[0] if ((isinstance(results, list)) and (len(results) > 0)) else results
  # Guard against empty result lists by delegating to the fallback.
  if (res is None):
    print(f"InterpretPrediction fallback: empty result for '{imagePath}'; predicting class index 0.")
    return 0, 1.0
  # Extract the probability container from the result.
  probsContainer = getattr(res, "probs", None)
  if (probsContainer is None):
    print(f"InterpretPrediction fallback: no probs on result for '{imagePath}'; predicting class index 0.")
    return 0, 1.0
  # Normalize the probability container to a plain list through the known conversion chains.
  probsList = None
  if (hasattr(probsContainer, "tolist")):
    try:
      probsList = probsContainer.tolist()
    except Exception:
      probsList = None
  elif (hasattr(probsContainer, "data")):
    try:
      probsList = probsContainer.data.cpu().numpy().tolist()
    except Exception:
      probsList = None
  elif (hasattr(probsContainer, "numpy")):
    try:
      probsList = probsContainer.numpy().tolist()
    except Exception:
      probsList = None
  # Fallback when no conversion chain succeeded.
  if ((probsList is None) or (len(probsList) == 0)):
    print(f"InterpretPrediction fallback: unreadable probs for '{imagePath}'; predicting class index 0.")
    return 0, 1.0
  # Derive the argmax index and its confidence from the probability list.
  predIdx = int(np.argmax(np.asarray(probsList, dtype=float)))
  conf = float(probsList[predIdx])
  return predIdx, conf


def JsonSafeConvert(obj):
  """
  Convert common non-JSON-serializable types (especially NumPy) to JSON-safe equivalents.
  """
  import numpy as np
  if isinstance(obj, dict):
    return {key: JsonSafeConvert(value) for key, value in obj.items()}
  elif isinstance(obj, (list, tuple)):
    return [JsonSafeConvert(item) for item in obj]
  elif isinstance(obj, np.ndarray):
    return obj.tolist()
  elif isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
    return int(obj)
  elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
    return float(obj)
  elif isinstance(obj, np.bool_):
    return bool(obj)
  elif obj is None or isinstance(obj, (str, int, float, bool)):
    return obj
  else:
    # Fallback: convert to string if unknown (prevents crash)
    return str(obj)
