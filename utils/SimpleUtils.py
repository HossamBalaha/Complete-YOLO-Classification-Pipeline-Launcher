import json, os, shutil, random, time, yaml, sys, torch, hashlib, pickle, matplotlib

matplotlib.use("Agg")  # Use non-interactive backend for matplotlib.

import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
from matplotlib.patches import Patch
from typing import Optional, Dict, List, Tuple, Any
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, log_loss
from HMB.YOLOHelper import *
from HMB.ImagesHelper import *
from HMB.PerformanceMetrics import *
import HMB.StatisticalAnalysisHelper as sah
from HMB.Initializations import EnsureCUDAAvailable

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
  "yolo11n-cls.pt",
  "yolo11s-cls.pt",
  "yolo11m-cls.pt",
  "yolo11l-cls.pt",
  "yolo11x-cls.pt",
]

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


def LoadModelsList(filePath: str):
  '''Load a list of model names from a JSON or YAML file.
  Supports these shapes:
    - ["yolo11n-cls.pt", "yolo11s-cls.pt", "yolo11m-cls.pt"].
    - {"models": [ ... ]}.
    - [{"model": "yolo11n-cls.pt"}, {"name": "yolo11s-cls.pt"}].
  Returns a list of strings or None if loading failed.
  '''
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


def DiscoverRunDirs(projectDir: Path, subset: str) -> List[Path]:
  '''Discover experiment run directories under the project folder.

  This function is more permissive than before: it will look for runs not only
  at the project root but also inside Step* subfolders (e.g. Step1/RunName)
  and inside Tuning folders at any depth. A run directory is identified by
  the presence of an `args.yaml`, a `weights/` folder or any `.pt` file.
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
  '''Pick best.pt if present, else last.pt, else any .pt under weights/.'''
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
  '''Load Ultralytics args.yaml from the run directory if present.'''
  argsPath = runDir / "args.yaml"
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
