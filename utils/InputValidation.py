import sys, shutil
from pathlib import Path
from utils.Utils import DiscoverRunDirs, SUPPORTED_CAM_TYPES

DEFAULT_COMPRESSION_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
DEFAULT_ROBUSTNESS_LEVELS = [0.1, 0.2, 0.3, 10, 20, 30, 40, 50]
ALL_COMPRESSION_METHODS = ["jit", "onnx", "pruneUnstructured", "dynamic"]
ALL_PERTURBATIONS = [
  "gaussian", "brightness", "jpeg", "speckle", "saltPepper", "contrast", "shotNoise",
  "motionBlur", "downscale", "occlusion", "colorJitter", "fog", "snow", "spatter",
  "glassBlur", "pixelate", "saturate", "zoomBlur", "shadow",
]
ALL_DRIFT_METRICS = ["psi", "jsd", "kl"]
DEFAULT_DRIFT_THRESHOLDS = [0.05, 0.1, 0.2, 0.25, 0.3, 0.5]
DEFAULT_MODEL_CALIBRATION_METHODS = ["temperature", "platt", "isotonic", "histogram", "beta", "none"]


def ValidateProject(projectDir):
  projectDir = Path(projectDir)
  if (not projectDir.exists()):
    print(f"ERROR: Specified project directory does not exist: {projectDir}")
    sys.exit(1)
  if (not projectDir.is_dir()):
    print(f"ERROR: Specified project path is not a directory: {projectDir}")
    sys.exit(1)
  return projectDir


def ValidatePredictions(predictionsFile):
  predictionsFile = Path(predictionsFile)
  if (not predictionsFile.exists()):
    print(f"ERROR: Specified predictions file does not exist: {predictionsFile}")
    sys.exit(1)
  if (not predictionsFile.is_file()):
    print(f"ERROR: Specified predictions path is not a file: {predictionsFile}")
    sys.exit(1)
  return predictionsFile


def ValidateInputDir(inputDir):
  inputDir = Path(inputDir)
  if (not inputDir.exists()):
    print(f"ERROR: Specified input directory does not exist: {inputDir}")
    sys.exit(1)
  if (not inputDir.is_dir()):
    print(f"ERROR: Specified input path is not a directory: {inputDir}")
    sys.exit(1)
  return inputDir


def ValidateDatasetDir(datasetDir):
  datasetDir = Path(datasetDir)
  if (not datasetDir.exists()):
    print(f"ERROR: Specified dataset directory does not exist: {datasetDir}")
    sys.exit(1)
  if (not datasetDir.is_dir()):
    print(f"ERROR: Specified dataset path is not a directory: {datasetDir}")
    sys.exit(1)
  return datasetDir


def ValidateRuns(projectDir, modelPath, weightsPath=None, stepName="Step1-Training", dynamicSteps=True):
  # Determine runs to operate on. If a specific model file was provided and exists, use it.
  modelPath = Path(modelPath) if (modelPath) else None
  weightsPath = Path(weightsPath) if (weightsPath) else None

  # Adjust step name if dynamic steps are enabled and model/weights path indicates a different step.
  if (dynamicSteps):
    if (
      (modelPath is not None and "Step1" in str(modelPath)) or
      (weightsPath is not None and "Step1" in str(weightsPath))
    ):
      stepName = "Step1-Training"
    elif (
      (modelPath is not None and "Step4" in str(modelPath)) or
      (weightsPath is not None and "Step4" in str(weightsPath))
    ):
      stepName = "Step4-MultiTrial"

  if (((modelPath is None) or (not modelPath.exists())) and ((weightsPath is None) or (not weightsPath.exists()))):
    print("No specific model or weights file provided; discovering all runs under project directory.")
    print("Attempting to work on all runs under the project directory instead.")
    runs = DiscoverRunDirs(projectDir / stepName)
    print(f"Found {len(runs)} run(s) under project directory.")
  elif (modelPath is not None):
    if (modelPath.is_file()):
      print("Model weights file found.")
      print(f"Using specified model weights file: {modelPath}")
    else:
      print("Model path is a directory.")
      print(f"Using specified weights directory to discover runs: {modelPath}")
    runs = [modelPath]
  elif (weightsPath is not None):
    print("Weights path is a directory.")
    print(f"Using specified weights directory to discover runs: {weightsPath}")
    runs = [weightsPath]
  else:
    print(f"ERROR: Specified model path is neither a file nor a directory: {modelPath}")
    sys.exit(1)

  return runs, modelPath


def ValidateCreateStorageDir(projectDir, run, stepName="Step1", cleanFirst=False):
  # Store under StepX and name of the run.
  # if (modelPath is None and weightsPath is None):
  #   storeDir = projectDir / stepName / run.name
  # elif (modelPath.is_file() or (weightsPath is not None and weightsPath.is_file())):
  #   # Experiment_BS32/Step1/Tuning/yolov8s-cls_VeryLowLR/weights/best.pt
  #   # We want: yolov8s-cls_VeryLowLR
  #   # Another example:
  #   # Experiment_BS32/Step4/Trial_009/training/weights/best.pt
  #   # We want: Trial_009
  #   temp = run
  #   tempName = str(temp.name).lower().strip()
  #   while ("weights" in tempName or "training" in tempName or tempName.endswith(".pt")):
  #     temp = temp.parent
  #   storeDir = projectDir / stepName / temp.name
  # else:
  temp = Path(run)
  tempName = str(temp.name).lower().strip()
  while ("weights" in tempName or "training" in tempName or tempName.endswith(".pt")):
    temp = temp.parent
    tempName = str(temp.name).lower().strip()
  storeDir = projectDir / stepName / temp.name
  if (cleanFirst and storeDir.exists()):
    print(f"Cleaning existing output directory: {storeDir}", flush=True)
    shutil.rmtree(storeDir)

  storeDir.mkdir(parents=True, exist_ok=True)
  print(f"Output directory for this run: {storeDir}", flush=True)
  return storeDir


def ValidateDPI(dpi):
  try:
    dpi = int(dpi)
    if (dpi <= 0):
      print(f"ERROR: DPI must be a positive integer; defaulting to 100.")
      dpi = 100
  except Exception as e:
    print(f"ERROR: Unable to parse DPI '{dpi}': {e}; defaulting to 100.")
    dpi = 100
  print(f"Using DPI: {dpi}")
  return dpi


def ValidateMaxSamples(maxSamples):
  try:
    maxSamples = int(maxSamples)
    if (maxSamples <= 0):
      print(f"ERROR: maxSamples must be a positive integer; defaulting to 1000.")
      maxSamples = 1000
  except Exception as e:
    print(f"ERROR: Unable to parse maxSamples '{maxSamples}': {e}; defaulting to 1000.")
    maxSamples = 1000
  print(f"Using max samples: {maxSamples}")
  return maxSamples


def ValidateCSV(csvPath):
  csvPath = Path(csvPath)
  if (not csvPath.exists()):
    print(f"ERROR: Specified CSV file does not exist: {csvPath}")
    sys.exit(1)
  if (not csvPath.is_file()):
    print(f"ERROR: Specified CSV path is not a file: {csvPath}")
    sys.exit(1)
  if (csvPath.suffix.lower() != ".csv"):
    print(f"ERROR: Specified file is not a CSV file: {csvPath}")
    sys.exit(1)
  return csvPath


def ValidateFigureSize(figureSizeStr):
  try:
    widthStr, heightStr = figureSizeStr.split("x")
    width = float(widthStr.strip())
    height = float(heightStr.strip())
    if (width <= 0.0 or height <= 0.0):
      print(f"ERROR: Figure dimensions must be positive numbers; defaulting to (8.0x6.0).")
      width, height = 8.0, 6.0
  except Exception as e:
    print(f"ERROR: Unable to parse figure size '{figureSizeStr}': {e}; defaulting to (8.0x6.0).")
    width, height = 8.0, 6.0
  print(f"Using figure size: ({width}, {height})")
  return (width, height)


def ValidatePreSplitNames(preSplitNames):
  names = [name.strip() for name in preSplitNames.split(",") if (name.strip())]
  if (not names):
    print("ERROR: No valid pre-split names provided; defaulting to empty list.")
    names = []
  print(f"Using pre-split names: {names}")
  return names


def ValidateSplitsRatios(splits):
  total = sum(splits.values())
  if (not abs(total - 1.0) < 1e-6):
    print(f"ERROR: Provided splits do not sum to 1.0 (sum={total}). Provided splits: {splits}")
    sys.exit(1)
  return splits


def ValidateValidationFraction(valFraction):
  try:
    valFraction = float(valFraction)
    if (valFraction < 0.0 or valFraction > 1.0):
      print(f"ERROR: Validation fraction must be in range [0.0, 1.0]; defaulting to 0.2.")
      valFraction = 0.2
  except Exception as e:
    print(f"ERROR: Unable to parse validation fraction '{valFraction}': {e}; defaulting to 0.2.")
    valFraction = 0.2
  print(f"Using validation fraction: {valFraction}")
  return valFraction


def ValidateStep5CamTechniques(techsStr):
  techsStr = techsStr.lower().strip()
  if ("all" in techsStr or len(techsStr) == 0):
    techs = SUPPORTED_CAM_TYPES
  else:
    techs = [t.strip() for t in techsStr.split(",")]

  validatedTechs = []
  for t in techs:
    if (t in SUPPORTED_CAM_TYPES):
      validatedTechs.append(t)
    else:
      print(f"Warning: requested technique " + str(t) + " is not supported and will be skipped.")

  if (not validatedTechs):
    print("ERROR: No valid explainability techniques requested.")
    sys.exit(1)

  return validatedTechs


def ValidateStep6Perturbations(perturbations):
  # Parse perturbations argument and fallback to all if parsing fails.
  try:
    # Check if the user requested all perturbations.
    if ("all" in perturbations.lower().strip()):
      perturbations = ALL_PERTURBATIONS
    else:
      perturbations = [p.strip() for p in perturbations.split(",") if (p.strip())]
  except Exception:
    # Print an error when perturbation parsing fails.
    # Notify that perturbation parsing failed.
    print("ERROR: Unable to parse perturbations argument.")
    # Print the received raw perturbation string for debugging.
    # Show received perturbation input.
    print(f"Received: {perturbations}; will use all perturbations.")
    # Fallback to the default full list of perturbations.
    perturbations = ALL_PERTURBATIONS
  # Validate perturbations against the supported list without mutating the iterated list.
  validatedPerturbations = []
  for p in perturbations:
    if (p in ALL_PERTURBATIONS):
      validatedPerturbations.append(p)
    else:
      print(f"ERROR: Perturbation '{p}' is not recognized; will be omitted.")
  perturbations = validatedPerturbations
  # Announce which perturbations will be used.
  # Show the chosen perturbations.
  print(f"Using perturbations: {perturbations}")
  # Do not prepend a synthetic "baseline" here; the evaluation utility will compute a proper unperturbed baseline.
  return perturbations


def ValidateStep6Levels(levels):
  # Use args.levels (fix bug where "levels" was referenced before assignment)
  if ("all" in levels.lower().strip() or len(levels.strip()) == 0):
    levels = DEFAULT_ROBUSTNESS_LEVELS
  else:
    try:
      levels = [float(x) for x in levels.split(",")]
    except Exception as e:
      print(f"ERROR: Unable to parse levels from input '{levels}': {e}")
      print("Will use default levels instead.")
      levels = DEFAULT_ROBUSTNESS_LEVELS
  levels = sorted(list(set(levels)))  # Remove duplicates and sort.
  # Filter out-of-range levels without mutating the iterated list.
  validLevels = []
  for level in levels:
    if (level >= 0.0):
      validLevels.append(level)
    else:
      print(f"ERROR: Robustness level {level} is out of range [0.0, inf); will be omitted.")
  levels = validLevels
  print(f"Using robustness levels: {levels}")
  return levels


def ValidateStep7Levels(levels):
  # Use args.levels (fix bug where "levels" was referenced before assignment)
  if ("all" in levels.lower().strip() or len(levels.strip()) == 0):
    levels = DEFAULT_COMPRESSION_LEVELS
  else:
    try:
      levels = [float(x) for x in levels.split(",")]
    except Exception as e:
      print(f"ERROR: Unable to parse levels from input '{levels}': {e}")
      print("Will use default levels instead.")
      levels = DEFAULT_COMPRESSION_LEVELS
  levels = sorted(list(set(levels)))  # Remove duplicates and sort.
  # Filter out-of-range levels without mutating the iterated list.
  validLevels = []
  for level in levels:
    if (0.0 <= level <= 1.0):
      validLevels.append(level)
    else:
      print(f"ERROR: Compression level {level} is out of range [0.0, 1.0]; will be omitted.")
  levels = validLevels
  print(f"Using compression levels: {levels}")
  return levels


def ValidateStep7Methods(method):
  # Expand the request to the full method list when the user asks for all methods.
  if ("all" in method.lower().strip()):
    selectedMethods = list(ALL_COMPRESSION_METHODS)
  else:
    # Normalize the legacy "quantize" alias onto "dynamic" (both drive the same dynamic-quantization machinery downstream).
    requestedMethod = method.strip()
    if (requestedMethod.lower() == "quantize"):
      requestedMethod = "dynamic"
    selectedMethods = [requestedMethod]
  # Keep only the recognized methods without mutating the iterated list.
  validatedMethods = []
  for m in selectedMethods:
    if (m in ALL_COMPRESSION_METHODS):
      validatedMethods.append(m)
    else:
      print(f"ERROR: Compression method '{m}' is not recognized; will be omitted.")
  print(f"Using compression methods: {validatedMethods}")
  return validatedMethods


def ValidateStep11Metric(metric):
  if (metric is None):
    return None
  metric = metric.lower().strip()
  if (metric not in ALL_DRIFT_METRICS):
    print(f"ERROR: Drift metric '{metric}' is not recognized; defaulting to None.")
    metric = None
  return metric


def ValidateStep11Threshold(threshold):
  if (threshold is None):
    return None
  try:
    threshold = float(threshold)
    if (threshold < 0.0 or threshold > 1.0):
      print(f"ERROR: threshold must be in range [0.0, 1.0]; defaulting to None.")
      threshold = None
  except Exception as e:
    print(f"ERROR: Unable to parse threshold '{threshold}': {e}; defaulting to None.")
    threshold = None
  print(f"Using threshold: {threshold}")
  return threshold


def ValidationStep11Current(curPath):
  curPath = Path(curPath)
  if (not curPath.exists()):
    print(f"ERROR: Specified current predictions file does not exist: {curPath}")
    sys.exit(1)
  if (not curPath.is_file()):
    print(f"ERROR: Specified current predictions path is not a file: {curPath}")
    sys.exit(1)
  if (curPath.suffix.lower() != ".csv"):
    print(f"ERROR: Specified current predictions file is not a CSV file: {curPath}")
    sys.exit(1)
  return curPath


def ValidateStep12CalibrationMethod(methodsStr):
  if (methodsStr is not None):
    methodsStr = methodsStr.lower().strip()
    if ("all" in methodsStr or len(methodsStr) == 0):
      methods = DEFAULT_MODEL_CALIBRATION_METHODS
    else:
      try:
        methods = [m.strip() for m in methodsStr.split(",")]
      except Exception as e:
        print(f"ERROR: Unable to parse calibration methods from input '{methodsStr}': {e}")
        print("Will use default calibration methods instead.")
        methods = DEFAULT_MODEL_CALIBRATION_METHODS
  else:
    methods = DEFAULT_MODEL_CALIBRATION_METHODS

  validatedMethods = []
  for m in methods:
    if (m in DEFAULT_MODEL_CALIBRATION_METHODS):
      validatedMethods.append(m)
    else:
      print(f"Warning: requested calibration method " + str(m) + " is not supported and will be skipped.")

  if (not validatedMethods):
    print("ERROR: No valid model calibration methods requested.")
    sys.exit(1)

  return validatedMethods
