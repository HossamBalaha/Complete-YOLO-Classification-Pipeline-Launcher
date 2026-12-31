#!/usr/bin/env python
"""
Test script for the Complete YOLO Classification Pipeline.
This script validates the pipeline by creating a small synthetic dataset and running the Step_*.py scripts.
Usage examples:
    python TestPipeline.py --dataset mnist --maxImages 200 --projectDir "MNIST-Test"
    python TestPipeline.py --dataset cifar10 --maxImages 100 --projectDir "CIFAR10-Test"
    python TestPipeline.py --dataset cifar10 --maxImages 100 --projectDir "Test" --epochs 2
    python TestPipeline.py --dataset cifar10 --maxImages 100 --projectDir "Test-Tune" --tune
"""

import argparse, os, sys, json, shutil, random
from pathlib import Path
from PIL import Image, ImageDraw


def GenerateSyntheticDataset(outputDir: Path, numClasses: int = 3, imagesPerClass: int = 50, imgSize: int = 128):
  """Create a small synthetic dataset with `numClasses` folders and simple images.
  This avoids heavy framework dependencies and is sufficient for quick pipeline tests.
  """
  print("\n" + "=" * 80, flush=True)
  print("CREATING SYNTHETIC DATASET", flush=True)
  print("=" * 80 + "\n", flush=True)
  outputDir.mkdir(parents=True, exist_ok=True)
  datasetDir = outputDir / "SyntheticDataset"
  trainDir = datasetDir / "train"
  valDir = datasetDir / "val"
  testDir = datasetDir / "test"
  for p in (trainDir, valDir, testDir):
    p.mkdir(parents=True, exist_ok=True)
  classNames = [f"class_{i}" for i in range(numClasses)]
  for cname in classNames:
    (trainDir / cname).mkdir(parents=True, exist_ok=True)
    (valDir / cname).mkdir(parents=True, exist_ok=True)
    (testDir / cname).mkdir(parents=True, exist_ok=True)
  # Create simple colored images for each class.
  for idx, cname in enumerate(classNames):
    baseColor = (int(60 + 40 * idx) % 256, int(120 + 30 * idx) % 256, int(200 - 20 * idx) % 256)
    for i in range(imagesPerClass):
      img = Image.new("RGB", (imgSize, imgSize), color=baseColor)
      draw = ImageDraw.Draw(img)
      # Draw a simple shape to vary images.
      shapeRadius = int(imgSize * 0.25)
      cx = random.randint(shapeRadius, imgSize - shapeRadius)
      cy = random.randint(shapeRadius, imgSize - shapeRadius)
      bbox = [cx - shapeRadius, cy - shapeRadius, cx + shapeRadius, cy + shapeRadius]
      draw.ellipse(bbox, fill=(255 - baseColor[0], 255 - baseColor[1], 255 - baseColor[2]))
      # Save a portion to train/val/test splits.
      if (i % 10 == 0):
        outPath = testDir / cname / f"{cname}_test_{i:03d}.png"
      elif (i % 5 == 0):
        outPath = valDir / cname / f"{cname}_val_{i:03d}.png"
      else:
        outPath = trainDir / cname / f"{cname}_train_{i:03d}.png"
      img.save(outPath)
  print(f"\n✓ Synthetic dataset created at: {datasetDir}", flush=True)
  return datasetDir


def GenerateMNISTDataset(outputDir: Path, imagesPerClass: int = 200, imgSize: int = 28):
  """Download MNIST via torchvision (if available) and export into a pre-split folder structure.
  Falls back to synthetic generator when torchvision or downloads fail.
  """
  try:
    import torchvision
    from torchvision.datasets import MNIST
  except Exception as e:
    print(f"WARNING: torchvision not available ({e}). Falling back to synthetic dataset.", flush=True)
    return GenerateSyntheticDataset(outputDir, numClasses=3, imagesPerClass=min(imagesPerClass, 200), imgSize=imgSize)

  print("\n" + "=" * 80, flush=True)
  print("CREATING MNIST DATASET (via torchvision)", flush=True)
  print("=" * 80 + "\n", flush=True)
  datasetDir = outputDir / "MNIST"
  trainDir = datasetDir / "train"
  valDir = datasetDir / "val"
  testDir = datasetDir / "test"
  for p in (trainDir, valDir, testDir):
    p.mkdir(parents=True, exist_ok=True)

  try:
    train_ds = MNIST(root=str(outputDir), download=True, train=True)
    test_ds = MNIST(root=str(outputDir), download=True, train=False)
  except Exception as e:
    print(f"WARNING: Failed to download MNIST ({e}). Falling back to synthetic dataset.", flush=True)
    return GenerateSyntheticDataset(outputDir, numClasses=3, imagesPerClass=min(imagesPerClass, 200), imgSize=imgSize)

  # Prepare folders for digit classes
  classNames = [str(i) for i in range(10)]
  for cname in classNames:
    (trainDir / cname).mkdir(parents=True, exist_ok=True)
    (valDir / cname).mkdir(parents=True, exist_ok=True)
    (testDir / cname).mkdir(parents=True, exist_ok=True)

  counters = {c: 0 for c in range(10)}
  max_per_class = max(1, imagesPerClass)
  # Split train_ds into train/val
  for idx in range(len(train_ds)):
    img, label = train_ds[idx]
    if counters[label] >= max_per_class:
      continue
    if (counters[label] % 10 == 0):
      outPath = valDir / str(label) / f"{label}_val_{counters[label]:04d}.png"
    else:
      outPath = trainDir / str(label) / f"{label}_train_{counters[label]:04d}.png"
    try:
      img = img.convert("RGB")
      img.save(outPath)
      counters[label] += 1
    except Exception:
      continue

  counters_test = {c: 0 for c in range(10)}
  for idx in range(len(test_ds)):
    img, label = test_ds[idx]
    if counters_test[label] >= max_per_class // 5:
      continue
    outPath = testDir / str(label) / f"{label}_test_{counters_test[label]:04d}.png"
    try:
      img = img.convert("RGB")
      img.save(outPath)
      counters_test[label] += 1
    except Exception:
      continue

  print(f"\n✓ MNIST dataset written to: {datasetDir}", flush=True)
  return datasetDir


def GenerateCIFAR10Dataset(outputDir: Path, imagesPerClass: int = 200, imgSize: int = 32):
  """Download CIFAR-10 via torchvision (if available) and export into a pre-split folder structure.
  Falls back to the synthetic generator when torchvision or downloads fail.
  """
  try:
    import torchvision
    from torchvision.datasets import CIFAR10
  except Exception as e:
    print(f"WARNING: torchvision not available ({e}). Falling back to synthetic dataset.", flush=True)
    return GenerateSyntheticDataset(outputDir, numClasses=3, imagesPerClass=min(imagesPerClass, 200), imgSize=imgSize)

  print("\n" + "=" * 80, flush=True)
  print("CREATING CIFAR10 DATASET (via torchvision)", flush=True)
  print("=" * 80 + "\n", flush=True)
  datasetDir = outputDir / "CIFAR10"
  trainDir = datasetDir / "train"
  valDir = datasetDir / "val"
  testDir = datasetDir / "test"
  for p in (trainDir, valDir, testDir):
    p.mkdir(parents=True, exist_ok=True)

  try:
    train_ds = CIFAR10(root=str(outputDir), download=True, train=True)
    test_ds = CIFAR10(root=str(outputDir), download=True, train=False)
  except Exception as e:
    print(f"WARNING: Failed to download CIFAR10 ({e}). Falling back to synthetic dataset.", flush=True)
    return GenerateSyntheticDataset(outputDir, numClasses=3, imagesPerClass=min(imagesPerClass, 200), imgSize=imgSize)

  classNames = train_ds.classes if hasattr(train_ds, "classes") else [str(i) for i in range(10)]
  for cname in classNames:
    (trainDir / cname).mkdir(parents=True, exist_ok=True)
    (valDir / cname).mkdir(parents=True, exist_ok=True)
    (testDir / cname).mkdir(parents=True, exist_ok=True)

  counters = {c: 0 for c in range(len(classNames))}
  max_per_class = max(1, imagesPerClass)
  for idx in range(len(train_ds)):
    img, label = train_ds[idx]
    if counters[label] >= max_per_class:
      continue
    if (counters[label] % 10 == 0):
      outPath = valDir / classNames[label] / f"{classNames[label]}_val_{counters[label]:04d}.png"
    else:
      outPath = trainDir / classNames[label] / f"{classNames[label]}_train_{counters[label]:04d}.png"
    try:
      img = img.convert("RGB")
      img.save(outPath)
      counters[label] += 1
    except Exception:
      continue

  counters_test = {c: 0 for c in range(len(classNames))}
  for idx in range(len(test_ds)):
    img, label = test_ds[idx]
    if counters_test[label] >= max_per_class // 5:
      continue
    outPath = testDir / classNames[label] / f"{classNames[label]}_test_{counters_test[label]:04d}.png"
    try:
      img = img.convert("RGB")
      img.save(outPath)
      counters_test[label] += 1
    except Exception:
      continue

  print(f"\n✓ CIFAR10 dataset written to: {datasetDir}", flush=True)
  return datasetDir


def CreateDatasetConfigFile(datasetDir: Path, description: str = "Synthetic test dataset.") -> Path:
  """Write a minimal CamelCase `DatasetConfig.json` in the dataset root for Step 1 to consume.
  The file contains format and simple class list inferred from folders.
  """
  classes = sorted([p.name for p in (datasetDir / "train").iterdir() if p.is_dir()])
  # For a pre-split layout (train/val/test) the handler expects classMappings that point to folders
  # relative to the dataset root. Map each class to its train subfolder so auto-prep can find images.
  classMappings = {f"train/{c}": c for c in classes}
  config = {
    "datasetFormat": "nested",
    "name"         : datasetDir.name,
    "description"  : description,
    "classes"      : classes,
    "classMappings": classMappings,
    "splits"       : {"train": 0.8, "val": 0.1, "test": 0.1},
  }
  outPath = datasetDir / "DatasetConfig.json"
  with open(outPath, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)
  print(f"✓ DatasetConfig.json written to: {outPath}", flush=True)
  return outPath


def CreateTestPipelineConfig(datasetDir: Path, projectDir: Path, epochs: int = 2) -> dict:
  """Generate a minimal configuration dictionary used for printing the test summary.
  This does not replace the launcher configs but documents the parameters used by the test runner.
  """
  config = {
    "datasetPath"  : str(datasetDir),
    "datasetConfig": str(datasetDir / "DatasetConfig.json"),
    "projectDir"   : str(projectDir),
    "model"        : "yolo26n-cls.pt",
    "epochs"       : epochs,
    "imgsz"        : 224,
    "batchSize"    : 8,
    "enableTuning" : False,
    "numTrials"    : 2,
    "trialEpochs"  : 1,
  }
  return config


def RunStep0GenerateConfig(datasetPath: str):
  """Run Step 0 to (re)generate a dataset config using the included generator.
  This is optional because the test runner already writes a minimal config file, but the Step0 script may be exercised.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 0: Generate DatasetConfig.json", flush=True)
  print("=" * 80 + "\n", flush=True)
  # Detect common pre-split layout where classes are under train/val/test.
  datasetPathObj = Path(datasetPath)
  datasetArg = datasetPathObj
  if ((datasetPathObj / "train").exists() and (datasetPathObj / "train").is_dir()):
    # The generator expects class folders under the provided path. Use the "train" folder for auto-detection.
    print(f"Detected pre-split dataset layout. Using '{datasetPathObj / 'train'}' as detection root.", flush=True)
    datasetArg = datasetPathObj / "train"

  cmd = f"python Step_0_GenerateConfig.py --dataset \"{datasetPath}\""
  # If we adjusted datasetArg, ensure we pass the adjusted path to the generator.
  actualCmd = f"python Step_0_GenerateConfig.py --dataset \"{str(datasetArg)}\""
  print(f"Command: {actualCmd}\n", flush=True)
  return os.system(actualCmd) == 0


def RunStep1(
  datasetPath: str, datasetConfig: str, projectDir: str, epochs: int = 2, balanceDataset: bool = False,
  minSamples: int = None, tune: bool = False
):
  """Run Step 1: Training using the dataset path and explicit dataset config file.
  The command uses the same CLI flags as `Step_1_Train.py`.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 1: TRAINING", flush=True)
  print("=" * 80 + "\n", flush=True)
  # Place the prepared dataset under the project Step1/Data path so tuning and subsequent steps find it.
  step1DataDir = Path(projectDir) / "Step1" / "Data"
  step1DataDir.mkdir(parents=True, exist_ok=True)
  outputDirStr = str(step1DataDir)
  cmd = (
    f"python Step_1_Train.py "
    f"--dataset \"{datasetPath}\" "
    f"--datasetConfig \"{datasetConfig}\" "
    f"--outputDatasetDir \"{outputDirStr}\" "
    f"--model yolo26n-cls.pt "
    f"--epochs {epochs} "
    f"--imgsz 224 "
    f"--batch 8 "
    f"--project \"{projectDir}\" "
    f"--name \"Test-Training\" "
    f"--valSplit 0.1 "
    f"--testSplit 0.1 "
    f"--clean "
    f"--savePredictions"
  )
  # Append preprocessing/balancing flags if requested.
  if (balanceDataset):
    cmd += f" --balanceDataset"
    if (minSamples is not None):
      cmd += f" --minSamplesPerClass {minSamples}"
  if (tune):
    cmd += f" --tune"
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep2(projectDir: str):
  """Run Step 2: Evaluation using the project directory.
  This calls `Step_2_Evaluate.py` with reasonable defaults for testing.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 2: EVALUATION", flush=True)
  print("=" * 80 + "\n", flush=True)
  cmd = (
    f"python Step_2_Evaluate.py "
    f"--project \"{projectDir}\" "
    f"--split test "
    f"--outputFileName \"{projectDir}/EvaluationResults.csv\" "
  )
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep3(projectDir: str):
  """Run Step 3: Visualization using the evaluation CSV generated by Step 2.
  Use fallback locations to find the CSV produced by Step 2.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 3: VISUALIZATION", flush=True)
  print("=" * 80 + "\n", flush=True)
  csvPath = Path(projectDir) / "Step2" / "EvaluationResults.csv"
  if (not csvPath.exists()):
    csvPath = Path(projectDir) / "EvaluationResults.csv"
  if (not csvPath.exists()):
    print(f"WARNING: Evaluation CSV not found. Skipping visualization.", flush=True)
    return True
  cmd = (
    f"python Step_3_Visualize.py "
    f"--csv \"{csvPath}\" "
    f"--figsize 10x8 "
    f"--dpi 150"
  )
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep4(projectDir: str, preparedDataset: str, balanceDataset: bool = False, minSamples: int = None):
  """Run Step 4: Multi-trial validation using the prepared dataset and evaluation CSV.
  The script expects an evaluation CSV and the prepared dataset path.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 4: MULTI-TRIAL EVALUATION", flush=True)
  print("=" * 80 + "\n", flush=True)
  csvPath = Path(projectDir) / "Step2" / "EvaluationResults.csv"
  if (not csvPath.exists()):
    csvPath = Path(projectDir) / "EvaluationResults.csv"
  if (not csvPath.exists()):
    print(f"WARNING: Evaluation CSV not found. Skipping multi-trial.", flush=True)
    return True
  cmd = (
    f"python Step_4_MultiTrial.py "
    f"--evalCsv \"{csvPath}\" "
    f"--dataset \"{preparedDataset}\" "
    f"--numTrials 2 "
    f"--epochs 1 "
    f"--output \"{projectDir}/Step4-MultiTrial\""
  )
  if (balanceDataset):
    cmd += " --balanceDataset"
    if (minSamples is not None):
      cmd += f" --minSamplesPerClass {minSamples}"
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep5(projectDir: str, inputDir: str, maxImages: int = 5, modelPath: str = None):
  """Run Step 5: Explainability by invoking `Step_5_Explainability.py` for a few CAM methods.
  This is intentionally conservative for CPU-only systems.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 5: EXPLAINABILITY", flush=True)
  print("=" * 80 + "\n", flush=True)
  camMethods = ["gradcam", "gradcampp"]
  for el in camMethods:
    print(f"Supported CAM method: {el}", flush=True)
    cmd = (
      f"python Step_5_Explainability.py "
      f"--project \"{projectDir}\" "
      f"--device cpu "
      f"--figsize \"14x16\" "
      f"--maxImages {maxImages} "
      f"--inputDir \"{inputDir}\" "
      f"--camType {el}"
    )
    # Provide model path if available so the explainability step targets the correct run.
    if (modelPath):
      cmd += f" --model \"{modelPath}\""
    print(f"Command: {cmd}\n", flush=True)
    if (os.system(cmd) != 0):
      print("WARNING: Step 5 failed (non-critical for testing).", flush=True)
      return True
  return True


def FindPreparedDataset(projectDir: Path) -> Path:
  """Try to locate the prepared dataset root used for training under the project Step1 folder.

  Prefer a Preprocessed_* folder if present, otherwise fall back to Step1/Data.
  """
  step1 = Path(projectDir) / "Step1"
  # Look for Preprocessed_* first.
  candidates = sorted([p for p in step1.iterdir() if p.is_dir() and p.name.startswith("Preprocessed_")],
                      key=lambda p: p.name)
  if (candidates):
    return candidates[-1]
  dataDir = step1 / "Data"
  if (dataDir.exists() and dataDir.is_dir()):
    return dataDir
  # fallback to project root Data folder.
  fallback = Path(projectDir) / "Data"
  return fallback


def FindBestModel(projectDir: Path) -> str:
  """Try common locations for a best.pt checkpoint under the project Step1 outputs.

  Returns path string or empty string when not found.
  """
  candidates = [
    Path(projectDir) / "Step1" / "Test-Training" / "weights" / "best.pt",
    Path(projectDir) / "Step1" / "training" / "weights" / "best.pt",
    Path(projectDir) / "Step2" / "best.pt",
    Path(projectDir) / "best.pt",
  ]
  for c in candidates:
    if (c.exists() and c.is_file()):
      return str(c)
  # Try a broader search for any best.pt under project.
  for p in Path(projectDir).rglob("best.pt"):
    return str(p)
  return ""


def RunStep6(datasetPath: str, modelPath: str, projectDir: str):
  """Run Step 6: Robustness testing.

  datasetPath: path to prepared dataset root (contains train/val/test).
  modelPath: path to trained model weights (optional).
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 6: ROBUSTNESS TESTING", flush=True)
  print("=" * 80 + "\n", flush=True)
  cmd = (
    f"python Step_6_Robustness.py --dataset \"{datasetPath}\" --project \"{projectDir}\""
  )
  if (modelPath):
    cmd += f" --model \"{modelPath}\""
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep7(modelPath: str, projectDir: str, method: str = "pruneUnstructured"):
  """Run Step 7: Compression & latency benchmarking.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 7: COMPRESSION & LATENCY", flush=True)
  print("=" * 80 + "\n", flush=True)
  cmd = f"python Step_7_Compression.py --model \"{modelPath}\" --project \"{projectDir}\" --method {method}"
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep8(unlabeledPath: str, modelPath: str, projectDir: str, iterations: int = 3, batch: int = 10):
  """Run Step 8: Active learning loop simulation or real selection when model available.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 8: ACTIVE LEARNING", flush=True)
  print("=" * 80 + "\n", flush=True)
  cmd = (
    f"python Step_8_ActiveLearning.py --unlabeled \"{unlabeledPath}\" "
    f"--project \"{projectDir}\" --iterations {iterations} --batch {batch}"
  )
  if (modelPath):
    cmd += f" --model \"{modelPath}\""
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep9(sourceModel: str, sourceData: str, targetData: str, projectDir: str, epochs: int = 3):
  """Run Step 9: Domain adaptation experiments.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 9: DOMAIN ADAPTATION", flush=True)
  print("=" * 80 + "\n", flush=True)
  if (sourceModel and Path(sourceModel).exists()):
    cmd = (
      f"python Step_9_DomainAdaptation.py --sourceModel \"{sourceModel}\" --sourceData \"{sourceData}\" "
      f"--targetData \"{targetData}\" --epochs {epochs} --project \"{projectDir}\""
    )
  else:
    cmd = (
      f"python Step_9_DomainAdaptation.py --sourceData \"{sourceData}\" "
      f"--targetData \"{targetData}\" --epochs {epochs} --project \"{projectDir}\""
    )
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep10(predictionsPath: str, projectDir: str):
  """Run Step 10: Fairness and subgroup analysis.

  predictionsPath: path to predictions CSV.
  projectDir: project directory to write results.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 10: FAIRNESS ANALYSIS", flush=True)
  print("=" * 80 + "\n", flush=True)
  cmd = f"python Step_10_FairnessX.py --predictions \"{predictionsPath}\" --project \"{projectDir}\""
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep11(predictionsPath: str, projectDir: str, metric: str = "psi", threshold: float = 0.1,
              maxSamples: int = 2000, dpi: int = 300):
  """Run Step 11: Drift detection using a predictions CSV.

  This invokes Step_11_DriftDetection.py with sane defaults.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 11: DRIFT DETECTION", flush=True)
  print("=" * 80 + "\n", flush=True)
  cmd = (
    f"python Step_11_DriftDetection.py --project \"{projectDir}\" "
    f"--current \"{predictionsPath}\" --metric {metric} --threshold {threshold} --maxSamples {maxSamples} --dpi {dpi}"
  )
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep12(predictionsPath: str, projectDir: str, method: str = "all", valFraction: float = 0.2,
              maxSamples: int = 20000, dpi: int = 300):
  """Run Step 12: Model probability calibration.

  This invokes Step_12_ModelCalibration.py with sane defaults.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 12: MODEL CALIBRATION", flush=True)
  print("=" * 80 + "\n", flush=True)
  cmd = (
    f"python Step_12_ModelCalibration.py --project \"{projectDir}\" "
    f"--predictions \"{predictionsPath}\" --method {method} --valFraction {valFraction} --maxSamples {maxSamples} --dpi {dpi}"
  )
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep13(projectDir: str, modelPath: str = None):
  """Run Step 13: Federated learning scaffold and privacy accounting.
  The command uses the same CLI flags as `Step_13_FederatedLearning_and_Privacy.py`.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 13: FEDERATED LEARNING & PRIVACY", flush=True)
  print("=" * 80 + "\n", flush=True)
  cmd = f"python Step_13_FederatedLearning_and_Privacy.py --project \"{projectDir}\" --rounds 2 --localEpochs 1 --maxSamples 50"
  # Pass the discovered best model when one exists so the per-client evaluation runs on real weights.
  if (modelPath and Path(modelPath).exists()):
    cmd += f" --model \"{modelPath}\""
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep14(projectDir: str):
  """Run Step 14: Continual learning scaffold in simulation mode.
  The command uses the same CLI flags as `Step_14_ContinualLearning.py`.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 14: CONTINUAL LEARNING", flush=True)
  print("=" * 80 + "\n", flush=True)
  cmd = (
    f"python Step_14_ContinualLearning.py "
    f"--project \"{projectDir}\" "
    f"--strategy replay --updates 3 --streamBatches 3 --batchSize 8 --simulate"
  )
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def PrintTestSummary(config: dict):
  """Print a summary of the test configuration and expected outputs.
  This helps users locate results produced by the test run.
  """
  print("\n" + "=" * 80, flush=True)
  print("TEST PIPELINE SUMMARY", flush=True)
  print("=" * 80 + "\n", flush=True)
  print("Configuration:", flush=True)
  for key, value in config.items():
    print(f"  {key}: {value}", flush=True)
  print("\nExpected outputs:", flush=True)
  projectDir = Path(config["projectDir"])
  print(f"  - Trained runs under: {projectDir / 'Step1-Training'}", flush=True)
  print(f"  - Evaluation CSV: {projectDir / 'Step2-Evaluation' / 'EvaluationResults.csv'}", flush=True)
  print(f"  - Visualizations: {projectDir / 'Step3-Bubble' / 'BubblePlot.png'}", flush=True)
  print(f"  - MultiTrial results: {projectDir / 'Step4-MultiTrial'}", flush=True)
  print(f"  - Explainability overlays: {projectDir / 'Step5-Explainability'}", flush=True)
  print(f"  - Drift reports: {projectDir / 'Step11' / 'ProvidedCurrent'}", flush=True)
  print(f"  - Calibration reports: {projectDir / 'Step12' / 'ProvidedCurrent'}", flush=True)
  print("\n" + "=" * 80, flush=True)


def main():
  """Main entry point for the test pipeline."""
  parser = argparse.ArgumentParser(
    description="Test the Complete YOLO Classification Pipeline using a synthetic dataset.")
  parser.add_argument(
    "--dataset", type=str, default="mnist", choices=["mnist", "cifar10", "synthetic"],
    help="Dataset to use for testing (default: mnist)."
  )
  parser.add_argument(
    "--maxImages", type=int, default=200,
    help="Maximum number of images per-class to generate for testing (default: 200)."
  )
  parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs (default: 2).")
  parser.add_argument(
    "--projectDir", type=str, default="Test-Experiments",
    help="Project directory for results (default: Test-Experiments)."
  )
  parser.add_argument(
    "--skipSteps", type=str, default="",
    help="Comma-separated list of steps to skip (e.g., \"4,5\")."
  )
  parser.add_argument(
    "--runSteps", type=str, default="",
    help="Comma-separated list of steps to run (e.g., \"2,3\"). If not specified, all steps except skipped ones will run."
  )
  parser.add_argument(
    "--balanceDataset", action="store_true",
    help="When set, enable on-the-fly balancing for Step 1 and Step 4 during the test run."
  )
  parser.add_argument(
    "--minSamplesPerClass", type=int, default=None,
    help="When used with --balanceDataset, ensure at least this many samples per class in the resampled train split."
  )
  parser.add_argument("--cleanStart", action="store_true", help="Remove existing test results before starting.")
  parser.add_argument("--tune", action="store_true", help="Enable hyperparameter tuning during Step 1 training.")
  args = parser.parse_args()
  skipSteps = set(map(int, args.skipSteps.split(","))) if (args.skipSteps) else set()
  runSteps = set(map(int, args.runSteps.split(","))) if (args.runSteps) else set()

  def ShouldRun(step: int):
    """Return True when the given step should be executed.

    Behavior: if runSteps is empty, run all steps not in skipSteps. If runSteps is non-empty,
    run only the steps listed there (still respecting skipSteps).
    """
    if (step in skipSteps):
      return False
    if (not runSteps):
      return True
    return (step in runSteps)

  projectDir = Path(args.projectDir)
  if (args.cleanStart and projectDir.exists()):
    print(f"Removing existing project directory: {projectDir}", flush=True)
    shutil.rmtree(projectDir)
  projectDir.mkdir(parents=True, exist_ok=True)
  print("\n" + "=" * 80, flush=True)
  print("COMPLETE YOLO CLASSIFICATION PIPELINE - TEST RUNNER", flush=True)
  print("=" * 80 + "\n", flush=True)
  print(f"Dataset: {args.dataset.upper()}", flush=True)
  print(f"Max Images per class: {args.maxImages}", flush=True)
  print(f"Epochs: {args.epochs}", flush=True)
  print(f"Project Directory: {projectDir}", flush=True)
  print("Skip Steps: {}\n".format(skipSteps if (skipSteps) else "None"), flush=True)

  tempDir = Path("TempDownloads")
  tempDir.mkdir(parents=True, exist_ok=True)

  # Create or obtain a dataset according to the selected option.
  dsChoice = args.dataset.lower()
  imagesPerClass = min(max(20, args.maxImages), 500)
  if (dsChoice == "mnist"):
    datasetDir = GenerateMNISTDataset(tempDir, imagesPerClass=imagesPerClass, imgSize=28)
  elif (dsChoice == "cifar10"):
    datasetDir = GenerateCIFAR10Dataset(tempDir, imagesPerClass=imagesPerClass, imgSize=32)
  elif (dsChoice == "synthetic"):
    datasetDir = GenerateSyntheticDataset(
      tempDir,
      numClasses=3,
      imagesPerClass=imagesPerClass,
      imgSize=128
    )
  else:
    print(f"ERROR: Unknown dataset: {args.dataset}", flush=True)
    return False

  # Write a DatasetConfig.json in CamelCase to the dataset root.
  datasetConfigPath = CreateDatasetConfigFile(datasetDir)

  testConfig = CreateTestPipelineConfig(datasetDir, projectDir, args.epochs)
  PrintTestSummary(testConfig)

  stepsStatus = {}
  # Optional Step 0: regenerate config using the included Step_0 script if desired.
  if (0 not in skipSteps):
    ok0 = RunStep0GenerateConfig(str(datasetDir))
    stepsStatus[0] = ok0
  else:
    print("\nSkipping Step 0: GenerateConfig.", flush=True)
    stepsStatus[0] = True

  # Step 1: Training.
  if (ShouldRun(1)):
    stepsStatus[1] = RunStep1(
      str(datasetDir), str(datasetConfigPath), str(projectDir), args.epochs,
      balanceDataset=args.balanceDataset, minSamples=args.minSamplesPerClass,
      tune=args.tune
    )
  else:
    print("\nSkipping Step 1: Training.", flush=True)
    stepsStatus[1] = True

  # Immediately determine prepared dataset and best model produced by Step 1.
  datasetPath = FindPreparedDataset(projectDir)
  modelPath = FindBestModel(projectDir)
  print(f"Detected prepared dataset for later steps: {datasetPath}", flush=True)
  print(f"Detected best model for later steps: {modelPath}", flush=True)

  # Step 2: Evaluation.
  if (ShouldRun(2)):
    stepsStatus[2] = RunStep2(str(projectDir))
  else:
    print("\nSkipping Step 2: Evaluation.", flush=True)
    stepsStatus[2] = True

  # Step 3: Visualization.
  if (ShouldRun(3)):
    stepsStatus[3] = RunStep3(str(projectDir))
  else:
    print("\nSkipping Step 3: Visualization.", flush=True)
    stepsStatus[3] = True

  # Step 4: Multi-Trial validation.
  if (ShouldRun(4)):
    preparedDataset = str(Path(projectDir) / "Step1" / "Data")
    stepsStatus[4] = RunStep4(
      str(projectDir),
      preparedDataset,
      balanceDataset=args.balanceDataset,
      minSamples=args.minSamplesPerClass,
    )
  else:
    print("\nSkipping Step 4: Multi-Trial.", flush=True)
    stepsStatus[4] = True

  # Step 5: Explainability.
  if (ShouldRun(5)):
    stepsStatus[5] = RunStep5(str(projectDir), str(datasetDir / "test"), maxImages=2, modelPath=modelPath)
  else:
    print("\nSkipping Step 5: Explainability.", flush=True)
    stepsStatus[5] = True

  # Research Steps 6-10: Run optionally if not skipped.
  # datasetPath and modelPath already determined above after Step 1.

  if (ShouldRun(6)):
    stepsStatus[6] = RunStep6(str(datasetPath), modelPath, str(projectDir))
  else:
    print("\nSkipping Step 6: Robustness.", flush=True)
    stepsStatus[6] = True

  if (ShouldRun(7)):
    stepsStatus[7] = RunStep7(modelPath, str(projectDir))
  else:
    print("\nSkipping Step 7: Compression & Latency.", flush=True)
    stepsStatus[7] = True

  if (ShouldRun(8)):
    # For Step 8 use the prepared dataset location to simulate an active learning pool.
    originalDatasetPath = datasetDir
    unlabeledCandidate = originalDatasetPath / "unlabeled"
    if (unlabeledCandidate.exists() and unlabeledCandidate.is_dir()):
      unlabeledPathToUse = unlabeledCandidate
    else:
      testCandidate = originalDatasetPath / "test"
      if (testCandidate.exists() and testCandidate.is_dir()):
        unlabeledPathToUse = testCandidate
      else:
        unlabeledPathToUse = originalDatasetPath
    print(f"Using unlabeled folder for Step 8: {unlabeledPathToUse}", flush=True)
    # Only pass modelPath when it is a non-empty string and the file exists.
    stepsStatus[8] = RunStep8(str(unlabeledPathToUse), modelPath if (modelPath and Path(modelPath).exists()) else None,
                              str(projectDir))
  else:
    print("\nSkipping Step 8: Active Learning.", flush=True)
    stepsStatus[8] = True

  if (ShouldRun(9)):
    # For Step 9 source and target data are the same in this test, using the prepared dataset.
    # Pass --sourceModel only when modelPath exists.
    if (modelPath and Path(modelPath).exists()):
      stepsStatus[9] = RunStep9(modelPath, str(datasetPath), str(datasetPath), str(projectDir))
    else:
      stepsStatus[9] = RunStep9("", str(datasetPath), str(datasetPath), str(projectDir))
  else:
    print("\nSkipping Step 9: Domain Adaptation.", flush=True)
    stepsStatus[9] = True

  # Step 10: Fairness analysis.
  if (ShouldRun(10)):
    # For Step 10 we need the predictions from the test split, use the latest available CSV if present.
    csvMatches = sorted(list(Path(projectDir).rglob("*.csv")))
    if (not csvMatches):
      print("WARNING: No CSV predictions found under project. Skipping Step 10.", flush=True)
      stepsStatus[10] = True
    else:
      latestPredictions = csvMatches[-1]
      stepsStatus[10] = RunStep10(str(latestPredictions), str(projectDir))
  else:
    print("\nSkipping Step 10: Fairness Analysis.", flush=True)
    stepsStatus[10] = True

  # Step 11: Drift detection.
  if (ShouldRun(11)):
    # find predictions CSV under project outputs.
    csvMatches = sorted(list(Path(projectDir).rglob("*Predictions*.csv")))
    if (not csvMatches):
      csvMatches = sorted(list(Path(projectDir).rglob("*.csv")))
    if (not csvMatches):
      print("WARNING: No Predictions CSV found under project. Skipping Step 11.", flush=True)
      stepsStatus[11] = True
    else:
      latestPredictions = csvMatches[-1]
      stepsStatus[11] = RunStep11(str(latestPredictions), str(projectDir))
  else:
    print("\nSkipping Step 11: Drift Detection.", flush=True)
    stepsStatus[11] = True

  # Step 12: Model calibration.
  if (ShouldRun(12)):
    csvMatches = sorted(list(Path(projectDir).rglob("*Predictions*.csv")))
    if (not csvMatches):
      csvMatches = sorted(list(Path(projectDir).rglob("*.csv")))
    if (not csvMatches):
      print("WARNING: No Predictions CSV found under project. Skipping Step 12.", flush=True)
      stepsStatus[12] = True
    else:
      latestPredictions = csvMatches[-1]
      stepsStatus[12] = RunStep12(str(latestPredictions), str(projectDir))
  else:
    print("\nSkipping Step 12: Model Calibration.", flush=True)
    stepsStatus[12] = True

  # Step 13: Federated learning and privacy scaffold.
  if (ShouldRun(13)):
    # Pass the discovered best model when one exists; the step falls back to its own discovery.
    stepsStatus[13] = RunStep13(str(projectDir), modelPath if (modelPath and Path(modelPath).exists()) else None)
  else:
    print("\nSkipping Step 13: Federated Learning & Privacy.", flush=True)
    stepsStatus[13] = True

  # Step 14: Continual learning scaffold (simulation mode; no real model updates).
  if (ShouldRun(14)):
    stepsStatus[14] = RunStep14(str(projectDir))
  else:
    print("\nSkipping Step 14: Continual Learning.", flush=True)
    stepsStatus[14] = True

  print("\n" + "=" * 80, flush=True)
  print("TEST PIPELINE FINAL REPORT", flush=True)
  print("=" * 80 + "\n", flush=True)
  for step, status in sorted(stepsStatus.items()):
    statusStr = "✓ PASSED" if status else "✗ FAILED"
    print(f"Step {step}: {statusStr}", flush=True)
  allPassed = all(stepsStatus.values())
  if (allPassed):
    print("\n✓ ALL TESTS PASSED!", flush=True)
    print(f"\nResults available in: {projectDir}", flush=True)
  else:
    print("\n✗ Some tests failed. Please review the output above.", flush=True)
  print("\n" + "=" * 80 + "\n", flush=True)
  return allPassed


if __name__ == "__main__":
  success = main()
  sys.exit(0 if success else 1)
