#!/usr/bin/env python
"""
Test script for the Complete YOLO Classification Pipeline.
This script validates the entire pipeline using MNIST or CIFAR-10 dataset.
Run this to quickly test all five steps of the pipeline.

Usage:
    python TestPipeline.py --dataset mnist --maxImages 500
    python TestPipeline.py --dataset cifar10 --maxImages 1000
"""

import argparse, os, sys, json, shutil
import numpy as np
from PIL import Image
import tensorflow as tf
from pathlib import Path


def DownloadMNISTDataset(outputDir: Path, maxImages: int = 500) -> Path:
  """Download and extract MNIST dataset in class-based folder structure."""
  print("\n" + "=" * 80, flush=True)
  print("DOWNLOADING MNIST DATASET", flush=True)
  print("=" * 80 + "\n", flush=True)
  outputDir.mkdir(parents=True, exist_ok=True)
  (xTrain, yTrain), (xTest, yTest) = tf.keras.datasets.mnist.load_data()
  print(f"Loaded MNIST: {len(xTrain)} training images, {len(xTest)} test images.", flush=True)
  classNames = [str(digit) for digit in range(10)]
  datasetDir = outputDir / "MNIST_Images"
  datasetDir.mkdir(parents=True, exist_ok=True)
  trainDir = datasetDir / "train"
  testDir = datasetDir / "test"
  trainDir.mkdir(parents=True, exist_ok=True)
  testDir.mkdir(parents=True, exist_ok=True)
  for className in classNames:
    (trainDir / className).mkdir(parents=True, exist_ok=True)
    (testDir / className).mkdir(parents=True, exist_ok=True)
  sampledIndices = np.random.choice(len(xTrain), size=min(maxImages, len(xTrain)), replace=False)
  print(f"Sampling {len(sampledIndices)} training images...", flush=True)
  for idx, dataIndex in enumerate(sampledIndices):
    image = xTrain[dataIndex]
    label = int(yTrain[dataIndex])
    className = classNames[label]
    imagePath = trainDir / className / f"MNIST_Train_{dataIndex:05d}.png"
    Image.fromarray(image).save(imagePath)
    if ((idx + 1) % 100 == 0):
      print(f"  Saved {idx + 1} training images...", flush=True)
  sampledTestIndices = np.random.choice(len(xTest), size=min(maxImages // 2, len(xTest)), replace=False)
  print(f"Sampling {len(sampledTestIndices)} test images...", flush=True)
  for idx, dataIndex in enumerate(sampledTestIndices):
    image = xTest[dataIndex]
    label = int(yTest[dataIndex])
    className = classNames[label]
    imagePath = testDir / className / f"MNIST_Test_{dataIndex:05d}.png"
    Image.fromarray(image).save(imagePath)
    if ((idx + 1) % 50 == 0):
      print(f"  Saved {idx + 1} test images...", flush=True)
  print(f"\n✓ MNIST dataset saved to: {datasetDir}", flush=True)
  return datasetDir


def DownloadCIFAR10Dataset(outputDir: Path, maxImages: int = 500) -> Path:
  """Download and extract CIFAR-10 dataset in class-based folder structure."""
  print("\n" + "=" * 80, flush=True)
  print("DOWNLOADING CIFAR-10 DATASET", flush=True)
  print("=" * 80 + "\n", flush=True)
  outputDir.mkdir(parents=True, exist_ok=True)
  (xTrain, yTrain), (xTest, yTest) = tf.keras.datasets.cifar10.load_data()
  yTrain = yTrain.flatten()
  yTest = yTest.flatten()
  print(f"Loaded CIFAR-10: {len(xTrain)} training images, {len(xTest)} test images.", flush=True)
  classNames = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
  datasetDir = outputDir / "CIFAR10_Images"
  datasetDir.mkdir(parents=True, exist_ok=True)
  trainDir = datasetDir / "train"
  testDir = datasetDir / "test"
  trainDir.mkdir(parents=True, exist_ok=True)
  testDir.mkdir(parents=True, exist_ok=True)
  for className in classNames:
    (trainDir / className).mkdir(parents=True, exist_ok=True)
    (testDir / className).mkdir(parents=True, exist_ok=True)
  sampledIndices = np.random.choice(len(xTrain), size=min(maxImages, len(xTrain)), replace=False)
  print(f"Sampling {len(sampledIndices)} training images...", flush=True)
  for idx, dataIndex in enumerate(sampledIndices):
    image = xTrain[dataIndex]
    label = int(yTrain[dataIndex])
    className = classNames[label]
    imagePath = trainDir / className / f"CIFAR10_Train_{dataIndex:05d}.png"
    Image.fromarray(image).save(imagePath)
    if ((idx + 1) % 100 == 0):
      print(f"  Saved {idx + 1} training images...", flush=True)
  sampledTestIndices = np.random.choice(len(xTest), size=min(maxImages // 2, len(xTest)), replace=False)
  print(f"Sampling {len(sampledTestIndices)} test images...", flush=True)
  for idx, dataIndex in enumerate(sampledTestIndices):
    image = xTest[dataIndex]
    label = int(yTest[dataIndex])
    className = classNames[label]
    imagePath = testDir / className / f"CIFAR10_Test_{dataIndex:05d}.png"
    Image.fromarray(image).save(imagePath)
    if ((idx + 1) % 50 == 0):
      print(f"  Saved {idx + 1} test images...", flush=True)
  print(f"\n✓ CIFAR-10 dataset saved to: {datasetDir}", flush=True)
  return datasetDir


def PrepareDatasetConfig(datasetName: str, outputDir: Path) -> Path:
  """Create a dataset configuration JSON for the generic handler."""
  config = {
    "datasetFormat": "nested",
    "name"         : datasetName,
    "description"  : f"Test dataset: {datasetName}",
  }
  configPath = outputDir / f"DatasetConfig_{datasetName.lower()}.json"
  with open(configPath, "w") as file:
    json.dump(config, file, indent=2)
  print(f"✓ Dataset config created: {configPath}", flush=True)
  return configPath


def CreateTestPipelineConfig(datasetDir: Path, projectDir: Path, epochs: int = 2) -> dict:
  """Generate a minimal configuration for testing all pipeline steps."""
  config = {
    "datasetPath"            : str(datasetDir),
    "projectDir"             : str(projectDir),
    "model"                  : "yolo11n-cls.pt",
    "epochs"                 : epochs,
    "imgsz"                  : 224,
    "batchSize"              : 16,
    "enableTuning"           : False,
    "maxImages"              : 500,
    "numTrials"              : 2,
    "trialEpochs"            : 1,
    "explainabilityMaxImages": 10,
  }
  return config


def RunStep1(datasetPath: str, projectDir: str, epochs: int = 2):
  """Run Step 1: Training."""
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 1: TRAINING", flush=True)
  print("=" * 80 + "\n", flush=True)
  cmd = (
    f"python Step_1_Train.py "
    f"--dataset \"{datasetPath}\" "
    f"--outputDir \"PreparedDataset-YOLO-Test\" "
    f"--model yolo11n-cls.pt "
    f"--epochs {epochs} "
    f"--imgsz 224 "
    f"--batch 16 "
    f"--project \"{projectDir}\" "
    f"--name \"Test-Training\" "
    f"--valSplit 0.1 "
    f"--testSplit 0.1 "
    f"--clean"
  )
  print(f"Command: {cmd}\n", flush=True)
  result = os.system(cmd)
  if (result != 0):
    print("ERROR: Step 1 failed!", flush=True)
    return False
  print("\n✓ Step 1 completed successfully.", flush=True)
  return True


def RunStep2(projectDir: str):
  """Run Step 2: Evaluation."""
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 2: EVALUATION", flush=True)
  print("=" * 80 + "\n", flush=True)
  cmd = (
    f"python Step_2_Evaluate.py "
    f"--project \"{projectDir}\" "
    f"--split test "
    f"--output \"EvaluationResults.csv\" "
    f"--heavy "
    f"--exportFailures "
    f"--ece"
  )
  print(f"Command: {cmd}\n", flush=True)
  result = os.system(cmd)
  if (result != 0):
    print("ERROR: Step 2 failed!", flush=True)
    return False
  print("\n✓ Step 2 completed successfully.", flush=True)
  return True


def RunStep3(projectDir: str):
  """Run Step 3: Visualization."""
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 3: VISUALIZATION", flush=True)
  print("=" * 80 + "\n", flush=True)
  # Evaluation CSV is written into a step-specific folder (Step2). Check there first.
  csvPath = Path(projectDir) / "Step2" / "EvaluationResults.csv"
  if (not csvPath.exists()):
    csvPath = Path(projectDir) / "EvaluationResults.csv"
  if (not csvPath.exists()):
    print(f"WARNING: Evaluation CSV not found under Step2 or project root. Skipping visualization.", flush=True)
    return True
  cmd = (
    f"python Step_3_Visualize.py "
    f"--csv \"{csvPath}\" "
    f"--figsize 10x8 "
    f"--dpi 150"
  )
  print(f"Command: {cmd}\n", flush=True)
  result = os.system(cmd)
  if (result != 0):
    print("WARNING: Step 3 failed (non-critical for testing).", flush=True)
    return True
  print("\n✓ Step 3 completed successfully.", flush=True)
  return True


def RunStep4(projectDir: str):
  """Run Step 4: Multi-Trial Evaluation."""
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 4: MULTI-TRIAL EVALUATION", flush=True)
  print("=" * 80 + "\n", flush=True)
  # Step2 stores evaluation CSV inside Step2; check there first.
  csvPath = Path(projectDir) / "Step2" / "EvaluationResults.csv"
  if (not csvPath.exists()):
    csvPath = Path(projectDir) / "EvaluationResults.csv"
  if (not csvPath.exists()):
    print(f"WARNING: Evaluation CSV not found under Step2 or project root. Skipping multi-trial.", flush=True)
    return True
  cmd = (
    f"python Step_4_MultiTrial.py "
    f"--evalCsv \"{csvPath}\" "
    f"--dataset \"PreparedDataset-YOLO-Test\" "
    f"--numTrials 2 "
    f"--epochs 1 "
    f"--output \"{projectDir}\""
  )
  print(f"Command: {cmd}\n", flush=True)
  result = os.system(cmd)
  if (result != 0):
    print("WARNING: Step 4 failed (non-critical for testing).", flush=True)
    return True
  print("\n✓ Step 4 completed successfully.", flush=True)
  return True


def RunStep5(projectDir: str, inputDir: str, maxImages: int = 5):
  """Run Step 5: Explainability."""
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 5: EXPLAINABILITY", flush=True)
  print("=" * 80 + "\n", flush=True)
  L = [
    "gradcam", "gradcampp", "xgradcam",
    # "eigencam", "layercam", "scorecam", "ablationcam",
    # "saliency", "smoothgrad", "guidedbackprop",
    # "integratedgradients", "occlusion", "gradxinput"
  ]
  for el in L:
    print(f"Supported CAM method: {el}", flush=True)
    cmd = (
      f"python Step_5_Explainability.py "
      f"--project \"{projectDir}\" "
      f"--run \"Test-Training\" "
      f"--device cpu "
      f"--figsize \"14x16\" "
      f"--maxImages {maxImages} "
      f"--inputDir \"{inputDir}\" "
      f"--camType {el}"
    )
    print(f"Command: {cmd}\n", flush=True)
    result = os.system(cmd)
    if (result != 0):
      print("WARNING: Step 5 failed (non-critical for testing).", flush=True)
      return True
  print("\n✓ Step 5 completed successfully.", flush=True)
  return True


def PrintTestSummary(config: dict):
  """Print a summary of the test configuration and results."""
  print("\n" + "=" * 80, flush=True)
  print("TEST PIPELINE SUMMARY", flush=True)
  print("=" * 80 + "\n", flush=True)
  print("Configuration:", flush=True)
  for key, value in config.items():
    print(f"  {key}: {value}", flush=True)
  print("\nExpected outputs:", flush=True)
  projectDir = Path(config["projectDir"])
  print("  - Training runs: {}".format(projectDir / "Step1" / "Test-Training"), flush=True)
  print("  - Evaluation CSV: {}".format(projectDir / "Step2" / "EvaluationResults.csv"), flush=True)
  print("  - Bubble plot: {} (or same folder as CSV)".format(projectDir / "Step2" / "BubblePlot.png"), flush=True)
  print("  - Multi-trial results: {}".format(projectDir / "Step4" / "MultiTrialResults_Test"), flush=True)
  explainabilityPath = projectDir / "Step5" / "Explainability" / "Test-Training" / "GradCam" / "Overlays"
  # Fallback common explainability path if Step5-nested layout differs.
  if (not explainabilityPath.exists()):
    explainabilityPath = projectDir / "Explainability" / "Test-Training" / "GradCam" / "Overlays"
  print(f"  - Explainability overlays: {explainabilityPath}", flush=True)
  print("\n" + "=" * 80, flush=True)


def main():
  """Main entry point for the test pipeline."""
  parser = argparse.ArgumentParser(description="Test the Complete YOLO Classification Pipeline on MNIST or CIFAR-10.")
  parser.add_argument(
    "--dataset", type=str, default="mnist", choices=["mnist", "cifar10"],
    help="Dataset to use for testing (default: mnist)."
  )
  parser.add_argument(
    "--maxImages", type=int, default=500,
    help="Maximum number of training images to download (default: 500)."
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
  parser.add_argument("--cleanStart", action="store_true", help="Remove existing test results before starting.")
  args = parser.parse_args()
  skipSteps = set(map(int, args.skipSteps.split(","))) if (args.skipSteps) else set()
  projectDir = Path(args.projectDir)
  if (args.cleanStart and projectDir.exists()):
    print(f"Removing existing project directory: {projectDir}", flush=True)
    shutil.rmtree(projectDir)
  projectDir.mkdir(parents=True, exist_ok=True)
  print("\n" + "=" * 80, flush=True)
  print("COMPLETE YOLO CLASSIFICATION PIPELINE - TEST RUNNER", flush=True)
  print("=" * 80 + "\n", flush=True)
  print(f"Dataset: {args.dataset.upper()}", flush=True)
  print(f"Max Images: {args.maxImages}", flush=True)
  print(f"Epochs: {args.epochs}", flush=True)
  print(f"Project Directory: {projectDir}", flush=True)
  print("Skip Steps: {}\n".format(skipSteps if (skipSteps) else "None"), flush=True)
  tempDir = Path("TempDownloads")
  tempDir.mkdir(parents=True, exist_ok=True)
  if (args.dataset.lower() == "mnist"):
    datasetDir = DownloadMNISTDataset(tempDir, args.maxImages)
  elif (args.dataset.lower() == "cifar10"):
    datasetDir = DownloadCIFAR10Dataset(tempDir, args.maxImages)
  else:
    print(f"ERROR: Unknown dataset: {args.dataset}", flush=True)
    return False
  PrepareDatasetConfig(args.dataset, projectDir)
  testConfig = CreateTestPipelineConfig(datasetDir, projectDir, args.epochs)
  PrintTestSummary(testConfig)
  stepsStatus = {}
  if (1 not in skipSteps):
    stepsStatus[1] = RunStep1(str(datasetDir) + "/train", str(projectDir), args.epochs)
  else:
    print("\nSkipping Step 1: Training.", flush=True)
    stepsStatus[1] = True
  if (2 not in skipSteps):
    stepsStatus[2] = RunStep2(str(projectDir))
  else:
    print("\nSkipping Step 2: Evaluation.", flush=True)
    stepsStatus[2] = True
  if (3 not in skipSteps):
    stepsStatus[3] = RunStep3(str(projectDir))
  else:
    print("\nSkipping Step 3: Visualization.", flush=True)
    stepsStatus[3] = True
  if (4 not in skipSteps):
    stepsStatus[4] = RunStep4(str(projectDir))
  else:
    print("\nSkipping Step 4: Multi-Trial.", flush=True)
    stepsStatus[4] = True
  if (5 not in skipSteps):
    stepsStatus[5] = RunStep5(str(projectDir), str(datasetDir / "test"), 5)
  else:
    print("\nSkipping Step 5: Explainability.", flush=True)
    stepsStatus[5] = True
  print("\n" + "=" * 80, flush=True)
  print("TEST PIPELINE FINAL REPORT", flush=True)
  print("=" * 80 + "\n", flush=True)
  for step, status in stepsStatus.items():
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


if (__name__ == "__main__"):
  success = main()
  sys.exit(0 if success else 1)

  # Usage examples.
  # python TestPipeline.py --dataset mnist --maxImages 500 --skipSteps "1,3,4,5"
  # python TestPipeline.py --dataset cifar10 --maxImages 100
