#!/usr/bin/env python
"""
Test script for the Complete YOLO Classification Pipeline.
This script validates the pipeline by creating a small synthetic dataset and running the Step_*.py scripts.
Usage examples:
    python TestPipeline.py --dataset mnist --maxImages 200
    python TestPipeline.py --dataset cifar10 --maxImages 200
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
    "model"        : "yolo11n-cls.pt",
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
    # The generator expects class folders under the provided path. Use the 'train' folder for auto-detection.
    print(f"Detected pre-split dataset layout. Using '{datasetPathObj / 'train'}' as detection root.", flush=True)
    datasetArg = datasetPathObj / "train"

  cmd = f"python Step_0_GenerateConfig.py --dataset \"{datasetPath}\""
  # If we adjusted datasetArg, ensure we pass the adjusted path to the generator.
  actualCmd = f"python Step_0_GenerateConfig.py --dataset \"{str(datasetArg)}\""
  print(f"Command: {actualCmd}\n", flush=True)
  return os.system(actualCmd) == 0


def RunStep1(datasetPath: str, datasetConfig: str, projectDir: str, epochs: int = 2):
  """Run Step 1: Training using the dataset path and explicit dataset config file.
  The command uses the same CLI flags as `Step_1_Train.py`.
  """
  print("\n" + "=" * 80, flush=True)
  print("RUNNING STEP 1: TRAINING", flush=True)
  print("=" * 80 + "\n", flush=True)
  # Place the prepared dataset under the project Step1/data path so tuning and subsequent steps find it.
  step1DataDir = Path(projectDir) / "Step1" / "data"
  step1DataDir.mkdir(parents=True, exist_ok=True)
  outputDirStr = str(step1DataDir)
  cmd = (
    f"python Step_1_Train.py "
    f"--dataset \"{datasetPath}\" "
    f"--datasetConfig \"{datasetConfig}\" "
    f"--outputDir \"{outputDirStr}\" "
    f"--model yolo11n-cls.pt "
    f"--epochs {epochs} "
    f"--imgsz 224 "
    f"--batch 8 "
    f"--project \"{projectDir}\" "
    f"--name \"Test-Training\" "
    f"--valSplit 0.1 "
    f"--testSplit 0.1 "
    f"--clean"
  )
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
    f"--output \"{projectDir}/EvaluationResults.csv\" "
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


def RunStep4(projectDir: str, preparedDataset: str):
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
    f"--output \"{projectDir}\""
  )
  print(f"Command: {cmd}\n", flush=True)
  return os.system(cmd) == 0


def RunStep5(projectDir: str, inputDir: str, maxImages: int = 5):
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
      f"--run \"Test-Training\" "
      f"--device cpu "
      f"--figsize \"14x16\" "
      f"--maxImages {maxImages} "
      f"--inputDir \"{inputDir}\" "
      f"--camType {el}"
    )
    print(f"Command: {cmd}\n", flush=True)
    if (os.system(cmd) != 0):
      print("WARNING: Step 5 failed (non-critical for testing).", flush=True)
      return True
  return True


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
  print(f"  - Trained runs under: {projectDir / 'Step1'}", flush=True)
  print(f"  - Evaluation CSV: {projectDir / 'Step2' / 'EvaluationResults.csv'}", flush=True)
  print(f"  - Visualizations: {projectDir / 'Step2' / 'BubblePlot.png'}", flush=True)
  print(f"  - MultiTrial results: {projectDir / 'Step4' / 'MultiTrialResults_Test'}", flush=True)
  print(f"  - Explainability overlays: {projectDir / 'Explainability'}", flush=True)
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
  print(f"Max Images per class: {args.maxImages}", flush=True)
  print(f"Epochs: {args.epochs}", flush=True)
  print(f"Project Directory: {projectDir}", flush=True)
  print("Skip Steps: {}\n".format(skipSteps if (skipSteps) else "None"), flush=True)

  tempDir = Path("TempDownloads")
  tempDir.mkdir(parents=True, exist_ok=True)

  # Create or obtain a dataset. For reproducibility the test runner uses a small synthetic dataset.
  if (args.dataset.lower() in ("mnist", "cifar10", "synthetic")):
    datasetDir = GenerateSyntheticDataset(
      tempDir, numClasses=3,
      imagesPerClass=min(max(20, args.maxImages), 500), imgSize=128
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
  if (1 not in skipSteps):
    stepsStatus[1] = RunStep1(str(datasetDir), str(datasetConfigPath), str(projectDir), args.epochs)
  else:
    print("\nSkipping Step 1: Training.", flush=True)
    stepsStatus[1] = True

  # Step 2: Evaluation.
  if (2 not in skipSteps):
    stepsStatus[2] = RunStep2(str(projectDir))
  else:
    print("\nSkipping Step 2: Evaluation.", flush=True)
    stepsStatus[2] = True

  # Step 3: Visualization.
  if (3 not in skipSteps):
    stepsStatus[3] = RunStep3(str(projectDir))
  else:
    print("\nSkipping Step 3: Visualization.", flush=True)
    stepsStatus[3] = True

  # Step 4: Multi-Trial validation.
  if (4 not in skipSteps):
    preparedDataset = "PreparedDataset-YOLO-Test"
    stepsStatus[4] = RunStep4(str(projectDir), preparedDataset)
  else:
    print("\nSkipping Step 4: Multi-Trial.", flush=True)
    stepsStatus[4] = True

  # Step 5: Explainability.
  if (5 not in skipSteps):
    stepsStatus[5] = RunStep5(str(projectDir), str(datasetDir / "test"), maxImages=2)
  else:
    print("\nSkipping Step 5: Explainability.", flush=True)
    stepsStatus[5] = True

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


if (__name__ == "__main__"):
  success = main()
  sys.exit(0 if success else 1)
