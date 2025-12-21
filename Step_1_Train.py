# Import seed and warning utilities from HMB package.
from HMB.Initializations import SeedEverything

import argparse, sys, shutil, time, json, torch, yaml
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from HMB.PerformanceMetrics import CalculatePerformanceMetrics
from GenericDatasetHandler import GenericDatasetHandler


# Perform comprehensive hyperparameter and model tuning.
def PerformComprehensiveTuning(outputDir: Path, args, externalHparams=None):
  """
  Test multiple models and hyperparameter combinations to find the best configuration.
  If externalHparams is provided, use it instead of built-in defaults.
  If maxExperiments is set, randomly select that many from all possible combinations.
  If resume is True, load progress from previous run and skip completed experiments.
  """

  # Print tuning header.
  print(f"\n{'=' * 80}", flush=True)
  print("COMPREHENSIVE MODEL AND HYPERPARAMETER TUNING", flush=True)
  print(f"{'=' * 80}\n", flush=True)

  # Define models to test.
  modelsToTest = ["yolo11n-cls.pt", "yolo11s-cls.pt", "yolo11m-cls.pt", "yolo11l-cls.pt", "yolo11x-cls.pt"]

  # Use external hyperparameters if provided, else fall back to defaults.
  if (externalHparams is not None and isinstance(externalHparams, list) and len(externalHparams) > 0):
    hyperparameterSets = externalHparams
    print(f"Using external hyperparameters from file. Count: {len(hyperparameterSets)}", flush=True)
  else:
    # Define hyperparameter combinations to test.
    hyperparameterSets = [
      {
        "name"         : "Default",
        "lr0"          : 0.01,
        "lrf"          : 0.2,
        "momentum"     : 0.937,
        "weight_decay" : 0.0005,
        "warmup_epochs": 3.0,
        "batch"        : 16,
        # Augmentations.
        "degrees"      : 5.0, "translate": 0.1, "scale": 0.1, "shear": 0.0,
        "hsv_h"        : 0.015, "hsv_s": 0.7, "hsv_v": 0.4,
        "flipud"       : 0.0, "fliplr": 0.5, "mosaic": 0.0, "mixup": 0.0,
      },
    ]

  # Initialize results storage.
  allResults = []

  # Calculate total possible experiments.
  totalPossibleExperiments = len(modelsToTest) * len(hyperparameterSets)

  # Create list of all possible (model, hparam) combinations.
  allCombinations = [
    (model, hparam)
    for model in modelsToTest
    for hparam in hyperparameterSets
  ]

  # Define path to tuning progress file.
  progressPath = Path(args.project) / "Tuning_Progress.json"

  # Load existing progress if resume is enabled.
  completedExperiments = set()
  if (args.resume and progressPath.exists()):
    try:
      with open(progressPath, "r", encoding="utf-8") as f:
        progressData = json.load(f)

      # Extract completed experiment identifiers.
      for exp in progressData.get("experiments", []):
        if (exp.get("completed", False)):
          expId = f"{exp['model']}_{exp['hyperparams_name']}"
          completedExperiments.add(expId)
          # Also load the result if available.
          if ("result" in exp):
            allResults.append(exp["result"])

      print(f"Resume mode: Loaded {len(completedExperiments)} completed experiments from {progressPath}", flush=True)
      print(f"Completed experiments will be skipped.\n", flush=True)
    except Exception as e:
      print(f"Warning: Could not load progress file: {e}", flush=True)
      print("Starting fresh tuning run.\n", flush=True)
      completedExperiments = set()

  # Apply maxExperiments limit if specified.
  if (args.maxExperiments is not None and args.maxExperiments > 0):
    maxExp = min(args.maxExperiments, len(allCombinations))
    if (maxExp < len(allCombinations)):
      # Randomly select subset of experiments.
      print(f"Limiting experiments: {maxExp} out of {len(allCombinations)} possible.", flush=True)
      selectedIndices = np.random.choice(
        len(allCombinations),
        size=maxExp,
        replace=False
      )
      allCombinations = [allCombinations[i] for i in selectedIndices]
    totalExperimentsToRun = maxExp
  else:
    totalExperimentsToRun = len(allCombinations)

  currentExperiment = 0
  skippedExperiments = 0

  # Print tuning configuration.
  print(f"Models to test: {len(modelsToTest)}", flush=True)
  print(f"Hyperparameter sets: {len(hyperparameterSets)}", flush=True)
  print(f"Total possible experiments: {totalPossibleExperiments}", flush=True)
  print(f"Total experiments to run: {totalExperimentsToRun}", flush=True)
  if (args.resume and len(completedExperiments) > 0):
    print(f"Previously completed experiments: {len(completedExperiments)}", flush=True)
  print(f"Epochs per experiment: {args.tuneEpochs}", flush=True)
  print(f"\n{'=' * 80}\n", flush=True)

  # Iterate through selected combinations.
  for modelName, hparams in allCombinations:
    # Increment experiment counter.
    currentExperiment += 1

    # Create unique experiment identifier.
    experimentId = f"{modelName}_{hparams['name']}"

    # Skip if this experiment was already completed (resume mode).
    if (experimentId in completedExperiments):
      skippedExperiments += 1
      print(f"Skipping experiment {currentExperiment}/{totalExperimentsToRun} (already completed): {experimentId}", flush=True)
      continue

    # Print experiment information.
    print(f"\n{'-' * 80}", flush=True)
    print(f"Experiment {currentExperiment}/{totalExperimentsToRun}", flush=True)
    print(f"Model: {modelName}", flush=True)
    print(f"Hyperparameters: {hparams['name']}", flush=True)
    print(f"{'-' * 80}\n", flush=True)

    # Record start time.
    startTime = time.time()

    try:
      # Initialize YOLO model.
      model = YOLO(modelName, task="classify")

      # Create experiment name.
      experimentName = f"{modelName.replace('.pt', '')}_{hparams['name']}"

      # Train model with current configuration.
      results = model.train(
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
        # Augmentations for tuning.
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

      # Calculate training duration.
      duration = time.time() - startTime

      # Validate model on test set.
      metrics = model.val(split="test", verbose=False)

      # Extract key metrics from validation.
      top1Accuracy = float(metrics.top1)
      top5Accuracy = float(metrics.top5)

      # Manually collect predictions for confusion matrix (ClassifyMetrics doesn't expose predictions).
      try:
        # Build path to test split directory.
        testSplitDir = Path(outputDir) / "test"

        # Check if test split directory exists.
        if (not testSplitDir.exists()):
          raise ValueError(f"Test split directory not found: {testSplitDir}")

        # Initialize lists for predictions and ground truths.
        allPreds = []
        allGts = []

        # Get sorted class directories.
        classDirs = sorted([d for d in testSplitDir.iterdir() if d.is_dir()])

        # Iterate through each class directory.
        for classIdx, classDir in enumerate(classDirs):
          # Get all image files in this class directory.
          imageFiles = (
            list(classDir.glob("*.jpg"))
            + list(classDir.glob("*.jpeg"))
            + list(classDir.glob("*.png"))
            + list(classDir.glob("*.JPG"))
            + list(classDir.glob("*.JPEG"))
            + list(classDir.glob("*.PNG"))
          )

          # Run prediction on each image.
          for imgPath in imageFiles:
            # Predict with verbose off.
            results = model.predict(str(imgPath), verbose=False)
            # Extract predicted class index.
            if (len(results) > 0 and hasattr(results[0], "probs")):
              predClass = int(results[0].probs.top1)
              allPreds.append(predClass)
              allGts.append(classIdx)

        # Check if predictions were collected.
        if (len(allPreds) > 0 and len(allGts) > 0):
          # Calculate confusion matrix from predictions.
          confMatrix = confusion_matrix(allGts, allPreds)
          # Calculate detailed performance metrics.
          calcMetrics = CalculatePerformanceMetrics(
            confMatrix,  # Confusion matrix (2D list or numpy array).
            eps=1e-10,  # Small value to avoid division by zero.
            addWeightedAverage=True,  # Whether to include weighted averages in the output.
            addPerClass=False,  # Whether to include per-class metrics in the output.
          )
          weightedMetrics = {k: v for k, v in calcMetrics.items() if k.startswith("Weighted")}
        else:
          # No predictions collected, use empty weighted metrics.
          weightedMetrics = {}

      except Exception as predError:
        # If prediction collection fails, use empty weighted metrics.
        weightedMetrics = {}
        print(f"Warning: Could not collect predictions for confusion matrix: {str(predError)}", flush=True)

      # Store results.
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

      # Print results.
      print(f"\n{'=' * 80}", flush=True)
      print(f"RESULTS - Experiment {currentExperiment}", flush=True)
      print(f"{'=' * 80}", flush=True)
      print(f"Model: {modelName}", flush=True)
      print(f"Hyperparameters: {hparams['name']}", flush=True)
      print(f"Top-1 Accuracy: {top1Accuracy:.4f} ({top1Accuracy * 100:.2f}%)", flush=True)
      print(f"Top-5 Accuracy: {top5Accuracy:.4f} ({top5Accuracy * 100:.2f}%)", flush=True)
      print(f"Duration: {duration:.1f} seconds ({duration / 60:.1f} minutes)", flush=True)
      print(f"{'=' * 80}\n", flush=True)

    except Exception as e:
      # Calculate duration even on failure.
      duration = time.time() - startTime

      # Store failed result.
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
        "status"              : f"failed: {str(e)}",
        "Weighted Precision"  : 0.0,
        "Weighted Recall"     : 0.0,
        "Weighted F1"         : 0.0,
        "Weighted Accuracy"   : 0.0,
        "Weighted Specificity": 0.0,
        "Weighted BAC"        : 0.0,
        "Weighted Average"    : 0.0,
      }

      # Print error message.
      print(f"\nERROR in experiment {currentExperiment}: {str(e)}\n", flush=True)

    # Add result to list (for both success and failure cases).
    allResults.append(resultDict)

    # Save progress to JSON file after each experiment.
    try:
      # Create progress data structure.
      progressData = {
        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_experiments_planned": totalExperimentsToRun,
        "completed_count": len(allResults),
        "skipped_count": skippedExperiments,
        "experiments": []
      }

      # Add all completed experiments to progress data.
      for result in allResults:
        expId = f"{result['model']}_{result['hyperparams_name']}"
        progressData["experiments"].append({
          "experiment_id": expId,
          "model": result["model"],
          "hyperparams_name": result["hyperparams_name"],
          "completed": True,
          "result": result
        })

      # Write progress to file.
      with open(progressPath, "w", encoding="utf-8") as f:
        json.dump(progressData, f, indent=2)

      print(f"Progress saved: {len(allResults)}/{totalExperimentsToRun} experiments completed", flush=True)
    except Exception as saveError:
      print(f"Warning: Could not save progress: {saveError}", flush=True)

  # Create results DataFrame.
  resultsDF = pd.DataFrame(allResults)

  # Save results to CSV.
  resultsPath = Path(args.project) / "Tuning_Results.csv"
  resultsDF.to_csv(resultsPath, index=False)
  print(f"\nResults saved to: {resultsPath}", flush=True)

  # Filter successful results.
  successfulResults = resultsDF[resultsDF["status"] == "success"]

  # Check if any successful results exist.
  if (len(successfulResults) > 0):
    # Find best configuration by top-1 accuracy.
    bestIdx = successfulResults["top1_accuracy"].idxmax()
    bestResult = successfulResults.loc[bestIdx]

    # Print best results.
    print(f"\n{'=' * 80}", flush=True)
    print("BEST CONFIGURATION FOUND", flush=True)
    print(f"{'=' * 80}", flush=True)
    print(f"Model: {bestResult['model']}", flush=True)
    print(f"Hyperparameters: {bestResult['hyperparams_name']}", flush=True)
    print(f"Top-1 Accuracy: {bestResult['top1_accuracy']:.4f} ({bestResult['top1_accuracy'] * 100:.2f}%)", flush=True)
    print(f"Top-5 Accuracy: {bestResult['top5_accuracy']:.4f} ({bestResult['top5_accuracy'] * 100:.2f}%)", flush=True)
    print(f"Duration: {bestResult['duration_seconds']:.1f} seconds", flush=True)
    print(f"\nHyperparameters:", flush=True)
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

    # Save best configuration to JSON.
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
      }
    }

    # Write best configuration to file.
    with open(bestConfigPath, "w") as f:
      json.dump(bestConfig, f, indent=2)

    # Print save location.
    print(f"Best configuration saved to: {bestConfigPath}", flush=True)

    # Print top 5 configurations.
    print(f"\n{'=' * 80}", flush=True)
    print("TOP 5 CONFIGURATIONS", flush=True)
    print(f"{'=' * 80}", flush=True)
    topResults = successfulResults.nlargest(5, 'top1_accuracy')
    for idx, (_, row) in enumerate(topResults.iterrows(), 1):
      print(f"\n{idx}. {row['model']} - {row['hyperparams_name']}", flush=True)
      print(f"   Top-1 Accuracy: {row['top1_accuracy'] * 100:.2f}%", flush=True)
      print(f"   Top-5 Accuracy: {row['top5_accuracy'] * 100:.2f}%", flush=True)
    print(f"\n{'=' * 80}\n", flush=True)

    # Return best configuration.
    return bestConfig
  else:
    # Print failure message.
    print("\nERROR: No successful experiments completed!", flush=True)
    # Return None.
    return None


# Main execution block.
if __name__ == "__main__":
  # Generate random seed number for reproducibility.
  rndNumber = np.random.randint(0, 10000)
  # Set random seed for all libraries.
  SeedEverything(seed=rndNumber)

  # Create argument parser with description.
  parser = argparse.ArgumentParser(
    description="Train YOLO11 classification model on any image classification dataset"
  )

  # Add argument for generic dataset path (NEW - recommended).
  parser.add_argument(
    "--dataset",
    type=str,
    default=None,
    help="Path to image classification dataset (auto-detects class structure). Supports nested folders, flat structure, and custom formats.",
  )

  # Add argument for dataset configuration file (optional).
  parser.add_argument(
    "--datasetConfig",
    type=str,
    default=None,
    help="Optional: Path to DatasetConfig.json for custom dataset configurations.",
  )

  # Add argument for output directory path.
  parser.add_argument(
    "--outputDir",
    type=str,
    default=None,
    help="Output directory for prepared dataset (auto-generated if not specified).",
  )
  # Add argument for YOLO model selection.
  parser.add_argument(
    "--model",
    type=str,
    default="yolo11n-cls.pt",
    help="YOLO classification model (e.g. yolo11n-cls.pt, yolo11s-cls.pt, yolo11m-cls.pt).",
  )
  # Add argument for number of training epochs.
  parser.add_argument(
    "--epochs",
    type=int,
    default=50,
    help="Number of training epochs.",
  )
  # Add argument for input image size.
  parser.add_argument(
    "--imgsz",
    type=int,
    default=640,
    help="Input image size.",
  )
  # Add argument for batch size.
  parser.add_argument(
    "--batch",
    type=int,
    default=16,
    help="Batch size.",
  )
  # Add argument for project folder name.
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder name.",
  )
  # Add argument for experiment name.
  parser.add_argument(
    "--name",
    type=str,
    default="Classification-Experiment",
    help="Experiment name.",
  )
  # Add argument for validation split ratio.
  parser.add_argument(
    "--valSplit",
    type=float,
    default=0.2,
    help="Validation split ratio (default: 0.2).",
  )
  # Add argument for test split ratio.
  parser.add_argument(
    "--testSplit",
    type=float,
    default=0.1,
    help="Test split ratio (default: 0.1).",
  )
  # Add argument for comprehensive tuning mode.
  parser.add_argument(
    "--tune",
    action="store_true",
    help="Enable comprehensive model and hyperparameter tuning.",
  )
  # Add argument for tuning epochs.
  parser.add_argument(
    "--tuneEpochs",
    type=int,
    default=30,
    help="Number of epochs for each tuning experiment (default: 30).",
  )
  # Add argument for resume mode.
  parser.add_argument(
    "--resume",
    action="store_true",
    help="Resume tuning from previous progress (loads Tuning_Progress.json and skips completed experiments).",
  )
  # Add argument for clean start mode.
  parser.add_argument(
    "--clean",
    action="store_true",
    help="Remove existing project directory before starting (clean start). Warning: deletes all previous experiments!",
  )
  # Add argument for external hyperparameters file path.
  parser.add_argument(
    "--hparamsFile",
    type=str,
    default=str((Path(__file__).parent / "hyperparameters.json").resolve()),
    help="Path to JSON/YAML file containing hyperparameter sets for tuning.",
  )
  # Add argument to limit maximum number of experiments.
  parser.add_argument(
    "--maxExperiments",
    type=int,
    default=None,
    help="Maximum number of experiments to run. If less than total possible experiments, random subset will be selected.",
  )
  # Parse command-line arguments.
  args = parser.parse_args()

  # Handle clean start if requested.
  if (args.clean):
    projectPath = Path(args.project)
    if (projectPath.exists()):
      print(f"\nClean mode enabled. Removing existing project directory: {projectPath}", flush=True)
      try:
        shutil.rmtree(projectPath)
        print(f"Successfully removed: {projectPath}", flush=True)
      except Exception as e:
        print(f"Warning: Failed to remove directory: {e}", flush=True)
    else:
      print(f"Clean mode enabled, but directory doesn't exist: {projectPath}", flush=True)

  # Print project directory being used.
  print(f"\nProject directory: {args.project}", flush=True)

  # Load hyperparameter sets if tuning is enabled.
  loadedHparams = None
  if (args.tune):
    # Resolve hyperparameters file path.
    hparamsPath = Path(args.hparamsFile)
    # Check existence.
    if (not hparamsPath.exists()):
      print(f"ERROR: hyperparameters file not found: {hparamsPath}", flush=True)
      sys.exit(1)
    # Try parse JSON first; fallback to YAML if needed.
    try:
      with open(hparamsPath, "r", encoding="utf-8") as f:
        loadedHparams = json.load(f)
      # Validate structure is a list.
      if (not isinstance(loadedHparams, list)):
        raise ValueError("Hyperparameters file must contain a JSON array of objects.")
    except Exception as je:
      # Try YAML parsing.
      try:
        with open(hparamsPath, "r", encoding="utf-8") as f:
          loadedHparams = yaml.safe_load(f)
        if (not isinstance(loadedHparams, list)):
          raise ValueError("Hyperparameters YAML must be a list of mappings.")
      except Exception as ye:
        print(f"ERROR: Failed to parse hyperparameters file as JSON or YAML: {je} | {ye}", flush=True)
        sys.exit(1)

    # Minimal field validation for each entry.
    requiredKeys = ["name", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "batch"]
    for i, hp in enumerate(loadedHparams):
      missing = [k for k in requiredKeys if k not in hp]
      if (missing):
        print(f"ERROR: Hyperparameters entry #{i} missing required keys: {missing}", flush=True)
        sys.exit(1)

  # Try to check CUDA availability.
  try:
    # Check if CUDA is available on the system.
    if (not torch.cuda.is_available()):
      # Print error message if CUDA is not available.
      print("ERROR: CUDA is not available. A GPU is required for training.", flush=True)
      # Exit with error code.
      sys.exit(1)
  # Handle import errors.
  except Exception:
    # Print error message if PyTorch import fails.
    print("ERROR: PyTorch is not installed or failed to import.", flush=True)
    # Exit with error code.
    sys.exit(1)

  # Handle dataset input (new generic approach).
  if (args.dataset):
    # New generic approach
    sourceDir = Path(args.dataset)
    datasetConfig = Path(args.datasetConfig) if (args.datasetConfig) else None
    # Auto-generate output directory if not specified
    if (args.outputDir is None):
      outputDir = Path(f"{sourceDir.name}-YOLO")
    else:
      outputDir = Path(args.outputDir)

    print(f"\nUsing generic dataset handler for: {sourceDir}", flush=True)

    # Import generic dataset handler.
    try:
      # Initialize handler (will auto-detect structure).
      handler = GenericDatasetHandler(sourceDir, datasetConfig)
      # Print dataset summary.
      handler.PrintSummary()
      # Prepare dataset in YOLO format.
      datasetYaml = handler.Prepare(outputDir, valSplit=args.valSplit, testSplit=args.testSplit)
      print(f"Dataset prepared successfully using `GenericDatasetHandler`!", flush=True)

    except ImportError:
      print("ERROR: `GenericDatasetHandler.py` not found. Please ensure it exists.", flush=True)
      sys.exit(1)
    except Exception as e:
      print(f"ERROR: Failed to prepare dataset: {e}", flush=True)
      sys.exit(1)
  else:
    # No dataset specified.
    print("ERROR: Please provide --dataset argument", flush=True)
    print("\nUsage:", flush=True)
    print("  Recommended:  python Step_1_Train.py --dataset path/to/dataset", flush=True)
    sys.exit(1)

  try:
    # Dataset has been prepared above by the generic handler.
    print(f"\nDataset prepared successfully!", flush=True)
    print(f"Training will use: {datasetYaml}", flush=True)

    # Check if comprehensive tuning mode is enabled.
    if (args.tune):
      # Print tuning mode message.
      print("\nStarting comprehensive model and hyperparameter tuning...", flush=True)

      # Perform comprehensive tuning.
      bestConfig = (
        PerformComprehensiveTuning(outputDir, args)
        if (loadedHparams is None)
        else PerformComprehensiveTuning(outputDir, args, loadedHparams)
      )
    else:
      # Print training start message.
      print("\nStarting training with Ultralytics YOLO...", flush=True)
      # Initialize YOLO model for classification task.
      model = YOLO(args.model, task="classify")

      # Start model training with specified parameters.
      model.train(
        data=str(outputDir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        verbose=True,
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
        # Explicit data augmentation defaults for classification.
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

      # Print training completion message.
      print("Training finished successfully!", flush=True)

  # Handle any exceptions during dataset preparation or training.
  except Exception as e:
    # Print error message with exception details.
    print(f"ERROR: {e}", flush=True)
    # Import traceback module for detailed error information.
    import traceback

    # Print full traceback.
    traceback.print_exc()
    # Exit with error code.
    sys.exit(1)
