# Import required libraries.
import argparse, sys, json, pickle, shutil, os
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import HMB.StatisticalAnalysisHelper as sah
from HMB.PerformanceMetrics import *


# Load hyperparameters from JSON file.
def LoadHyperparameters(hparamsJsonPath: Path, configName: str):
  '''
  Load hyperparameters from hyperparameters.json based on config name.

  Args:
    hparamsJsonPath: Path to hyperparameters.json
    configName: Name of the configuration (e.g., "VeryLowLR")

  Returns:
    Dictionary of hyperparameters for the specified config
  '''
  # Load JSON file.
  with open(hparamsJsonPath, 'r') as f:
    allConfigs = json.load(f)

  # Find matching configuration.
  for config in allConfigs:
    if (config.get("name") == configName):
      print(f"Loaded hyperparameters for config: {configName}", flush=True)
      return config

  # If not found, raise error.
  raise ValueError(f"Configuration '{configName}' not found in {hparamsJsonPath}")


# Perform multiple trials with different data splits and training.
def PerformMultiTrialEvaluation(
  modelPath: Path,
  datasetPath: Path,
  numTrials: int = 10,
  outputDir: Path = None,
  seed: int = np.random.randint(0, 10000),
  trainSplitRatio: float = 0.8,
  epochs: int = 50,
  batchSize: int = None,
  modelArch: str = None,
  configName: str = None,
  hparamsJsonPath: Path = None,
):
  '''
  Perform multiple trials with different random splits of the dataset.
  For each trial: train a new model on train split, evaluate on test split.
  Stores predictions and ground truths for each trial for later analysis.

  Parameters:
    modelPath: Path to the trained model weights (best.pt) - used to determine model architecture.
    datasetPath: Path to the dataset directory (e.g., IQ-OTHNCCD-YOLO).
    numTrials: Number of trials to perform with different splits.
    outputDir: Directory to save trial results (default: same as modelPath).
    seed: Random seed for reproducibility.
    trainSplitRatio: Ratio of data to use for training (rest used for testing).
    epochs: Number of epochs to train each trial model.
    batchSize: Batch size for training (auto-detected from best record if None).
    modelArch: YOLO model architecture (auto-detected from best record if None).
    configName: Hyperparameter configuration name from best model (e.g., "VeryLowLR").
    hparamsJsonPath: Path to hyperparameters.json file.

  Returns:
    Dictionary containing all trial results and statistics.
  '''

  # Determine model architecture from best model if not provided.
  if (modelArch is None):
    # Extract architecture name from model path (e.g., runs/classify/train/weights/best.pt -> yolo11s-cls.pt).
    # Try to infer from the parent run directory.
    try:
      runPath = modelPath.parent.parent.parent
      # Look for architecture in run name or use default based on best.pt content.
      if (runPath.name and "yolo" in runPath.name.lower()):
        # Extract model size from run name (e.g., yolo11l-cls_Default -> yolo11l-cls).
        runNameParts = runPath.name.split("_")
        if (len(runNameParts) > 0):
          modelNameCandidate = runNameParts[0]
          if ("yolo" in modelNameCandidate.lower()):
            modelArch = modelNameCandidate + ".pt"

      # If still not found, try to determine from model path structure.
      if (modelArch is None):
        # Load the model to inspect its architecture.
        print(f"Detecting model architecture from: {modelPath}", flush=True)
        tempModel = YOLO(str(modelPath))
        # Extract model info to determine architecture.
        modelInfo = str(tempModel.model)
        if ("11l" in modelInfo or "11l" in modelPath.parent.parent.parent.name):
          modelArch = "yolo11l-cls.pt"
        elif ("11m" in modelInfo or "11m" in modelPath.parent.parent.parent.name):
          modelArch = "yolo11m-cls.pt"
        elif ("11s" in modelInfo or "11s" in modelPath.parent.parent.parent.name):
          modelArch = "yolo11s-cls.pt"
        else:
          modelArch = "yolo11s-cls.pt"  # Default fallback.
    except Exception as e:
      print(f"  Warning: Could not auto-detect model architecture: {e}", flush=True)
      print(f"  Using default: yolo11s-cls.pt", flush=True)
      modelArch = "yolo11s-cls.pt"

  # Set default batch size if not provided.
  if (batchSize is None):
    batchSize = 32  # Default fallback batch size.

  # Print trial header.
  print(f"\n{'=' * 80}", flush=True)
  print(f"MULTI-TRIAL EVALUATION WITH SEPARATE TRAINING AND TESTING", flush=True)
  print(f"{'=' * 80}\n", flush=True)
  print(f"Reference Model: {modelPath}", flush=True)
  print(f"Dataset: {datasetPath}", flush=True)
  print(f"Number of trials: {numTrials}", flush=True)
  print(f"Train/Test Split Ratio: {trainSplitRatio:.2f}/{1 - trainSplitRatio:.2f}", flush=True)
  print(f"Epochs per trial: {epochs}", flush=True)
  print(f"Batch size: {batchSize}", flush=True)
  print(f"Model architecture: {modelArch}", flush=True)
  print(f"Random seed: {seed}\n", flush=True)

  # Set output directory if not provided.
  if (outputDir is None):
    outputDir = Path(datasetPath).parent / "MultiTrialResults_WithTraining"

  # Create output directory.
  outputDir.mkdir(parents=True, exist_ok=True)
  print(f"Results will be saved to: {outputDir}\n", flush=True)

  # Collect all images and their ground truth labels from all directories.
  print("Collecting all images for multi-trial cross-validation...", flush=True)
  allImages = []
  allLabels = []
  classNames = []
  classNameToIdx = {}

  # Get sorted class directories from training data.
  datasetPath = Path(datasetPath)
  trainDir = datasetPath / "train"
  if (not trainDir.exists()):
    raise ValueError(f"Train directory not found: {trainDir}")

  classDirs = sorted([d for d in trainDir.iterdir() if d.is_dir()])

  # Iterate through each class directory and collect ALL images.
  for classIdx, classDir in enumerate(classDirs):
    classNames.append(classDir.name)
    classNameToIdx[classDir.name] = classIdx

    # Get all image files.
    imageFiles = (
      list(classDir.glob("*.jpg"))
      + list(classDir.glob("*.jpeg"))
      + list(classDir.glob("*.png"))
      + list(classDir.glob("*.JPG"))
      + list(classDir.glob("*.JPEG"))
      + list(classDir.glob("*.PNG"))
    )

    # Also collect from val and test directories.
    valDir = datasetPath / "val" / classDir.name
    testDir = datasetPath / "test" / classDir.name
    if (valDir.exists()):
      imageFiles.extend(
        list(valDir.glob("*.jpg"))
        + list(valDir.glob("*.jpeg"))
        + list(valDir.glob("*.png"))
        + list(valDir.glob("*.JPG"))
        + list(valDir.glob("*.JPEG"))
        + list(valDir.glob("*.PNG"))
      )
    if (testDir.exists()):
      imageFiles.extend(
        list(testDir.glob("*.jpg"))
        + list(testDir.glob("*.jpeg"))
        + list(testDir.glob("*.png"))
        + list(testDir.glob("*.JPG"))
        + list(testDir.glob("*.JPEG"))
        + list(testDir.glob("*.PNG"))
      )

    # Add images and labels.
    for imgPath in imageFiles:
      allImages.append(str(imgPath))
      allLabels.append(classIdx)

  # Convert to numpy arrays.
  allImages = np.array(allImages)
  allLabels = np.array(allLabels)

  print(f"Found {len(allImages)} total images across {len(classNames)} classes", flush=True)
  print(f"Classes: {classNames}", flush=True)
  print(f"Class distribution: {np.bincount(allLabels)}\n", flush=True)

  # Initialize storage for all trials.
  allTrialResults = []
  allTrialPredictions = []
  allTrialGroundTruths = []
  allTrialProbabilities = []
  trialModelPaths = []

  # Set random seed.
  np.random.seed(seed)

  # Perform multiple trials.
  for trialIdx in range(numTrials):
    print(f"\n{'-' * 80}", flush=True)
    print(f"TRIAL {trialIdx + 1}/{numTrials}", flush=True)
    print(f"{'-' * 80}\n", flush=True)

    # Create random train/test split for this trial using stratified split.
    trainIndices, testIndices = train_test_split(
      np.arange(len(allImages)),
      test_size=1 - trainSplitRatio,
      stratify=allLabels,
      random_state=seed + trialIdx,
    )

    trialTrainImages = allImages[trainIndices]
    trialTrainLabels = allLabels[trainIndices]
    trialTestImages = allImages[testIndices]
    trialTestLabels = allLabels[testIndices]

    print(f"Train set: {len(trialTrainImages)} images, {np.bincount(trialTrainLabels)}", flush=True)
    print(f"Test set: {len(trialTestImages)} images, {np.bincount(trialTestLabels)}", flush=True)

    # Create temporary dataset structure for this trial.
    trialDataDir = outputDir / f"Trial_{trialIdx + 1:03d}" / "dataset"
    trialDataDir.mkdir(parents=True, exist_ok=True)

    # Create train/val/test directories.
    for split in ["train", "val", "test"]:
      for className in classNames:
        (trialDataDir / split / className).mkdir(parents=True, exist_ok=True)

    # Copy training images to trial dataset.
    print("\nPreparing training dataset for this trial...", flush=True)
    for imgIdx, (imgPath, label) in enumerate(zip(trialTrainImages, trialTrainLabels)):
      className = classNames[label]
      destPath = trialDataDir / "train" / className / Path(imgPath).name
      try:
        shutil.copy(imgPath, destPath)
      except Exception as e:
        print(f"  Warning: Could not copy {imgPath}: {e}", flush=True)

    # Copy testing images to trial dataset.
    print("Preparing testing dataset for this trial...", flush=True)
    for imgIdx, (imgPath, label) in enumerate(zip(trialTestImages, trialTestLabels)):
      className = classNames[label]
      destPath = trialDataDir / "test" / className / Path(imgPath).name
      try:
        shutil.copy(imgPath, destPath)
      except Exception as e:
        print(f"  Warning: Could not copy {imgPath}: {e}", flush=True)

    # Create dummy val set (copy from train).
    print("Creating validation dataset (copy of train)...", flush=True)
    for className in classNames:
      valSrcDir = trialDataDir / "train" / className
      valDstDir = trialDataDir / "val" / className
      for imgFile in valSrcDir.glob("*"):
        try:
          destPath = valDstDir / imgFile.name
          shutil.copy(imgFile, destPath)
        except Exception as e:
          print(f"  Warning: Could not copy {imgFile}: {e}", flush=True)

    # Create dataset.yaml for this trial.
    trialYamlPath = trialDataDir / "dataset.yaml"
    trialYamlContent = f"""path: {trialDataDir}
train: train
val: val
test: test
nc: {len(classNames)}
names: {{{', '.join([f'{i}: {name}' for i, name in enumerate(classNames)])}}}
"""
    with open(trialYamlPath, "w") as f:
      f.write(trialYamlContent)
    print(f"Dataset YAML created: {trialYamlPath}", flush=True)

    # Train a new model for this trial.
    print(f"\nTraining model for trial {trialIdx + 1}...", flush=True)
    trialModel = YOLO(modelArch, task="classify", verbose=False)

    # Set trial-specific output directory for model.
    trialModelDir = outputDir / f"Trial_{trialIdx + 1:03d}" / "weights"
    trialModelDir.mkdir(parents=True, exist_ok=True)

    # Load hyperparameters if config name is provided.
    hparams = {}
    if (configName and hparamsJsonPath):
      try:
        print(f"Loading hyperparameters for config: {configName}", flush=True)
        hparams = LoadHyperparameters(hparamsJsonPath, configName)
        # Remove the 'name' field as it's not a YOLO training parameter.
        hparams.pop("name", None)
        print(f"Hyperparameters loaded: {list(hparams.keys())}", flush=True)
      except Exception as e:
        print(f"  Warning: Could not load hyperparameters: {e}", flush=True)
        print(f"  Using default hyperparameters", flush=True)

    # If hyperparameters were loaded, use them; otherwise use defaults.
    if (hparams):
      # Use loaded hyperparameters from JSON.
      train_kwargs = {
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
        **hparams,  # Merge loaded hyperparameters.
      }
    else:
      # Use default hardcoded hyperparameters.
      train_kwargs = {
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

    # Train the model with kwargs.
    results = trialModel.train(**train_kwargs)

    print(f"Training completed for trial {trialIdx + 1}", flush=True)

    # Get the best model path from training results.
    trialBestModelPath = outputDir / f"Trial_{trialIdx + 1:03d}" / "training" / "weights" / "best.pt"
    if (not trialBestModelPath.exists()):
      raise FileNotFoundError(f"Best model not found for trial {trialIdx + 1}: {trialBestModelPath}")

    trialModelPaths.append(str(trialBestModelPath))
    print(f"Best model saved: {trialBestModelPath}", flush=True)

    # Load the trained model and perform inference on test set.
    print(f"\nRunning inference on test set ({len(trialTestImages)} images)...", flush=True)
    trialModel = YOLO(str(trialBestModelPath), task="classify", verbose=False)

    # Initialize lists for this trial.
    trialPreds = []
    trialGts = []
    trialProbs = []

    # Run predictions on all test images.
    for imgIdx, imgPath in enumerate(trialTestImages):
      # Show progress every 20 images.
      if ((imgIdx + 1) % 20 == 0 or imgIdx == 0):
        print(f"  Processing image {imgIdx + 1}/{len(trialTestImages)}...", flush=True)

      # Run prediction.
      results = trialModel.predict(imgPath, verbose=False)

      # Extract predicted class and probabilities.
      if (len(results) > 0 and hasattr(results[0], "probs")):
        predClass = int(results[0].probs.top1)

        # Extract probabilities.
        try:
          probsData = results[0].probs.data
          predProbs = probsData.cpu().numpy().tolist()
        except Exception:
          # Fallback to zeros if extraction fails.
          predProbs = [0.0] * len(classNames)

        # Store results.
        trialPreds.append(predClass)
        trialGts.append(trialTestLabels[imgIdx])
        trialProbs.append(predProbs)

    # Convert to numpy arrays.
    trialPreds = np.array(trialPreds)
    trialGts = np.array(trialGts)
    trialProbs = np.array(trialProbs)

    print(f"\nCompleted predictions for trial {trialIdx + 1}", flush=True)
    print(f"Predictions shape: {trialPreds.shape}", flush=True)
    print(f"Ground truths shape: {trialGts.shape}", flush=True)
    print(f"Probabilities shape: {trialProbs.shape}", flush=True)

    # Calculate metrics for this trial.
    trialAccuracy = accuracy_score(trialGts, trialPreds)
    trialCM = confusion_matrix(trialGts, trialPreds)

    # Calculate weighted metrics.
    try:
      trialMetrics = CalculatePerformanceMetrics(
        trialCM,
        eps=1e-10,
        addWeightedAverage=True,
        addPerClass=False,
      )
      weightedMetrics = {k: float(v) for k, v in trialMetrics.items() if k.startswith("Weighted")}
    except Exception:
      weightedMetrics = {}

    # Store trial results.
    trialResult = {
      "trial"           : trialIdx + 1,
      "accuracy"        : float(trialAccuracy),
      "num_samples"     : len(trialPreds),
      "confusion_matrix": trialCM.tolist(),
      **weightedMetrics,
    }

    # Print trial results.
    print(f"\nTrial {trialIdx + 1} Results:", flush=True)
    print(f"  Accuracy: {trialAccuracy:.4f} ({trialAccuracy * 100:.2f}%)", flush=True)
    if ("Weighted Average" in weightedMetrics):
      print(f"  Weighted Average: {weightedMetrics['Weighted Average']:.4f}", flush=True)

    # Add to storage.
    allTrialResults.append(trialResult)
    allTrialPredictions.append(trialPreds)
    allTrialGroundTruths.append(trialGts)
    allTrialProbabilities.append(trialProbs)

  # Calculate summary statistics across all trials.
  print(f"\n{'=' * 80}", flush=True)
  print("SUMMARY STATISTICS ACROSS ALL TRIALS", flush=True)
  print(f"{'=' * 80}\n", flush=True)

  accuracies = [r["accuracy"] for r in allTrialResults]
  weightedAvgs = [r.get("Weighted Average", 0.0) for r in allTrialResults]

  summaryStats = {
    "num_trials"           : numTrials,
    "num_samples_per_trial": len(allImages),
    "num_classes"          : len(classNames),
    "class_names"          : classNames,
    "seed"                 : seed,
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

  # Print summary.
  print(f"Accuracy:", flush=True)
  print(f"  Mean: {summaryStats['accuracy']['mean']:.4f} ({summaryStats['accuracy']['mean'] * 100:.2f}%)", flush=True)
  print(f"  Std:  {summaryStats['accuracy']['std']:.4f}", flush=True)
  print(f"  Min:  {summaryStats['accuracy']['min']:.4f}", flush=True)
  print(f"  Max:  {summaryStats['accuracy']['max']:.4f}", flush=True)
  print(f"\nWeighted Average:", flush=True)
  print(f"  Mean: {summaryStats['weighted_average']['mean']:.4f}", flush=True)
  print(f"  Std:  {summaryStats['weighted_average']['std']:.4f}", flush=True)
  print(f"  Min:  {summaryStats['weighted_average']['min']:.4f}", flush=True)
  print(f"  Max:  {summaryStats['weighted_average']['max']:.4f}", flush=True)

  # Save results to files.
  print(f"\n{'=' * 80}", flush=True)
  print("SAVING RESULTS", flush=True)
  print(f"{'=' * 80}\n", flush=True)

  # Save summary statistics as JSON.
  summaryPath = outputDir / "SummaryStatistics.json"
  with open(summaryPath, "w") as f:
    json.dump(summaryStats, f, indent=2)
  print(f"✓ Summary statistics saved: {summaryPath}", flush=True)

  # Save detailed trial results as JSON.
  trialsPath = outputDir / "TrialResults.json"
  with open(trialsPath, "w") as f:
    json.dump(allTrialResults, f, indent=2)
  print(f"✓ Trial results saved: {trialsPath}", flush=True)

  # Save predictions and ground truths as numpy arrays.
  predsPath = outputDir / "AllPredictions.npy"
  np.save(predsPath, np.array(allTrialPredictions))
  print(f"✓ Predictions saved: {predsPath}", flush=True)

  gtsPath = outputDir / "AllGroundTruths.npy"
  np.save(gtsPath, np.array(allTrialGroundTruths))
  print(f"✓ Ground truths saved: {gtsPath}", flush=True)

  probsPath = outputDir / "AllProbabilities.npy"
  np.save(probsPath, np.array(allTrialProbabilities))
  print(f"✓ Probabilities saved: {probsPath}", flush=True)

  # Save everything as a single pickle file for convenience.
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
  with open(picklePath, "wb") as f:
    pickle.dump(pickleData, f)
  print(f"✓ Complete results saved: {picklePath}", flush=True)

  # Create a summary CSV for easy viewing.
  summaryDF = pd.DataFrame(allTrialResults)
  csvPath = outputDir / "TrialResults.csv"
  summaryDF.to_csv(csvPath, index=False)
  print(f"✓ Trial results CSV saved: {csvPath}", flush=True)

  # Generate weighted metrics CSV report.
  metricsCSVPath = GenerateWeightedMetricsCSV(allTrialResults, outputDir)
  print(f"✓ Weighted metrics CSV saved: {metricsCSVPath}", flush=True)

  dataSah, namesSah, metricsSah = sah.ExtractDataFromSummaryFile(metricsCSVPath)
  print("\nWeighted Metrics Summary Table:", flush=True)
  print("Names:", namesSah, flush=True)
  print("Metrics:", metricsSah, flush=True)
  for record in dataSah:
    print(record, flush=True)

  # Plot metrics using StatisticalAnalysisHelper.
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
  print("✓ Performance plots generated.", flush=True)

  # Generate statistical analysis report.
  print("\nGenerating statistical analysis report...", flush=True)
  overallReport = []
  for metric in metricsSah:
    for i, data in enumerate(dataSah):
      report = sah.StatisticalAnalysis(
        data[metric]["Trials"],
        hypothesizedMean=data[metric]["Mean"],
        secondMetricList=None
      )
      report["Type"] = namesSah[i]
      report["Metric"] = metric

      overallReport.append(report)
  reportDF = pd.DataFrame(overallReport)
  reportCsvPath = outputDir / "StatisticalAnalysisReport.csv"
  reportDF.to_csv(reportCsvPath, index=False)
  print(f"✓ Statistical analysis report saved: {reportCsvPath}", flush=True)

  print(f"\n{'=' * 80}", flush=True)
  print("MULTI-TRIAL EVALUATION COMPLETE!", flush=True)
  print(f"{'=' * 80}\n", flush=True)

  # Return summary statistics and results.
  return {
    "summary"   : summaryStats,
    "results"   : allTrialResults,
    "output_dir": str(outputDir),
  }


# Generate weighted metrics CSV report from trial results.
def GenerateWeightedMetricsCSV(allTrialResults: list, outputDir: Path):
  '''
  Generate a CSV file containing weighted metrics from all trials.

  Format:
    - Header: Precision, Recall, F1, Accuracy, Specificity, Average
    - Subheader: Metric, Metric, Metric, Metric, Metric, Metric
    - Rows: One per trial with values for each metric

  Args:
    allTrialResults: List of trial result dictionaries.
    outputDir: Output directory for the CSV file.

  Returns:
    Path to the generated CSV file.
  '''

  # Define metric columns to export.
  metricColumns = [
    "Weighted Precision",
    "Weighted Recall",
    "Weighted F1",
    "Weighted Accuracy",
    "Weighted Specificity",
    "Weighted Average",
  ]

  # Extract column names (remove "Weighted " prefix for cleaner header).
  columnNames = [col.replace("Weighted ", "") for col in metricColumns]

  # Initialize data for CSV.
  csvData = []

  # Add subheader row.
  csvData.append(["Metric"] * len(columnNames))

  # Extract metrics from each trial result.
  for trialResult in allTrialResults:
    rowData = []
    for metricCol in metricColumns:
      # Get metric value from trial result, default to 0.0 if not present.
      metricValue = trialResult.get(metricCol, 0.0)
      rowData.append(float(metricValue))
    csvData.append(rowData)

  # Create DataFrame with metric data.
  metricsDF = pd.DataFrame(csvData, columns=columnNames)

  # Save to CSV file.
  csvPath = outputDir / "WeightedMetrics.csv"
  metricsDF.to_csv(csvPath, index=False)

  # Print the data to console for verification.
  print(f"\nWeighted Metrics Report:", flush=True)
  print(f"{metricsDF.to_string(index=False)}", flush=True)

  return csvPath


# Load and use the top-1 model from evaluation results.
def GetTop1ModelFromEvaluation(evaluationCsv: Path):
  '''
  Load evaluation results CSV and extract the top-1 model path, architecture, and batch size.

  Args:
    evaluationCsv: Path to evaluation_results.csv

  Returns:
    Tuple of (modelPath, modelArch, batchSize) extracted from the best performing run
  '''
  # Load evaluation results.
  print(f"Loading evaluation results from: {evaluationCsv}", flush=True)
  df = pd.read_csv(evaluationCsv)

  # Check required columns.
  if ("Weighted Average" not in df.columns):
    raise ValueError("'Weighted Average' column not found in evaluation results!")

  if ("run_name" not in df.columns):
    raise ValueError("'run_name' column not found in evaluation results!")

  if ("model" not in df.columns):
    raise ValueError("'model' column not found in evaluation results!")

  if ("batch" not in df.columns):
    raise ValueError("'batch' column not found in evaluation results!")

  # Filter successful runs.
  successfulRuns = df[df["status"] == "success"]

  if (len(successfulRuns) == 0):
    raise ValueError("No successful runs found in evaluation results!")

  # Find the best run by Weighted Average.
  bestIdx = successfulRuns["Weighted Average"].idxmax()
  bestRun = successfulRuns.loc[bestIdx]

  # Extract run information.
  runName = bestRun["run_name"]
  weightedAvg = bestRun["Weighted Average"]
  top1Acc = bestRun.get("top1_accuracy", 0.0)
  modelArch = bestRun["model"]  # Extract model architecture from CSV.
  batchSize = int(bestRun["batch"])  # Extract batch size from CSV.

  # Extract config name from run_name (e.g., "yolo11l-cls_VeryLowLR" -> "VeryLowLR").
  configName = None
  if ("_" in runName):
    configName = runName.split("_", 1)[1]  # Split at first underscore and take everything after.

  print(f"\nTop-1 Model Found:", flush=True)
  print(f"  Run: {runName}", flush=True)
  print(f"  Config: {configName}", flush=True)
  print(f"  Weighted Average: {weightedAvg:.4f}", flush=True)
  print(f"  Top-1 Accuracy: {top1Acc:.4f}", flush=True)
  print(f"  Model Architecture: {modelArch}", flush=True)
  print(f"  Batch Size: {batchSize}", flush=True)

  # Construct path to model weights.
  # Assuming structure: Experiments/Tuning/{run_name}/weights/best.pt.
  projectDir = evaluationCsv.parent
  modelPath = projectDir / "Tuning" / runName / "weights" / "best.pt"

  # Check if model exists.
  if (not modelPath.exists()):
    # Try alternative path: Experiments/{run_name}/weights/best.pt.
    modelPath = projectDir / runName / "weights" / "best.pt"

  if (not modelPath.exists()):
    raise FileNotFoundError(f"Model weights not found: {modelPath}")

  print(f"  Model Path: {modelPath}\n", flush=True)

  # Return tuple of model path, architecture, batch size, and config name.
  return modelPath, modelArch, batchSize, configName


# Main entry point.
def Main():
  # Create argument parser.
  parser = argparse.ArgumentParser(
    description="Perform multiple trials with different data splits using top-1 model from evaluation results."
  )

  # Add argument for evaluation CSV path.
  parser.add_argument(
    "--evalCsv",
    type=str,
    default="Experiments/EvaluationResults.csv",
    help="Path to evaluation results CSV file.",
  )

  # Add argument for dataset path.
  parser.add_argument(
    "--dataset",
    type=str,
    default="IQ-OTHNCCD-YOLO",
    help="Path to dataset directory (containing test/ folder).",
  )

  # Add argument for number of trials.
  parser.add_argument(
    "--numTrials",
    type=int,
    default=10,
    help="Number of trials to perform with different splits (default: 10).",
  )

  # Add argument for output directory.
  parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Output directory for trial results (default: auto-generated under model directory).",
  )

  # Add argument for random seed.
  parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Random seed for reproducibility (default: 42).",
  )

  # Add argument for train/test split ratio.
  parser.add_argument(
    "--trainSplit",
    type=float,
    default=0.8,
    help="Ratio of data to use for training (default: 0.8 = 80% train, 20% test).",
  )

  # Add argument for epochs per trial.
  parser.add_argument(
    "--epochs",
    type=int,
    default=50,
    help="Number of epochs to train each trial model (default: 50).",
  )

  # Add argument for batch size per trial.
  parser.add_argument(
    "--batchSize",
    type=int,
    default=None,
    help="Batch size for training (default: from best evaluation record).",
  )

  # Add argument for hyperparameters JSON path.
  parser.add_argument(
    "--hparams",
    type=str,
    default="hyperparameters.json",
    help="Path to hyperparameters.json file (default: hyperparameters.json).",
  )

  # Parse arguments.
  args = parser.parse_args()

  # Convert paths to Path objects.
  evalCsvPath = Path(args.evalCsv)
  datasetPath = Path(args.dataset)
  outputDir = Path(args.output) if (args.output) else None
  hparamsJsonPath = Path(args.hparams)

  # Check if evaluation CSV exists.
  if (not evalCsvPath.exists()):
    print(f"ERROR: Evaluation CSV not found: {evalCsvPath}", flush=True)
    sys.exit(1)

  # Check if dataset directory exists.
  if (not datasetPath.exists()):
    print(f"ERROR: Dataset directory not found: {datasetPath}", flush=True)
    sys.exit(1)

  # Check if hyperparameters JSON exists.
  if (not hparamsJsonPath.exists()):
    print(f"WARNING: Hyperparameters JSON not found: {hparamsJsonPath}", flush=True)
    print(f"Using default hyperparameters instead.", flush=True)
    hparamsJsonPath = None

  try:
    # Get top-1 model from evaluation results.
    modelPath, modelArch, batchSize, configName = GetTop1ModelFromEvaluation(evalCsvPath)

    # Override batch size if provided via CLI.
    if (args.batchSize is not None):
      print(f"Overriding batch size: {batchSize} -> {args.batchSize}", flush=True)
      batchSize = args.batchSize

    # Perform multi-trial evaluation.
    results = PerformMultiTrialEvaluation(
      modelPath=modelPath,
      datasetPath=datasetPath,
      numTrials=args.numTrials,
      outputDir=outputDir,
      seed=args.seed,
      trainSplitRatio=args.trainSplit,
      epochs=args.epochs,
      batchSize=batchSize,
      modelArch=modelArch,
      configName=configName,
      hparamsJsonPath=hparamsJsonPath,
    )

    print(f"\nResults saved to: {results['output_dir']}", flush=True)
    print("\nFiles generated:", flush=True)
    print("  - SummaryStatistics.json      : Overall statistics across trials", flush=True)
    print("  - TrialResults.json           : Detailed results per trial", flush=True)
    print("  - TrialResults.csv            : Results in CSV format", flush=True)
    print("  - WeightedMetrics.csv         : Weighted metrics per trial (Precision, Recall, F1, etc.)", flush=True)
    print("  - AllPredictions.npy          : Predictions for all trials (numpy)", flush=True)
    print("  - AllGroundTruths.npy         : Ground truths for all trials (numpy)", flush=True)
    print("  - AllProbabilities.npy        : Probabilities for all trials (numpy)", flush=True)
    print("  - CompleteResults.pkl         : Everything in one pickle file", flush=True)

    # Test multi-trial plotting functions.
    print(f"\n{'=' * 80}", flush=True)
    print("GENERATING MULTI-TRIAL ROC AND PR CURVES", flush=True)
    print(f"{'=' * 80}\n", flush=True)

    try:
      # Load the saved data using the correct output directory path.
      outputDirPath = Path(results["output_dir"])
      print(f"Loading data from: {outputDirPath}", flush=True)

      # Check if files exist before loading.
      gtsFile = outputDirPath / "AllGroundTruths.npy"
      probsFile = outputDirPath / "AllProbabilities.npy"
      summaryFile = outputDirPath / "SummaryStatistics.json"

      if (not gtsFile.exists()):
        raise FileNotFoundError(f"Ground truths file not found: {gtsFile}")
      if (not probsFile.exists()):
        raise FileNotFoundError(f"Probabilities file not found: {probsFile}")
      if (not summaryFile.exists()):
        raise FileNotFoundError(f"Summary file not found: {summaryFile}")

      allGts = np.load(gtsFile)
      allProbs = np.load(probsFile)

      # Get class names from summary.
      with open(summaryFile, "r") as f:
        summaryData = json.load(f)
      classNames = summaryData["class_names"]

      # Convert to list of arrays (one per trial).
      allGtsList = [allGts[i] for i in range(allGts.shape[0])]
      allProbsList = [allProbs[i] for i in range(allProbs.shape[0])]

      print(f"Loaded {len(allGtsList)} trials", flush=True)
      print(f"Ground truths shape per trial: {allGtsList[0].shape}", flush=True)
      print(f"Probabilities shape per trial: {allProbsList[0].shape}", flush=True)
      print(f"Classes: {classNames}\n", flush=True)

      # Generate multi-trial ROC-AUC plot.
      print("Generating multi-trial ROC-AUC plot...", flush=True)
      rocResults = PlotMultiTrialROCAUC(
        allYTrue=allGtsList,
        allYPred=allProbsList,
        classes=classNames,
        confidenceLevel=0.95,
        title="Multi-Trial ROC Curve with 95% Confidence Intervals",
        figSize=(10, 8),
        display=False,
        save=True,
        fileName=str(outputDirPath / "MultiTrial_ROC_AUC.pdf"),
        fontSize=16,
        dpi=300,
      )

      # Print ROC results.
      print("\nMulti-Trial ROC-AUC Results:", flush=True)
      for className, metrics in rocResults.items():
        print(f"  {className}:", flush=True)
        print(f"    Mean AUC: {metrics['mean_auc']:.4f} ± {metrics['std_auc']:.4f}", flush=True)
        print(f"    95% CI: [{metrics['auc_ci_lower']:.4f}, {metrics['auc_ci_upper']:.4f}]", flush=True)

      # Generate multi-trial PR curve plot.
      print("\nGenerating multi-trial Precision-Recall plot...", flush=True)
      prResults = PlotMultiTrialPRCurve(
        allYTrue=allGtsList,
        allYPred=allProbsList,
        classes=classNames,
        confidenceLevel=0.95,
        title="Multi-Trial Precision-Recall Curve with 95% CI",
        figSize=(10, 8),
        display=False,
        save=True,
        fileName=str(outputDirPath / "MultiTrial_PRC.pdf"),
        fontSize=16,
        dpi=300,
      )

      # Print PR results.
      print("\nMulti-Trial Precision-Recall Results:", flush=True)
      for className, metrics in prResults.items():
        print(f"  {className}:", flush=True)
        print(f"    Mean AP: {metrics['mean_ap']:.4f} ± {metrics['std_ap']:.4f}", flush=True)
        print(f"    95% CI: [{metrics['ap_ci_lower']:.4f}, {metrics['ap_ci_upper']:.4f}]", flush=True)

      print(f"\n✓ Multi-trial plots saved:", flush=True)
      print(f"  - {outputDirPath / 'MultiTrial_ROC_AUC.pdf'}", flush=True)
      print(f"  - {outputDirPath / 'MultiTrial_PRC.pdf'}", flush=True)

    except ImportError as ie:
      print(f"\n[WARNING] Could not import MultiTrialPlotting module: {ie}", flush=True)
      print("Skipping multi-trial plot generation.", flush=True)
      print("Make sure the MultiTrialPlotting.py file is in Draft/ directory or PYTHONPATH.", flush=True)
    except FileNotFoundError as fnf:
      print(f"\n[WARNING] File not found during plotting: {fnf}", flush=True)
      print(f"Expected files in: {outputDirPath}", flush=True)
      print("Make sure the multi-trial evaluation completed successfully.", flush=True)
    except Exception as plotError:
      print(f"\n[WARNING] Failed to generate multi-trial plots: {plotError}", flush=True)
      print(f"Output directory was: {outputDirPath}", flush=True)
      import traceback
      traceback.print_exc()

  except Exception as e:
    print(f"\nERROR: {e}", flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)


# Execute main when script is run directly.
if (__name__ == "__main__"):
  Main()
