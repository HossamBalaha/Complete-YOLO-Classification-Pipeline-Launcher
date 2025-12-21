import argparse, json, sys, yaml
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
from sklearn.metrics import *
import matplotlib.pyplot as plt
from HMB.PerformanceMetrics import *
from typing import Dict, List, Optional, Tuple


# Discover experiment run directories under the project folder.
def DiscoverRunDirs(projectDir: Path, subset: str) -> List[Path]:
  r'''
  Discover experiment run directories under the project folder.
  - If subset == "tuning", only return runs under project/Tuning/*.
  - If subset == "runs", return top-level runs under project/* except "Tuning" and files.
  - If subset == "all", return both.
  '''

  # Initialize list to store run directories.
  runDirs: List[Path] = []

  # Define tuning root directory path.
  tuningRoot = projectDir / "Tuning"
  # Check if tuning runs should be included and tuning root exists.
  if (subset in ("tuning", "all") and tuningRoot.exists()):
    # Iterate through entries in tuning root.
    for p in sorted(tuningRoot.iterdir()):
      # Check if entry is a directory.
      if (p.is_dir()):
        # Add directory to run list.
        runDirs.append(p)

  # Check if top-level runs should be included.
  if (subset in ("runs", "all")):
    # Iterate through entries in project directory.
    for p in sorted(projectDir.iterdir()):
      # Skip tuning directory.
      if (p.name == "Tuning"):
        # Continue to next entry.
        continue
      # Check if entry is a directory.
      if (p.is_dir()):
        # Check for markers of a run directory.
        if ((p / "args.yaml").exists() or (p / "weights").exists()):
          # Add directory to run list.
          runDirs.append(p)

  # Return discovered run directories.
  return runDirs


# Select weights file for a run directory.
def SelectWeights(runDir: Path) -> Optional[Path]:
  '''
  Pick best.pt if present, else last.pt, else any .pt under weights/.
  '''

  # Define weights directory path.
  weightsDir = runDir / "weights"
  # Check if weights directory exists.
  if (not weightsDir.exists()):
    # Return None if not found.
    return None
  # Define best.pt path.
  best = weightsDir / "best.pt"
  # Return best if exists.
  if (best.exists()):
    return best
  # Define last.pt path.
  last = weightsDir / "last.pt"
  # Return last if exists.
  if (last.exists()):
    return last
  # List any .pt files in weights.
  pts = list(weightsDir.glob("*.pt"))
  # Return first .pt if available else None.
  return pts[0] if pts else None


# Load Ultralytics args.yaml from a run directory.
def LoadArgsYaml(runDir: Path) -> Dict:
  '''
  Load Ultralytics args.yaml from the run directory if present.
  '''

  # Define path to args.yaml.
  ypath = runDir / "args.yaml"
  # Return empty dict if args.yaml not found.
  if (not ypath.exists()):
    return {}
  try:
    # Open and parse YAML content.
    with open(ypath, "r", encoding="utf-8") as f:
      return yaml.safe_load(f) or {}
  except Exception:
    # Return empty dict on parse error.
    return {}


# Compute weighted metrics from confusion matrix.
def ComputeWeightedMetricsFromCM(cm: np.ndarray) -> Dict[str, float]:
  '''
  Compute weighted metrics from a confusion matrix. Prefer HMB if available.
  Fallback to sklearn-based approximations if HMB is missing.
  '''

  # Handle empty confusion matrix.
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

  # Calculate metrics using HMB utility.
  metrics = CalculatePerformanceMetrics(
    cm,
    eps=1e-10,
    addWeightedAverage=True,
    addPerClass=False,
  )
  # Return only weighted entries.
  return {k: float(v) for k, v in metrics.items() if k.startswith("Weighted")}


# Evaluate a single run directory.
def EvaluateRun(
  runDir: Path,
  split: str = "test",
  figuresDir: str = "EvaluationFigures"
) -> Tuple[Dict, Optional[str]]:
  '''
  Evaluate a single run directory. Returns (resultDict, errorMessage).
  resultDict includes hyperparameters (from args.yaml), top-1/top-5, and weighted metrics.
  '''

  # Initialize result dictionary with basic info.
  resultDict: Dict = {
    "run_name": runDir.name,
    "run_path": str(runDir),
    "status"  : "pending",
  }

  # Load arguments from args.yaml.
  argsYaml = LoadArgsYaml(runDir)
  # Attach selected hyperparameters and metadata from args.yaml when available.
  for k in [
    "model", "data", "epochs", "imgsz", "batch", "optimizer",
    "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "patience", "cos_lr",
    "degrees", "translate", "scale", "shear", "hsv_h", "hsv_s", "hsv_v", "flipud", "fliplr", "mosaic", "mixup"
  ]:
    if (k in argsYaml):
      # Store the parameter in result dictionary.
      resultDict[k] = argsYaml[k]

  # Select the best available weights file.
  weightsPath = SelectWeights(runDir)
  # Handle missing weights.
  if (weightsPath is None):
    # Mark as failed due to missing weights and return.
    resultDict["status"] = "failed: missing weights"
    return resultDict, "missing_weights"

  # Determine dataset path for evaluation.
  dataPath = argsYaml.get("data")
  # Fallback to generic default if not specified.
  if (not dataPath):
    # Define default dataset directory.
    defaultDataset = Path("Dataset-YOLO")
    # Use default if exists.
    dataPath = str(defaultDataset) if (defaultDataset.exists()) else None

  # Handle missing dataset path.
  if (not dataPath):
    # Mark as failed due to missing data path and return.
    resultDict["status"] = "failed: dataset path unknown"
    return resultDict, "missing_data"

  try:
    # Initialize YOLO model from selected weights for classification.
    model = YOLO(str(weightsPath), task="classify", verbose=False)

    # Validate model using specified data and split.
    metrics = model.val(data=dataPath, split=split, verbose=False, save=False, save_txt=False, save_conf=False)

    # Extract top-1 and top-5 accuracy metrics if available.
    top1 = float(getattr(metrics, "top1", 0.0))
    top5 = float(getattr(metrics, "top5", 0.0))

    # ClassifyMetrics doesn't expose predictions/ground_truths directly.
    # Manually collect predictions by running inference on split directory.
    try:
      # Build path to split directory.
      datasetPath = Path(dataPath)
      splitDir = datasetPath / split

      # Check if split directory exists.
      if (not splitDir.exists()):
        raise ValueError(f"Split directory not found: {splitDir}")

      # Initialize lists to collect predictions and ground truths.
      allPreds = []
      allPredsProbList = []
      allGts = []
      allGtsProbList = []

      # Get sorted class directories to ensure consistent class indexing.
      classDirs = sorted([d for d in splitDir.iterdir() if d.is_dir()])

      # Iterate through class directories with their indices.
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

            # Extract predicted probabilities if available.
            # Access the underlying data tensor and convert to list.
            try:
              probsData = results[0].probs.data
              # Shape: (num_classes,)
              predProbList = probsData.cpu().numpy().tolist()
            except Exception:
              predProbList = []
            # print(f"    Image: {imgPath.name}, GT: {classIdx}, Pred: {predClass}, Probs: {predProbList}")

            allPredsProbList.append(predProbList)
            gtProbList = [0.0] * len(predProbList)
            if (classIdx < len(gtProbList)):
              gtProbList[classIdx] = 1.0
            allGtsProbList.append(gtProbList)

      # Check if we collected predictions successfully.
      if (len(allPreds) > 0 and len(allGts) > 0):
        # Compute confusion matrix from collected predictions.
        cm = confusion_matrix(allGts, allPreds)
        # Compute weighted metrics using confusion matrix.
        weightedMetrics = ComputeWeightedMetricsFromCM(cm)

        # Update result dictionary with all metrics and status.
        resultDict.update({
          "top1_accuracy": top1,
          "top5_accuracy": top5,
          "status"       : "success",
          **{f: float(v) for f, v in weightedMetrics.items()},
        })

        if (figuresDir):
          try:
            # Create figures directory under run directory.
            figsPath = runDir / figuresDir
            figsPath.mkdir(parents=True, exist_ok=True)

            # Save confusion matrix figure.
            classesNames = [d.name for d in classDirs]
            classes = classesNames if (classesNames) else [str(i) for i in range(cm.shape[0])]

            print(f"  -> Generating confusion matrix figure for {len(classes)} classes.", flush=True)
            PlotConfusionMatrix(
              cm,  # Confusion matrix (2D list or numpy array).
              classes,  # List of class labels.
              normalize=False,  # Whether to normalize the confusion matrix.
              roundDigits=3,  # Number of decimal places to round normalized values.
              title="Confusion Matrix",  # Title of the plot.
              cmap=plt.cm.Blues,  # Colormap for the plot.
              display=False,  # Whether to display the plot.
              save=True,  # Whether to save the plot.
              fileName=str(figsPath / f"{split}_CM_{runDir.name}.pdf"),
              fontSize=15,  # Font size for labels and annotations.
              annotate=True,  # Whether to annotate cells with values.
              figSize=(8, 8),  # Figure size in inches.
              colorbar=True,  # Whether to show colorbar.
              returnFig=False,  # Whether to return the figure object.
              dpi=720,  # DPI for saving the figure.
            )

            print(f"  -> Saved confusion matrix figure to: {figsPath / f'{split}_CM_{runDir.name}.pdf'}", flush=True)

            print("  -> Preparing data for ROC/AUC and PRC figures.", flush=True)
            print(f"     Collected {len(allPredsProbList)} predictions.", flush=True)
            print(f"     Sample predicted probabilities: {allPredsProbList[0] if allPredsProbList else 'N/A'}",
                  flush=True)
            print(f"     Sample ground truth probabilities: {allGtsProbList[0] if allGtsProbList else 'N/A'}",
                  flush=True)
            allPredsProbList = np.array(allPredsProbList)
            allGtsProbList = np.array(allGtsProbList)
            allGtsProbListArgMax = np.argmax(allGtsProbList, axis=1)
            print(f"     Converted predicted probabilities shape: {allPredsProbList.shape}", flush=True)
            print(f"     Converted ground truth probabilities shape: {allGtsProbList.shape}", flush=True)

            print(f"  -> Generating ROC/AUC and PRC figures for {len(classes)} classes.", flush=True)
            print(f"     Predictions shape: {allPredsProbList.shape}, Ground Truths shape: {allGtsProbList.shape}",
                  flush=True)

            PlotROCAUCCurve(
              allGtsProbListArgMax,  # True labels (one-hot or binary).
              allPredsProbList,  # Predicted labels (one-hot or binary).
              classes,  # List of class names.
              areProbabilities=True,  # Whether yPred are probabilities.
              title="ROC Curve & AUC",  # Plot title.
              figSize=(5, 5),  # Figure size.
              cmap=None,  # Colormap for ROC curves.
              display=False,  # Display the plot.
              save=True,  # Save the plot.
              fileName=str(figsPath / f"{split}_ROC_AUC_{runDir.name}.pdf"),
              fontSize=15,  # Font size.
              plotDiagonal=True,  # Plot diagonal reference line.
              annotateAUC=True,  # Annotate AUC value on plot.
              showLegend=True,  # Show legend.
              returnFig=False,  # Return figure object.
              dpi=720,  # DPI for saving the figure.
            )

            PlotPRCCurve(
              allGtsProbListArgMax,  # True labels (one-hot or binary).
              allPredsProbList,  # Predicted labels (one-hot or binary).
              classes,  # List of class names.
              areProbabilities=True,  # Whether yPred are probabilities.
              title="PRC Curve",  # Plot title.
              figSize=(5, 5),  # Figure size.
              cmap=None,  # Colormap for PRC curves.
              display=False,  # Display the plot.
              save=True,  # Save the plot.
              fileName=str(figsPath / f"{split}_PRC_{runDir.name}.pdf"),
              fontSize=15,  # Font size.
              annotateAvg=True,  # Annotate average precision value on plot.
              showLegend=True,  # Show legend.
              returnFig=False,  # Return figure object.
              dpi=720,  # DPI for saving the figure.
            )
            print(f"  -> Saved CM/AUC/PRC figures to: {figsPath}", flush=True)
          except Exception as figError:
            print(f"  -> WARNING: Failed to save CM/AUC/PRC figures: {figError}", flush=True)
      else:
        print("  -> WARNING: No predictions collected during evaluation.", flush=True)
        # No predictions collected, return top-k only.
        resultDict.update({
          "top1_accuracy": top1,
          "top5_accuracy": top5,
          "status"       : "success_no_cm",
        })



    except Exception as cmError:
      print(f"  -> WARNING: Failed to compute confusion matrix: {cmError}", flush=True)
      # Failed to compute confusion matrix, still return top-k metrics.
      resultDict.update({
        "top1_accuracy": top1,
        "top5_accuracy": top5,
        "status"       : f"success_no_cm: {cmError}",
      })

    # Return successful result.
    return resultDict, None

  except Exception as e:
    # Update status with failure reason.
    resultDict["status"] = f"failed: {e}"
    # Return result with error message.
    return resultDict, str(e)


# Main entry point.
def Main():
  # Create argument parser for evaluation script.
  parser = argparse.ArgumentParser(description="Evaluate YOLO11 classification experiments and aggregate metrics.")
  # Add argument for project directory path.
  parser.add_argument("--project", type=str, default="Experiments", help="Project directory containing runs.")
  # Add argument to select subset of runs.
  parser.add_argument(
    "--subset",
    type=str,
    default="tuning",
    choices=["tuning", "runs", "all"],
    help="Which runs to evaluate."
  )
  # Add argument for dataset split to evaluate on.
  parser.add_argument(
    "--split",
    type=str,
    default="test",
    choices=["test", "val"],
    help="Dataset split to evaluate on."
  )
  # Add argument for output CSV filename.
  parser.add_argument(
    "--output",
    type=str,
    default="EvaluationResults.csv",
    help="Output CSV filename (written under project)."
  )
  # Add argument to stop on first failure.
  parser.add_argument("--fail_fast", action="store_true", help="Stop on first failure.")
  # Add argument for CM/AUC/PRC figure output directory.
  parser.add_argument(
    "--figures_dir",
    type=str,
    default="EvaluationFigures",
    help="Directory to save CM/AUC/PRC figures (under each run)."
  )
  # Parse command-line arguments.
  args = parser.parse_args()

  # Convert project directory to Path.
  projectDir = Path(args.project)
  # Check if project directory exists.
  if (not projectDir.exists()):
    # Print error message if not found.
    print(f"ERROR: Project directory does not exist: {projectDir}", flush=True)
    # Exit with error code.
    sys.exit(1)

  # Discover run directories to evaluate.
  runDirs = DiscoverRunDirs(projectDir, args.subset)
  # Check if any runs were found.
  if (not runDirs):
    # Print error message if none found.
    print(f"ERROR: No run directories found under {projectDir} (subset='{args.subset}').", flush=True)
    # Exit with error code.
    sys.exit(1)

  # Print count of discovered runs.
  print(f"Found {len(runDirs)} run(s) to evaluate under '{projectDir}'. Subset='{args.subset}'.", flush=True)

  # Initialize list to store all results.
  allResults: List[Dict] = []
  # Initialize list to store failures.
  failures: List[Tuple[str, str]] = []

  # Iterate through run directories.
  for idx, runDir in enumerate(runDirs, 1):
    # Print current progress and run directory.
    print(f"[{idx}/{len(runDirs)}] Evaluating: {runDir}", flush=True)
    # Evaluate run and capture result and error.
    result, err = EvaluateRun(runDir, split=args.split, figuresDir=args.figures_dir)
    # Append result to all results list.
    allResults.append(result)
    # Check for error message.
    if (err is not None):
      # Record failure with run name and error message.
      failures.append((runDir.name, err))
      # Print warning for the specific run.
      print(f"  -> WARNING: {runDir.name}: {err}", flush=True)
      # Respect fail-fast behavior if enabled.
      if (args.fail_fast):
        # Break out of loop early.
        break

  # Create DataFrame from all results.
  df = pd.DataFrame(allResults)
  # Define output CSV path under project directory.
  outPath = projectDir / args.output
  # Save DataFrame to CSV file.
  df.to_csv(outPath, index=False)
  # Print save location message.
  print(f"\nAggregated evaluation results saved to: {outPath}", flush=True)

  # Create JSON summary with key information.
  summary = {
    "project"    : str(projectDir),
    "subset"     : args.subset,
    "split"      : args.split,
    "count"      : len(allResults),
    "failures"   : [{"run": r, "error": e} for r, e in failures],
    "top_by_top1": df.sort_values("top1_accuracy", ascending=False).head(5).to_dict(orient="records") if (
      "top1_accuracy" in df.columns) else [],
  }
  # Define summary JSON path.
  summaryPath = projectDir / "EvaluationSummary.json"
  # Write summary JSON to file.
  with open(summaryPath, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
  # Print summary save location.
  print(f"Summary written to: {summaryPath}", flush=True)

  # Print small top-5 preview if metrics available.
  if (("top1_accuracy" in df.columns) and ("run_name" in df.columns)):
    # Print header for top configurations.
    print("\nTop 5 by Top-1 Accuracy:", flush=True)
    # Select top 5 rows by Top-1 Accuracy.
    top5 = df.sort_values("top1_accuracy", ascending=False).head(5)
    # Iterate through top 5 rows and print.
    for i, row in enumerate(top5.itertuples(index=False), 1):
      # Extract run name.
      rn = getattr(row, "run_name", "N/A")
      # Extract Top-1 accuracy.
      t1 = getattr(row, "top1_accuracy", 0.0)
      # Extract Top-5 accuracy.
      t5 = getattr(row, "top5_accuracy", 0.0)
      # Print formatted line for this configuration.
      print(f"  {i}. {rn}: Top-1={t1 * 100:.2f}%, Top-5={t5 * 100:.2f}%", flush=True)
      # Print the weighted metrics if available.
      for metric in [
        "Weighted Precision", "Weighted Recall", "Weighted F1",
        "Weighted Accuracy", "Weighted Specificity", "Weighted BAC", "Weighted Average"
      ]:
        if (metric in df.columns):
          mv = getattr(row, metric, 0.0)
          print(f"       {metric}: {mv * 100:.2f}%", flush=True)


# Execute main when script is run directly.
if (__name__ == "__main__"):
  # Call main entry point.
  Main()
