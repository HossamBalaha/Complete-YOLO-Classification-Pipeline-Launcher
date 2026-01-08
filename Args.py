import argparse
from pathlib import Path


def Step0Args():
  parser = argparse.ArgumentParser(description="Generate dataset config JSON for the pipeline.")
  parser.add_argument(
    "--dataset",
    required=True,
    help="Path to the raw dataset root.",
  )
  parser.add_argument(
    "--output",
    required=False,
    help="Output config file path. Defaults to <dataset>/DatasetConfig.json.",
  )
  parser.add_argument(
    "--splits",
    required=False,
    help="Comma-separated splits, e.g. train=0.8,val=0.1,test=0.1.",
  )
  parser.add_argument(
    "--minSamples",
    type=int,
    required=False,
    help="Minimum samples per class override.",
  )
  parser.add_argument(
    "--description",
    required=False,
    help="Optional description/name for the dataset.",
  )
  args = parser.parse_args()
  return args


def Step1Args():
  parser = argparse.ArgumentParser(
    description="Train YOLO11 classification model on any image classification dataset"
  )
  parser.add_argument(
    "--dataset",
    type=str,
    default=None,
    help="Path to image classification dataset (auto-detects class structure). Supports nested folders, flat structure, and custom formats."
  )
  parser.add_argument(
    "--outputDatasetDir",
    type=str,
    default=None,
    help="Output directory for prepared dataset (auto-generated if not specified)."
  )
  parser.add_argument(
    "--balanceDataset",
    action="store_true",
    help="When set, create an on-the-fly balanced copy of the dataset for training/tuning (oversampling)."
  )
  parser.add_argument(
    "--balanceMethod",
    type=str,
    default="duplication",
    choices=["duplication", "augmentation"],
    help="Method to use for dataset balancing when --balanceDataset is set. 'duplication' simply duplicates existing images, 'augmentation' uses data augmentation to create new samples."
  )
  parser.add_argument(
    "--minSamplesPerClass",
    type=int,
    default=None,
    help="When used with --balanceDataset, ensure at least this many samples per class in the resampled train split."
  )
  parser.add_argument(
    "--balanceTarget",
    type=str,
    default="max",
    help="Target number of samples per class when balancing. Can be 'max' (match the largest class) or an integer number of samples."
  )
  parser.add_argument(
    "--datasetConfig",
    type=str,
    default=None,
    help="Optional: Path to DatasetConfig.json for custom dataset configurations."
  )
  parser.add_argument(
    "--model",
    type=str,
    default="yolo11n-cls.pt",
    help="YOLO classification model (e.g. yolo11n-cls.pt, yolo11s-cls.pt, yolo11m-cls.pt)."
  )
  parser.add_argument(
    "--epochs",
    type=int,
    default=50,
    help="Number of training epochs."
  )
  parser.add_argument(
    "--imgsz",
    type=int,
    default=224,
    help="Input image size."
  )
  parser.add_argument(
    "--batch",
    type=int,
    default=16,
    help="Batch size."
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder name."
  )
  parser.add_argument(
    "--name",
    type=str,
    default="Classification-Experiment",
    help="Experiment name."
  )
  parser.add_argument(
    "--valSplit",
    type=float,
    default=0.2,
    help="Validation split ratio (default: 0.2)."
  )
  parser.add_argument(
    "--testSplit",
    type=float,
    default=0.1,
    help="Test split ratio (default: 0.1)."
  )
  parser.add_argument(
    "--clean",
    action="store_true",
    help="Remove existing project directory before starting (clean start). Warning: deletes all previous experiments!)"
  )
  parser.add_argument(
    "--cuda",
    action="store_true",
    help="Use CUDA if available for training."
  )
  parser.add_argument(
    "--tune",
    action="store_true",
    help="Enable comprehensive model and hyperparameter tuning."
  )
  parser.add_argument(
    "--tuneEpochs",
    type=int,
    default=30,
    help="Number of epochs for each tuning experiment (default: 30)."
  )
  parser.add_argument(
    "--resume",
    action="store_true",
    help="Resume tuning from previous progress (loads Tuning_Progress.json and skips completed experiments)."
  )
  parser.add_argument(
    "--hparamsFile",
    type=str,
    default=str((Path(__file__).parent / "hyperparameters.json").resolve()),
    help="Path to JSON/YAML file containing hyperparameter sets for tuning."
  )
  parser.add_argument(
    "--includeInactive",
    action="store_true",
    help="Include hyperparameter sets marked inactive in the HParams file when tuning."
  )
  parser.add_argument(
    "--maxExperiments",
    type=int,
    default=None,
    help="Maximum number of experiments to run. If less than total possible experiments, random subset will be selected."
  )
  parser.add_argument(
    "--savePredictions",
    action="store_true",
    help="Save per-image predictions and probabilities to Predictions.csv for the entire dataset."
  )
  parser.add_argument(
    "--modelsFile",
    type=str,
    default=str((Path(__file__).parent / "ModelsToTest.json").resolve()),
    help="Optional: Path to JSON/YAML file containing list of models to test during tuning."
  )
  parser.add_argument(
    "--listHparams",
    action="store_true",
    help="List hyperparameter set names and their active state from the HParams file and exit."
  )
  parser.add_argument(
    "--listModels",
    action="store_true",
    help="Print the parsed models from the models file and exit."
  )
  args = parser.parse_args()

  return args


def Step2Args():
  parser = argparse.ArgumentParser(description="Evaluate YOLO11 classification experiments and aggregate metrics.")
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project directory containing runs."
  )
  parser.add_argument(
    "--subset",
    type=str,
    default="tuning",
    choices=["tuning", "runs", "all"],
    help="Which runs to evaluate."
  )
  parser.add_argument(
    "--split",
    type=str,
    default="test",
    choices=["test", "val"],
    help="Dataset split to evaluate on."
  )
  parser.add_argument(
    "--outputFileName",
    type=str,
    default="EvaluationResults.csv",
    help="Output CSV filename (written under project)."
  )
  parser.add_argument(
    "--failFast",
    action="store_true",
    help="Stop on first failure."
  )
  parser.add_argument(
    "--figuresDir",
    type=str,
    default="EvaluationFigures",
    help="Directory to save CM/AUC/PRC figures (under each run)."
  )
  parser.add_argument(
    "--heavy",
    action="store_true",
    help="Enable heavy evaluation: per-class metrics, calibration curves, and figure saving."
  )
  parser.add_argument(
    "--exportFailures",
    action="store_true",
    help="Export misclassified samples to CSV."
  )
  parser.add_argument(
    "--ece",
    action="store_true",
    help="Compute Expected Calibration Error (ECE)."
  )
  args = parser.parse_args()

  return args


def Step3Args():
  parser = argparse.ArgumentParser(description="Generate bubble plot visualization of evaluation results.")
  parser.add_argument(
    "--csv",
    type=str,
    required=True,
    help="Path to evaluation results CSV file."
  )
  parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Output path for the generated figure (default: BubblePlot.png in same directory as CSV)."
  )
  parser.add_argument(
    "--figsize",
    type=str,
    default="12x6",
    help="Figure size as WIDTHxHEIGHT (default: 12x6)."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="DPI (dots per inch) for output figure (default: 300)."
  )
  parser.add_argument(
    "--calibration",
    action="store_true",
    help="Plot calibration curve if ECE/probabilities are available in CSV (publication mode)."
  )
  parser.add_argument(
    "--fast",
    action="store_true",
    help="Skip heavy plots (e.g., calibration) for speed."
  )
  args = parser.parse_args()

  return args


def Step4Args():
  parser = argparse.ArgumentParser(
    description="Perform multiple trials with different data splits using top-1 model from evaluation results.")
  parser.add_argument(
    "--evalCsv",
    type=str,
    default="Experiments/EvaluationResults.csv",
    help="Path to evaluation results CSV file."
  )
  parser.add_argument(
    "--dataset",
    type=str,
    default="IQ-OTHNCCD-YOLO",
    help="Path to prepared dataset root."
  )
  parser.add_argument(
    "--numTrials",
    type=int,
    default=10,
    help="Number of trials to perform with different splits (default: 10)."
  )
  parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Output directory for trial results (default: auto-generated under model directory)."
  )
  parser.add_argument(
    "--trainSplit",
    type=float,
    default=0.8,
    help="Ratio of data to use for training (default: 0.8 = 80% train, 20% test)."
  )
  parser.add_argument(
    "--epochs",
    type=int,
    default=50,
    help="Number of epochs to train each trial model (default: 50)."
  )
  parser.add_argument(
    "--batchSize",
    type=int,
    default=None,
    help="Batch size for training (default: from best evaluation record)."
  )
  parser.add_argument(
    "--hparams",
    type=str,
    default="hyperparameters.json",
    help="Path to hyperparameters.json file (default: hyperparameters.json)."
  )
  parser.add_argument(
    "--reevalOnly",
    action="store_true",
    help="Skip retraining; only re-evaluate existing best weights (fast path)."
  )
  args = parser.parse_args()

  return args


def Step5Args():
  parser = argparse.ArgumentParser(description="Step 5: Explainability via Grad-CAM and variants")
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder containing runs"
  )
  parser.add_argument(
    "--model",
    type=str,
    default=None,
    help="Path to trained model weights."
  )
  parser.add_argument(
    "--weights",
    type=str,
    default=None,
    help="Specific weights file (.pt) to load"
  )
  parser.add_argument(
    "--inputDir",
    type=str,
    default=None,
    help="Directory of images to process"
  )
  parser.add_argument(
    "--split",
    type=str,
    default="test",
    choices=["train", "val", "test"],
    help="Dataset split"
  )
  parser.add_argument(
    "--device",
    type=str,
    default="cpu",
    choices=["cpu", "cuda"],
    help="Device to run on"
  )
  parser.add_argument(
    "--maxImages",
    type=int,
    default=200,
    help="Maximum number of images to process"
  )
  parser.add_argument(
    "--imgSize",
    type=int,
    default=640,
    help="Input image size"
  )
  parser.add_argument(
    "--outputDir",
    type=str,
    default=None,
    help="Output directory"
  )
  parser.add_argument(
    "--alpha",
    type=float,
    default=0.45,
    help="Overlay transparency"
  )
  parser.add_argument(
    "--balanced",
    action="store_true",
    help="Enable class-balanced sampling"
  )
  parser.add_argument(
    "--camType",
    type=str,
    default="gradcam",
    choices=[
      "gradcam", "gradcampp", "xgradcam", "eigencam", "layercam", "scorecam", "ablationcam",
      "saliency", "smoothgrad", "integratedgradients", "occlusion", "gradxinput",
      "smoothgradcampp", "all",
    ],
    help="CAM or attribution variant to use. If all, generates all supported types."
  )
  parser.add_argument(
    "--figsize",
    type=str,
    default="14x12",
    help="Figure size as WIDTHxHEIGHT in inches."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="DPI (resolution) for saved annotated figure."
  )
  parser.add_argument(
    "--fontSize",
    type=int,
    default=14,
    help="Base font size for figure text."
  )
  parser.add_argument(
    "--topN",
    type=int,
    default=20,
    help="Top-N images for uncertainty/confidence reports"
  )
  parser.add_argument(
    "--contrast", action="store_true",
    help="Enable class-contrast CAM (target highest non-pred class)"
  )
  args = parser.parse_args()

  return args


def Step6Args():
  parser = argparse.ArgumentParser(description="Robustness testing for classification models.")
  parser.add_argument(
    "--dataset",
    type=str,
    required=True,
    help="Path to prepared dataset root (contains train/val/test)"
  )
  parser.add_argument(
    "--model",
    type=str,
    default=None,
    help="Path to trained model weights."
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project dir to store reports."
  )
  parser.add_argument(
    "--perturbations",
    type=str,
    default="gaussian,brightness,blur",
    help="Comma-separated perturbations."
  )
  parser.add_argument(
    "--levels",
    type=str,
    default="5,10,20",
    help="Comma-separated numeric levels for perturbations."
  )
  parser.add_argument(
    "--batch",
    type=int,
    default=8,
    help="Batch size for batched inference."
  )
  parser.add_argument(
    "--maxSamples",
    type=int,
    default=200,
    help="Max test images to evaluate (for speed)."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="DPI (dots per inch) for output figure (default: 300)."
  )
  args = parser.parse_args()
  return args


def Step7Args():
  parser = argparse.ArgumentParser(description="Compression and latency benchmarking for classification models.")
  parser.add_argument(
    "--model",
    type=str,
    default=None,
    help="Path to trained model weights."
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project dir to store results."
  )
  parser.add_argument(
    "--method",
    type=str,
    default="quantize",
    choices=["quantize", "dynamic", "jit", "onnx", "pruneUnstructured", "all"],
    help="Compression method: quantize|dynamic|jit|onnx|pruneUnstructured|all"
  )
  parser.add_argument(
    "--levels",
    type=str,
    default="0.25,0.5,0.75",
    help=(
      "Comma-separated compression levels. "
      "Interpretation depends on method (e.g., sparsity for pruning, quant aggressiveness for quantization). "
      "Use `all` to run all supported levels for the method."
    )
  )
  parser.add_argument(
    "--runs",
    type=int,
    default=20,
    help="Number of runs for latency averaging."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="DPI (dots per inch) for output figure (default: 300)."
  )
  args = parser.parse_args()
  return args


def Step8Args():
  parser = argparse.ArgumentParser(description="Active learning loop (deterministic simulation or real selection).")
  parser.add_argument(
    "--unlabeled",
    type=str,
    required=True,
    help="Path to unlabeled images folder."
  )
  parser.add_argument(
    "--model",
    type=str,
    default=None,
    help="Current model weights (optional)."
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder to store artifacts."
  )
  parser.add_argument(
    "--iterations",
    type=int,
    default=3,
    help="Number of AL iterations."
  )
  parser.add_argument(
    "--batch",
    type=int,
    default=10,
    help="Samples to label per iteration."
  )
  parser.add_argument(
    "--selectBatchSize",
    type=int,
    default=8,
    help="Batch size when running model predictions for selection."
  )
  parser.add_argument(
    "--numClasses",
    type=int,
    default=3,
    help="Number of classes for deterministic labeling fallback."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="DPI (dots per inch) for output figure (default: 300)."
  )
  parser.add_argument(
    "--candidateMultiplier",
    type=int,
    default=5,
    help="Multiplier for candidate pool size (batch * candidateMultiplier)."
  )
  parser.add_argument(
    "--diversitySampling",
    action="store_true",
    help="Enable embedding-based diversity sampling (clustering) among uncertain candidates."
  )
  parser.add_argument(
    "--clusterCount",
    type=int,
    default=10,
    help="Number of clusters to use when diversitySampling is enabled."
  )
  parser.add_argument(
    "--autoIngest",
    action="store_true",
    help="Enable auto-ingest-and-continue human-in-the-loop mode. The step will wait for a signal or labeled folder."
  )
  parser.add_argument(
    "--ingestSignalPath",
    type=str,
    default=str((Path(__file__).parent / "ingest.signal").resolve()),
    help="Path to the ingest signal file that indicates human labeling is complete."
  )
  parser.add_argument(
    "--ingestLabeledFolder",
    type=str,
    default=str((Path(__file__).parent / "IngestedLabels").resolve()),
    help="Folder path where human-labeled files (e.g., labels.csv) are placed for ingestion."
  )
  parser.add_argument(
    "--ingestTimeout",
    type=int,
    default=86400,
    help="Timeout in seconds to wait for auto-ingest signal (default: 86400 = 24h)."
  )
  parser.add_argument(
    "--continueOnPartial",
    action="store_true",
    help="When auto-ingest is enabled, continue processing even if only a partial set of labels is provided."
  )
  parser.add_argument(
    "--benefitThreshold",
    type=float,
    default=0.4,
    help="Minimum benefitScore threshold to mark an iteration as medium/high benefit."
  )
  parser.add_argument(
    "--benefitWeightCluster",
    type=float,
    default=0.4,
    help="Weight given to cluster coverage when computing benefitScore (0.0-1.0)."
  )

  args = parser.parse_args()
  return args


def Step9Args():
  parser = argparse.ArgumentParser(description="Domain adaptation experiment scaffold.")
  parser.add_argument(
    "--sourceModel",
    type=str,
    default=None,
    help="Path to source model weights. If omitted or not found, the script will discover runs under <project>/Step1 and operate on each run's weights."
  )
  parser.add_argument(
    "--sourceData",
    type=str,
    required=True
  )
  parser.add_argument(
    "--targetData",
    type=str,
    required=True
  )
  parser.add_argument(
    "--epochs",
    type=int,
    default=5
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments"
  )
  parser.add_argument(
    "--batch",
    type=int,
    default=8
  )
  parser.add_argument(
    "--imgsz",
    type=int,
    default=224
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="DPI (dots per inch) for output figure (default: 300)."
  )

  args = parser.parse_args()
  return args


def Step10Args():
  parser = argparse.ArgumentParser(description="Fairness and subgroup analysis scaffold.")
  parser.add_argument(
    "--predictions",
    type=str,
    required=True,
    help="Path to per-image predictions CSV (required). The script will read this CSV to compute subgroup/fairness metrics and write reports under <project>/Step10."
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project dir to store report."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="DPI (dots per inch) for output figure (default: 300)."
  )

  args = parser.parse_args()
  return args


def Step11Args():
  parser = argparse.ArgumentParser(description="Step 11: Drift detection and covariate shift checks vs baseline.")
  parser.add_argument(
    "--baseline",
    type=str,
    default=None,
    help="Path to baseline predictions CSV (optional). If omitted, a synthetic baseline will be used."
  )
  parser.add_argument(
    "--current",
    type=str,
    required=True,
    help="Path to current predictions CSV to analyze for drift."
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder to store reports."
  )
  parser.add_argument(
    "--metric",
    type=str,
    default="psi",
    choices=["psi", "jsd", "kl"],
    help="Drift metric to compute: psi|jsd|kl (default: psi)."
  )
  parser.add_argument(
    "--threshold",
    type=float,
    default=0.1,
    help="Alert threshold for per-class drift metric (default: 0.1)."
  )
  parser.add_argument(
    "--maxSamples",
    type=int,
    default=2000,
    help="Maximum number of samples to load from CSV for speed."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="DPI for saved figures (default: 300)."
  )
  args = parser.parse_args()
  return args


def Step12Args():
  parser = argparse.ArgumentParser(
    description="Step 12: Model probability calibration (Platt / Isotonic / Temperature)."
  )
  parser.add_argument(
    "--predictions",
    type=str,
    required=True,
    help="Path to predictions CSV with probabilities and true labels."
  )
  parser.add_argument(
    "--method",
    type=str,
    default="temperature",
    choices=["temperature", "platt", "isotonic", "all"],
    help="Calibration method to apply (default: temperature)."
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder to store calibration outputs."
  )
  parser.add_argument(
    "--valFraction",
    type=float,
    default=0.2,
    help="Fraction of data to hold out for fitting calibrator when only predictions CSV is provided."
  )
  parser.add_argument(
    "--maxSamples",
    type=int,
    default=20000,
    help="Maximum number of samples to use for calibration fitting."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="DPI for saved figures (default: 300)."
  )
  args = parser.parse_args()
  return args
