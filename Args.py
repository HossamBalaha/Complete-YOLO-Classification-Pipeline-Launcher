import argparse
from pathlib import Path


def PrintArgs(args):
  print("\n==============================")
  print("Parsed arguments:")
  for arg, value in vars(args).items():
    print(f"  {arg}: {value}")
  print("==============================\n")


# ---------------------------------------------------------------------
# STEP 0: Dataset config generation
# Purpose: Produce a DatasetConfig.json describing dataset layout/splits.
# Key args:
#   --dataset    Path to raw dataset root (required).
#   --output     Optional output path (defaults to <dataset>/DatasetConfig.json).
#   --splits     Optional comma-separated train/val/test spec (train=0.8,val=0.1,test=0.1).
# Notes: This is used to create a portable dataset config consumed by later steps.
# ---------------------------------------------------------------------
def Step0Args():
  parser = argparse.ArgumentParser(description="Generate dataset config JSON for the pipeline.")
  parser.add_argument(
    "--dataset",
    required=True,
    help=(
      "Path to the raw dataset root directory. "
      "Expected to contain class subfolders (or a flat list); used by Step_0_GenerateConfig.py to discover files and create a portable DatasetConfig.json. "
      "Example: ./raw_data/cats_vs_dogs."
    ),
  )
  parser.add_argument(
    "--output",
    required=False,
    help=(
      "Output file path for the generated dataset config (JSON). "
      "If omitted, defaults to <dataset>/DatasetConfig.json. "
      "This file is consumed by later steps (Step_1_Train.py and evaluation scripts).")
  )
  parser.add_argument(
    "--splits",
    required=False,
    help=(
      "Optional comma-separated split specification (train=0.8,val=0.1,test=0.1). "
      "If omitted the script will infer reasonable defaults. Use this when you need exact control over split ratios."
    ),
  )
  parser.add_argument(
    "--preSplitNames",
    required=False,
    default="train,val,test",
    help=("Comma-separated names of pre-existing split folders inside the dataset (default: train,val,test). "),
  )
  parser.add_argument(
    "--minSamples",
    type=int,
    required=False,
    help=(
      "Integer minimum number of samples per class to include in the produced config. "
      "Use to filter out extremely small classes before downstream training/evaluation."
    ),
  )
  parser.add_argument(
    "--description",
    required=False,
    help=(
      "Optional short description or name for the dataset. "
      "Stored inside the generated JSON and shown in pipeline logs for traceability."
    ),
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=720,
    help="DPI (dots per inch) for the saved figure (higher = larger file and better quality)."
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 1: Training & Hyperparameter Tuning
# Purpose: Train a single YOLO26 classification model or run hyperparameter tuning.
# Key args (high level):
#   --dataset            Path to dataset (optional here; launchers commonly pass it).
#   --outputDatasetDir   Where prepared dataset is written.
#   --model              Base YOLO model architecture (e.g., yolo26n-cls.pt).
#   --epochs             Training epochs.
#   --imgsz / --batch    Input image size and batch size.
#   --project / --name   Experiment project/name for saving results.
#   --tune / --tuneEpochs
#   --hparamsFile        JSON file with hyperparameter sets for tuning.
#   --includeInactive    Include hparams marked inactive during tuning.
#   --savePredictions    Save per-image predictions to CSV (useful for Step 10/11/12).
# Examples:
#   python Step_1_Train.py --dataset ./data --outputDatasetDir PreparedDataset-YOLO --tune --hparamsFile hyperparameters-yolo.json
# Notes: Flags using action='store_true' are passed from the launcher only when enabled.
# ---------------------------------------------------------------------
def Step1Args():
  parser = argparse.ArgumentParser(
    description="Train YOLO26 classification model on any image classification dataset"
  )
  parser.add_argument(
    "--dataset",
    type=str,
    default=None,
    help=(
      "Path to the prepared YOLO-format dataset root (train/val/test directories). "
      "When omitted the launcher may set this automatically from Step 0/Run configuration. "
      "Accepted by Step_1_Train.py and should match the 'data' argument Ultralytics expects."
    )
  )
  parser.add_argument(
    "--outputDatasetDir",
    type=str,
    default=None,
    help=(
      "Directory where a prepared dataset (train/val/test) will be written. "
      "If omitted Step_1 may create a local prepared copy. Use this to persist the dataset used for training."
    )
  )
  parser.add_argument(
    "--balanceDataset",
    action="store_true",
    default=False,
    help=(
      "Enable simple balancing of the training set (oversampling). "
      "When set the script will duplicate or augment minority class images so each class has similar sample counts. "
      "Used before training/tuning to reduce class imbalance effects."
    )
  )
  parser.add_argument(
    "--balanceMethod",
    type=str,
    default="duplication",
    choices=["duplication", "augmentation"],
    help=(
      "Method used when --balanceDataset is enabled. 'duplication' copies existing images; 'augmentation' applies lightweight transforms. "
      "Choose 'augmentation' when you prefer synthetic variety over exact copies."
    )
  )
  parser.add_argument(
    "--minSamplesPerClass",
    type=int,
    default=None,
    help=(
      "When balancing, enforce at least this many samples per class in the resampled training set. "
      "Use to avoid extremely small classes being ignored."
    )
  )
  parser.add_argument(
    "--balanceTarget",
    type=str,
    default="max",
    help=(
      "Target per-class sample count when balancing. 'max' matches the largest class; otherwise provide an integer value (e.g., 500). "
      "Controls how many samples each class will have after balancing."
    )
  )
  parser.add_argument(
    "--datasetConfig",
    type=str,
    default=None,
    help=(
      "Path to a DatasetConfig.json created by Step_0_GenerateConfig.py. "
      "When provided Step_1 will use the explicit dataset layout and splits declared in that file."
    )
  )
  parser.add_argument(
    "--model",
    type=str,
    default="yolo26n-cls.pt",
    help=(
      "Classification model identifier (filename or full path to .pt). "
      "Supported: pretrained YOLO26/YOLO11/YOLOv8 weights ('yolo26n-cls.pt' ... 'yolov8x-cls.pt'), "
      "YOLO12 scratch configs ('yolo12n-cls.yaml' ... 'yolo12x-cls.yaml'), bare stems auto-resolved to -cls.pt, "
      "local .pt paths, or torchvision backbone names. Used as the seed weights for training/tuning."
    )
  )
  parser.add_argument(
    "--epochs",
    type=int,
    default=50,
    help=(
      "Number of training epochs for normal training runs. Larger values improve convergence but increase runtime. "
      "When using --tune this value controls main training runs unless --tuneEpochs is provided."
    )
  )
  parser.add_argument(
    "--imgsz",
    type=int,
    default=224,
    help=(
      "Input image size in pixels (single integer). Ultralytics expects square input (imgsz x imgsz). "
      "Choose 224, 320, or 640 to match typical model variants and speed/memory trade-offs."
    )
  )
  parser.add_argument(
    "--batch",
    type=int,
    default=16,
    help=(
      "Training batch size. Tune according to available GPU memory; larger batches increase throughput. "
      "This value is forwarded to Ultralytics' train API as 'batch' unless hyperparameters override it."
    )
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help=(
      "Project folder where experiment outputs are saved (relative to repo root). "
      "Training will create directories under <project>/<name>/ where weights, args.yaml and outputs are stored."
    )
  )
  parser.add_argument(
    "--name",
    type=str,
    default="Classification-Experiment",
    help=(
      "Experiment run name used when creating the project subfolder (keeps multiple experiments organized). "
      "Resulting run folder is <project>/<name> unless tuning creates nested folders."
    )
  )
  parser.add_argument(
    "--valSplit",
    type=float,
    default=0.2,
    help=(
      "Validation split ratio used when preparing the dataset (float between 0.0 and 1.0). "
      "If dataset already contains val/test folders this flag is ignored."
    )
  )
  parser.add_argument(
    "--testSplit",
    type=float,
    default=0.1,
    help=(
      "Test split ratio used when preparing the dataset (float between 0.0 and 1.0). "
      "If dataset already contains a test folder this flag is ignored."
    )
  )
  parser.add_argument(
    "--clean",
    action="store_true",
    help=(
      "If set, remove the existing project/name directory before training (dangerous: deletes previous runs). "
      "Useful for reproducible clean runs but use with caution."
    )
  )
  parser.add_argument(
    "--cuda",
    action="store_true",
    help=(
      "Request use of CUDA/GPU if available. The training script will still fall back to CPU when CUDA is not present. "
      "Equivalent to passing device='cuda' to Ultralytics when available."
    )
  )
  parser.add_argument(
    "--tune",
    action="store_true",
    help=(
      "Enable hyperparameter tuning mode. When set Step_1 will read --hparamsFile and run experiments for each hparam set. "
      "See hyperparameters-yolo.json for expected structure; tuning behavior implemented in utils.PerformComprehensiveTuning."
    )
  )
  parser.add_argument(
    "--tuneEpochs",
    type=int,
    default=30,
    help=(
      "Number of epochs to use for each tuning sub-experiment (only used when --tune is set). "
      "Shorter values speed up tuning but may reduce accuracy of comparisons."
    )
  )
  parser.add_argument(
    "--resume",
    action="store_true",
    help=(
      "When tuning, resume from previous progress file (TuningProgress.json) and skip completed experiments. "
      "Useful when tuning was interrupted and you want to continue without repeating work."
    )
  )
  parser.add_argument(
    "--hparamsFile",
    type=str,
    default=str((Path(__file__).parent / "hyperparameters-yolo.json").resolve()),
    help=(
      "Path to a JSON/YAML file containing hyperparameter sets for tuning. "
      "Each entry should include keys like lr0, lrf, batch, etc. (See hyperparameters-yolo.json for examples)."
    )
  )
  parser.add_argument(
    "--includeInactive",
    action="store_true",
    help=(
      "Include hyperparameter sets marked inactive in the hparams file when running tuning. "
      "By default only active sets are considered; use this to force testing all sets."
    )
  )
  parser.add_argument(
    "--maxExperiments",
    type=int,
    default=None,
    help=(
      "Limit the total number of tuning experiments (random subset). "
      "When omitted the script runs all model x hyperparameter combinations."
    )
  )
  parser.add_argument(
    "--savePredictions",
    action="store_true",
    help=(
      "Save per-image predictions and probabilities to a Predictions.csv in the run folder. "
      "This output is consumed by Steps 10/11/12 (fairness, drift, calibration)."
    )
  )
  parser.add_argument(
    "--modelsFile",
    type=str,
    default=str((Path(__file__).parent / "ModelsToTest.json").resolve()),
    help=(
      "Optional path to a JSON/YAML file listing candidate models to use during comprehensive tuning. "
      "Each entry can be a string or an object with keys 'model'/'name'."
    )
  )
  parser.add_argument(
    "--listHparams",
    action="store_true",
    help=(
      "Print hyperparameter set names and their active state from the hparams file and exit. "
      "Useful to quickly inspect available tuning configurations."
    )
  )
  parser.add_argument(
    "--listModels",
    action="store_true",
    help=(
      "Print the parsed models from the models file and exit. Helps verify ModelsToTest.json formatting."
    )
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 2: Evaluation & Metrics Aggregation
# Purpose: Evaluate experiments/runs, aggregate metrics and optionally save figures.
# Key args:
#   --project           Project folder to read runs from.
#   --subset            Which runs to evaluate (tuning|runs|all).
#   --split             Dataset split to evaluate on (test|val).
#   --outputFileName    CSV filename for aggregated evaluation results.
#   --heavy             Enable heavy evaluation (per-class metrics, calibration curves).
#   --exportFailures    Export misclassified samples for inspection.
#   --ece               Compute Expected Calibration Error.
# ---------------------------------------------------------------------
def Step2Args():
  parser = argparse.ArgumentParser(description="Evaluate YOLO26 classification experiments and aggregate metrics.")
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help=(
      "Project directory containing experiment runs. Step_2_Evaluate.py will scan run subfolders (and Tuning) to find weights and args.yaml. "
      "Use this to target a specific project when aggregating metrics."
    )
  )
  parser.add_argument(
    "--subset",
    type=str,
    default="tuning",
    choices=["tuning", "runs", "all"],
    help=(
      "Which runs to evaluate: 'tuning' inspects Tuning/*, 'runs' inspects top-level run folders, 'all' searches both. "
      "Controls the search scope used by utils.DiscoverRunDirs."
    )
  )
  parser.add_argument(
    "--split",
    type=str,
    default="test",
    choices=["test", "val"],
    help=(
      "Dataset split to evaluate on (test or val). The evaluation code will look under the dataset root for the chosen split folder."
    )
  )
  parser.add_argument(
    "--outputFileName",
    type=str,
    default="EvaluationResults.csv",
    help=(
      "Filename for the aggregated evaluation CSV written under the project folder. "
      "Contains per-run metrics (Weighted Average, Top-1, etc.) used by Step_3 visualization."
    )
  )
  parser.add_argument(
    "--failFast",
    action="store_true",
    help=(
      "Stop the evaluation run on the first error encountered. Useful during debugging, but for production runs leave unset to collect all available results."
    )
  )
  parser.add_argument(
    "--figuresDir",
    type=str,
    default="EvaluationFigures",
    help=(
      "Directory name (under each run folder) to save confusion matrix, ROC and PRC figures. "
      "If omitted the default 'EvaluationFigures' is used."
    )
  )
  parser.add_argument(
    "--heavy",
    action="store_true",
    help=(
      "Enable heavy evaluation: compute per-class metrics, calibration curves and additional figures. "
      "This increases runtime but provides richer diagnostic outputs."
    )
  )
  parser.add_argument(
    "--exportFailures",
    action="store_true",
    help=(
      "Export misclassified samples for inspection into Failures_<split>.csv under each run. "
      "Useful for qualitative error analysis."
    )
  )
  parser.add_argument(
    "--ece",
    action="store_true",
    help=(
      "Compute Expected Calibration Error (ECE) when probability vectors are available in predictions. "
      "Requires the model to emit per-class probabilities (Ultralytics classification)."
    )
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 3: Visualization
# Purpose: Generate a bubble plot and other visual summaries from evaluation CSV.
# Key args:
#   --csv      Path to evaluation CSV (required).
#   --output   Optional path for generated figure (defaults to BubblePlot.png).
#   --figsize  WIDTHxHEIGHT in inches (e.g., 14x10).
#   --calibration / --fast toggles for plot detail.
# ---------------------------------------------------------------------
def Step3Args():
  parser = argparse.ArgumentParser(description="Generate bubble plot visualization of evaluation results.")
  parser.add_argument(
    "--csv",
    type=str,
    required=True,
    help="Path to the evaluation results CSV file produced by Step 2 (EvaluationResults.csv)."
  )
  parser.add_argument(
    "--output",
    type=str,
    default=None,
    help=(
      "Optional output path for the generated figure. If omitted the script writes BubblePlot.png next to the CSV."
    )
  )
  parser.add_argument(
    "--figsize",
    type=str,
    default="12x6",
    help=(
      "Figure size as WIDTHxHEIGHT in inches (e.g., 14x10). Controls the output image aspect ratio and detail."
    )
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=720,
    help="DPI (dots per inch) for the saved figure (higher = larger file and better quality)."
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 4: Multi-trial validation
# Purpose: Re-run training multiple times (with different splits) using top models
#          to assess variability and robustness (random seed / splits controlled inside).
# Key args: --evalCsv, --dataset, --numTrials, --epochs, --batchSize, --hparams
# Notes: Use --reevalOnly to skip retraining and only re-evaluate existing weights.
# ---------------------------------------------------------------------
def Step4Args():
  parser = argparse.ArgumentParser(
    description="Perform multiple trials with different data splits using top-1 model from evaluation results.")
  parser.add_argument(
    "--evalCsv",
    type=str,
    default="Experiments/EvaluationResults.csv",
    help=(
      "Path to the aggregated evaluation CSV produced by Step 2. Step_4 uses this to find the top model (see utils.GetTop1ModelFromEvaluation). "
      "If omitted the default under Experiments is used."
    )
  )
  parser.add_argument(
    "--dataset",
    type=str,
    default="IQ-OTHNCCD-YOLO",
    help=(
      "Path to the prepared dataset root (train/val/test) to use for multi-trial training/evaluation. "
      "This dataset will be re-split per trial unless --reevalOnly is set."
    )
  )
  parser.add_argument(
    "--numTrials",
    type=int,
    default=10,
    help="Number of distinct trials to run with different random splits (default: 10)."
  )
  parser.add_argument(
    "--output",
    type=str,
    default=None,
    help=(
      "Output directory where Trial_XXX folders and their CSVs/weights will be written. "
      "If omitted the script auto-generates a sensible output path near the model/dataset."
    )
  )
  parser.add_argument(
    "--trainSplit",
    type=float,
    default=0.8,
    help=(
      "Fraction of data to use for training and validation inside each trial. "
      "For example, 0.8 = 80% train and validation, 20% test: "
      "the script further splits the train+val portion internally. The test set is held out. "
      "Then, within the train+val portion, an 80/20 split is used for training vs. validation."
    )
  )
  parser.add_argument(
    "--epochs",
    type=int,
    default=50,
    help="Number of epochs to train the model for each trial (default: 50)."
  )
  parser.add_argument(
    "--batchSize",
    type=int,
    default=None,
    help=(
      "Batch size to use for training each trial. If omitted the batch size is inferred from the best evaluation record or defaults in code."
    )
  )
  parser.add_argument(
    "--reevalOnly",
    action="store_true",
    help=(
      "Skip retraining and only run evaluation on existing best weights (fast). "
      "Useful when you only want to measure variability of evaluation metrics without full retraining."
    )
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 5: Explainability (Grad-CAM and attribution variants)
# Purpose: Generate saliency / CAM overlays and summarized CSVs for model runs.
# Key args:
#   --project / --model / --weights  Where to find model(s) to explain.
#   --inputDir / --split            Source images to explain (folder or dataset split).
#   --device (cpu|cuda), --maxImages, --imgSize
#   --camType (many supported variants; 'all' runs each variant sequentially)
#   --alpha, --topN, --contrast, --figsize, --dpi, --fontSize
# Notes: When using --camType=all the explainability script loops internal variants.
# ---------------------------------------------------------------------
def Step5Args():
  parser = argparse.ArgumentParser(description="Step 5: Explainability via Grad-CAM and variants")
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder containing runs. Explainability reads runs under this folder when --model/--weights not provided."
  )
  parser.add_argument(
    "--model",
    type=str,
    default=None,
    help=(
      "Path to a model run directory containing weights/args.yaml. When provided the script attempts to explain that run. "
      "Prefer pointing to the run folder rather than a loose .pt for full args metadata."
    )
  )
  parser.add_argument(
    "--weights",
    type=str,
    default=None,
    help=(
      "Direct path to a .pt weights file to explain (overrides --model when set). "
      "Example: Experiments/MyRun/weights/best.pt."
    )
  )
  parser.add_argument(
    "--inputDir",
    type=str,
    default=None,
    help=(
      "Directory of images to process. If omitted, the script will use the evaluation/test split under the run's dataset."
    )
  )
  parser.add_argument(
    "--split",
    type=str,
    default="test",
    choices=["train", "val", "test"],
    help="Dataset split to use when inputDir is not provided."
  )
  parser.add_argument(
    "--device",
    type=str,
    default="cpu",
    choices=["cpu", "cuda"],
    help="Device to run explainability on. Use 'cuda' for GPU when available."
  )
  parser.add_argument(
    "--maxImages",
    type=int,
    default=200,
    help="Maximum number of images to process for explainability in a single run (helps bound runtime)."
  )
  parser.add_argument(
    "--imgSize",
    type=int,
    default=640,
    help="Image size (maps to --imgSize used by some explainability internals)."
  )
  parser.add_argument(
    "--outputDir",
    type=str,
    default=None,
    help="Optional output directory for generated overlays; defaults to run-specific explainability folder."
  )
  parser.add_argument(
    "--alpha",
    type=float,
    default=0.45,
    help="Transparency for overlay visualizations (0.0-1.0)."
  )
  parser.add_argument(
    "--balanced",
    action="store_true",
    help="Select images in a class-balanced way for explainability when sampling a subset."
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
    help=(
      "CAM/attribution method to compute. 'all' will run all supported types sequentially (slower)."
    )
  )
  parser.add_argument(
    "--figsize",
    type=str,
    default="14x12",
    help="Figure size as WIDTHxHEIGHT for saved annotation grids."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=720,
    help="DPI for saved figures."
  )
  parser.add_argument(
    "--fontSize",
    type=int,
    default=14,
    help="Base font size used in overlays/figures."
  )
  parser.add_argument(
    "--topN",
    type=int,
    default=20,
    help="Top-N uncertain/confident images to include in summary CSVs."
  )
  parser.add_argument(
    "--contrast", action="store_true",
    help="Enable class-contrast CAM (targets highest non-predicted class) when available."
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 6: Robustness (perturbation testing)
# Purpose: Run model(s) under a set of input perturbations and levels to measure
#          performance degradation (e.g., gaussian noise, jpeg, brightness).
# Key args: --dataset, --model, --perturbations (csv), --levels (csv), --batch, --maxSamples, --dpi
# Example: --perturbations "gaussian,brightness,jpeg" --levels "5,10,20"
# ---------------------------------------------------------------------
def Step6Args():
  parser = argparse.ArgumentParser(description="Robustness testing for classification models.")
  parser.add_argument(
    "--dataset",
    type=str,
    required=True,
    help=(
      "Path to the prepared dataset root (train/val/test). "
      "Step_6_Robustness.py applies perturbations to test images found under this path."
    )
  )
  parser.add_argument(
    "--model",
    type=str,
    default=None,
    help="Path to trained model weights to evaluate under perturbations."
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project directory to store robustness reports (default: Experiments)."
  )
  parser.add_argument(
    "--perturbations",
    type=str,
    default="gaussian,brightness,jpeg",
    help=(
      "Comma-separated perturbations to run (supported: gaussian, brightness, jpeg, jpeg, etc.). "
      "Example: 'gaussian,brightness,jpeg' to test those three types. "
      "Use 'all' to run all built-in perturbations. "
      "Options are 'gaussian', 'brightness', 'jpeg', 'speckle', 'saltPepper', 'contrast', 'shotNoise'."
    )
  )
  parser.add_argument(
    "--levels",
    type=str,
    default="5,10,20",
    help=(
      "Comma-separated numeric levels for each perturbation (interpretation depends on perturbation type). "
      "Example: '5,10,20' for gaussian sigma or JPEG quality values. "
      "Use 'all' to run all built-in levels for each perturbation."
    )
  )
  parser.add_argument(
    "--batch",
    type=int,
    default=8,
    help="Batch size used for batched model inference during robustness evaluation."
  )
  parser.add_argument(
    "--maxSamples",
    type=int,
    default=200,
    help="Maximum number of test images to use (helps keep runtime bounded)."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=720,
    help="DPI for any saved figures in robustness reports."
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 7: Compression & latency benchmarking
# Purpose: Exercise quantization, pruning, ONNX/JIT export and measure latency/size.
# Key args: --model, --project, --method (quantize|dynamic|jit|onnx|pruneUnstructured|all), --levels, --runs, --dpi
# Notes: The interpretation of --levels depends on method (e.g., sparsity for pruning).
# ---------------------------------------------------------------------
def Step7Args():
  parser = argparse.ArgumentParser(description="Compression and latency benchmarking for classification models.")
  parser.add_argument(
    "--model",
    type=str,
    default=None,
    help="Path to trained model weights to compress/benchmark."
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project directory to store compression/latency results."
  )
  parser.add_argument(
    "--method",
    type=str,
    default="quantize",
    choices=["quantize", "dynamic", "jit", "onnx", "pruneUnstructured", "all"],
    help=(
      "Compression/optimization method to run. 'quantize' runs post-training quantization; 'pruneUnstructured' runs pruning; 'all' runs all supported methods."
    )
  )
  parser.add_argument(
    "--levels",
    type=str,
    default="0.25,0.5,0.75",
    help=(
      "Comma-separated compression levels. Interpretation depends on method (e.g., sparsity for pruning). "
      "Use 'all' to try all built-in levels for the selected method."
    )
  )
  parser.add_argument(
    "--runs",
    type=int,
    default=20,
    help="Number of inference runs to average latency measurements (higher -> more stable latency estimates)."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=720,
    help="DPI for saved figures (if any)."
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 8: Active Learning (selection / simulation)
# Purpose: Run an active learning selection loop (deterministic simulation or integrated ingest flow).
# Key args:
#   --unlabeled            Path to unlabeled images (required)
#   --model                Optional model weights to score candidates
#   --iterations, --batch  How many AL iterations and how many new labels per iteration
#   --selectBatchSize      Batch size used when running model predictions for selection
#   --candidateMultiplier  Multiply selectBatch to score larger candidate pools
#   --diversitySampling / --clusterCount  If enabled, run embedding-based clustering to boost diversity
#   --autoIngest / --ingestSignalPath / --ingestLabeledFolder / --ingestTimeout / --continueOnPartial
#   --benefitThreshold / --benefitWeightCluster  Tunable scoring weights used by simulation analyses
# Notes: Many flags control human-in-the-loop ingestion behavior — the launcher exposes these
#        so you can automate or simulate different workflows.
# ---------------------------------------------------------------------
def Step8Args():
  parser = argparse.ArgumentParser(description="Active learning loop (deterministic simulation or real selection).")
  parser.add_argument(
    "--unlabeled",
    type=str,
    required=True,
    help=(
      "Path to the unlabeled images folder (required). The script treats files in this folder as candidate images for selection. "
      "Step_8_ActiveLearning.py reads images here to simulate or run AL selection."
    )
  )
  parser.add_argument(
    "--model",
    type=str,
    default=None,
    help=(
      "Optional current model weights used to score candidates. "
      "When omitted the selection may use deterministic heuristics instead of model-based uncertainty."
    )
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder used to store artifacts, AL logs and simulated labeled outputs."
  )
  parser.add_argument(
    "--iterations",
    type=int,
    default=3,
    help="Number of AL iterations to perform. Each iteration selects --batch new samples."
  )
  parser.add_argument(
    "--batch",
    type=int,
    default=10,
    help="Number of samples to select (and label) per AL iteration."
  )
  parser.add_argument(
    "--selectBatchSize",
    type=int,
    default=8,
    help=(
      "Batch size used when running model predictions for scoring candidate pools. Larger values can improve throughput but use more memory."
    )
  )
  parser.add_argument(
    "--numClasses",
    type=int,
    default=3,
    help="Number of classes used by deterministic fallback labeling heuristics (when no model is provided)."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=720,
    help="DPI for any output figures generated by the active learning step."
  )
  parser.add_argument(
    "--candidateMultiplier",
    type=int,
    default=5,
    help=(
      "Multiplier for the candidate pool size: candidatePool = batch * candidateMultiplier. "
      "Larger pools increase selection diversity at the cost of scoring time."
    )
  )
  parser.add_argument(
    "--diversitySampling",
    action="store_true",
    help=(
      "Enable embedding-based clustering to boost diversity among uncertain candidates. "
      "Requires a model capable of producing embeddings."
    )
  )
  parser.add_argument(
    "--clusterCount",
    type=int,
    default=10,
    help="Number of clusters used for diversity sampling when --diversitySampling is set."
  )
  parser.add_argument(
    "--autoIngest",
    action="store_true",
    help=(
      "Enable an auto-ingest flow where the script waits for a signal file or labeled folder before continuing the loop. "
      "Useful to simulate human-in-the-loop ingestion in automated pipelines."
    )
  )
  parser.add_argument(
    "--ingestSignalPath",
    type=str,
    default=str((Path(__file__).parent / "ingest.signal").resolve()),
    help=(
      "Path to a signal file which indicates human labeling is complete. Used only when --autoIngest is enabled."
    )
  )
  parser.add_argument(
    "--ingestLabeledFolder",
    type=str,
    default=str((Path(__file__).parent / "IngestedLabels").resolve()),
    help=(
      "Folder expected to contain newly labeled files for ingestion when --autoIngest is enabled. "
      "The script looks here for CSVs or label artefacts to continue."
    )
  )
  parser.add_argument(
    "--ingestTimeout",
    type=int,
    default=86400,
    help="Timeout in seconds to wait for the ingest signal before aborting (default: 86400 = 24h)."
  )
  parser.add_argument(
    "--continueOnPartial",
    action="store_true",
    help=(
      "When auto-ingest is enabled, continue processing even if only a partial set of labels is provided. "
      "Useful for iterative or incremental labeling workflows."
    )
  )
  parser.add_argument(
    "--benefitThreshold",
    type=float,
    default=0.4,
    help="Minimum benefitScore threshold used by simulation analysis to categorize an iteration as medium/high benefit."
  )
  parser.add_argument(
    "--benefitWeightCluster",
    type=float,
    default=0.4,
    help="Weight applied to cluster coverage when computing the benefitScore (0.0-1.0)."
  )

  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 9: Domain Adaptation
# Purpose: Fine-tune (or scaffold) adaptation experiments from a source to a target dataset.
# Key args: --sourceModel, --sourceData (required by some flows), --targetData (required), --epochs, --batch, --imgsz, --project, --dpi
# Notes: When sourceData is omitted the script may discover runs under <project>/Step1 to use as sources.
# ---------------------------------------------------------------------
def Step9Args():
  parser = argparse.ArgumentParser(description="Domain adaptation experiment scaffold.")
  parser.add_argument(
    "--sourceModel",
    type=str,
    default=None,
    help=(
      "Path to the source model weights for adaptation. If omitted the script may search <project>/Step1 for candidate runs."
    )
  )
  parser.add_argument(
    "--sourceData",
    type=str,
    required=True,
    help="Path to the source dataset used for adaptation (required by some adaptation flows)."
  )
  parser.add_argument(
    "--targetData",
    type=str,
    required=True,
    help="Path to the target dataset to adapt to (required)."
  )
  parser.add_argument(
    "--epochs",
    type=int,
    default=5,
    help="Number of fine-tuning epochs for adaptation (default: 5)."
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project directory to store adaptation outputs."
  )
  parser.add_argument(
    "--batch",
    type=int,
    default=8,
    help="Batch size for adaptation training (integer)."
  )
  parser.add_argument(
    "--imgsz",
    type=int,
    default=224,
    help="Input image size for adaptation training (integer)."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=720,
    help="DPI for any output figures generated by domain adaptation scripts."
  )

  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 10: Fairness & Subgroup Analysis
# Purpose: Compute subgroup metrics and disparity reports using a predictions CSV.
# Key args: --predictions (path to per-image Predictions.csv, required), --project, --dpi
# Notes: The launcher will default to <project>/Step1/Predictions.csv when not explicitly provided.
# ---------------------------------------------------------------------
def Step10Args():
  parser = argparse.ArgumentParser(description="Fairness and subgroup analysis scaffold.")
  parser.add_argument(
    "--predictions",
    type=str,
    required=False,
    default=None,
    help=(
      "Path to a per-image predictions CSV produced by Step_1_Train (when --savePredictions) or Step_4/Step_2. "
      "If omitted the script will attempt to discover per-run predictions CSVs under Step9. "
      "Expected columns include image, trueClassIndex/trueClassName, predictedClassIndex/predictedClassName and a 'probabilities' JSON column. "
      "This CSV is the primary input for subgroup and disparity analysis."
    )
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project directory used to store fairness reports and visualizations."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=720,
    help="DPI for output figures."
  )

  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 11: Drift Detection
# Purpose: Compare a current predictions CSV to a baseline (or synthesize one) and compute drift metrics.
# Key args: --current (optional), --baseline (optional), --metric (psi|jsd|kl), --threshold, --maxSamples, --dpi
# Notes: Choose the metric appropriate to your use-case; psi is the default population stability index.
# ---------------------------------------------------------------------
def Step11Args():
  parser = argparse.ArgumentParser(description="Step 11: Drift detection and covariate shift checks vs baseline.")
  parser.add_argument(
    "--baseline",
    type=str,
    default=None,
    help=(
      "Path to a baseline predictions CSV (optional). If omitted a synthetic baseline may be derived. "
      "Use the same CSV format as --current."
    )
  )
  parser.add_argument(
    "--current",
    type=str,
    default=None,
    help=(
      "Path to the current predictions CSV to analyze for drift (optional). If omitted the script will search the project for prediction CSVs to process."
    )
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder to store drift reports and figures."
  )
  parser.add_argument(
    "--metric",
    type=str,
    default=None,
    choices=["psi", "jsd", "kl"],
    help="Drift metric to compute: psi (Population Stability Index), jsd (Jensen-Shannon divergence), or kl (Kullback–Leibler)."
  )
  parser.add_argument(
    "--threshold",
    type=float,
    default=None,
    help="Action threshold for per-class drift metric; values above this will be flagged (watch = half unless defaults are used)."
  )
  parser.add_argument(
    "--maxSamples",
    type=int,
    default=1000,
    help="Maximum number of rows to load from CSV (helps limit memory/time for very large files)."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=720,
    help="DPI for any saved figures."
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 12: Model Calibration
# Purpose: Fit calibration transforms (temperature, Platt, isotonic) to predicted probabilities using a CSV.
# Key args: --predictions (required), --method (temperature|platt|isotonic|all), --valFraction, --maxSamples, --dpi
# Notes: The calibration step writes calibrated probabilities and visualizations under the project folder.
# ---------------------------------------------------------------------
def Step12Args():
  parser = argparse.ArgumentParser(
    description="Step 12: Model probability calibration (Platt / Isotonic / Temperature)."
  )
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder to store calibrated outputs and visualizations."
  )
  parser.add_argument(
    "--predictions",
    type=str,
    default=None,
    help=(
      "Path to a predictions CSV with per-sample probabilities and true labels (produced by Step_1/Step_4). "
      "This CSV is used to fit calibrators (temperature, isotonic) and to evaluate calibration performance."
    )
  )
  parser.add_argument(
    "--method",
    type=str,
    default=None,
    choices=["temperature", "platt", "isotonic", "histogram", "beta", "none"],
    help="Calibration method to apply. 'temperature' fits a single scalar temperature; 'isotonic' fits per-class isotonic regressors."
  )
  parser.add_argument(
    "--valFraction",
    type=float,
    default=0.2,
    help=(
      "Fraction of the provided predictions CSV to hold out for fitting the calibrator when labels are not provided separately. "
      "Used to prevent overfitting the calibration transform."
    )
  )
  parser.add_argument(
    "--maxSamples",
    type=int,
    default=20000,
    help="Maximum number of samples to use when fitting calibration transforms (limits memory/time)."
  )
  parser.add_argument(
    "--dpi",
    type=int,
    default=720,
    help="DPI for calibration plots (reliability diagrams, calibration curves)."
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 13: Federated Learning & Privacy
# Purpose: Simulate federated training across multiple clients and measure privacy leakage.
# Key args: --project, --clientsDir, --numClients, --rounds, --localEpochs, --model, --dp, --epsilon, --delta, --simulate
# ---------------------------------------------------------------------

def Step13Args():
  parser = argparse.ArgumentParser(
    description="Step 13: Federated learning simulation and privacy accounting scaffold.")
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder to store federated training reports and artifacts."
  )
  parser.add_argument(
    "--clientsDir",
    type=str,
    default=None,
    help=(
      "Path to a directory containing per-client dataset folders. "
      "Each client folder should contain class subfolders with labeled images. This argument is required for real evaluation."
    )
  )
  parser.add_argument(
    "--rounds",
    type=int,
    default=5,
    help="Number of federated aggregation rounds to simulate/report (used only for reporting)."
  )
  parser.add_argument(
    "--localEpochs",
    type=int,
    default=1,
    help="Number of local epochs per client per round (informational)."
  )
  parser.add_argument(
    "--model",
    type=str,
    default=None,
    help="Optional path to base model weights used as a seed for federated updates. If omitted the script will try to discover the best model from Step2 outputs."
  )
  parser.add_argument(
    "--dp",
    action="store_true",
    help="Enable differential privacy accounting (assumes per-round epsilon provided)."
  )
  parser.add_argument(
    "--epsilon",
    type=float,
    default=1.0,
    help="Per-round epsilon to report when --dp is enabled (simple composition reported)."
  )
  parser.add_argument(
    "--delta",
    type=float,
    default=1e-5,
    help="Delta parameter for differential privacy accounting (reported if --dp is set)."
  )
  parser.add_argument(
    "--maxSamples",
    type=int,
    default=500,
    help=(
      "Maximum number of samples to evaluate per client. "
      "Use to bound runtime when clients have many images."
    )
  )
  parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Optional output folder override (defaults to <project>/Step13/<run>)."
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args


# ---------------------------------------------------------------------
# STEP 14: Continual Learning
# Purpose: Scaffold online/continual update strategies (replay, EWC, fine-tune) and report forgetting metrics
# Key args: --model, --streamDir, --strategy (fineTune|replay|ewc), --replaySize, --updates, --project, --simulate
# ---------------------------------------------------------------------

def Step14Args():
  parser = argparse.ArgumentParser(description="Step 14: Continual learning scaffold and forgetting analysis.")
  parser.add_argument(
    "--project",
    type=str,
    default="Experiments",
    help="Project folder to store continual learning artifacts and reports."
  )
  parser.add_argument(
    "--model",
    type=str,
    default=None,
    help="Path to base model weights to continually update. If omitted the step runs in simulation mode."
  )
  parser.add_argument(
    "--streamDir",
    type=str,
    default=None,
    help=(
      "Optional path to a folder containing sequential batches (subfolders) representing data stream. "
      "If omitted, a simulated stream will be used based on --streamBatches and --batchSize."
    )
  )
  parser.add_argument(
    "--strategy",
    type=str,
    default="replay",
    choices=["fineTune", "replay", "ewc"],
    help="Continual learning strategy to apply: fineTune | replay | ewc."
  )
  parser.add_argument(
    "--replaySize",
    type=int,
    default=200,
    help="Maximum number of examples to retain in the replay buffer when using --strategy replay."
  )
  parser.add_argument(
    "--updates",
    type=int,
    default=10,
    help="Maximum number of incremental updates (batches) to process from the stream."
  )
  parser.add_argument(
    "--streamBatches",
    type=int,
    default=10,
    help="When simulating, number of sequential batches to generate for the synthetic stream."
  )
  parser.add_argument(
    "--batchSize",
    type=int,
    default=32,
    help="When simulating, number of samples per synthetic stream batch."
  )
  parser.add_argument(
    "--simulate",
    action="store_true",
    help=(
      "Run a simulation of continual learning instead of actual model updates. "
      "Simulation produces forgetting metrics and a representative report."
    )
  )
  parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Optional output folder override (defaults to <project>/Step14/<run>)."
  )
  args = parser.parse_args()
  PrintArgs(args)
  return args
