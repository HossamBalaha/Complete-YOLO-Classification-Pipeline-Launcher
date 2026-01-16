import heapq, sys
import numpy as np
import pandas as pd
from ultralytics import YOLO
from HMB.ExplainabilityHelper import CAMExplainerPyTorch
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step5Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step5Args()

  projectDir = Path(args.project)
  if (not projectDir.exists()):
    print(f"ERROR: Specified project directory does not exist: {projectDir}")
    sys.exit(1)

  inputDir = args.inputDir
  if (inputDir is None):
    print("ERROR: No input directory specified for explainability images.")
    sys.exit(1)
  inputDir = Path(inputDir)
  if (not inputDir.exists()):
    print(f"ERROR: Specified input directory does not exist: {inputDir}")
    sys.exit(1)

  # Determine techniques to apply.
  if (args.camType):
    techArg = args.camType.strip().lower()
    if (techArg == "all"):
      techs = SUPPORTED_CAM_TYPES
    else:
      techs = [t.strip().lower() for t in args.camType.split(",") if t.strip()]
  else:
    techs = [args.camType]

  if (not techs):
    print("ERROR: No explainability techniques specified.")
    sys.exit(1)

  # Validate requested techniques.
  validatedTechs = []
  for t in techs:
    if (t in SUPPORTED_CAM_TYPES):
      validatedTechs.append(t)
    else:
      print(f"Warning: requested technique " + str(t) + " is not supported and will be skipped.")

  if (not validatedTechs):
    print("ERROR: No valid explainability techniques requested.")
    sys.exit(1)

  # Determine runs to operate on. If a specific model file was provided and exists, use it.
  modelPath = Path(args.model) if (args.model) else None
  weightsPath = Path(args.weights) if (args.weights) else None

  if (modelPath is None and weightsPath is None):
    print("No specific model or weights file provided; discovering all runs under project directory.")
    print("Attempting to work on all runs under the project directory instead.")
    runs = DiscoverRunDirs(projectDir / "Step1", subset="all")
    print(f"Found {len(runs)} run(s) under project directory.")
  elif (modelPath is None and weightsPath is not None):
    print(f"Using specified weights directory to discover runs: {weightsPath}")
    runs = [weightsPath]
    print(f"Found {len(runs)} run(s) under specified weights directory.")
  elif (modelPath is not None and weightsPath is None):
    print(f"Using specified model weights file: {modelPath}")
    runs = [modelPath]
  else:
    print(f"Using specified model weights file: {modelPath} (weights arg ignored)")
    runs = [modelPath]

  for run in runs:
    print("\n" + "=" * 60)
    if (run.is_file()):
      print(f"Processing specified model file: {run}")
      weights = run
    else:
      print(f"Processing run directory: {run}")
      weights = SelectWeights(run)
    if (weights is None):
      print(f"Skipping run (no weights found): {run}")
      continue
    print(f"Processing explainability for run: {run}")

    # Store under Step5 and name of the run.
    if (modelPath is None and weightsPath is None):
      outputDir = projectDir / "Step5" / run.name
    else:
      # Experiment_BS32/Step1/Tuning/yolov8s-cls_VeryLowLR/weights/best.pt
      # We want: yolov8s-cls_VeryLowLR
      # Another example:
      # Experiment_BS32/Step4/Trial_009/training/weights/best.pt
      # We want: Trial_009
      temp = run
      while ("weights" in temp.name or "training" in temp.name or temp.name.endswith(".pt")):
        temp = temp.parent
      outputDir = projectDir / "Step5" / temp.name
    outputDir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory for this run: {outputDir}")

    # Create YOLO model once per run and load class names.
    try:
      yolo = YOLO(str(weights), task="classify", verbose=False)
    except Exception as e:
      print(f"ERROR: Failed to load YOLO model from {weights}: {e}")
      continue

    # Load class names.
    classNames = LoadClassNames(str(run), yolo)
    print(f"Loaded {len(classNames)} class names.")

    imageGroups = GroupImagesByClass(args.inputDir)
    print(f"Images per class: { {classKey: len(imagePaths) for classKey, imagePaths in imageGroups.items()} }")
    if (args.balanced):
      imageFiles = SelectBalancedImages(imageGroups, args.maxImages)
      print(f"Selected {len(imageFiles)} balanced images across {len(imageGroups)} classes")
    else:
      imageFiles = []
      for classImages in imageGroups.values():
        imageFiles.extend(classImages)
      imageFiles = sorted(imageFiles)[: args.maxImages]
    print(f"Found {len(imageFiles)} images in {inputDir}")

    # Apply each technique; create separate output subfolder per technique.
    for tech in validatedTechs:
      print(f"Applying technique: {tech} (run: {run})")
      outputBase = Path(args.outputDir) if (args.outputDir) else outputDir
      print(f"Output base directory: {outputBase}")

      obj = CAMExplainerPyTorch(
        torchModel=None,
        yoloModel=yolo,
        device=args.device,
        camType=tech,
        imgSize=args.imgSize,
        alpha=args.alpha,
        outputBase=outputBase,
        figsize=tuple(int(x) for x in args.figsize.lower().split("x")),
        dpi=args.dpi,
        fontSize=args.fontSize,
        topN=args.topN,
        debug=True,
      )

      results = []
      uncertaintyHeap = []
      confidenceHeap = []

      # Iterate through images and compute saliency maps, overlays, and annotations.
      for idx, imagePath in enumerate(imageFiles, 1):
        try:
          result = obj.ProcessImage(
            imagePath,
            classNames=classNames,
            overlaysDir=None,
            heatmapsDir=None,
            contrast=args.contrast,
          )

          confidence = result.get("confidence", 0.0)

          heapq.heappush(uncertaintyHeap, (confidence, imagePath))
          if (len(uncertaintyHeap) > args.topN):
            heapq.heappop(uncertaintyHeap)
          heapq.heappush(confidenceHeap, (-confidence, imagePath))
          if (len(confidenceHeap) > args.topN):
            heapq.heappop(confidenceHeap)

          results.append(result)
          if ((idx % 10) == 0):
            print(f"Processed {idx}/{len(imageFiles)} images...")
        except Exception as error:
          print(f"WARNING: Failed to process {imagePath}: {error}")
          if (args.debug):
            import traceback
            traceback.print_exc()

      resultsFrame = pd.DataFrame(results)
      # Save results and parameters to the step output folder.
      csvPath = obj.outputBase / "ExplainabilityResults.csv"
      csvPath.parent.mkdir(parents=True, exist_ok=True)
      resultsFrame.to_csv(csvPath, index=False)
      paramsPath = obj.outputBase / "Params.json"
      DumpJsonFile(str(paramsPath), vars(args), indent=2)

      if ((len(uncertaintyHeap) > 0) or (len(confidenceHeap) > 0)):
        # Use helper to save Top-N summary.
        topNSummaryFile = obj.outputBase / "TopNSummary.json"
        summaryPath = SaveTopNSummary(topNSummaryFile, uncertaintyHeap, confidenceHeap, args.topN)
        print(f"Top-N uncertainty/confidence summary saved: {summaryPath}")

      print(f"Results for technique '{tech}' saved to: {csvPath}")

  print("\n✅ All Explainability runs complete!")


if __name__ == "__main__":
  main()

  # Usage examples for Step_5_Explainability.py:
  # python Step_5_Explainability.py --project "Test" --inputDir "PH2-YOLO/test" --maxImages 5 --balanced --topN 5
  # python Step_5_Explainability.py --project "Test" --inputDir "PH2-YOLO/test" --maxImages 5 --balanced --topN 5 --camType "all"
  # python Step_5_Explainability.py --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --project "Test" --inputDir "PH2-YOLO/test" --maxImages 5 --balanced --topN 5
  # python Step_5_Explainability.py --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --project "Test" --inputDir "PH2-YOLO/test" --maxImages 5 --balanced --topN 5 --camType "gradcampp" --contrast
  # python Step_5_Explainability.py --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --project "Test" --inputDir "PH2-YOLO/test" --maxImages 5 --balanced --topN 5 --camType "scorecam" --contrast --dpi 150 --fontSize 14
  # python Step_5_Explainability.py --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --project "Test" --inputDir "PH2-YOLO/test" --maxImages 5 --balanced --topN 5 --camType "smoothgradcampp" --contrast --dpi 150 --fontSize 14 --balanced
  # python Step_5_Explainability.py --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --project "Test" --inputDir "PH2-YOLO/test" --maxImages 5 --balanced --topN 5 --camType "gradxinput" --contrast --dpi 150 --fontSize 14 --balanced --alpha 0.8
