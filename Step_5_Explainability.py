import heapq, sys
import numpy as np
import pandas as pd
from ultralytics import YOLO
from HMB.ExplainabilityHelper import CAMExplainerPyTorch
from HMB.Initializations import SeedEverything
from HMB.Utils import GroupImagesByClass, SelectBalancedImages
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step5Args
from utils.InputValidation import *

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def Step5Explainability(args, run, weights, inputDir, outputDir, validatedTechs, randomNumber):
  print(f"\n--- Explainability for run: {run} ---")
  # Create YOLO model once per run and load class names.
  try:
    yolo = YOLO(str(weights), task="classify", verbose=False)
  except Exception as e:
    print(f"ERROR: Failed to load YOLO model from {weights}: {e}")
    return

  # Load class names.
  classNames = Step5LoadTrainedModelClassNames(str(run), yolo)
  print(f"Loaded {len(classNames)} class names.")

  imageGroups = GroupImagesByClass(inputDir)
  print(f"Images per class: { {classKey: len(imagePaths) for classKey, imagePaths in imageGroups.items()} }")
  if (args.balanced):
    imageFiles = SelectBalancedImages(
      imageGroups,
      args.maxImages,
      seed=randomNumber,
    )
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
      summaryPath = Step5SaveTopNSummary(topNSummaryFile, uncertaintyHeap, confidenceHeap, args.topN)
      print(f"Top-N uncertainty/confidence summary saved: {summaryPath}")

    print(f"Results for technique '{tech}' saved to: {csvPath}")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step5Args()

  # Validate inputs.
  projectDir = ValidateProject(args.project)
  inputDir = ValidateInputDir(args.inputDir)
  validatedTechs = ValidateStep5CamTechniques(args.camType)
  runs, modelPath = ValidateRuns(projectDir, args.model, weightsPath=args.weights, stepName="Step4")

  for run in runs:
    print("\n" + "=" * 60)
    weights = run if (run.is_file()) else SelectWeights(run)
    if (weights is None):
      print(f"Skipping run (no weights found): {run}")
      continue
    print(f"Using weights file: {weights}")

    # Create storage directory for this run after validation.
    outputDir = ValidateCreateStorageDir(projectDir, run, stepName="Step5-Explainability")

    Step5Explainability(args, run, weights, inputDir, outputDir, validatedTechs, randomNumber)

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
