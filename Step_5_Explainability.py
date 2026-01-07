import cv2, torch, heapq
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

  if (args.debug):
    print("DEBUG: Debug mode enabled", flush=True)
    print(f"DEBUG: Device: {args.device}", flush=True)
  projectPath = Path(args.project)
  if (not projectPath.exists()):
    print(f"ERROR: Project path not found: {projectPath}", flush=True)
    return
  if (args.weights):
    weightsPath = Path(args.weights)
    runDir = weightsPath.parents[1] if (len(weightsPath.parents) > 1) else None
    print(f"Using explicit weights path: {weightsPath}", flush=True)
  elif (args.run):
    # Allow run argument to specify nested Step path like "Step1/RunName" or just "RunName".
    candidate = Path(args.run)
    if (candidate.parts and candidate.parts[0].startswith("Step")):
      runDir = projectPath / candidate
    else:
      explicit = projectPath / args.run
      runDir = explicit if explicit.exists() else None
    print(f"Resolved run directory: {runDir}", flush=True)

    # Use helper to locate weights if not provided explicitly.
    weightsPath = None
    if (runDir is None and args.run):
      try:
        weightsPath = FindWeightsForRun(projectPath, args.run)
      except Exception:
        weightsPath = None
      print(f"Resolved weights path via broader search: {weightsPath}", flush=True)
    if (weightsPath is None and runDir is not None):
      try:
        weightsPath = SelectWeights(runDir)
      except Exception:
        weightsPath = None
      print(f"Resolved weights path from run directory: {weightsPath}", flush=True)
    if (weightsPath is None and args.run and runDir is None):
      # Try broader search using helper as a last resort.
      try:
        weightsPath = FindWeightsForRun(projectPath, args.run)
      except Exception:
        weightsPath = None
      print(f"Resolved weights path via broader search (2nd attempt): {weightsPath}", flush=True)
    if (not weightsPath):
      print(f"ERROR: No weights found for run '{args.run}' in project folders.", flush=True)
      return
  else:
    print("ERROR: Provide --run or --weights", flush=True)
    return
  if (not weightsPath.exists()):
    print(f"ERROR: Weights file not found: {weightsPath}", flush=True)
    return

  print(f"Using weights: {weightsPath}", flush=True)
  print(f"Using project: {projectPath}", flush=True)

  # Resolve input directory using helper which respects args.inputDir and args.yaml.
  inputDir = ResolveInputDir(args, runDir, projectPath)
  if (inputDir is None):
    print("ERROR: Could not resolve input directory from --inputDir or run args.yaml.", flush=True)
    return
  if (not inputDir.exists()):
    print(f"ERROR: Input directory not found: {inputDir}", flush=True)
    return
  runName = runDir.name if (runDir) else weightsPath.stem

  # Use a Step5 directory inside the explainability output base for better organization.
  outputBase = Path(args.outputDir) if (args.outputDir) else (projectPath / "Step5" / runName)

  yolo = YOLO(str(weightsPath), task="classify", verbose=False)
  obj = CAMExplainerPyTorch(
    torchModel=None,
    yoloModel=yolo,
    device=args.device,
    camType=args.camType,
    imgSize=args.imgSize,
    alpha=args.alpha,
    outputBase=outputBase,
    figsize=tuple(int(x) for x in args.figsize.lower().split("x")),
    dpi=args.dpi,
    fontSize=args.fontSize,
    topN=args.topN,
    debug=args.debug,
  )

  classNames = LoadClassNames(runDir, yolo)
  if (args.debug):
    print(f"DEBUG: Loaded class names: {classNames}", flush=True)
  # Collect image groups by class from the input directory.
  imageGroups = GroupImagesByClass(inputDir)
  if (args.debug):
    print(
      f"DEBUG: Images per class: { {classKey: len(imagePaths) for classKey, imagePaths in imageGroups.items()} }",
      flush=True
    )
  if (args.balanced):
    # Select a balanced subset of images across classes.
    imageFiles = SelectBalancedImages(imageGroups, args.maxImages)
    print(f"Selected {len(imageFiles)} balanced images across {len(imageGroups)} classes", flush=True)
  else:
    # Build a sorted list of image files to process.
    imageFiles = []
    for classImages in imageGroups.values():
      imageFiles.extend(classImages)
    imageFiles = sorted(imageFiles)[:args.maxImages]
  print(f"Found {len(imageFiles)} images in {inputDir}", flush=True)
  # targetLayer = obj.GetLastConvLayer(torchModel)
  # if (targetLayer is None):
  #   print("ERROR: Could not locate a Conv2d layer for Grad-CAM", flush=True)
  #   return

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
        print(f"Processed {idx}/{len(imageFiles)} images...", flush=True)
    except Exception as error:
      print(f"WARNING: Failed to process {imagePath}: {error}", flush=True)
      if (args.debug):
        import traceback
        traceback.print_exc()

  resultsFrame = pd.DataFrame(results)
  # Save results and parameters to the step output folder.
  csvPath = outputBase / args.camType / "ExplainabilityResults.csv"
  resultsFrame.to_csv(csvPath, index=False)
  paramsPath = outputBase / args.camType / "Params.json"
  with open(paramsPath, "w") as file:
    json.dump(vars(args), file, indent=2)

  if ((len(uncertaintyHeap) > 0) or (len(confidenceHeap) > 0)):
    # Use helper to save Top-N summary.
    topNSummaryFile = outputBase / args.camType / "TopNSummary.json"
    try:
      summaryPath = SaveTopNSummary(topNSummaryFile, uncertaintyHeap, confidenceHeap, args.topN)
      print(f"Top-N uncertainty/confidence summary saved: {summaryPath}", flush=True)
    except Exception:
      # Fallback: original inline save logic.
      uncertaintySorted = sorted(uncertaintyHeap, key=lambda item: item[0])
      confidenceSorted = sorted(confidenceHeap, key=lambda item: item[0])
      summaryTop = {
        "topUncertain": [
          {"confidence": float(confidenceVal), "image": str(pathVal)}
          for confidenceVal, pathVal in uncertaintySorted
        ],
        "topConfident": [
          {"confidence": float(-confidenceVal), "image": str(pathVal)}
          for confidenceVal, pathVal in confidenceSorted
        ],
      }
      with open(topNSummaryFile, "w") as file:
        json.dump(summaryTop, file, indent=2)
      print(
        f"Top-N uncertainty/confidence summary saved: {topNSummaryFile}",
        flush=True
      )
  print("\n✅ Processing complete!", flush=True)
  print(f"Processed {len(results)}/{len(imageFiles)} images successfully", flush=True)
  # print(f"Overlays saved to: {str(overlaysDir)}", flush=True)
  # print(f"Heatmaps saved to: {str(heatmapsDir)}", flush=True)
  print(f"Results saved to: {str(csvPath)}", flush=True)


if __name__ == "__main__":
  main()

  # Usage examples for Step_5_Explainability.py:
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3" --batch 16
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --model "Test/Step1/yolov8m-cls_LightAug/best.pt" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3,10" --batch 16
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --model "Test/Step1/yolov8m-cls_LightAug/best.pt" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3" --batch 16 --maxSamples 100
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --model "Test/Step1/yolov8m-cls_LightAug/best.pt" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3,10,20" --batch 16 --maxSamples 100
