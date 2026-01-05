import argparse, json, time, cv2, torch, matplotlib, heapq, logging
from utils.LoggerConfigurator import ConfigureLogger
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from typing import Optional
from ultralytics import YOLO
from HMB.ExplainabilityHelper import CAMExplainerPyTorch

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def LoadImage(imagePath, imageSize=640):
  """Load and preprocess an image for the classifier."""
  # Read image, convert to RGB and prepare tensor for model inference.
  image = Image.open(str(imagePath)).convert("RGB")
  imageArray = np.array(image)
  originalImage = imageArray.copy()
  imageResized = cv2.resize(imageArray, (imageSize, imageSize), interpolation=cv2.INTER_LINEAR)
  imageNormalized = imageResized.astype(np.float32) / 255.0
  imageTensor = torch.from_numpy(imageNormalized).permute(2, 0, 1).unsqueeze(0)
  return imageTensor, originalImage


def GroupImagesByClass(inputDir):
  """Collect image paths grouped by class directory.

  This implementation:
  - walks the input directory recursively once
  - accepts a wider set of image extensions (case-insensitive)
  - groups images by the top-level directory under `inputDir` (so nested subfolders
    such as augmentation folders don't split a class into multiple keys)
  - sorts file lists deterministically
  """
  imageGroups = {}
  inputPath = Path(inputDir)
  if (not inputPath.exists()):
    return imageGroups

  # Accept common image extensions (lowercase comparison)
  allowedExt = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

  # Walk once and filter by extension (case-insensitive)
  for path in inputPath.rglob("*"):
    if (not path.is_file()):
      continue
    if (path.suffix.lower() not in allowedExt):
      continue

    # Determine class name as the top-level folder under inputDir, if any.
    # Example: inputDir/class_name/aug1/image.jpg -> class_name
    try:
      rel = path.relative_to(inputPath)
      parts = rel.parts
      if (len(parts) >= 2):
        className = parts[0]
      elif (len(parts) == 1):
        # Image directly inside inputDir: group under the input directory name
        className = inputPath.name
      else:
        className = path.parent.name
    except Exception:
      className = path.parent.name

    imageGroups.setdefault(className, []).append(path)

  # Sort keys and file lists for deterministic behavior and print counts
  for className in sorted(imageGroups.keys()):
    imageGroups[className] = sorted(imageGroups[className])
    print(f"  Class '{className}': {len(imageGroups[className])} images", flush=True)

  return imageGroups


def SelectBalancedImages(imageGroups, maxImages, seed=42):
  """Select images evenly across classes up to maxImages."""
  # Select a balanced subset of images across classes.
  randomGenerator = np.random.default_rng(seed)
  classNames = sorted(imageGroups.keys())
  print(f"Selecting balanced images across {len(classNames)} classes", flush=True)
  if (len(classNames) == 0):
    return []
  perClass = max(1, maxImages // len(classNames))
  print(f"Selecting up to {perClass} images per class for {len(classNames)} classes", flush=True)
  selected = []
  for className in classNames:
    classImages = imageGroups[className]
    if (len(classImages) > perClass):
      chosen = randomGenerator.choice(classImages, size=perClass, replace=False)
    else:
      chosen = classImages
    selected.extend(list(chosen))
    print(f"  Class '{className}': selected {len(chosen)}/{len(classImages)} images", flush=True)
  remaining = maxImages - len(selected)
  if (remaining > 0):
    pool = [path for className in classNames for path in imageGroups[className] if (path not in selected)]
    if (len(pool) > 0):
      extra = min(remaining, len(pool))
      selected.extend(list(randomGenerator.choice(pool, size=extra, replace=False)))
  print(f"Total selected images: {len(selected)}", flush=True)
  return selected[:maxImages]


def LoadClassNames(runDir, yoloModel):
  """Load class id->name mapping from args.yaml or model metadata."""
  # Load class names from the YAML args file or directly from the YOLO model metadata.
  classNames = {}
  if (runDir):
    try:
      argsYamlPath = runDir / "args.yaml"
      if (argsYamlPath.exists()):
        import yaml
        with open(argsYamlPath, "r", encoding="utf-8") as file:
          argsYaml = yaml.safe_load(file) or {}
        names = argsYaml.get("names") or argsYaml.get("dataset_names")
        if (isinstance(names, dict)):
          classNames = {int(key): value for key, value in names.items()}
    except Exception:
      pass
  if ((not classNames) and hasattr(yoloModel, "names")):
    classNames = {int(key): value for key, value in yoloModel.names.items()}
  if ((not classNames) and hasattr(yoloModel.model, "names")):
    names = yoloModel.model.names
    if (isinstance(names, dict)):
      classNames = {int(key): value for key, value in names.items()}
    elif (isinstance(names, list)):
      classNames = {index: value for index, value in enumerate(names)}
  return classNames


def main():
  """Entry point for Grad-CAM explainability."""
  parser = argparse.ArgumentParser(description="Step 5: Explainability via Grad-CAM and variants")
  parser.add_argument("--project", type=str, default="Experiments", help="Project folder containing runs")
  parser.add_argument("--run", type=str, default=None, help="Specific run folder name under project")
  parser.add_argument("--weights", type=str, default=None, help="Specific weights file (.pt) to load")
  parser.add_argument("--inputDir", type=str, default=None, help="Directory of images to process")
  parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"], help="Dataset split")
  parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run on")
  parser.add_argument("--maxImages", type=int, default=200, help="Maximum number of images to process")
  parser.add_argument("--imgSize", type=int, default=640, help="Input image size")
  parser.add_argument("--outputDir", type=str, default=None, help="Output directory")
  parser.add_argument("--alpha", type=float, default=0.45, help="Overlay transparency")
  parser.add_argument("--debug", action="store_true", help="Enable debug output")
  parser.add_argument("--balanced", action="store_true", help="Enable class-balanced sampling")
  parser.add_argument(
    "--camType",
    type=str,
    default="gradcam",
    choices=[
      "gradcam", "gradcampp", "xgradcam", "eigencam", "layercam", "scorecam", "ablationcam",
      "saliency", "smoothgrad", "integratedgradients", "occlusion", "gradxinput",
      "smoothgradcampp"
    ],
    help="CAM or attribution variant to use"
  )
  parser.add_argument("--figsize", type=str, default="14x12", help="Figure size as WIDTHxHEIGHT in inches.")
  parser.add_argument("--dpi", type=int, default=300, help="DPI (resolution) for saved annotated figure.")
  parser.add_argument("--fontSize", type=int, default=14, help="Base font size for figure text.")
  parser.add_argument("--topN", type=int, default=20, help="Top-N images for uncertainty/confidence reports")
  parser.add_argument(
    "--contrast", action="store_true",
    help="Enable class-contrast CAM (target highest non-pred class)"
  )
  args = parser.parse_args()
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
  elif (args.run):
    # Allow run argument to specify nested Step path like 'Step1/RunName' or just 'RunName'.
    candidate = Path(args.run)
    if candidate.parts and candidate.parts[0].startswith("Step"):
      runDir = projectPath / candidate
    else:
      # Search common locations for the run inside project, including Step* subfolders and Tuning.
      explicit = projectPath / args.run
      if explicit.exists():
        runDir = explicit
      else:
        found = None
        # check Step* folders
        for stepFolder in sorted([
          d
          for d in projectPath.iterdir()
          if (d.is_dir() and d.name.startswith("Step"))
        ]):
          cand = stepFolder / args.run
          if cand.exists():
            found = cand
            break
        # check Tuning
        if (found is None):
          tuning = projectPath / "Tuning" / args.run
          if tuning.exists():
            found = tuning
        runDir = found if found is not None else explicit
    # find weights inside runDir using common precedence
    weightsPath = None
    if runDir and runDir.exists():
      weightsDir = runDir / "weights"
      best = weightsDir / "best.pt"
      last = weightsDir / "last.pt"
      if best.exists():
        weightsPath = best
      elif last.exists():
        weightsPath = last
      else:
        ptFiles = list(weightsDir.glob("*.pt")) if weightsDir.exists() else []
        weightsPath = ptFiles[0] if ptFiles else None
    if (not weightsPath):
      # try to locate via searching Step* folders and Tuning
      def search_for_weights(name: str, project: Path) -> Optional[Path]:
        # Look under project/Tuning, project/Step*/Tuning, project/Step*/name
        candidates = [project / "Tuning" / name, project / name]
        for stepFolder in [d for d in project.iterdir() if d.is_dir() and d.name.startswith("Step")]:
          candidates.append(stepFolder / name)
          candidates.append(stepFolder / "Tuning" / name)
        for cand in candidates:
          if cand.exists():
            w = cand / "weights"
            if w.exists():
              b = w / "best.pt"
              if b.exists():
                return b
              l = w / "last.pt"
              if l.exists():
                return l
              for p in w.glob("*.pt"):
                return p
        # broad rglob search as last resort
        for p in project.rglob(f"**/{args.run}/weights/best.pt"):
          return p
        for p in project.rglob(f"**/{args.run}/weights/*.pt"):
          return p
        return None

      try:
        weightsPath = search_for_weights(args.run, projectPath)
      except Exception:
        weightsPath = None
    if (not weightsPath):
      print(f"ERROR: No weights found in {runDir} or project Step/Tuning folders for run '{args.run}'", flush=True)
      return
  else:
    print("ERROR: Provide --run or --weights", flush=True)
    return
  if (not weightsPath.exists()):
    print(f"ERROR: Weights file not found: {weightsPath}", flush=True)
    return
  if (args.inputDir):
    inputDir = Path(args.inputDir)
  else:
    if (runDir):
      try:
        argsYamlPath = runDir / "args.yaml"
        if (argsYamlPath.exists()):
          import yaml
          with open(argsYamlPath, "r", encoding="utf-8") as file:
            argsYaml = yaml.safe_load(file) or {}
          dataPath = argsYaml.get("data")
          if (dataPath):
            inputDir = Path(dataPath) / args.split
          else:
            print("ERROR: Could not find dataset path", flush=True)
            return
        else:
          print("ERROR: Could not find dataset path", flush=True)
          return
      except Exception:
        print("ERROR: Could not find dataset path", flush=True)
        return
    else:
      print("ERROR: Provide --inputDir or --run", flush=True)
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

  # def CamTypeToFolderName(camTypeString):
  #   """Return CamelCase folder name for a camType string."""
  #   mapping = {
  #     "gradcam"            : "GradCam",
  #     "gradcampp"          : "GradCamPP",
  #     "xgradcam"           : "XGradCam",
  #     "eigencam"           : "EigenCam",
  #     "layercam"           : "LayerCam",
  #     "scorecam"           : "ScoreCam",
  #     "ablationcam"        : "AblationCam",
  #     "saliency"           : "Saliency",
  #     "smoothgrad"         : "SmoothGrad",
  #     "integratedgradients": "IntegratedGradients",
  #     "occlusion"          : "Occlusion",
  #     "gradxinput"         : "GradXInput",
  #     "smoothgradcampp"    : "SmoothGradCamPP",
  #   }
  #   return mapping.get(camTypeString.lower(), camTypeString.title())
  #
  # methodFolder = CamTypeToFolderName(args.camType)
  # overlaysDir = outputBase / "Overlays"
  # heatmapsDir = outputBase / "Heatmaps"
  # overlaysDir.mkdir(parents=True, exist_ok=True)
  # heatmapsDir.mkdir(parents=True, exist_ok=True)
  # if (args.debug):
  #   print(f"DEBUG: Using CAM method: {args.camType} -> folder: {methodFolder}", flush=True)
  #   print(f"DEBUG: Output base directory: {outputBase}", flush=True)
  # # Load the YOLO model and extract the underlying torch model for CAM computations.
  # print(f"Loading model: {weightsPath}", flush=True)

  # torchModel = ExtractModel(yolo)

  # torchModel.to(device)
  # torchModel.eval()
  # device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
  # if (args.debug):
  #   print(f"DEBUG: Model loaded and moved to {args.device}", flush=True)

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
  csvPath = outputBase / "ExplainabilityResults.csv"
  resultsFrame.to_csv(csvPath, index=False)
  paramsPath = outputBase / "Params.json"
  with open(paramsPath, "w") as file:
    json.dump(vars(args), file, indent=2)
  if ((len(uncertaintyHeap) > 0) or (len(confidenceHeap) > 0)):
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
    # Save Top N summaries using CamelCase filename.
    with open(outputBase / "TopNSummary.json", "w") as file:
      json.dump(summaryTop, file, indent=2)
    print(f"Top-N uncertainty/confidence summary saved: {outputBase / 'TopNSummary.json'}", flush=True)
  print("\n✅ Processing complete!", flush=True)
  print(f"Processed {len(results)}/{len(imageFiles)} images successfully", flush=True)
  # print(f"Overlays saved to: {str(overlaysDir)}", flush=True)
  # print(f"Heatmaps saved to: {str(heatmapsDir)}", flush=True)
  print(f"Results saved to: {str(csvPath)}", flush=True)


if (__name__ == "__main__"):
  main()
