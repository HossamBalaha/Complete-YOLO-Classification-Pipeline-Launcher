import argparse, json, time, cv2, torch, matplotlib, heapq, logging
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from ultralytics import YOLO

# Quiet ultralytics and other libraries to prevent noisy output during explainability runs.
logging.getLogger("ultralytics").setLevel(logging.ERROR)
logging.getLogger("matplotlib").setLevel(logging.ERROR)
logging.getLogger("PIL").setLevel(logging.ERROR)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def LoadImage(imagePath, imageSize=640):
  """Load and preprocess an image for the classifier."""
  image = Image.open(str(imagePath)).convert("RGB")
  imageArray = np.array(image)
  originalImage = imageArray.copy()
  imageResized = cv2.resize(imageArray, (imageSize, imageSize), interpolation=cv2.INTER_LINEAR)
  imageNormalized = imageResized.astype(np.float32) / 255.0
  imageTensor = torch.from_numpy(imageNormalized).permute(2, 0, 1).unsqueeze(0)
  return imageTensor, originalImage


def GroupImagesByClass(inputDir):
  """Collect image paths grouped by class directory."""
  imageGroups = {}
  for extension in ["*.jpg", "*.png", "*.jpeg", "*.bmp"]:
    for imagePath in Path(inputDir).rglob(extension):
      classDir = imagePath.parent.name
      imageGroups.setdefault(classDir, []).append(imagePath)
  return imageGroups


def SelectBalancedImages(imageGroups, maxImages, seed=42):
  """Select images evenly across classes up to maxImages."""
  randomGenerator = np.random.default_rng(seed)
  classNames = sorted(imageGroups.keys())
  if (len(classNames) == 0):
    return []
  perClass = max(1, maxImages // len(classNames))
  selected = []
  for className in classNames:
    classImages = imageGroups[className]
    if (len(classImages) > perClass):
      chosen = randomGenerator.choice(classImages, size=perClass, replace=False)
    else:
      chosen = classImages
    selected.extend(list(chosen))
  remaining = maxImages - len(selected)
  if (remaining > 0):
    pool = [path for className in classNames for path in imageGroups[className] if path not in selected]
    if (len(pool) > 0):
      extra = min(remaining, len(pool))
      selected.extend(list(randomGenerator.choice(pool, size=extra, replace=False)))
  return selected[:maxImages]


def ExtractModel(yoloModel):
  """Extract torch model from YOLO wrapper."""
  if (hasattr(yoloModel, "model")):
    modelInner = yoloModel.model
    if (hasattr(modelInner, "model")):
      return modelInner.model
    return modelInner
  return yoloModel


def GetLastConvLayer(model):
  """Find the last Conv2d layer to target for Grad-CAM."""
  lastConvolution = None
  for module in model.modules():
    if (isinstance(module, torch.nn.Conv2d)):
      lastConvolution = module
  return lastConvolution


def ComputeGradCamSaliency(model, inputTensor, targetClass, targetLayer=None, device="cpu"):
  """Compute Grad-CAM heatmap for the predicted class."""
  model.eval()
  model.to(device)
  inputData = inputTensor.to(device).detach()
  inputData.requires_grad_(True)
  if (targetLayer is None):
    targetLayer = GetLastConvLayer(model)
    if (targetLayer is None):
      raise RuntimeError("No Conv2d layer found for Grad-CAM.")
  activations = []
  gradients = []

  def forwardHook(module, inputValues, outputValues):
    activations.append(outputValues.detach())

  def backwardHook(module, gradientInput, gradientOutput):
    gradients.append(gradientOutput[0].detach())

  forwardHandle = targetLayer.register_forward_hook(forwardHook)
  backwardHandle = targetLayer.register_full_backward_hook(backwardHook)
  try:
    outputs = model(inputData)
    if (isinstance(outputs, (list, tuple))):
      outputs = outputs[0]
    if (outputs.dim() == 2):
      logits = outputs[0]
    elif (outputs.dim() == 1):
      logits = outputs
    else:
      raise ValueError(f"Unexpected output shape: {outputs.shape}")
    score = logits[targetClass]
    model.zero_grad()
    if (inputData.grad is not None):
      inputData.grad.zero_()
    score.backward(retain_graph=True)
    if ((len(activations) == 0) or (len(gradients) == 0)):
      raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")
    activation = activations[-1]
    gradient = gradients[-1]
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    classActivationMap = torch.relu((weights * activation).sum(dim=1, keepdim=True))
    classActivationMap = torch.nn.functional.interpolate(
      classActivationMap, size=(inputData.shape[2], inputData.shape[3]), mode="bilinear", align_corners=False
    )
    classActivationMap = classActivationMap.squeeze().cpu().numpy()
    classActivationMap = classActivationMap - classActivationMap.min()
    if (classActivationMap.max() > 0):
      classActivationMap = classActivationMap / classActivationMap.max()
    return classActivationMap.astype(np.float32)
  finally:
    forwardHandle.remove()
    backwardHandle.remove()


def NormalizeHeatmap(heatmap):
  """Normalize and enhance heatmap contrast."""
  heatmapArray = np.asarray(heatmap, dtype=np.float32)
  if (heatmapArray.size == 0):
    return heatmapArray
  heatmapArray = np.maximum(heatmapArray, 0.0)
  maxValue = heatmapArray.max()
  if (maxValue <= 1e-8):
    return np.zeros_like(heatmapArray)
  heatmapArray = heatmapArray / maxValue
  percentile99 = np.percentile(heatmapArray, 99.5)
  if (percentile99 > 1e-6):
    heatmapArray = np.clip(heatmapArray / percentile99, 0, 1)
  heatmapArray = cv2.GaussianBlur(heatmapArray, (5, 5), 0)
  heatmapArray = np.power(heatmapArray, 0.7)
  return np.clip(heatmapArray, 0, 1)


def ApplyHeatmapOverlay(imageRgb, heatmap, alpha=0.45):
  """Blend heatmap onto RGB image."""
  heatmapUint8 = (np.clip(heatmap, 0, 1) * 255).astype(np.uint8)
  heatmapColor = cv2.applyColorMap(heatmapUint8, cv2.COLORMAP_VIRIDIS)
  heatmapColor = cv2.cvtColor(heatmapColor, cv2.COLOR_BGR2RGB)
  baseImage = np.asarray(imageRgb, dtype=np.uint8)
  overlayResult = cv2.addWeighted(baseImage, 1.0 - alpha, heatmapColor, alpha, 0)
  return overlayResult.astype(np.uint8)


def CreateAnnotatedVisualization(
  imageRgb, heatmap, overlayImage, className, predictedClassName, trueClassName, alpha,
  confidence, methodName="GradCam", figureSize=(12, 12), dpiValue=300, fontSize=14
):
  """Build a 2x2 annotated saliency figure with colorbars."""
  fontSizeTitle = int(fontSize * 1.6)
  fontSizePanel = int(fontSize * 1.2)
  fontSizeText = int(fontSize)
  fontSizeFooter = max(10, int(fontSize * 0.9))
  figure = plt.figure(figsize=(figureSize[0], figureSize[1]), dpi=dpiValue)
  grid = figure.add_gridspec(2, 2, hspace=0, wspace=0.05)
  axisOriginal = figure.add_subplot(grid[0, 0])
  axisOriginal.imshow(imageRgb)
  axisOriginal.set_title("Original Image", fontsize=fontSizePanel, fontweight="bold", pad=8)
  axisOriginal.axis("off")
  infoText = f"Predicted: {predictedClassName}\nConfidence: {confidence * 100:.1f}%"
  if (trueClassName != "Unknown"):
    infoText += f"\nGround Truth: {trueClassName}"
  axisOriginal.text(
    0.03, 0.95, infoText, transform=axisOriginal.transAxes, fontsize=fontSizeText, va="top",
    bbox=dict(boxstyle="round,pad=0.6", facecolor="white", alpha=0.9, edgecolor="black", linewidth=1.2)
  )
  axisHeatmapJet = figure.add_subplot(grid[0, 1])
  imageJet = axisHeatmapJet.imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0, interpolation="bilinear")
  axisHeatmapJet.set_title(f"{methodName} (JET)", fontsize=fontSizePanel, fontweight="bold", pad=6)
  axisHeatmapJet.axis("off")
  colorbarJet = plt.colorbar(imageJet, ax=axisHeatmapJet, fraction=0.045, pad=0.03, shrink=0.85)
  colorbarJet.set_label("Importance", rotation=270, labelpad=14, fontsize=fontSizeText, fontweight="bold")
  colorbarJet.ax.tick_params(labelsize=max(10, int(fontSizeText * 0.9)))
  colorbarJet.ax.text(
    1.12, 1.02, "High", transform=colorbarJet.ax.transAxes, fontsize=max(9, int(fontSizeText * 0.9)), color="red",
    fontweight="bold"
  )
  colorbarJet.ax.text(
    1.12, -0.08, "Low", transform=colorbarJet.ax.transAxes, fontsize=max(9, int(fontSizeText * 0.9)), color="blue",
    fontweight="bold"
  )
  axisOverlay = figure.add_subplot(grid[1, 0])
  axisOverlay.imshow(overlayImage)
  axisOverlay.set_title(rf"Overlay ($\alpha={alpha:.2f}$)", fontsize=fontSizePanel, fontweight="bold", pad=6)
  axisOverlay.axis("off")
  axisOverlay.text(
    0.03, 0.95, f"Explaining predicted: {className}", transform=axisOverlay.transAxes, fontsize=fontSizeText, va="top",
    bbox=dict(boxstyle="round,pad=0.6", facecolor="yellow", alpha=0.85, edgecolor="orange", linewidth=1.2)
  )
  axisHeatmapViridis = figure.add_subplot(grid[1, 1])
  imageViridis = axisHeatmapViridis.imshow(heatmap, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="bilinear")
  axisHeatmapViridis.set_title(f"{methodName} (VIRIDIS)", fontsize=fontSizePanel, fontweight="bold", pad=6)
  axisHeatmapViridis.axis("off")
  colorbarViridis = plt.colorbar(imageViridis, ax=axisHeatmapViridis, fraction=0.045, pad=0.03, shrink=0.85)
  colorbarViridis.set_label("Importance", rotation=270, labelpad=14, fontsize=fontSizeText, fontweight="bold")
  colorbarViridis.ax.tick_params(labelsize=max(10, int(fontSizeText * 0.9)))
  colorbarViridis.ax.text(
    1.12, 1.02, "High", transform=colorbarViridis.ax.transAxes, fontsize=max(9, int(fontSizeText * 0.9)),
    color="yellow", fontweight="bold"
  )
  colorbarViridis.ax.text(
    1.12, -0.08, "Low", transform=colorbarViridis.ax.transAxes, fontsize=max(9, int(fontSizeText * 0.9)),
    color="purple", fontweight="bold"
  )
  figure.suptitle(f"{methodName} Visualization: {className}", fontsize=fontSizeTitle, fontweight="bold", y=0.97)
  footer = (
    "Maps highlight regions driving the predicted class.\n"
    "Higher colors = stronger evidence. Only predicted class is visualized for clarity."
  )
  figure.text(
    0.5, 0.02, footer, ha="center", fontsize=fontSizeFooter, style="italic",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.6, edgecolor="blue", linewidth=1.0)
  )
  try:
    figure.subplots_adjust(left=0.03, right=0.94, top=0.94, bottom=0.02, hspace=0.06, wspace=0.12)
  except Exception:
    pass
  figure.canvas.draw()
  bufferRgba = figure.canvas.buffer_rgba()
  annotatedImage = np.asarray(bufferRgba)[..., :3]
  plt.close(figure)
  return annotatedImage


def LoadClassNames(runDir, yoloModel):
  """Load class id->name mapping from args.yaml or model metadata."""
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


def FormatClassName(classIndex, classNames, defaultLabel):
  """Return readable class name from index."""
  if (classIndex is None):
    return defaultLabel
  return classNames.get(classIndex, defaultLabel)


def Main():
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
  parser.add_argument("--camType", type=str, default="gradcam", choices=["gradcam"], help="CAM variant to use")
  parser.add_argument("--figsize", type=str, default="14x12", help="Figure size as WIDTHxHEIGHT in inches.")
  parser.add_argument("--dpi", type=int, default=300, help="DPI (resolution) for saved annotated figure.")
  parser.add_argument("--fontSize", type=int, default=14, help="Base font size for figure text.")
  parser.add_argument("--topN", type=int, default=20, help="Top-N images for uncertainty/confidence reports")
  parser.add_argument("--contrast", action="store_true",
                      help="Enable class-contrast CAM (target highest non-pred class)")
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
    runDir = projectPath / args.run
    weightsPath = runDir / "weights" / "best.pt"
    if (not weightsPath.exists()):
      weightsPath = runDir / "weights" / "last.pt"
    if (not weightsPath.exists()):
      ptFiles = list((runDir / "weights").glob("*.pt"))
      weightsPath = ptFiles[0] if ptFiles else None
    if (not weightsPath):
      print(f"ERROR: No weights found in {runDir}", flush=True)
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

  def CamTypeToFolderName(camTypeString):
    """Return CamelCase folder name for a camType string."""
    mapping = {
      "gradcam": "GradCam",
    }
    return mapping.get(camTypeString.lower(), camTypeString.title())

  methodFolder = CamTypeToFolderName(args.camType)
  outputBase = Path(args.outputDir) if (args.outputDir) else (projectPath / "Explainability" / runName / methodFolder)
  # Use a Step5 directory inside the explainability output base for better organization.
  outputBase = outputBase / "Step5"
  outputBase.mkdir(parents=True, exist_ok=True)
  # Prepare output directories for overlays and heatmaps.
  overlaysDir = outputBase / "Overlays"
  heatmapsDir = outputBase / "Heatmaps"
  overlaysDir.mkdir(parents=True, exist_ok=True)
  heatmapsDir.mkdir(parents=True, exist_ok=True)
  if (args.debug):
    print(f"DEBUG: Using CAM method: {args.camType} -> folder: {methodFolder}", flush=True)
    print(f"DEBUG: Output base directory: {outputBase}", flush=True)
  # Load the YOLO model and extract the underlying torch model for CAM computations.
  print(f"Loading model: {weightsPath}", flush=True)
  yolo = YOLO(str(weightsPath), task="classify", verbose=False)
  torchModel = ExtractModel(yolo)
  device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
  torchModel.to(device)
  torchModel.eval()
  if (args.debug):
    print(f"DEBUG: Model loaded and moved to {device}", flush=True)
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
  else:
    # Build a sorted list of image files to process.
    imageFiles = []
    for classImages in imageGroups.values():
      imageFiles.extend(classImages)
    imageFiles = sorted(imageFiles)[:args.maxImages]
  print(f"Found {len(imageFiles)} images in {inputDir}", flush=True)
  targetLayer = GetLastConvLayer(torchModel)
  if (targetLayer is None):
    print("ERROR: Could not locate a Conv2d layer for Grad-CAM", flush=True)
    return
  results = []
  uncertaintyHeap = []
  confidenceHeap = []
  # Iterate through images and compute saliency maps, overlays, and annotations.
  for idx, imagePath in enumerate(imageFiles, 1):
    try:
      startTime = time.time()
      parentClass = imagePath.parent.name
      if (args.debug):
        print(f"\nDEBUG: Processing image {idx}/{len(imageFiles)}: {imagePath.name} (Class: {parentClass})", flush=True)
      inputTensor, originalImage = LoadImage(imagePath, imageSize=args.imgSize)
      if (args.debug):
        print(f"DEBUG: Input tensor shape: {inputTensor.shape}", flush=True)
        print(f"DEBUG: Original image shape: {originalImage.shape}", flush=True)
      with torch.no_grad():
        output = torchModel(inputTensor.to(device))
        if (isinstance(output, (list, tuple))):
          output = output[0]
        if (output.dim() == 2):
          logits = output[0]
        elif (output.dim() == 1):
          logits = output
        else:
          raise ValueError(f"Unexpected output shape: {output.shape}")
        predictedClass = int(torch.argmax(logits).item())
        probabilities = torch.softmax(logits, dim=0)
        confidence = float(probabilities[predictedClass].item())
      heapq.heappush(uncertaintyHeap, (confidence, imagePath))
      if (len(uncertaintyHeap) > args.topN):
        heapq.heappop(uncertaintyHeap)
      heapq.heappush(confidenceHeap, (-confidence, imagePath))
      if (len(confidenceHeap) > args.topN):
        heapq.heappop(confidenceHeap)
      targetForCam = predictedClass
      if (args.contrast and (len(probabilities) > 1)):
        probabilitiesNp = probabilities.cpu().numpy()
        sortedIdx = np.argsort(probabilitiesNp)[::-1]
        for alternative in sortedIdx:
          if (alternative != predictedClass):
            targetForCam = int(alternative)
            break
      if (args.camType == "gradcam"):
        saliencyMap = ComputeGradCamSaliency(
          torchModel, inputTensor, targetForCam, targetLayer=targetLayer, device=device
        )
      else:
        saliencyMap = ComputeGradCamSaliency(
          torchModel, inputTensor, targetForCam, targetLayer=targetLayer, device=device
        )
      if (args.debug):
        print(f"DEBUG: Saliency map shape: {saliencyMap.shape}", flush=True)
        print(f"DEBUG: Saliency range: [{saliencyMap.min():.4f}, {saliencyMap.max():.4f}]", flush=True)
      saliencyMap = NormalizeHeatmap(saliencyMap)
      saliencyResized = cv2.resize(saliencyMap, (originalImage.shape[1], originalImage.shape[0]),
                                   interpolation=cv2.INTER_LINEAR)
      overlay = ApplyHeatmapOverlay(originalImage, saliencyResized, alpha=args.alpha)
      className = FormatClassName(predictedClass, classNames, str(predictedClass))
      predictedClassName = className
      trueClass = None
      try:
        for classIdx, className in classNames.items():
          if (className == parentClass):
            trueClass = classIdx
            break
      except Exception:
        trueClass = None
      trueClassName = FormatClassName(trueClass, classNames, "Unknown")
      annotatedVisualization = CreateAnnotatedVisualization(
        originalImage,
        saliencyResized,
        overlay,
        className,
        predictedClassName,
        trueClassName,
        alpha=args.alpha,
        confidence=confidence,
        methodName=methodFolder,
        figureSize=tuple(map(int, args.figsize.split("x"))),
        dpiValue=args.dpi,
        fontSize=args.fontSize,
      )
      overlayPath = overlaysDir / f"{imagePath.stem}_Class{predictedClass}__Overlay.png"
      annotatedPath = overlaysDir / f"{imagePath.stem}_Class{predictedClass}__Annotated.png"
      heatmapPath = heatmapsDir / f"{imagePath.stem}_Class{predictedClass}__Heatmap.npy"
      Image.fromarray(overlay).save(overlayPath)
      Image.fromarray(annotatedVisualization).save(annotatedPath)
      np.save(heatmapPath, saliencyResized)
      elapsed = time.time() - startTime
      results.append({
        "image"               : str(imagePath),
        "true_class_idx"      : trueClass if (trueClass is not None) else -1,
        "true_class_name"     : trueClassName,
        "predicted_class_idx" : predictedClass,
        "predicted_class_name": predictedClassName,
        "mean_saliency"       : float(np.mean(saliencyResized)),
        "max_saliency"        : float(np.max(saliencyResized)),
        "time_s"              : elapsed,
      })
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
  print(f"Overlays saved to: {str(overlaysDir)}", flush=True)
  print(f"Heatmaps saved to: {str(heatmapsDir)}", flush=True)
  print(f"Results saved to: {str(csvPath)}", flush=True)


if (__name__ == "__main__"):
  Main()
