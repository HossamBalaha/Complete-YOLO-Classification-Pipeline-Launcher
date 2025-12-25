import argparse, json, time, cv2, torch, matplotlib, heapq, logging
from utils.LoggerConfigurator import ConfigureLogger
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from typing import Optional
from ultralytics import YOLO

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
  """Collect image paths grouped by class directory."""
  # Walk input directory and group image files by their parent folder name.
  imageGroups = {}
  for extension in ["*.jpg", "*.png", "*.jpeg", "*.bmp"]:
    for imagePath in Path(inputDir).rglob(extension):
      classDir = imagePath.parent.name
      imageGroups.setdefault(classDir, []).append(imagePath)
  return imageGroups


def SelectBalancedImages(imageGroups, maxImages, seed=42):
  """Select images evenly across classes up to maxImages."""
  # Select a balanced subset of images across classes.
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
    pool = [path for className in classNames for path in imageGroups[className] if (path not in selected)]
    if (len(pool) > 0):
      extra = min(remaining, len(pool))
      selected.extend(list(randomGenerator.choice(pool, size=extra, replace=False)))
  return selected[:maxImages]


def ExtractModel(yoloModel):
  """Extract torch model from YOLO wrapper."""
  # Extract the underlying torch model from the YOLO object.
  if (hasattr(yoloModel, "model")):
    modelInner = yoloModel.model
    if (hasattr(modelInner, "model")):
      return modelInner.model
    return modelInner
  return yoloModel


def GetLastConvLayer(model):
  """Find the last Conv2d layer to target for Grad-CAM."""
  # Traverse the model layers and return the last Conv2d layer found.
  lastConvolution = None
  for module in model.modules():
    if (isinstance(module, torch.nn.Conv2d)):
      lastConvolution = module
  return lastConvolution


def ComputeGradCamSaliency(model, inputTensor, targetClass, targetLayer=None, device="cpu"):
  """Compute Grad-CAM heatmap for the predicted class."""
  # Compute the Grad-CAM saliency map for the given input tensor and target class.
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


def ComputeGradCamPlusPlusSaliency(model, inputTensor, targetClass, targetLayer=None, device="cpu"):
  """Compute Grad-CAM++ heatmap for the predicted class."""
  model.eval()
  model.to(device)
  x = inputTensor.to(device).detach()
  x.requires_grad_(True)
  if (targetLayer is None):
    targetLayer = GetLastConvLayer(model)
    if (targetLayer is None):
      raise RuntimeError("No Conv2d layer found for Grad-CAM++.")
  activations = []
  gradients = []

  def forwardHook(module, inp, out):
    activations.append(out.detach())

  def backwardHook(module, gradIn, gradOut):
    gradients.append(gradOut[0].detach())

  fh = targetLayer.register_forward_hook(forwardHook)
  bh = targetLayer.register_full_backward_hook(backwardHook)
  try:
    outputs = model(x)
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
    if (x.grad is not None):
      x.grad.zero_()
    score.backward(retain_graph=True)
    if (len(activations) == 0 or len(gradients) == 0):
      raise RuntimeError("Grad-CAM++ hooks did not capture activations/gradients.")
    act = activations[-1]
    grad = gradients[-1]
    grad2 = grad * grad
    grad3 = grad2 * grad
    eps = 1e-8
    alphaNum = grad2
    alphaDen = 2.0 * grad2 + (act * grad3).sum(dim=(2, 3), keepdim=True)
    alpha = alphaNum / (alphaDen + eps)
    weights = (alpha * torch.relu(grad)).sum(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = cam - cam.min()
    if (cam.max() > 0):
      cam = cam / cam.max()
    return cam.astype(np.float32)
  finally:
    fh.remove()
    bh.remove()


def ComputeXGradCamSaliency(model, inputTensor, targetClass, targetLayer=None, device="cpu"):
  """Compute XGrad-CAM heatmap for the predicted class."""
  model.eval()
  model.to(device)
  x = inputTensor.to(device).detach()
  x.requires_grad_(True)
  if (targetLayer is None):
    targetLayer = GetLastConvLayer(model)
    if (targetLayer is None):
      raise RuntimeError("No Conv2d layer found for XGrad-CAM.")
  activations = []
  gradients = []

  def forwardHook(module, inp, out):
    activations.append(out.detach())

  def backwardHook(module, gradIn, gradOut):
    gradients.append(gradOut[0].detach())

  fh = targetLayer.register_forward_hook(forwardHook)
  bh = targetLayer.register_full_backward_hook(backwardHook)
  try:
    outputs = model(x)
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
    if (x.grad is not None):
      x.grad.zero_()
    score.backward(retain_graph=True)
    if (len(activations) == 0 or len(gradients) == 0):
      raise RuntimeError("XGrad-CAM hooks did not capture activations/gradients.")
    act = activations[-1]
    grad = gradients[-1]
    eps = 1e-8
    weights = (torch.relu(grad) * act).sum(dim=(2, 3), keepdim=True) / (grad.abs().sum(dim=(2, 3), keepdim=True) + eps)
    cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = cam - cam.min()
    if (cam.max() > 0):
      cam = cam / cam.max()
    return cam.astype(np.float32)
  finally:
    fh.remove()
    bh.remove()


def ComputeEigenCamSaliency(model, inputTensor, targetLayer=None, device="cpu"):
  """Compute Eigen-CAM heatmap using activation PCA (gradient-free)."""
  model.eval()
  model.to(device)
  with torch.no_grad():
    x = inputTensor.to(device)
    if (targetLayer is None):
      targetLayer = GetLastConvLayer(model)
      if (targetLayer is None):
        raise RuntimeError("No Conv2d layer found for Eigen-CAM.")
    activations = []

    def forwardHook(module, inp, out):
      activations.append(out.detach())

    fh = targetLayer.register_forward_hook(forwardHook)
    try:
      outputs = model(x)
      _ = outputs[0] if (isinstance(outputs, (list, tuple))) else outputs
    finally:
      fh.remove()

  if (len(activations) == 0):
    raise RuntimeError("Eigen-CAM hook did not capture activations.")
  act = activations[-1]  # Shape: (B, C, H, W)
  b, c, h, w = act.shape
  actFlat = act.reshape(b, c, h * w)
  cams = []
  for i in range(b):
    a = actFlat[i]  # (C, H*W)
    aCenter = a - a.mean(dim=1, keepdim=True)
    # compute truncated SVD; use svd_lowrank if available, fallback to svd
    try:
      u, s, v = torch.svd_lowrank(aCenter, q=min(32, min(aCenter.shape) - 1))
      principal = torch.matmul(aCenter.t(), u[:, 0]).reshape(h, w)
    except Exception:
      u, s, v = torch.svd(aCenter)
      principal = torch.matmul(aCenter.t(), u[:, 0]).reshape(h, w)
    principal = torch.relu(principal)
    principal = principal - principal.min()
    if (principal.max() > 0):
      principal = principal / principal.max()
    cams.append(principal.unsqueeze(0))
  cam = torch.stack(cams, dim=0)  # (B, 1, H, W)
  cam = torch.nn.functional.interpolate(cam, size=(inputTensor.shape[2], inputTensor.shape[3]), mode="bilinear",
                                        align_corners=False)
  cam = cam.squeeze().cpu().numpy()
  return cam.astype(np.float32)


def ComputeLayerCamSaliency(model, inputTensor, targetClass, targetLayer=None, device="cpu"):
  """Compute Layer-CAM heatmap for the predicted class."""
  model.eval()
  model.to(device)
  x = inputTensor.to(device).detach()
  x.requires_grad_(True)
  if (targetLayer is None):
    targetLayer = GetLastConvLayer(model)
    if (targetLayer is None):
      raise RuntimeError("No Conv2d layer found for Layer-CAM.")
  activations = []
  gradients = []

  def forwardHook(module, inp, out):
    activations.append(out.detach())

  def backwardHook(module, gradIn, gradOut):
    gradients.append(gradOut[0].detach())

  fh = targetLayer.register_forward_hook(forwardHook)
  bh = targetLayer.register_full_backward_hook(backwardHook)
  try:
    outputs = model(x)
    if (isinstance(outputs, (list, tuple))):
      outputs = outputs[0]
    logits = outputs[0] if (outputs.dim() == 2) else outputs
    score = logits[targetClass]
    model.zero_grad()
    if (x.grad is not None):
      x.grad.zero_()
    score.backward(retain_graph=True)
    if (len(activations) == 0 or len(gradients) == 0):
      raise RuntimeError("Layer-CAM hooks did not capture activations/gradients.")
    act = activations[-1]
    grad = gradients[-1]
    layerCam = torch.relu(grad * act).sum(dim=1, keepdim=True)
    layerCam = torch.nn.functional.interpolate(layerCam, size=(x.shape[2], x.shape[3]), mode="bilinear",
                                               align_corners=False)
    layerCam = layerCam.squeeze().cpu().numpy()
    layerCam = layerCam - layerCam.min()
    if (layerCam.max() > 0):
      layerCam = layerCam / layerCam.max()
    return layerCam.astype(np.float32)
  finally:
    fh.remove()
    bh.remove()


def ComputeScoreCamSaliency(model, inputTensor, targetClass, targetLayer=None, device="cpu", topK=32):
  """Compute Score-CAM heatmap (forward-based, no gradients) for the predicted class."""
  model.eval()
  model.to(device)
  x = inputTensor.to(device)
  if (targetLayer is None):
    targetLayer = GetLastConvLayer(model)
    if (targetLayer is None):
      raise RuntimeError("No Conv2d layer found for Score-CAM.")
  activations = []

  def forwardHook(module, inp, out):
    activations.append(out.detach())

  fh = targetLayer.register_forward_hook(forwardHook)
  try:
    with torch.no_grad():
      outputs = model(x)
      if (isinstance(outputs, (list, tuple))):
        outputs = outputs[0]
      logits = outputs[0] if (outputs.dim() == 2) else outputs
    if (len(activations) == 0):
      raise RuntimeError("Score-CAM hook did not capture activations.")
    act = activations[-1]  # (B, C, H, W)
    b, c, h, w = act.shape
    if (b != 1):
      act = act[:1]
    # Select top-K channels by activation energy to limit compute.
    energy = act.view(c, -1).norm(p=2, dim=1)
    topk = min(topK, c)
    topIdx = torch.topk(energy, k=topk).indices
    weights = []
    for idx in topIdx:
      fmap = act[0, idx]
      fmapUp = torch.nn.functional.interpolate(
        fmap.unsqueeze(0).unsqueeze(0), size=(x.shape[2], x.shape[3]),
        mode="bilinear", align_corners=False
      ).squeeze()
      fmapUp = fmapUp - fmapUp.min()
      if (fmapUp.max() > 0):
        fmapUp = fmapUp / fmapUp.max()
      masked = x * fmapUp.unsqueeze(0)
      with torch.no_grad():
        outMasked = model(masked)
        if (isinstance(outMasked, (list, tuple))):
          outMasked = outMasked[0]
        logitsMasked = outMasked[0] if (outMasked.dim() == 2) else outMasked
        weights.append(logitsMasked[targetClass].item())
    weights = torch.tensor(weights, device=device, dtype=torch.float32)
    weights = torch.relu(weights)
    if (weights.sum() > 0):
      weights = weights / weights.sum()
    cam = torch.zeros((topk, h, w), device=device)
    for i, idx in enumerate(topIdx):
      cam[i] = act[0, idx]
    cam = (weights.view(-1, 1, 1) * cam).sum(dim=0, keepdim=True).unsqueeze(0)
    cam = torch.relu(cam)
    cam = torch.nn.functional.interpolate(cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = cam - cam.min()
    if (cam.max() > 0):
      cam = cam / cam.max()
    return cam.astype(np.float32)
  finally:
    fh.remove()


def ComputeAblationCamSaliency(model, inputTensor, targetClass, targetLayer=None, device="cpu", topK=32):
  """Compute Ablation-CAM heatmap by ablating top channels in the target layer."""
  model.eval()
  model.to(device)
  x = inputTensor.to(device)
  if (targetLayer is None):
    targetLayer = GetLastConvLayer(model)
    if (targetLayer is None):
      raise RuntimeError("No Conv2d layer found for Ablation-CAM.")
  activations = []

  def forwardHook(module, inp, out):
    activations.append(out.detach())

  fh = targetLayer.register_forward_hook(forwardHook)
  try:
    with torch.no_grad():
      outputs = model(x)
      if (isinstance(outputs, (list, tuple))):
        outputs = outputs[0]
      logitsBase = outputs[0] if (outputs.dim() == 2) else outputs
    if (len(activations) == 0):
      raise RuntimeError("Ablation-CAM hook did not capture activations.")
    act = activations[-1]  # (B, C, H, W)
    b, c, h, w = act.shape
    if (b != 1):
      act = act[:1]
    # Select top-K channels by activation energy.
    energy = act.view(c, -1).norm(p=2, dim=1)
    topk = min(topK, c)
    topIdx = torch.topk(energy, k=topk).indices
    weights = []
    for idx in topIdx:
      mask = torch.ones_like(act)
      mask[:, idx:idx + 1] = 0.0
      maskedAct = act * mask
      # Forward with ablated activation by replacing layer output.
      handle = targetLayer.register_forward_hook(lambda m, i, o: maskedAct)
      try:
        with torch.no_grad():
          outMasked = model(x)
          if (isinstance(outMasked, (list, tuple))):
            outMasked = outMasked[0]
          logitsMasked = outMasked[0] if (outMasked.dim() == 2) else outMasked
          weights.append((logitsBase[targetClass] - logitsMasked[targetClass]).item())
      finally:
        handle.remove()
    weights = torch.tensor(weights, device=device, dtype=torch.float32)
    weights = torch.relu(weights)
    if (weights.sum() > 0):
      weights = weights / weights.sum()
    cam = torch.zeros((topk, h, w), device=device)
    for i, idx in enumerate(topIdx):
      cam[i] = act[0, idx]
    cam = (weights.view(-1, 1, 1) * cam).sum(dim=0, keepdim=True).unsqueeze(0)
    cam = torch.relu(cam)
    cam = torch.nn.functional.interpolate(cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = cam - cam.min()
    if (cam.max() > 0):
      cam = cam / cam.max()
    return cam.astype(np.float32)
  finally:
    fh.remove()


def ComputeSaliencyMap(model, inputTensor, targetClass, device="cpu"):
  """Compute vanilla saliency map (absolute gradients) for the predicted class."""
  model.eval()
  model.to(device)
  x = inputTensor.to(device).detach()
  x.requires_grad_(True)
  outputs = model(x)
  if (isinstance(outputs, (list, tuple))):
    outputs = outputs[0]
  logits = outputs[0] if (outputs.dim() == 2) else outputs
  score = logits[targetClass]
  model.zero_grad()
  if (x.grad is not None):
    x.grad.zero_()
  score.backward(retain_graph=False)
  grad = x.grad.detach().cpu().numpy()[0]  # (C, H, W).
  sal = np.mean(np.abs(grad), axis=0)
  sal = sal - sal.min()
  if (sal.max() > 0):
    sal = sal / sal.max()
  return sal.astype(np.float32)


def ComputeSmoothGrad(model, inputTensor, targetClass, device="cpu", samples=25, noiseLevel=0.15):
  """Compute SmoothGrad by averaging noisy gradients for the predicted class."""
  model.eval()
  model.to(device)
  xBase = inputTensor.to(device).detach()
  _, c, h, w = xBase.shape
  accumulated = np.zeros((h, w), dtype=np.float32)
  for i in range(samples):
    noise = torch.randn_like(xBase) * noiseLevel
    xNoisy = (xBase + noise).detach()
    xNoisy.requires_grad_(True)
    outputs = model(xNoisy)
    if (isinstance(outputs, (list, tuple))):
      outputs = outputs[0]
    logits = outputs[0] if (outputs.dim() == 2) else outputs
    score = logits[targetClass]
    model.zero_grad()
    if (xNoisy.grad is not None):
      xNoisy.grad.zero_()
    score.backward(retain_graph=False)
    grad = xNoisy.grad.detach().cpu().numpy()[0]
    accumulated += np.mean(np.abs(grad), axis=0)
  sal = accumulated / float(samples)
  sal = sal - sal.min()
  if (sal.max() > 0):
    sal = sal / sal.max()
  return sal.astype(np.float32)


def _RegisterGuidedReluHooks(model):
  """Register guided-backprop hooks on ReLU modules. Returns list of hook handles."""
  handles = []
  for module in model.modules():
    if (isinstance(module, torch.nn.ReLU)):
      def backward_hook(module, grad_in, grad_out):
        # grad_out is a tuple.
        if (isinstance(grad_out, tuple)):
          g = grad_out[0]
        else:
          g = grad_out
        g2 = torch.clamp(g, min=0.0)
        return (g2,)

      handles.append(module.register_full_backward_hook(backward_hook))
  return handles


def ComputeGuidedBackprop(model, inputTensor, targetClass, device="cpu"):
  """Compute Guided Backpropagation saliency for the predicted class."""
  model.eval()
  model.to(device)
  x = inputTensor.to(device).detach()
  x.requires_grad_(True)
  handles = _RegisterGuidedReluHooks(model)
  try:
    outputs = model(x)
    if (isinstance(outputs, (list, tuple))):
      outputs = outputs[0]
    logits = outputs[0] if (outputs.dim() == 2) else outputs
    score = logits[targetClass]
    model.zero_grad()
    if (x.grad is not None):
      x.grad.zero_()
    score.backward(retain_graph=False)
    grad = x.grad.detach().cpu().numpy()[0]
    sal = np.mean(np.abs(grad), axis=0)
    sal = sal - sal.min()
    if (sal.max() > 0):
      sal = sal / sal.max()
    return sal.astype(np.float32)
  finally:
    for h in handles:
      try:
        h.remove()
      except Exception:
        pass


def ComputeIntegratedGradients(model, inputTensor, targetClass, device="cpu", steps=50):
  """Compute Integrated Gradients for the predicted class from zero baseline."""
  model.eval()
  model.to(device)
  baseline = torch.zeros_like(inputTensor).to(device)
  scaled_inputs = [baseline + (float(k) / steps) * (inputTensor.to(device) - baseline) for k in range(1, steps + 1)]
  totalGrad = np.zeros((inputTensor.shape[2], inputTensor.shape[3]), dtype=np.float32)
  for xScaled in scaled_inputs:
    xScaled.requires_grad_(True)
    outputs = model(xScaled)
    if (isinstance(outputs, (list, tuple))):
      outputs = outputs[0]
    logits = outputs[0] if (outputs.dim() == 2) else outputs
    score = logits[targetClass]
    model.zero_grad()
    if (xScaled.grad is not None):
      xScaled.grad.zero_()
    score.backward(retain_graph=False)
    grad = xScaled.grad.detach().cpu().numpy()[0]
    totalGrad += np.mean(grad, axis=0)
  avgGrad = totalGrad / float(steps)
  delta = (inputTensor.detach().cpu().numpy()[0] - baseline.detach().cpu().numpy()[0])
  ig = avgGrad * np.mean(delta, axis=0)
  ig = ig - ig.min()
  if (ig.max() > 0):
    ig = ig / ig.max()
  return ig.astype(np.float32)


def ComputeOcclusion(model, inputTensor, targetClass, device="cpu", patchSize=32, stride=16):
  """Compute Occlusion sensitivity map by sliding a gray patch and measuring score drop."""
  model.eval()
  model.to(device)
  x = inputTensor.to(device).detach()
  _, c, H, W = x.shape
  baseOutputs = model(x)
  if (isinstance(baseOutputs, (list, tuple))):
    baseOutputs = baseOutputs[0]
  baseLogits = baseOutputs[0] if (baseOutputs.dim() == 2) else baseOutputs
  baseProb = float(torch.softmax(baseLogits, dim=0)[targetClass].item())
  sal = np.zeros((H, W), dtype=np.float32)
  counts = np.zeros((H, W), dtype=np.float32)
  for y in range(0, H, stride):
    for x0 in range(0, W, stride):
      y1 = min(y + patchSize, H)
      x1 = min(x0 + patchSize, W)
      xOcc = inputTensor.clone().to(device)
      xOcc[:, :, y:y1, x0:x1] = 0.5
      with torch.no_grad():
        outOcc = model(xOcc)
        if (isinstance(outOcc, (list, tuple))):
          outOcc = outOcc[0]
        logitsOcc = outOcc[0] if (outOcc.dim() == 2) else outOcc
        probOcc = float(torch.softmax(logitsOcc, dim=0)[targetClass].item())
      diff = max(0.0, baseProb - probOcc)
      sal[y:y1, x0:x1] += diff
      counts[y:y1, x0:x1] += 1.0
  counts[counts == 0] = 1.0
  sal = sal / counts
  sal = sal - sal.min()
  if (sal.max() > 0):
    sal = sal / sal.max()
  return sal.astype(np.float32)


def ComputeGradXInput(model, inputTensor, targetClass, device="cpu"):
  """Compute gradient times input attribution."""
  model.eval()
  model.to(device)
  x = inputTensor.to(device).detach()
  x.requires_grad_(True)
  outputs = model(x)
  if (isinstance(outputs, (list, tuple))):
    outputs = outputs[0]
  logits = outputs[0] if (outputs.dim() == 2) else outputs
  score = logits[targetClass]
  model.zero_grad()
  if (x.grad is not None):
    x.grad.zero_()
  score.backward(retain_graph=False)
  grad = x.grad.detach().cpu().numpy()[0]
  gx = grad * inputTensor.detach().cpu().numpy()[0]
  sal = np.sum(np.abs(gx), axis=0)
  sal = sal - sal.min()
  if (sal.max() > 0):
    sal = sal / sal.max()
  return sal.astype(np.float32)


def CreateAnnotatedVisualization(
  imageRgb, heatmap, overlayImage, className, predictedClassName, trueClassName, alpha,
  confidence, methodName="GradCam", figureSize=(12, 12), dpiValue=300, fontSize=14
):
  """Build a 2x2 annotated saliency figure with colorbars."""
  # Create a visual comparison of the original image, heatmap, and overlay with annotations.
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


def FormatClassName(classIndex, classNames, defaultLabel):
  """Return readable class name from index."""
  # Map the class index to its corresponding name, or return the default label.
  if (classIndex is None):
    return defaultLabel
  return classNames.get(classIndex, defaultLabel)


def NormalizeHeatmap(heatmap):
  """Normalize and enhance heatmap contrast to [0,1]."""
  hm = np.asarray(heatmap, dtype=np.float32)
  if hm.size == 0:
    return hm
  hm = np.maximum(hm, 0.0)
  maxVal = hm.max()
  if maxVal <= 1e-8:
    return np.zeros_like(hm)
  hm = hm / maxVal
  p99 = np.percentile(hm, 99.5)
  if p99 > 1e-6:
    hm = np.clip(hm / p99, 0, 1)
  hm = cv2.GaussianBlur(hm, (5, 5), 0)
  hm = np.power(hm, 0.7)
  return np.clip(hm, 0, 1)


def ApplyHeatmapOverlay(imageRgb, heatmap, alpha=0.45):
  """Blend heatmap onto an RGB image and return uint8 RGB result."""
  heatmapArray = np.asarray(heatmap, dtype=np.float32)
  if heatmapArray.size == 0:
    return np.asarray(imageRgb, dtype=np.uint8)
  heatmapArray = np.clip(heatmapArray, 0, 1)
  hmUint8 = (heatmapArray * 255).astype(np.uint8)
  hmColor = cv2.applyColorMap(hmUint8, cv2.COLORMAP_VIRIDIS)
  hmColor = cv2.cvtColor(hmColor, cv2.COLOR_BGR2RGB)
  base = np.asarray(imageRgb, dtype=np.uint8)
  # Ensure same shape
  if base.shape[:2] != hmColor.shape[:2]:
    hmColor = cv2.resize(hmColor, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_LINEAR)
  overlay = cv2.addWeighted(base, 1.0 - alpha, hmColor, alpha, 0)
  return overlay.astype(np.uint8)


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
  parser.add_argument(
    "--camType",
    type=str,
    default="gradcam",
    choices=[
      "gradcam", "gradcampp", "xgradcam", "eigencam", "layercam", "scorecam", "ablationcam",
      "saliency", "smoothgrad", "guidedbackprop", "integratedgradients", "occlusion", "gradxinput"
    ],
    help="CAM or attribution variant to use"
  )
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
        for stepFolder in sorted([d for d in projectPath.iterdir() if d.is_dir() and d.name.startswith("Step")]):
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

  def CamTypeToFolderName(camTypeString):
    """Return CamelCase folder name for a camType string."""
    mapping = {
      "gradcam"            : "GradCam",
      "gradcampp"          : "GradCamPP",
      "xgradcam"           : "XGradCam",
      "eigencam"           : "EigenCam",
      "layercam"           : "LayerCam",
      "scorecam"           : "ScoreCam",
      "ablationcam"        : "AblationCam",
      "saliency"           : "Saliency",
      "smoothgrad"         : "SmoothGrad",
      "guidedbackprop"     : "GuidedBackprop",
      "integratedgradients": "IntegratedGradients",
      "occlusion"          : "Occlusion",
      "gradxinput"         : "GradXInput",
    }
    return mapping.get(camTypeString.lower(), camTypeString.title())

  methodFolder = CamTypeToFolderName(args.camType)
  # Use a Step5 directory inside the explainability output base for better organization.
  outputBase = Path(args.outputDir) if (args.outputDir) else (projectPath / "Step5" / runName / methodFolder)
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
      # Dispatch to the chosen CAM / attribution function.
      if (args.camType == "gradcam"):
        saliencyMap = ComputeGradCamSaliency(
          torchModel, inputTensor, targetForCam, targetLayer=targetLayer, device=device
        )
      elif (args.camType == "gradcampp"):
        saliencyMap = ComputeGradCamPlusPlusSaliency(
          torchModel, inputTensor, targetForCam, targetLayer=targetLayer, device=device
        )
      elif (args.camType == "xgradcam"):
        saliencyMap = ComputeXGradCamSaliency(
          torchModel, inputTensor, targetForCam, targetLayer=targetLayer, device=device
        )
      elif (args.camType == "eigencam"):
        saliencyMap = ComputeEigenCamSaliency(torchModel, inputTensor, targetLayer=targetLayer, device=device)
      elif (args.camType == "layercam"):
        saliencyMap = ComputeLayerCamSaliency(
          torchModel, inputTensor, targetForCam, targetLayer=targetLayer, device=device
        )
      elif (args.camType == "scorecam"):
        saliencyMap = ComputeScoreCamSaliency(
          torchModel, inputTensor, predictedClass, targetLayer=targetLayer, device=device
        )
      elif args.camType == "ablationcam":
        saliencyMap = ComputeAblationCamSaliency(
          torchModel, inputTensor, predictedClass, targetLayer=targetLayer, device=device
        )
      elif (args.camType == "saliency"):
        saliencyMap = ComputeSaliencyMap(torchModel, inputTensor, predictedClass, device=device)
      elif (args.camType == "smoothgrad"):
        saliencyMap = ComputeSmoothGrad(torchModel, inputTensor, predictedClass, device=device)
      elif (args.camType == "guidedbackprop"):
        saliencyMap = ComputeGuidedBackprop(torchModel, inputTensor, predictedClass, device=device)
      elif (args.camType == "integratedgradients"):
        saliencyMap = ComputeIntegratedGradients(torchModel, inputTensor, predictedClass, device=device)
      elif (args.camType == "occlusion"):
        saliencyMap = ComputeOcclusion(torchModel, inputTensor, predictedClass, device=device)
      elif (args.camType == "gradxinput"):
        saliencyMap = ComputeGradXInput(torchModel, inputTensor, predictedClass, device=device)
      else:
        # Fallback to Grad-CAM.
        saliencyMap = ComputeGradCamSaliency(
          torchModel, inputTensor, targetForCam, targetLayer=targetLayer, device=device
        )
      if (args.debug):
        print(f"DEBUG: Saliency map shape: {saliencyMap.shape}", flush=True)
        print(f"DEBUG: Saliency range: [{saliencyMap.min():.4f}, {saliencyMap.max():.4f}]", flush=True)
      saliencyMap = NormalizeHeatmap(saliencyMap)
      saliencyResized = cv2.resize(
        saliencyMap, (originalImage.shape[1], originalImage.shape[0]),
        interpolation=cv2.INTER_LINEAR
      )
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
      # Use CamelCase filenames for fixed parts of output names.
      overlayPath = overlaysDir / f"{imagePath.stem}_Class{predictedClass}_Overlay.png"
      annotatedPath = overlaysDir / f"{imagePath.stem}_Class{predictedClass}_Annotated.png"
      heatmapPath = heatmapsDir / f"{imagePath.stem}_Class{predictedClass}_Heatmap.npy"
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
