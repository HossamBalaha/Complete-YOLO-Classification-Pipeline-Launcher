import argparse, json, time, cv2, torch, matplotlib
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from Step_2_Evaluate import SelectWeights, LoadArgsYaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------
# Data loading helpers.
# ----------------------------
def LoadImage(imgPath, imgSize=640):
  """Load and preprocess an image for the classifier."""
  img = Image.open(str(imgPath)).convert("RGB")
  imgArray = np.array(img)
  origImg = imgArray.copy()  # Preserve original resolution.
  imgResized = cv2.resize(imgArray, (imgSize, imgSize), interpolation=cv2.INTER_LINEAR)
  imgNorm = imgResized.astype(np.float32) / 255.0
  imgTensor = torch.from_numpy(imgNorm).permute(2, 0, 1).unsqueeze(0)
  return imgTensor, origImg


def GroupImagesByClass(inputDir):
  """Collect image paths grouped by class directory."""
  imgGroups = {}
  for ext in ["*.jpg", "*.png", "*.jpeg", "*.bmp"]:
    for imgPath in Path(inputDir).rglob(ext):
      classDir = imgPath.parent.name
      imgGroups.setdefault(classDir, []).append(imgPath)
  return imgGroups


def SelectBalancedImages(imgGroups, maxImages, seed=42):
  """Select images evenly across classes up to maxImages."""
  rng = np.random.default_rng(seed)
  classNames = sorted(imgGroups.keys())
  if (len(classNames) == 0):
    return []
  perClass = max(1, maxImages // len(classNames))
  selected = []
  # First pass: sample up to perClass from each class.
  for className in classNames:
    classImgs = imgGroups[className]
    if (len(classImgs) > perClass):
      chosen = rng.choice(classImgs, size=perClass, replace=False)
    else:
      chosen = classImgs
    selected.extend(list(chosen))
  # If still need more (due to rounding), fill from remaining.
  remaining = maxImages - len(selected)
  if (remaining > 0):
    pool = [p for c in classNames for p in imgGroups[c] if p not in selected]
    if (len(pool) > 0):
      extra = min(remaining, len(pool))
      selected.extend(list(rng.choice(pool, size=extra, replace=False)))
  return selected[:maxImages]


# ----------------------------
# Model helpers.
# ----------------------------
def ExtractModel(yoloModel):
  """Extract torch model from YOLO wrapper."""
  if (hasattr(yoloModel, "model")):
    m = yoloModel.model
    if (hasattr(m, "model")):
      return m.model
    return m
  return yoloModel


def GetLastConvLayer(model):
  """Find the last Conv2d layer to target for Grad-CAM."""
  lastConv = None
  for module in model.modules():
    if (isinstance(module, torch.nn.Conv2d)):
      lastConv = module
  return lastConv


# ----------------------------
# Saliency / Grad-CAM.
# ----------------------------
def ComputeGradCamSaliency(model, inputTensor, targetClass, targetLayer=None, device="cpu"):
  """Compute Grad-CAM heatmap for the predicted class."""
  model.eval()
  model.to(device)
  x = inputTensor.to(device).detach()
  x.requires_grad_(True)

  if (targetLayer is None):
    targetLayer = GetLastConvLayer(model)
    if (targetLayer is None):
      raise RuntimeError("No Conv2d layer found for Grad-CAM.")

  activations = []
  gradients = []

  def forwardHook(module, inp, out):
    activations.append(out.detach())

  def backwardHook(module, gradIn, gradOut):
    gradients.append(gradOut[0].detach())

  forwardHandle = targetLayer.register_forward_hook(forwardHook)
  backwardHandle = targetLayer.register_full_backward_hook(backwardHook)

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
      raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

    act = activations[-1]
    grad = gradients[-1]
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    cam = cam - cam.min()
    if (cam.max() > 0):
      cam = cam / cam.max()
    return cam.astype(np.float32)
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
  # Compute first principal component per batch via SVD on channels x spatial.
  cams = []
  for i in range(b):
    a = actFlat[i]  # (C, H*W)
    aCenter = a - a.mean(dim=1, keepdim=True)
    u, s, v = torch.svd_lowrank(aCenter, q=min(32, min(aCenter.shape) - 1))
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
      fmapUp = torch.nn.functional.interpolate(fmap.unsqueeze(0).unsqueeze(0), size=(x.shape[2], x.shape[3]),
                                               mode="bilinear", align_corners=False).squeeze()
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
      def tempHook(module, inp, out):
        return maskedAct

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


# ----------------------------
# Additional attribution techniques.
# ----------------------------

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
      # Forward hook not needed. Backward hook modifies gradients to pass only positive gradients.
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
  # Multiply average gradient by mean input change across channels to obtain per-pixel attribution.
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
      # Replace patch with mean color (gray) across channels.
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


# ----------------------------
# Heatmap utilities.
# ----------------------------
def NormalizeHeatmap(heatmap):
  """Normalize and enhance heatmap contrast."""
  hm = np.asarray(heatmap, dtype=np.float32)
  if (hm.size == 0):
    return hm
  hm = np.maximum(hm, 0.0)
  maxVal = hm.max()
  if (maxVal <= 1e-8):
    return np.zeros_like(hm)
  hm = hm / maxVal
  p99 = np.percentile(hm, 99.5)
  if (p99 > 1e-6):
    hm = np.clip(hm / p99, 0, 1)
  hm = cv2.GaussianBlur(hm, (5, 5), 0)  # Light smoothing.
  hm = np.power(hm, 0.7)  # Mild gamma for visibility.
  return np.clip(hm, 0, 1)


def ApplyHeatmapOverlay(imgRgb, heatmap, alpha=0.45):
  """Blend heatmap onto RGB image."""
  hmUint8 = (np.clip(heatmap, 0, 1) * 255).astype(np.uint8)
  hmColor = cv2.applyColorMap(hmUint8, cv2.COLORMAP_VIRIDIS)
  hmColor = cv2.cvtColor(hmColor, cv2.COLOR_BGR2RGB)
  base = np.asarray(imgRgb, dtype=np.uint8)
  overlay = cv2.addWeighted(base, 1.0 - alpha, hmColor, alpha, 0)
  return overlay.astype(np.uint8)


# ----------------------------
# Visualization.
# ----------------------------
def CreateAnnotatedVisualization(
  imgRgb, heatmap, overlayImg, className, predClassName, trueClassName, alpha,
  confidence, methodName="GradCam", figSize=(12, 12), dpi=300, fontSize=14
):
  """Build a 2x2 annotated saliency figure with colorbars. methodName is used in titles.
  figSize is (width, height) in inches. dpi controls the output resolution.
  fontSize sets the base font size for titles and labels."""
  # Scale fonts relative to requested fontSize.
  fsTitle = int(fontSize * 1.6)
  fsPanel = int(fontSize * 1.2)
  fsText = int(fontSize)
  fsFooter = max(10, int(fontSize * 0.9))
  fig = plt.figure(figsize=(figSize[0], figSize[1]), dpi=dpi)
  # Reduce vertical gap between the two rows to remove excessive white space.
  # Use a small hspace so top and bottom rows sit closer together while keeping colorbars readable.
  grid = fig.add_gridspec(2, 2, hspace=0, wspace=0.05)

  axOrig = fig.add_subplot(grid[0, 0])
  axOrig.imshow(imgRgb)
  axOrig.set_title("Original Image", fontsize=fsPanel, fontweight="bold", pad=8)
  axOrig.axis("off")
  infoText = f"Predicted: {predClassName}\nConfidence: {confidence * 100:.1f}%"
  if (trueClassName != "Unknown"):
    infoText += f"\nGround Truth: {trueClassName}"
  axOrig.text(
    0.03, 0.95, infoText, transform=axOrig.transAxes, fontsize=fsText, va="top",
    bbox=dict(boxstyle="round,pad=0.6", facecolor="white", alpha=0.9, edgecolor="black", linewidth=1.2)
  )

  axHeatJet = fig.add_subplot(grid[0, 1])
  imJet = axHeatJet.imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0, interpolation="bilinear")
  axHeatJet.set_title(f"{methodName} (JET)", fontsize=fsPanel, fontweight="bold", pad=6)
  axHeatJet.axis("off")
  cbarJet = plt.colorbar(imJet, ax=axHeatJet, fraction=0.045, pad=0.03, shrink=0.85)
  cbarJet.set_label("Importance", rotation=270, labelpad=14, fontsize=fsText, fontweight="bold")
  cbarJet.ax.tick_params(labelsize=max(10, int(fsText * 0.9)))
  cbarJet.ax.text(
    1.12, 1.02, "High", transform=cbarJet.ax.transAxes, fontsize=max(9, int(fsText * 0.9)), color="red",
    fontweight="bold"
  )
  cbarJet.ax.text(
    1.12, -0.08, "Low", transform=cbarJet.ax.transAxes, fontsize=max(9, int(fsText * 0.9)), color="blue",
    fontweight="bold"
  )

  axOverlay = fig.add_subplot(grid[1, 0])
  axOverlay.imshow(overlayImg)
  axOverlay.set_title(rf"Overlay ($\alpha={alpha:.2f}$)", fontsize=fsPanel, fontweight="bold", pad=6)
  axOverlay.axis("off")
  axOverlay.text(
    0.03, 0.95, f"Explaining predicted: {className}", transform=axOverlay.transAxes, fontsize=fsText, va="top",
    bbox=dict(boxstyle="round,pad=0.6", facecolor="yellow", alpha=0.85, edgecolor="orange", linewidth=1.2)
  )

  axHeatVir = fig.add_subplot(grid[1, 1])
  imVir = axHeatVir.imshow(heatmap, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="bilinear")
  axHeatVir.set_title(f"{methodName} (VIRIDIS)", fontsize=fsPanel, fontweight="bold", pad=6)
  axHeatVir.axis("off")
  cbarVir = plt.colorbar(imVir, ax=axHeatVir, fraction=0.045, pad=0.03, shrink=0.85)
  cbarVir.set_label("Importance", rotation=270, labelpad=14, fontsize=fsText, fontweight="bold")
  cbarVir.ax.tick_params(labelsize=max(10, int(fsText * 0.9)))
  cbarVir.ax.text(
    1.12, 1.02, "High", transform=cbarVir.ax.transAxes, fontsize=max(9, int(fsText * 0.9)),
    color="yellow", fontweight="bold"
  )
  cbarVir.ax.text(
    1.12, -0.08, "Low", transform=cbarVir.ax.transAxes, fontsize=max(9, int(fsText * 0.9)),
    color="purple", fontweight="bold"
  )

  # Move suptitle slightly down so it doesn't push subplots further apart.
  fig.suptitle(f"{methodName} Visualization: {className}", fontsize=fsTitle, fontweight="bold", y=0.97)
  footer = (
    "Maps highlight regions driving the predicted class.\n"
    "Higher colors = stronger evidence. Only predicted class is visualized for clarity."
  )
  # Footer placed slightly above the bottom margin.
  fig.text(
    0.5, 0.02,
    footer, ha="center", fontsize=fsFooter, style="italic",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.6, edgecolor="blue", linewidth=1.0)
  )

  # Adjust subplot layout explicitly to avoid tight_layout issues with colorbars and to tighten vertical spacing.
  try:
    fig.subplots_adjust(left=0.03, right=0.94, top=0.94, bottom=0.02, hspace=0.06, wspace=0.12)
  except Exception:
    pass
  fig.canvas.draw()
  buf = fig.canvas.buffer_rgba()
  annotated = np.asarray(buf)[..., :3]
  plt.close(fig)
  return annotated


# ----------------------------
# Class name helpers.
# ----------------------------
def LoadClassNames(runDir, yoloModel):
  """Load class id->name mapping from args.yaml or model metadata."""
  classNames = {}
  if (runDir):
    argsYaml = LoadArgsYaml(runDir)
    if (isinstance(argsYaml, dict)):
      names = argsYaml.get("names") or argsYaml.get("dataset_names")
      if (isinstance(names, dict)):
        classNames = {int(k): v for k, v in names.items()}
  if (not classNames and hasattr(yoloModel, "names")):
    classNames = {int(k): v for k, v in yoloModel.names.items()}
  if (not classNames and hasattr(yoloModel.model, "names")):
    names = yoloModel.model.names
    if (isinstance(names, dict)):
      classNames = {int(k): v for k, v in names.items()}
    elif (isinstance(names, list)):
      classNames = {i: v for i, v in enumerate(names)}
  return classNames


def FormatClassName(classIdx, classNames, defaultLabel):
  """Return readable class name from index."""
  if (classIdx is None):
    return defaultLabel
  return classNames.get(classIdx, defaultLabel)


# ----------------------------
# Main pipeline.
# ----------------------------
def main():
  """Entry point for Grad-CAM explainability."""
  parser = argparse.ArgumentParser(description="Step 5: Explainability via Grad-CAM and variants")
  parser.add_argument("--project", type=str, default="Experiments", help="Project folder containing runs")
  parser.add_argument("--run", type=str, default=None, help="Specific run folder name under project")
  parser.add_argument("--weights", type=str, default=None, help="Specific weights file (.pt) to load")
  parser.add_argument("--inputDir", type=str, default=None, help="Directory of images to process")
  parser.add_argument(
    "--split", type=str, default="test", choices=["train", "val", "test"],
    help="Dataset split"
  )
  parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run on")
  parser.add_argument("--maxImages", type=int, default=200, help="Maximum number of images to process")
  parser.add_argument("--imgSize", type=int, default=640, help="Input image size")
  parser.add_argument("--outputDir", type=str, default=None, help="Output directory")
  parser.add_argument("--alpha", type=float, default=0.45, help="Overlay transparency")
  parser.add_argument("--debug", action="store_true", help="Enable debug output")
  parser.add_argument("--balanced", action="store_true", help="Enable class-balanced sampling")
  parser.add_argument(
    "--camType", type=str, default="gradcam",
    choices=[
      "gradcam", "gradcampp", "xgradcam", "eigencam", "layercam", "scorecam", "ablationcam", "saliency",
      "smoothgrad", "guidedbackprop", "integratedgradients", "occlusion", "gradxinput"
    ],
    help="CAM or attribution variant to use"
  )
  parser.add_argument("--figsize", type=str, default="14x12", help="Figure size as WIDTHxHEIGHT in inches.")
  parser.add_argument("--dpi", type=int, default=300, help="DPI (resolution) for saved annotated figure.")
  parser.add_argument("--fontSize", type=int, default=14, help="Base font size for figure text.")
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
    weightsPath = SelectWeights(runDir)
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
      argsYaml = LoadArgsYaml(runDir)
      dataPath = argsYaml.get("data") if (isinstance(argsYaml, dict)) else None
      if (dataPath):
        inputDir = Path(dataPath) / args.split
      else:
        print("ERROR: Could not find dataset path", flush=True)
        return
    else:
      print("ERROR: Provide --inputDir or --run", flush=True)
      return

  if (not inputDir.exists()):
    print(f"ERROR: Input directory not found: {inputDir}", flush=True)
    return

  runName = runDir.name if (runDir) else weightsPath.stem

  # Map command-line camType to a CamelCase folder name to be used for outputs.
  def CamTypeToFolderName(camTypeStr):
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
      "gradxinput"         : "GradXInput"
    }
    return mapping.get(camTypeStr.lower(), camTypeStr.title())

  methodFolder = CamTypeToFolderName(args.camType)
  outputBase = Path(args.outputDir) if (args.outputDir) else (projectPath / "Explainability" / runName / methodFolder)
  overlaysDir = outputBase / "Overlays"
  heatmapsDir = outputBase / "Heatmaps"
  overlaysDir.mkdir(parents=True, exist_ok=True)
  heatmapsDir.mkdir(parents=True, exist_ok=True)

  if (args.debug):
    print(f"DEBUG: Using CAM method: {args.camType} -> folder: {methodFolder}", flush=True)
    print(f"DEBUG: Output base directory: {outputBase}", flush=True)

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

  imgGroups = GroupImagesByClass(inputDir)
  if (args.debug):
    print(f"DEBUG: Images per class: { {k: len(v) for k, v in imgGroups.items()} }", flush=True)

  if (args.balanced):
    imgFiles = SelectBalancedImages(imgGroups, args.maxImages)
  else:
    imgFiles = []
    for classList in imgGroups.values():
      imgFiles.extend(classList)
    imgFiles = sorted(imgFiles)[:args.maxImages]

  print(f"Found {len(imgFiles)} images in {inputDir}", flush=True)

  targetLayer = GetLastConvLayer(torchModel)
  if (targetLayer is None):
    print("ERROR: Could not locate a Conv2d layer for Grad-CAM", flush=True)
    return

  results = []
  for idx, imgPath in enumerate(imgFiles, 1):
    try:
      tStart = time.time()
      parentClass = imgPath.parent.name
      if (args.debug):
        print(f"\nDEBUG: Processing image {idx}/{len(imgFiles)}: {imgPath.name} (Class: {parentClass})", flush=True)

      inputTensor, origImg = LoadImage(imgPath, imgSize=args.imgSize)
      if (args.debug):
        print(f"DEBUG: Input tensor shape: {inputTensor.shape}", flush=True)
        print(f"DEBUG: Original image shape: {origImg.shape}", flush=True)

      with torch.no_grad():
        out = torchModel(inputTensor.to(device))
        if (isinstance(out, (list, tuple))):
          out = out[0]
        if (out.dim() == 2):
          logits = out[0]
        elif (out.dim() == 1):
          logits = out
        else:
          raise ValueError(f"Unexpected output shape: {out.shape}")
        predClass = int(torch.argmax(logits).item())
        probs = torch.softmax(logits, dim=0)
        confidence = float(probs[predClass].item())
      if (args.debug):
        print(f"DEBUG: Predicted class: {predClass} (confidence: {confidence:.4f})", flush=True)

      trueClass = None
      classNameToIdx = {v: k for k, v in classNames.items()}
      if (parentClass in classNameToIdx):
        trueClass = classNameToIdx[parentClass]

      # ----------------------------
      # Compute saliency / attribution map.
      # ----------------------------
      if (args.camType == "gradcampp"):
        saliencyMap = ComputeGradCamPlusPlusSaliency(
          torchModel, inputTensor, predClass, targetLayer=targetLayer, device=device)
      elif (args.camType == "xgradcam"):
        saliencyMap = ComputeXGradCamSaliency(
          torchModel, inputTensor, predClass, targetLayer=targetLayer, device=device
        )
      elif (args.camType == "eigencam"):
        saliencyMap = ComputeEigenCamSaliency(torchModel, inputTensor, targetLayer=targetLayer, device=device)
      elif (args.camType == "layercam"):
        saliencyMap = ComputeLayerCamSaliency(
          torchModel, inputTensor, predClass, targetLayer=targetLayer, device=device
        )
      elif (args.camType == "scorecam"):
        saliencyMap = ComputeScoreCamSaliency(
          torchModel, inputTensor, predClass, targetLayer=targetLayer, device=device
        )
      elif (args.camType == "ablationcam"):
        saliencyMap = ComputeAblationCamSaliency(
          torchModel, inputTensor, predClass, targetLayer=targetLayer, device=device
        )
      elif (args.camType == "saliency"):
        saliencyMap = ComputeSaliencyMap(torchModel, inputTensor, predClass, device=device)
      elif (args.camType == "smoothgrad"):
        saliencyMap = ComputeSmoothGrad(torchModel, inputTensor, predClass, device=device)
      elif (args.camType == "guidedbackprop"):
        saliencyMap = ComputeGuidedBackprop(torchModel, inputTensor, predClass, device=device)
      elif (args.camType == "integratedgradients"):
        saliencyMap = ComputeIntegratedGradients(torchModel, inputTensor, predClass, device=device)
      elif (args.camType == "occlusion"):
        saliencyMap = ComputeOcclusion(torchModel, inputTensor, predClass, device=device)
      elif (args.camType == "gradxinput"):
        saliencyMap = ComputeGradXInput(torchModel, inputTensor, predClass, device=device)
      else:
        saliencyMap = ComputeGradCamSaliency(torchModel, inputTensor, predClass, targetLayer=targetLayer, device=device)
      if (args.debug):
        print(f"DEBUG: Saliency map shape: {saliencyMap.shape}", flush=True)
        print(f"DEBUG: Saliency range: [{saliencyMap.min():.4f}, {saliencyMap.max():.4f}]", flush=True)

      saliencyMap = NormalizeHeatmap(saliencyMap)
      saliencyResized = cv2.resize(saliencyMap, (origImg.shape[1], origImg.shape[0]), interpolation=cv2.INTER_LINEAR)
      overlay = ApplyHeatmapOverlay(origImg, saliencyResized, alpha=args.alpha)

      className = FormatClassName(predClass, classNames, str(predClass))
      predClassName = className
      trueClassName = FormatClassName(trueClass, classNames, "Unknown")

      annotatedVis = CreateAnnotatedVisualization(
        origImg,
        saliencyResized,
        overlay,
        className,
        predClassName,
        trueClassName,
        alpha=args.alpha,
        confidence=confidence,
        methodName=methodFolder,
        figSize=tuple(map(int, args.figsize.split("x"))),
        dpi=args.dpi,
        fontSize=args.fontSize
      )

      overlayPath = overlaysDir / f"{imgPath.stem}_Class{predClass}__Overlay.png"
      annotatedPath = overlaysDir / f"{imgPath.stem}_Class{predClass}__Annotated.png"
      heatmapPath = heatmapsDir / f"{imgPath.stem}_Class{predClass}__Heatmap.npy"
      Image.fromarray(overlay).save(overlayPath)
      Image.fromarray(annotatedVis).save(annotatedPath)
      np.save(heatmapPath, saliencyResized)

      elapsed = time.time() - tStart
      results.append({
        "image"               : str(imgPath),
        "true_class_idx"      : trueClass if (trueClass is not None) else -1,
        "true_class_name"     : trueClassName,
        "predicted_class_idx" : predClass,
        "predicted_class_name": predClassName,
        "mean_saliency"       : float(np.mean(saliencyResized)),
        "max_saliency"        : float(np.max(saliencyResized)),
        "time_s"              : elapsed
      })

      if (idx % 10 == 0):
        print(f"Processed {idx}/{len(imgFiles)} images...", flush=True)

    except Exception as exc:
      print(f"WARNING: Failed to process {imgPath}: {exc}", flush=True)
      if (args.debug):
        import traceback
        traceback.print_exc()

  df = pd.DataFrame(results)
  csvPath = outputBase / "ExplainabilityResults.csv"
  df.to_csv(csvPath, index=False)
  paramsPath = outputBase / "Params.json"
  with open(paramsPath, "w") as f:
    json.dump(vars(args), f, indent=2)

  print("\n✅ Processing complete!", flush=True)
  print(f"Processed {len(results)}/{len(imgFiles)} images successfully", flush=True)
  print(f"Overlays saved to: {str(overlaysDir)}", flush=True)
  print(f"Heatmaps saved to: {str(heatmapsDir)}", flush=True)
  print(f"Results saved to: {str(csvPath)}", flush=True)


if (__name__ == "__main__"):
  main()
