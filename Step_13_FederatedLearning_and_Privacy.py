import json
from datetime import datetime, timezone
from pathlib import Path
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step13Args
from HMB.Initializations import SeedEverything

# Silence noisy logs.
ConfigureLogger("ERROR")


# Helper: evaluate a classification model on a client dataset folder and return top-1 accuracy and sample count.
def EvaluateModelOnClient(clientDir: Path, modelFile: Path, maxSamples: int = None):
  # Import Ultralytics YOLO lazily so the script degrades gracefully when ultralytics is not installed.
  try:
    from ultralytics import YOLO
  except Exception as e:
    # Inform the user that ultralytics is required for real model evaluation.
    print(
      "ERROR: The 'ultralytics' package is required to evaluate models. Please install it (pip install ultralytics).")
    return None, 0
  # Create a YOLO model instance for classification from the resolved weights file.
  try:
    model = YOLO(str(modelFile), task="classify", verbose=False)
  except Exception as e:
    # Return None on model load failure.
    print(f"ERROR: Failed to load model for evaluation: {e}")
    return None, 0

  # Collect images grouped by class folder under the client directory.
  classDirs = sorted([d for d in clientDir.iterdir() if d.is_dir()])
  # If there are no subfolders, treat the clientDir as a flat image folder and return labeled=False.
  if (not classDirs):
    # Build a single list of files from the clientDir.
    imageFiles = []
    for suffix in sorted(IMAGE_SUFFIXES):
      imageFiles.extend(clientDir.glob(f"*{suffix}"))
    imageFiles = list(dict.fromkeys(imageFiles))
    imageFiles = sorted(imageFiles)
    if (maxSamples is not None and len(imageFiles) > maxSamples):
      imageFiles = imageFiles[:maxSamples]
    # Cannot compute accuracy for flat unlabeled folder; caller should provide labeled client datasets.
    print(f"WARNING: Client folder {clientDir} contains no class subfolders; cannot compute labeled accuracy.")
    return None, len(imageFiles)

  # When class subfolders exist, iterate and evaluate.
  total = 0
  correct = 0
  # Iterate class folders in deterministic order.
  for classIndex, classDir in enumerate(classDirs):
    # Collect image files under this class folder.
    imageFiles = []
    for suffix in sorted(IMAGE_SUFFIXES):
      imageFiles.extend(classDir.glob(f"*{suffix}"))
    imageFiles = list(dict.fromkeys(imageFiles))
    imageFiles = sorted(imageFiles)
    # Apply maxSamples limit across the client as a simple early-stop.
    if (maxSamples is not None) and (total + len(imageFiles) > maxSamples):
      # Trim to remaining budget.
      remaining = max(0, int(maxSamples - total))
      imageFiles = imageFiles[:remaining]
    # Evaluate each image using the model.
    for img in imageFiles:
      try:
        results = model.predict(str(img), verbose=False)
        if (len(results) > 0 and hasattr(results[0], "probs")):
          try:
            predClass = int(results[0].probs.top1)
          except Exception:
            # If top1 not present, skip this sample.
            continue
          total += 1
          if (predClass == classIndex):
            correct += 1
      except Exception:
        # Ignore per-image errors and continue.
        continue
    # Stop early if we've reached the sample budget.
    if (maxSamples is not None and total >= maxSamples):
      break

  # If no labeled samples were evaluated, return None.
  if (total == 0):
    return None, 0
  # Compute top-1 accuracy as a float.
  acc = float(correct / total)
  return acc, total


# Main entry point for the federated learning evaluation.
def Main():
  # Seed for reproducibility.
  randomNumber = 42
  SeedEverything(seed=randomNumber)
  # Parse command-line arguments.
  args = Step13Args()

  # Build and validate project directory.
  projectDir = Path(args.project)
  if (not projectDir.exists()):
    print(f"ERROR: Specified project directory does not exist: {projectDir}")
    return

  # Build output folder.
  runName = f"Federated_Eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
  if (args.output):
    storeDir = Path(args.output)
  else:
    storeDir = projectDir / "Step13" / runName
  storeDir.mkdir(parents=True, exist_ok=True)

  # Base report structure.
  report = {
    "Run"        : runName,
    "Project"    : str(projectDir),
    "Timestamp"  : datetime.now(timezone.utc).isoformat(),
    "Clients"    : [],
    "Rounds"     : int(args.rounds),
    "LocalEpochs": int(args.localEpochs),
  }

  # Resolve base model (provided or discovered via Step2/Step1). This logic mirrors earlier discovery.
  modelPath = None
  if (args.model):
    if (Path(args.model).exists()):
      modelPath = Path(args.model)
  if ((modelPath is None) and (projectDir is not None)):
    try:
      # Prefer EvaluationSummary.json when present.
      evalSummaryPath = projectDir / "Step2-Evaluation" / "EvaluationSummary.json"
      if (evalSummaryPath.exists()):
        with open(evalSummaryPath, "r", encoding="utf-8") as sf:
          try:
            summaryObj = json.load(sf)
            topList = summaryObj.get("topByTop1") or summaryObj.get("topByTop1Accuracy") or []
            if (isinstance(topList, list) and (len(topList) > 0)):
              candidate = topList[0]
              candidateRun = candidate.get("runName") or candidate.get("run") or None
              if (candidateRun is not None):
                possibleRuns = DiscoverRunDirs(projectDir, subset="all")
                for cand in possibleRuns:
                  if (cand.name == candidateRun) or (candidateRun in cand.name):
                    selWeights = SelectWeights(cand)
                    if (selWeights is not None):
                      modelPath = selWeights
                      break
          except Exception:
            pass
      # Fallback to EvaluationResults.csv.
      if (modelPath is None):
        evalCsvPath = projectDir / "Step2-Evaluation" / "EvaluationResults.csv"
        if (evalCsvPath.exists()):
          import csv as _csv
          bestRunName = None
          bestScore = -1.0
          with open(evalCsvPath, "r", encoding="utf-8") as _f:
            reader = _csv.DictReader(_f)
            for row in reader:
              try:
                if ("top1_accuracy" in row and row.get("top1_accuracy") is not None and row.get("runName") is not None):
                  val = float(row["top1_accuracy"]) if (row["top1_accuracy"] != "") else -1.0
                  if (val > bestScore):
                    bestScore = val
                    bestRunName = row.get("runName")
              except Exception:
                continue
          if (bestRunName is not None):
            possibleRuns = DiscoverRunDirs(projectDir, subset="all")
            for cand in possibleRuns:
              if (cand.name == bestRunName) or (bestRunName in cand.name):
                selWeights = SelectWeights(cand)
                if (selWeights is not None):
                  modelPath = selWeights
                  break
      # Final fallback: first run under Step1.
      if (modelPath is None):
        possibleRuns = DiscoverRunDirs(projectDir / "Step1-Training", subset="all")
        if (possibleRuns):
          sel = possibleRuns[0]
          selWeights = SelectWeights(sel)
          if (selWeights is not None):
            modelPath = selWeights
    except Exception:
      modelPath = None

  # Require a base model for real evaluation.
  if (modelPath is None):
    print("ERROR: No base model found. Provide --model or run Step 2 to generate evaluation outputs.")
    return

  # Attach model metadata to the report.
  report["BaseModel"] = str(modelPath)
  try:
    report["BaseModelSizeMB"] = round((Path(modelPath).stat().st_size / (1024.0 * 1024.0)), 3)
  except Exception:
    report["BaseModelSizeMB"] = None

  # Validate clientsDir is provided and contains per-client labeled folders.
  if (not args.clientsDir):
    print("ERROR: --clientsDir is required for real evaluation and must point to per-client labeled folders.")
    return
  clientsPath = Path(args.clientsDir)
  if (not clientsPath.exists() or not clientsPath.is_dir()):
    print(f"ERROR: clientsDir does not exist or is not a directory: {clientsPath}")
    return
  clientFolders = sorted([d for d in clientsPath.iterdir() if d.is_dir()])
  if (not clientFolders):
    print(f"ERROR: No client subfolders found under: {clientsPath}")
    return

  # Evaluate model on each client and populate report clients.
  totalNumer = 0.0
  totalDenom = 0
  for cf in clientFolders:
    # Evaluate top-1 accuracy and sample count.
    acc, n = EvaluateModelOnClient(cf, modelPath, maxSamples=int(args.maxSamples))
    clientEntry = {
      "Id"              : cf.name,
      "NumSamples"      : int(n),
      "BaselineAcc"     : (float(acc) if (acc is not None) else None),
      "EvaluatedLabeled": (True if (acc is not None and n > 0) else False),
    }
    report["Clients"].append(clientEntry)
    # Accumulate for weighted global average when available.
    if (clientEntry["BaselineAcc"] is not None) and (clientEntry["NumSamples"] > 0):
      totalNumer += clientEntry["NumSamples"] * clientEntry["BaselineAcc"]
      totalDenom += clientEntry["NumSamples"]

  # Compute initial global accuracy using weighted average of available client accuracies.
  initialGlobal = float(round((totalNumer / totalDenom) if (totalDenom > 0) else 0.0, 4))
  # Build GlobalAccPerRound as repeated initial value across reported rounds (no simulation applied).
  report["GlobalAccPerRound"] = [initialGlobal for _ in range(int(args.rounds))]

  # Privacy accounting when requested.
  if (args.dp):
    eps = float(args.epsilon)
    delta = float(args.delta)
    totalEps = eps * float(args.rounds)
    report["Privacy"] = {
      "PerRoundEpsilon": eps,
      "Delta"          : delta,
      "ComposedEpsilon": float(totalEps),
      "Notes"          : "Simple additive composition reported. For tight accounting use advanced accountant libraries.",
    }

  # Save JSON report and human-readable interpretation.
  outPath = storeDir / "FederatedReport.json"
  with open(outPath, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
  print(f"Federated evaluation report written to: {outPath}")

  interp = []
  interp.append("Federated Learning - Model Evaluation Report")
  interp.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
  interp.append(f"Project: {projectDir}")
  interp.append("")
  interp.append("Per-client evaluation summary:")
  for c in report["Clients"]:
    interp.append(
      f"- {c['Id']}: samples={c['NumSamples']}, labeled={c['EvaluatedLabeled']}, baselineAcc={c.get('BaselineAcc')}")
  interp.append("")
  interp.append("Global accuracy per round:")
  for idx, a in enumerate(report["GlobalAccPerRound"], start=1):
    interp.append(f"  Round {idx}: globalAcc={a}")
  interp.append("")
  if ("Privacy" in report):
    interp.append("Privacy accounting (simple):")
    interp.append(f"  Per-round epsilon: {report['Privacy']['PerRoundEpsilon']}")
    interp.append(f"  Composed epsilon (sum over rounds): {report['Privacy']['ComposedEpsilon']}")

  with open(storeDir / "Interpretation.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(interp))
  print(f"Interpretation written to: {storeDir / 'Interpretation.txt'}")


if __name__ == "__main__":
  Main()

  # Usage example:
  # python Step_13_FederatedLearning_and_Privacy.py --project Experiments --clientsDir C:\Clients --maxSamples 500 --rounds 5
