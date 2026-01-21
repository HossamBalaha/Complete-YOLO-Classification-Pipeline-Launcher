import json
import numpy as np
import pandas as pd
from pathlib import Path
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step12Args
import matplotlib.pyplot as plt
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Silence verbose logger output.
ConfigureLogger("ERROR")


def main():
  # Seed for deterministic behaviour.
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step12Args()

  stepDir = Path(args.project) / "Step12"
  stepDir.mkdir(parents=True, exist_ok=True)

  # Load predictions CSV using pipeline utility.
  if (args.predictions is None):
    print("ERROR: --predictions path is required for calibration.")
    return

  if (not Path(args.predictions).is_file()):
    print(f"ERROR: Predictions CSV file not found: {args.predictions}")
    return

  df = LoadPredictionsCSV(args.predictions, maxSamples=args.maxSamples)
  if (df is None):
    print(f"ERROR: Failed to load predictions CSV: {args.predictions}")
    return

  # Extract probability vectors and true labels.
  probList = []
  for _, row in df.iterrows():
    p = None
    if ("probs_parsed" in row and row["probs_parsed"] is not None):
      p = row["probs_parsed"]
    elif ("probs" in row and isinstance(row["probs"], str)):
      try:
        p = np.array(json.loads(row["probs"]))
      except Exception:
        p = None
    elif ("probabilities" in row and isinstance(row["probabilities"], str)):
      try:
        p = np.array(json.loads(row["probabilities"]))
      except Exception:
        p = None
    probList.append(None if (p is None) else np.array(p, dtype=float))

  # Collect indices with valid probability vectors.
  validIdx = [i for i, p in enumerate(probList) if (p is not None)]

  # If no valid probability vectors, attempt to synthesize one-hot using predicted index and confidence.
  if (len(validIdx) == 0):
    print("No explicit probability vectors found, attempting to synthesize from predicted indices.")

    # Determine target number of classes from any available signal: existing prob lengths, true labels, or predicted indices.
    maxProbLen = 0
    try:
      existingLens = [len(p) for p in probList if (p is not None)]
      if (len(existingLens) > 0):
        maxProbLen = int(max(existingLens))
    except Exception:
      maxProbLen = 0

    maxTrue = -1
    try:
      if ("true" in df.columns):
        vals = pd.to_numeric(df["true"], errors="coerce")
        if (vals.notna().any()):
          maxTrue = int(np.nanmax(vals))
      if ("trueClassIndex" in df.columns):
        vals2 = pd.to_numeric(df["trueClassIndex"], errors="coerce")
        if (vals2.notna().any()):
          maxTrue = max(maxTrue, int(np.nanmax(vals2)))
    except Exception:
      maxTrue = maxTrue

    maxPred = -1
    try:
      if ("pred" in df.columns):
        predsSeries = df["pred"].apply(lambda x: float(x) if (pd.notna(x)) else np.nan)
        if (predsSeries.notna().any()):
          maxPred = int(np.nanmax(predsSeries))
      if ("predictedClassIndex" in df.columns):
        preds2 = df["predictedClassIndex"].apply(lambda x: float(x) if (pd.notna(x)) else np.nan)
        if (preds2.notna().any()):
          maxPred = max(maxPred, int(np.nanmax(preds2)))
    except Exception:
      maxPred = maxPred

    # Compute number of classes as maximum signal + 1, at least 1.
    inferredNumClasses = max(1, max(maxProbLen, (maxTrue + 1) if (maxTrue >= 0) else 0,
                                    (maxPred + 1) if (maxPred >= 0) else 0))

    # Use a fixed number of classes for all synthesized vectors to avoid shape mismatch.
    numClasses = inferredNumClasses

    synthList = []
    for _, row in df.iterrows():
      predVal = None
      if ("pred" in row and row["pred"] is not None):
        predVal = row["pred"]
      elif ("predictedClassIndex" in row and row["predictedClassIndex"] is not None):
        predVal = row["predictedClassIndex"]
      conf = None
      if ("predictedConfidence" in row and row["predictedConfidence"] is not None):
        try:
          conf = float(row["predictedConfidence"])
        except Exception:
          conf = None
      try:
        if (predVal is None):
          synthList.append(None)
        else:
          idx = int(float(predVal))
          # If a predicted index exceeds the inferred class count, grow numClasses and adjust previously created vectors.
          if (idx >= numClasses):
            # Grow existing synthList elements to accommodate the larger index.
            oldNum = numClasses
            numClasses = idx + 1
            for i, v in enumerate(synthList):
              if (v is None):
                continue
              newv = np.ones(numClasses, dtype=float) * 1e-6
              newv[:oldNum] = v * (1.0 - (numClasses - oldNum) * 1e-6) if (oldNum > 0) else newv
              synthList[i] = SafeNormalize(newv)
          eps = 1e-6
          vec = np.ones(numClasses, dtype=float) * eps
          if (conf is None):
            vec[idx] = 1.0 - (numClasses - 1) * eps
          else:
            vec[idx] = float(conf)
          vec = SafeNormalize(vec)
          synthList.append(vec)
      except Exception:
        synthList.append(None)
    probList = synthList
    validIdx = [i for i, p in enumerate(probList) if (p is not None)]

  if (len(validIdx) == 0):
    print("ERROR: No valid probability vectors available in predictions or could be synthesized.")
    return

  # Ensure all probability vectors have the same length by padding shorter ones with a small epsilon and renormalizing.
  try:
    maxLen = max([len(probList[i]) for i in validIdx])
    epsPad = 1e-8
    for i in validIdx:
      p = probList[i]
      if (p is None):
        continue
      if (len(p) < maxLen):
        newp = np.ones(maxLen, dtype=float) * epsPad
        newp[: len(p)] = p
        probList[i] = SafeNormalize(newp)
      else:
        # ensure numeric dtype and normalization.
        probList[i] = SafeNormalize(np.array(p, dtype=float))
  except Exception:
    # Fallback: try to coerce to numpy arrays and let stack raise if still incompatible.
    pass

  probsArray = np.stack([probList[i] for i in validIdx])

  # Sanitize probability matrix: replace NaN/inf, clip negatives, and renormalize rows.
  try:
    epsSan = 1e-12
    nanOrInfMask = ~np.isfinite(probsArray)
    numBad = int(np.sum(nanOrInfMask))
    if (numBad > 0):
      print(f"Warning: Detected {numBad} NaN/inf entries in probability matrix; replacing with eps and renormalizing.")
    probsArray = np.nan_to_num(probsArray, nan=epsSan, posinf=epsSan, neginf=epsSan)
    # Clip small/negative values and ensure non-negative.
    probsArray[probsArray < 0.0] = epsSan
    # Renormalize rows to sum to 1.
    rowSums = probsArray.sum(axis=1, keepdims=True)
    rowSums[rowSums == 0.0] = 1.0
    probsArray = probsArray / rowSums
  except Exception:
    # If sanitization fails for any reason, proceed and let downstream checks handle it.
    pass

  # Resolve true labels column.
  if ("true" in df.columns):
    labels = np.array([int(df.loc[i, "true"]) for i in validIdx], dtype=int)
  elif ("trueClassIndex" in df.columns):
    labels = np.array([int(df.loc[i, "trueClassIndex"]) for i in validIdx], dtype=int)
  else:
    print("ERROR: Could not find true labels in CSV. Please include a 'true' column or 'trueClassIndex'.")
    return

  nSamples, nClasses = probsArray.shape
  print(f"Loaded {nSamples} samples with {nClasses} classes for calibration.")

  # Split into train/val for calibrator fitting when requested.
  valFraction = float(args.valFraction) if (hasattr(args, "valFraction")) else None
  if (valFraction is None or valFraction <= 0 or valFraction >= 1.0):
    trainIdx = np.arange(nSamples)
    valIdx = np.array([], dtype=int)
  else:
    trainIdx, valIdx = train_test_split(
      np.arange(nSamples),
      test_size=valFraction,
      stratify=labels,
      random_state=randomNumber
    )
  print(f"Using {len(trainIdx)} samples for training calibrator and {len(valIdx)} for validation.")

  report: dict = {"input": str(args.predictions), "method": args.method, "samples": int(nSamples)}

  methodsToRun = [args.method] if (args.method != "all") else ["temperature", "platt", "isotonic"]

  results: dict = {}

  # Heuristics for accepting a calibration method based on relative improvement thresholds.
  acceptCriteria = {
    "minRelativeLogLossImprovement": 0.01,  # 1% relative improvement.
    "minAbsoluteEceImprovement"    : 0.002,  # 0.2 percentage points absolute improvement in ECE.
  }

  for method in methodsToRun:
    print(f"Running calibration method: {method}")
    try:
      if (method == "temperature"):
        # Fit temperature scaling on training subset when available.
        fitProbs = probsArray[trainIdx] if (len(valIdx) > 0) else probsArray
        fitLabels = labels[trainIdx] if (len(valIdx) > 0) else labels
        temperature = Step12FitTemperatureScaling([p for p in fitProbs], fitLabels.tolist())
        calibratedList = Step12ApplyTemperatureScaling([p for p in probsArray], temperature)
        calibratedArray = np.stack([np.array(p, dtype=float) for p in calibratedList])
        results[method] = {"temperature": float(temperature)}
      elif (method == "platt"):
        # Multiclass Platt using multinomial logistic regression on probability vectors.
        clf = LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=2000)
        xTrain = probsArray[trainIdx]
        yTrain = labels[trainIdx]
        clf.fit(xTrain, yTrain)
        calibratedArray = clf.predict_proba(probsArray)
        results[method] = {"PlattCoeffShape": clf.coef_.shape}
      elif (method == "isotonic"):
        isoList = Step12FitIsotonicCalibration(probsArray[trainIdx] if (len(valIdx) > 0) else probsArray,
                                               labels[trainIdx] if (len(valIdx) > 0) else labels)
        calibratedArray = Step12ApplyIsotonicCalibration(probsArray, isoList)
        nonTrivial = sum(1 for iso in isoList if (iso is not None))
        results[method] = {"NontrivialIsotonic": int(nonTrivial)}
      else:
        print(f"Unknown method: {method}")
        continue

      # Evaluate metrics before and after.
      try:
        beforeMetrics = {
          "log_loss": float(log_loss(labels, probsArray)),
          "ece"     : float(ComputeECE(probsArray, labels, binCount=15)),
        }
      except Exception:
        beforeMetrics = {"log_loss": None, "ece": None}
      try:
        afterMetrics = {
          "log_loss": float(log_loss(labels, calibratedArray)),
          "ece"     : float(ComputeECE(calibratedArray, labels, binCount=15)),
        }
      except Exception:
        afterMetrics = {"log_loss": None, "ece": None}

      results[method]["metrics_before"] = beforeMetrics
      results[method]["metrics_after"] = afterMetrics

      # Decide accept/reject using heuristics.
      judgement = "ManualReview"
      try:
        bl = beforeMetrics.get("log_loss")
        al = afterMetrics.get("log_loss")
        be = beforeMetrics.get("ece")
        ae = afterMetrics.get("ece")
        if ((bl is not None) and (al is not None) and (bl > 0)):
          rel = (bl - al) / bl
        else:
          rel = None
        absEceDelta = (be - ae) if ((be is not None) and (ae is not None)) else None
        # Accept when relative log loss improvement >= threshold OR abs ECE improvement >= threshold.
        if ((rel is not None and rel >= acceptCriteria["minRelativeLogLossImprovement"]) or
          (absEceDelta is not None and absEceDelta >= acceptCriteria["minAbsoluteEceImprovement"])):
          judgement = "Accept"
        else:
          judgement = "Reject" if ((rel is not None) or (absEceDelta is not None)) else "ManualReview"
      except Exception:
        judgement = "ManualReview"

      results[method]["judgement"] = judgement

      # Save calibrated CSV for this method using CamelCase filename.
      outCsv = stepDir / f"{Path(args.predictions).stem}_{method.capitalize()}_Calibrated.csv"
      dfOut = df.copy()
      # Fill new column aligned to original rows.
      calibratedFull = [None] * len(df)
      for pos, idxOrig in enumerate(validIdx):
        calibratedFull[idxOrig] = calibratedArray[pos]

      # Build probsJson safely to avoid static-analysis warnings.
      probsJson = []
      for c in calibratedFull:
        if (c is None):
          probsJson.append(None)
        else:
          try:
            probsJson.append(json.dumps(c.tolist()))
          except Exception:
            # Fallback: convert to Python list then dump.
            probsJson.append(json.dumps(list(map(float, c))))

      dfOut["probs_calibrated"] = probsJson
      dfOut.to_csv(outCsv, index=False)
      results[method]["calibrated_csv"] = str(outCsv)

      # Save a reliability plot comparing before/after aggregated calibration.
      try:
        relBefore = Step12ComputeReliability(probsArray, labels, bins=15)
        relAfter = Step12ComputeReliability(calibratedArray, labels, bins=15)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(relBefore["binConf"], relBefore["binAcc"], marker="o", label="Before")
        ax.plot(relAfter["binConf"], relAfter["binAcc"], marker="o", label="After")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_xlabel("Average confidence per bin")
        ax.set_ylabel("Accuracy per bin")
        ax.set_title(f"Reliability Diagram ({method})")
        ax.legend()
        plt.tight_layout()
        plotPath = stepDir / f"{Path(args.predictions).stem}_{method.capitalize()}_CalibrationPlot.png"
        fig.savefig(plotPath, dpi=args.dpi)
        plt.close(fig)
        results[method]["plot"] = str(plotPath)
      except Exception:
        pass

    except Exception as e:
      print(f"Warning: Calibration method {method} failed: {e}")
      results[method] = {"error": str(e)}

  # Persist report JSON with CamelCase name.
  reportPath = stepDir / f"{Path(args.predictions).stem}_CalibrationReport.json"
  with open(reportPath, "w", encoding="utf-8") as f:
    json.dump({"summary": report, "results": results}, f, indent=2)

  # Short human-readable interpretation.
  interp = stepDir / f"{Path(args.predictions).stem}_CalibrationInterpretation.txt"
  lines = []
  lines.append(f"Calibration run for: {args.predictions}.")
  lines.append("")
  # Detailed method and metric explanations.
  lines.append("Overview:")
  lines.append(
    "  This step evaluates and applies probability calibration to model outputs. "
    "Calibration methods adjust predicted probability distributions so that "
    "reported confidences better reflect true empirical accuracy."
  )
  lines.append("")
  lines.append("Methods covered:")
  lines.append(
    "  - temperature: Scalar temperature scaling applied to logits (simple, low-risk). "
    "Good when model is systematically over- or under-confident."
  )
  lines.append(
    "  - platt: Multiclass Platt scaling implemented via multinomial LogisticRegression "
    "trained on predicted probability vectors. Can correct complex systematic "
    "miscalibrations but needs sufficient data and no NaNs."
  )
  lines.append(
    "  - isotonic: Per-class isotonic regression (non-parametric). "
    "Flexible but can overfit when data per-class is small."
  )
  lines.append("")
  lines.append("Metrics reported:")
  lines.append(
    "  - log_loss: Negative log-likelihood; lower is better and more sensitive to "
    "confidence calibration across classes."
  )
  lines.append(
    "  - ECE: Expected Calibration Error; measures the average absolute gap between "
    "confidence and accuracy across confidence bins. Lower is better."
  )
  lines.append("")
  for method, info in results.items():
    lines.append(f"Method: {method}.")
    if ("metrics_before" in info and info["metrics_before"] is not None):
      mb = info["metrics_before"]
      ma = info.get("metrics_after")
      lines.append(f"  - Before log_loss: {mb.get('log_loss')}")
      lines.append(f"  - Before ECE: {mb.get('ece')}")
      if (ma is not None):
        lines.append(f"  - After log_loss: {ma.get('log_loss')}")
        lines.append(f"  - After ECE: {ma.get('ece')}")
      lines.append(f"  - Judgement: {info.get('judgement')}")
      # Interpret the judgement meaning and suggested actions.
      if (info.get("judgement") == "Accept"):
        lines.append(
          "    Interpretation: This calibrator produced a meaningful improvement by our heuristics. "
          "Consider adopting the calibrated probabilities in downstream systems."
        )
        lines.append(
          "    Suggested action: Replace model output probabilities with calibrated versions, "
          "re-run downstream validation, and monitor for regressions."
        )
      elif (info.get("judgement") == "Reject"):
        lines.append("    Interpretation: This calibrator did not improve calibration according to our heuristics.")
        lines.append(
          "    Suggested action: Do not apply automatically. Investigate whether more data, "
          "alternative methods, or preprocessing fixes are needed."
        )
      else:
        lines.append("    Interpretation: Mixed or inconclusive results; manual review recommended.")
        lines.append(
          "    Suggested action: Inspect reliability diagrams, per-bin sample counts, "
          "and class-level calibration statistics. Consider more data or simpler "
          "methods like temperature scaling."
        )
    else:
      lines.append("  - No metrics available or method failed.")
    lines.append("")

  # Additional notes.
  lines.append("Notes and caveats:")
  lines.append(
    "  - Platt (LogisticRegression) requires no NaNs in the input feature matrix. "
    "We sanitize NaN/inf values by replacing them with a tiny epsilon and renormalizing; "
    "however, heavy sanitization can reduce effectiveness."
  )
  lines.append(
    "  - Isotonic calibration can overfit when per-class sample counts are low; "
    "check NontrivialIsotonic count in the report to see how many classes were fit."
  )
  lines.append(
    "  - Temperature scaling is simple and low-variance; it is often a good first "
    "choice when model is globally miscalibrated."
  )
  lines.append(
    "  - Always validate any calibrated probabilities on a held-out set or in a "
    "controlled canary before deploying to production."
  )
  lines.append("")

  # --- Decision guide for accepting calibrators ---
  try:
    lines.append("Decision guide and acceptance policy:")
    lines.append("- Acceptance heuristics used in this run:")
    lines.append(
      f"  * Min relative log-loss improvement: "
      f"{acceptCriteria['minRelativeLogLossImprovement'] * 100:.1f}%"
    )
    lines.append(
      f"  * Min absolute ECE improvement: {acceptCriteria['minAbsoluteEceImprovement']:.3f}"
    )
    lines.append("")
    lines.append("- Quick policy:")
    lines.append(
      "  1) If a method is ACCEPTED, prefer temperature/platt if model-level stability is required; "
      "isotonic only with ample data."
    )
    lines.append(
      "  2) If multiple methods are ACCEPTED, choose the one with simplest deployment "
      "and smallest variance across multi-trial fits."
    )
    lines.append(
      "  3) If none are ACCEPTED, collect more labeled validation data or "
      "try regularization/simpler methods."
    )
  except Exception:
    pass

  lines.append("")
  # Practical next steps.
  lines.append("Practical next steps:")
  lines.append(
    "  1) If a method is ACCEPTED, use the supplied calibrated CSV for downstream "
    "tasks and archive the original probabilities."
  )
  lines.append(
    "  2) If none of the methods are ACCEPTED, gather more labeled validation data "
    "and retry calibration, or try regularization/simpler methods."
  )
  lines.append("  3) Add monitoring for log_loss and ECE over time to detect re-emergence of miscalibration.")
  lines.append("")
  with open(interp, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

  print(f"Calibration report saved to: {reportPath}")
  print("Done.")


if __name__ == "__main__":
  main()
