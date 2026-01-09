import json
import numpy as np
import pandas as pd
from pathlib import Path
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step11Args
import matplotlib.pyplot as plt

# Silence verbose output.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  stepArgs = Step11Args()

  stepDir = Path(stepArgs.project) / "Step11"
  stepDir.mkdir(parents=True, exist_ok=True)

  # Load current predictions CSV using utility.
  if (stepArgs.current is None):
    print("ERROR: --current path is required for drift detection.")
    return
  currentDf = LoadPredictionsCSV(stepArgs.current, maxSamples=stepArgs.maxSamples)
  if (currentDf is None):
    print(f"ERROR: Failed to load current predictions: {stepArgs.current}")
    return

  # Load baseline predictions when provided, else synthesize from current.
  if (stepArgs.baseline is not None):
    baselineDf = LoadPredictionsCSV(stepArgs.baseline, maxSamples=stepArgs.maxSamples)
    if (baselineDf is None):
      print(
        f"Warning: Could not load baseline predictions: {stepArgs.baseline}. "
        f"Proceeding with synthetic baseline."
      )
      baselineDf = None
  else:
    baselineDf = None

  # Extract predicted indices, confidences and probability arrays for both datasets.
  currentIdxs, currentConfs, currentProbs = ExtractClassIndexAndConf(currentDf)
  currentDf["_predIdx"] = currentIdxs
  currentDf["_predConf"] = currentConfs
  currentDf["_probsArr"] = currentProbs

  if (baselineDf is None):
    # Synthesize baseline by sampling a subset of current predictions.
    print("Synthesizing baseline from current predictions (no --baseline provided)")
    baselineDf = currentDf.sample(frac=0.5, random_state=42).reset_index(drop=True)
  baselineIdxs, baselineConfs, baselineProbs = ExtractClassIndexAndConf(baselineDf)
  baselineDf["_predIdx"] = baselineIdxs
  baselineDf["_predConf"] = baselineConfs
  baselineDf["_probsArr"] = baselineProbs

  # Determine number of classes from probability vectors or predicted indices.
  allProbs = [p for p in currentDf["_probsArr"].tolist() if (p is not None)]
  numClasses = 0
  if (len(allProbs) > 0):
    numClasses = int(max([len(p) for p in allProbs]))
  else:
    preds = [p for p in currentDf["_predIdx"].tolist() if (p is not None)]
    if (len(preds) > 0):
      numClasses = int(max(preds) + 1)
  if (numClasses == 0):
    print("ERROR: Could not determine number of classes from predictions.")
    return

  # Metric-specific default thresholds for interpretation.
  metricDefaults = {
    "psi": {"watch": 0.1, "action": 0.25},
    "jsd": {"watch": 0.05, "action": 0.15},
    "kl" : {"watch": 0.02, "action": 0.05},
  }

  # If user provided a threshold override, use it as the action threshold and compute watch as half.
  userActionThreshold = float(stepArgs.threshold)
  watchThreshold = userActionThreshold * 0.5
  actionThreshold = userActionThreshold
  # If metric has defined defaults and user used default value, use the defaults for nicer interpretation.
  try:
    defaultPair = metricDefaults.get(stepArgs.metric, None)
    if (defaultPair is not None and float(stepArgs.threshold) == defaultPair.get("watch", stepArgs.threshold)):
      watchThreshold = defaultPair.get("watch")
      actionThreshold = defaultPair.get("action")
  except Exception:
    pass

  # Compute per-class drift metric using PSI or JSD as selected.
  perClassMetrics = {}
  for classIdx in range(numClasses):
    baselineArr = np.array([])  # ensure variable exists in exception paths.
    currentArr = np.array([])  # ensure variable exists in exception paths.
    try:
      baselineMask = []
      currentMask = []
      try:
        for p in baselineDf["_predIdx"].tolist():
          baselineMask.append(1 if (p == classIdx) else 0)
      except Exception:
        baselineMask = []
      try:
        for p in currentDf["_predIdx"].tolist():
          currentMask.append(1 if (p == classIdx) else 0)
      except Exception:
        currentMask = []
      baselineArr = np.array(baselineMask)
      currentArr = np.array(currentMask)
      if (stepArgs.metric == "psi"):
        metricVal = ComputePSI(baselineArr, currentArr, buckets=10)
      elif (stepArgs.metric == "jsd"):
        # Compare the confidence mass for the class between baseline and current.
        baseConf = [0.0 if (p is None) else float(p[classIdx]) if (len(p) > classIdx) else 0.0 for p in
                    baselineDf["_probsArr"].tolist()]
        currConf = [0.0 if (p is None) else float(p[classIdx]) if (len(p) > classIdx) else 0.0 for p in
                    currentDf["_probsArr"].tolist()]
        try:
          histBase = np.histogram(baseConf, bins=20, range=(0.0, 1.0))[0]
          histCurr = np.histogram(currConf, bins=20, range=(0.0, 1.0))[0]
          metricVal = ComputeJSD(histBase, histCurr)
        except Exception:
          metricVal = float("nan")
      else:
        metricVal = float("nan")
    except Exception:
      metricVal = float("nan")

    # Decide judgement using thresholds.
    judgement = "Unknown"
    try:
      if (metricVal is None) or (not np.isfinite(metricVal)):
        judgement = "Unknown"
      else:
        if (float(metricVal) >= actionThreshold):
          judgement = "Action"
        elif (float(metricVal) >= watchThreshold):
          judgement = "Watch"
        else:
          judgement = "Safe"
    except Exception:
      judgement = "Unknown"

    perClassMetrics[str(classIdx)] = {
      "metric"      : (float(metricVal) if (not np.isnan(metricVal)) else None),
      "baseCount"   : (int(np.sum(baselineArr)) if (len(baselineArr) > 0) else 0),
      "currentCount": (int(np.sum(currentArr)) if (len(currentArr) > 0) else 0),
      "judgement"   : judgement,
    }

  # Global summary aggregation.
  metricValues = [v["metric"] for v in perClassMetrics.values() if (v["metric"] is not None)]
  globalMetric = float(np.mean(metricValues)) if (len(metricValues) > 0) else None
  alertedClasses = [int(k) for k, v in perClassMetrics.items() if (v.get("judgement") == "Action")]

  driftReport = {
    "usedConfig"      : {
      "current"   : str(stepArgs.current),
      "baseline"  : (str(stepArgs.baseline) if (stepArgs.baseline) else None),
      "metric"    : stepArgs.metric,
      "thresholds": {"watch": float(watchThreshold), "action": float(actionThreshold)},
    },
    "numClasses"      : int(numClasses),
    "perClass"        : perClassMetrics,
    "globalMetricMean": globalMetric,
    "alertedClasses"  : alertedClasses,
  }

  outPath = stepDir / "DriftReport.json"
  with open(outPath, "w", encoding="utf-8") as f:
    json.dump(driftReport, f, indent=2)
  print(f"Drift report saved to: {outPath}")

  # Save per-class CSV for easy inspection.
  try:
    perClassRows = []
    for clsKey, stats in perClassMetrics.items():
      perClassRows.append({
        "classIndex"  : int(clsKey),
        "metric"      : stats.get("metric"),
        "baseCount"   : stats.get("baseCount"),
        "currentCount": stats.get("currentCount"),
        "judgement"   : stats.get("judgement"),
      })
    perClassDf = pd.DataFrame(perClassRows)
    perClassCsv = stepDir / "DriftPerClass.csv"
    perClassDf.to_csv(perClassCsv, index=False)
    print(f"Per-class drift CSV saved to: {perClassCsv}")
  except Exception:
    pass

  # Interpretation and recommended actions.
  interp = stepDir / "Interpretation.txt"
  lines = []
  lines.append(f"Drift analysis for current predictions: {str(stepArgs.current)}.")
  lines.append("")
  # Detailed interpretation section with definitions and guidance.
  if (globalMetric is None):
    lines.append("No numeric drift metric could be computed. Ensure probabilities or predicted indices are present.")
  else:
    lines.append(f"Global {stepArgs.metric} (mean across classes): {globalMetric}.")
    lines.append("")
    lines.append(f"Thresholds used: Watch >= {watchThreshold} , Action >= {actionThreshold}.")
    lines.append("")

    # Add explanatory glossary for judgments.
    lines.append("Judgement glossary:")
    lines.append(
      "  - SAFE: The measured per-class drift metric is below the Watch threshold. Continue routine monitoring."
    )
    lines.append(
      "  - WATCH: The metric is between the Watch and Action thresholds. Investigate and monitor the class more closely."
    )
    lines.append(
      "  - ACTION: The metric is above the Action threshold. Immediate investigation and remediation recommended."
    )
    lines.append("")

    # Explain metric semantics.
    lines.append("Metric explanations:")
    if (stepArgs.metric == "psi"):
      lines.append(
        "  - PSI (Population Stability Index): measures change in categorical distribution between baseline and current. Values near 0 indicate little change, larger positive values indicate stronger shift. Typical heuristic thresholds: <0.1 (safe), 0.1-0.25 (watch), >0.25 (action)."
      )
    elif (stepArgs.metric == "jsd"):
      lines.append(
        "  - JSD (Jensen-Shannon Divergence): symmetric measure of divergence between two distributions (0 = identical, 1 = maximum divergence). We compute JSD on binned confidence mass per class. Typical heuristics: <0.05 (safe), 0.05-0.15 (watch), >0.15 (action)."
      )
    else:
      lines.append(
        "  - KL/Other: Divergence measures; interpret similarly but note asymmetry for KL. Consult metric documentation for ranges."
      )
    lines.append("")

    # Explain reported columns.
    lines.append("What is reported per class:")
    lines.append("  - metric: Numeric value of the selected drift metric for this class (higher means more shift).")
    lines.append(
      "  - baseCount: Number of baseline samples that were labeled/predicted as this class. Low numbers reduce confidence in the metric."
    )
    lines.append(
      "  - currentCount: Number of current samples labeled/predicted as this class. Low numbers reduce confidence in the metric."
    )
    lines.append("  - judgement: One of SAFE / WATCH / ACTION based on thresholds.")
    lines.append("")

    # Per-class breakdown and guidance.
    lines.append("Per-class judgements and recommended next steps:")
    anyAlert = False
    for clsKey, stats in perClassMetrics.items():
      val = stats.get("metric")
      if (val is None):
        lines.append(f"  - Class {clsKey}: metric=Unknown -> {stats.get('judgement')}")
        continue
      # Append detailed notes for each judgement.
      if (stats.get("judgement") == "Action"):
        anyAlert = True
        lines.append(
          f"  - Class {clsKey}: metric={val} (BASE={stats.get('baseCount')}, "
          f"CURR={stats.get('currentCount')}) -> ACTION."
        )
        lines.append("      Suggested diagnostics:")
        lines.append(
          "        1) Inspect raw inputs for this class for pipeline changes (format, preprocessing, resizing)."
        )
        lines.append(
          "        2) Confirm label quality for both baseline and current sets; "
          "look for label-flip or dataset drift."
        )
        lines.append(
          "        3) Check for upstream data-source changes (camera sensors, collection site, augmentation)."
        )
        lines.append(
          "        4) If drift is real, consider targeted data collection, reweighting, "
          "fine-tuning, or domain adaptation for this class."
        )
      elif (stats.get("judgement") == "Watch"):
        lines.append(
          f"  - Class {clsKey}: metric={val} (BASE={stats.get('baseCount')}, "
          f"CURR={stats.get('currentCount')}) -> WATCH."
        )
        lines.append("      Suggested diagnostics:")
        lines.append(
          "        1) Increase monitoring frequency for this class and collect additional validation samples."
        )
        lines.append("        2) Run spot checks on input preprocessing and labeling for a small sample set.")
        lines.append("        3) Consider temporary alerting or thresholds in production to flag suspect predictions.")
      else:
        lines.append(
          f"  - Class {clsKey}: metric={val} (BASE={stats.get('baseCount')}, "
          f"CURR={stats.get('currentCount')}) -> SAFE."
        )
        lines.append("      Suggested follow-up: none immediate; keep routine monitoring and periodic re-evaluation.")

    lines.append("")
    # Global recommendations.
    if (anyAlert):
      lines.append("Global recommendations when one or more classes are ACTION:")
      lines.append("  - Prioritise investigation on classes flagged as ACTION. Start with label and input checks.")
      lines.append(
        "  - If data pipeline changes are identified (resizing, normalization, augmentation), "
        "roll back or adapt transforms and re-evaluate."
      )
      lines.append(
        "  - If covariate shift is persistent, retrain or fine-tune the model using "
        "recent data or use importance weighting."
      )
      lines.append("  - Consider a staged rollout of any model update and track per-class metrics closely.")
    else:
      lines.append("No significant per-class drift detected above action thresholds. Recommended actions:")
      lines.append(
        "  - Continue routine monitoring and collect more samples for low-count classes to increase confidence."
      )
      lines.append("  - Schedule periodic drift scans (for example daily or weekly) depending on data arrival rate.")

    lines.append("")
    # Notes about confidence and pitfalls.
    lines.append("Caveats and notes:")
    lines.append(
      "  - Small sample sizes (baseCount or currentCount < ~30) make the metric noisy; "
      "treat results as indicative only."
    )
    lines.append(
      "  - PSI/JS D are distribution-level summaries and may miss localized failures "
      "(e.g., specific sub-populations)."
    )
    lines.append(
      "  - If predictions lack probability vectors and only predicted indices are available, "
      "we synthesize 1-hot signals which reduce sensitivity to subtle shifts in confidence mass."
    )
    lines.append(
      "  - Metric thresholds are heuristics; adapt them to your domain, desired sensitivity, and business risk."
    )
    lines.append("")

    # How to act in a controlled manner:
    lines.append("How to act in a controlled manner:")
    lines.append("  1) Reproduce the drift locally by sampling recent data and running an isolated evaluation.")
    lines.append("  2) Run targeted A/B tests or canary deployments when rolling out mitigation models.")
    lines.append("  3) Log and store raw inputs for flagged classes to build a curated re-training set if needed.")

    # --- Additional: Ranked alerted classes and quick decision guide ---
    try:
      lines.append("")
      lines.append("Quick decision guide and alerted-class ranking:")
      lines.append(f"- Action threshold: {actionThreshold} | Watch threshold: {watchThreshold}")
      # Rank classes by metric descending to prioritize investigation.
      rankedAlert = sorted(((int(k), v["metric"]) for k, v in perClassMetrics.items() if (v.get("metric") is not None)),
                           key=lambda x: x[1], reverse=True)
      if rankedAlert:
        lines.append("- Ranked classes by drift metric (highest first):")
        for clsIdx, mval in rankedAlert:
          j = perClassMetrics.get(str(clsIdx), {}).get("judgement")
          bcnt = perClassMetrics.get(str(clsIdx), {}).get("baseCount")
          ccnt = perClassMetrics.get(str(clsIdx), {}).get("currentCount")
          lines.append(f"  - Class {clsIdx}: metric={mval:.4f} | judgement={j} | base={bcnt} | curr={ccnt}")
        lines.append("")
        lines.append("- Triage policy:")
        lines.append(
          "  1) Start investigation with top-N classes above Action threshold, prioritizing those with >30 samples.")
        lines.append(
          "  2) For classes with Action but low samples, collect more validation data before heavy interventions.")
        lines.append(
          "  3) For Watch-level classes, increase monitoring frequency and collect extra labels for spot checks.")
      else:
        lines.append("- No numeric class metrics to rank.")
    except Exception:
      pass

  with open(interp, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
  print(f"Interpretation written to: {interp}")

  # Console machine-parseable summary line.
  try:
    print(f"DRIFT_SUMMARY: metric={stepArgs.metric}; global={globalMetric}; alerted={len(alertedClasses)}")
  except Exception:
    pass

  # Save a simple bar plot of per-class metric.
  try:
    labels = list(perClassMetrics.keys())
    values = [perClassMetrics[k]["metric"] if (perClassMetrics[k]["metric"] is not None) else 0.0 for k in labels]
    plt.figure(figsize=(max(6, len(labels) * 0.3), 3))
    plt.bar(labels, values, color="tab:orange")
    plt.axhline(y=actionThreshold, color="red", linestyle="--")
    plt.axhline(y=watchThreshold, color="yellow", linestyle=":")
    plt.ylim(0, max(0.2, max(values) * 1.2 if len(values) > 0 else 0.2))
    plt.title("Per-class drift metric.")
    plt.tight_layout()
    figPath = stepDir / "DriftPlot.png"
    plt.savefig(figPath, dpi=stepArgs.dpi)
    plt.close()
    print(f"Drift plot saved to: {figPath}")
  except Exception:
    pass

  print("Done.")


if __name__ == "__main__":
  main()

  # Usage examples for Step_11_DriftDetection.py:
  # python Step_11_DriftDetection.py --project "Test" --current "Test/Step1/Predictions.csv"
  # python Step_11_DriftDetection.py --project "Test" --current "Test/Step1/Predictions.csv" --metric psi --threshold 0.1
  # python Step_11_DriftDetection.py --project "Test" --current "Test/Step1/Predictions.csv" --metric jsd --threshold 0.05 --maxSamples 50
  # python Step_11_DriftDetection.py --project "Test" --current "Test/Step1/Predictions.csv" --metric jsd --threshold 0.05 --maxSamples 50 --dpi 600
  # python Step_11_DriftDetection.py --project "Test" --current "Test/Step1/Predictions.csv" --baseline "Test/Step1/BasePredictions.csv" --metric jsd --threshold 0.05 --maxSamples 50 --dpi 600
