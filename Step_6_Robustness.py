import json, csv
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timezone
from HMB.Initializations import SeedEverything
from Args import Step6Args
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")

# Ensure all prints flush by default to make logs appear promptly.
# Save the original built-in print function for delegation.
_original_print = print


# Define a wrapper that sets flush=True when not explicitly provided.
def print(*args, **kwargs):
  # Ensure flush is True by default when not provided.
  if ("flush" not in kwargs):
    kwargs["flush"] = True
  # Delegate to the original print implementation.
  return _original_print(*args, **kwargs)


# Main entry point for robustness evaluation.
def main():
  # Generate a random seed number between 0 and 9999.
  randomNumber = np.random.randint(0, 10000)
  # Seed global RNGs for reproducibility.
  SeedEverything(seed=randomNumber)
  # Parse command-line arguments for this step.
  args = Step6Args()

  # Build dataset directory path from arguments.
  datasetDir = Path(args.dataset)
  # Build project directory path from arguments.
  projectDir = Path(args.project)

  # Define the default list of perturbations to test.
  allPerturbations = [
    "gaussian", "brightness", "jpeg", "speckle",
    "saltPepper", "contrast", "shotNoise",
    "motionBlur", "downscale", "occlusion", "colorJitter", "fog",
    "snow", "spatter", "glassBlur", "pixelate", "saturate",
    "zoomBlur", "shadow",
  ]

  # Parse perturbations argument and fallback to all if parsing fails.
  try:
    # Check if the user requested all perturbations.
    if (args.perturbations.lower().strip() == "all"):
      perturbations = allPerturbations
    else:
      perturbations = [p.strip() for p in args.perturbations.split(",") if (p.strip())]
  except Exception:
    # Print an error when perturbation parsing fails.
    # Notify that perturbation parsing failed.
    print(
      "ERROR: Unable to parse perturbations argument."
    )
    # Print the received raw perturbation string for debugging.
    # Show received perturbation input.
    print(
      f"Received: {args.perturbations}; will use all perturbations."
    )
    # Fallback to the default full list of perturbations.
    perturbations = allPerturbations
  # Announce which perturbations will be used.
  # Show the chosen perturbations.
  print(
    f"Using perturbations: {perturbations}"
  )
  # Do not prepend a synthetic 'baseline' here; the evaluation utility will compute a proper unperturbed baseline.

  # Parse severity levels argument into floats and fallback to defaults on error.
  try:
    levels = [float(x) for x in args.levels.split(",") if (x.strip())]
  except Exception:
    # Print an error when level parsing fails.
    # Notify that level parsing failed.
    print(
      "ERROR: Unable to parse levels argument."
    )
    # Print the received raw levels string for debugging.
    # Show received levels input.
    print(
      f"Received: {args.levels}; will use all default levels."
    )
    # Default severity levels to test.
    levels = [0.1, 0.2, 0.3, 10, 20, 30, 40, 50]
  # Announce which levels will be used.
  # Show the chosen levels.
  print(
    f"Using levels: {levels}"
  )

  # Validate that dataset directory exists.
  if (not datasetDir.exists()):
    # Print an error when the dataset directory is missing.
    # Notify missing dataset directory.
    print(f"ERROR: Specified dataset directory does not exist: {datasetDir}")
    # Exit the step early when dataset folder is missing.
    return
  # Validate that project directory exists.
  if (not projectDir.exists()):
    # Print an error when the project directory is missing.
    # Notify missing project directory.
    print(f"ERROR: Specified project directory does not exist: {projectDir}")
    # Exit the step early when project folder is missing.
    return
  # Validate that perturbations list is not empty.
  if (not perturbations):
    # Print an error when no perturbations are specified.
    # Notify empty perturbation selection.
    print("ERROR: No perturbations specified.")
    # Exit the step early when there are no perturbations.
    return
  # Validate that levels list is not empty.
  if (not levels):
    # Print an error when no levels are specified.
    # Notify empty levels selection.
    print("ERROR: No perturbation levels specified.")
    # Exit the step early when there are no levels.
    return

  # Print some context about the run.
  # Display dataset directory.
  print(f"Dataset directory: {datasetDir}")
  # Display project directory.
  print(f"Project directory: {projectDir}")
  # Display the perturbations to be tested.
  print(f"Perturbations: {perturbations}")
  # Display the severity levels to be tested.
  print(f"Levels: {levels}")

  # Resolve model path from arguments when provided.
  modelPath = Path(args.model) if args.model else None
  # Determine which runs to evaluate depending on the provided model path.
  if (modelPath is None or not modelPath.exists()):
    # Inform that the specified model path does not exist.
    # Warn about missing model path and search all runs.
    print(f"Warning: Specified model weights file does not exist: {modelPath}")
    # Inform that we'll search all runs under the project's Step1 folder.
    # Notify the user that all runs will be considered.
    print("Attempting to work on all runs under the project directory instead.")
    # Discover all run directories under the Step1 folder.
    runs = DiscoverRunDirs(projectDir / "Step1", subset="all")
    # Announce the number of discovered runs.
    # Show the count of discovered runs.
    print(f"Found {len(runs)} run(s) under project directory.")
  elif (modelPath.is_file()):
    # Announce that a specific weights file will be used.
    # Show that a single weights file will be processed.
    print(
      f"Using specified model weights file: {modelPath}"
    )
    # Use the single specified weights file as the run list.
    runs = [modelPath]
  else:
    # Announce that a run directory is being used.
    # Show that a run directory will be processed.
    print(f"Using specified run directory: {modelPath}")
    # Use the specified run directory as the single run.
    runs = [modelPath]

  # Iterate over discovered or specified runs.
  for run in runs:
    # Print a visual separator for readability.
    # Output a separator line.
    print(
      "\n" + "=" * 60
    )
    # Check whether the run entry is a file.
    if (run.is_file()):
      # Announce that a specified model file is being processed.
      # Inform user about processing of a model file.
      print(f"Processing specified model file: {run}")
      # Use the file itself as the weights path.
      weights = run
    else:
      # Announce that a run directory is being processed.
      # Inform user about processing of a run directory.
      print(f"Processing run directory: {run}")
      # Select an appropriate weights file from the run directory.
      weights = SelectWeights(run)
    # Skip the run when no weights were found.
    if (weights is None):
      # Announce skipping of the run due to missing weights.
      # Notify that the run is skipped.
      print(f"Skipping run (no weights found): {run}")
      # Continue to the next run in the loop.
      continue
    # Announce evaluation start for the current run.
    # Notify that evaluation is starting for this run.
    print(f"Evaluating robustness for run: {run}")
    # Convert weights path to string for downstream tools.
    runModelPath = str(weights)

    # Store results under Step6 and use the run name as the folder name.
    if (modelPath is None):
      # Build store directory when no specific model was requested.
      storeDir = projectDir / "Step6" / run.name
    elif (modelPath.is_file()):
      # Experiment_BS32/Step1/Tuning/yolov8s-cls_VeryLowLR/weights/best.pt
      # We want: yolov8s-cls_VeryLowLR
      # Another example:
      # Experiment_BS32/Step4/Trial_009/training/weights/best.pt
      # We want: Trial_009
      temp = run
      # Remove trailing path components until we reach a sensible run name.
      while ("weights" in temp.name or "training" in temp.name or temp.name.endswith(".pt")):
        # Move up one directory level.
        temp = temp.parent
      # Build the store directory using the discovered friendly name.
      storeDir = projectDir / "Step6" / temp.name
    else:
      # Build the store directory when a run directory was specified.
      storeDir = projectDir / "Step6" / run.name
    # Ensure the output directory exists.
    storeDir.mkdir(parents=True, exist_ok=True)
    # Announce where outputs will be written for this run.
    # Show the output directory.
    print(
      f"Output directory for this run: {storeDir}",
      flush=True
    )

    # Wrap evaluation per run in a try/except to continue on errors.
    try:
      # Run the evaluation across the requested perturbations and levels.
      reportPath = EvaluateOnPerturbations(
        datasetDir,
        runModelPath,
        projectDir,
        storeDir,
        perturbations,
        levels,
        batchSize=args.batch,
        maxSamples=args.maxSamples
      )
      # Announce where the robustness report was saved.
      # Show where the report was saved.
      print(
        f"Robustness report saved to: {reportPath}"
      )
      # Build the interpretation text file path.
      interpTxt = storeDir / "Interpretation.txt"
      # Open and load the JSON report generated by the evaluation.
      with open(reportPath, "r", encoding="utf-8") as f:
        report = json.load(f)

      # Build a detailed interpretation report with per-perturbation analysis and actionable guidance.
      lines = []
      # Append the title to the interpretation lines.
      lines.append("Robustness Interpretation")
      # Append the generation timestamp to the interpretation lines.
      lines.append(
        f"Generated: {datetime.now(timezone.utc).isoformat()}"
      )
      # Append dataset information from the report to the interpretation lines.
      lines.append(
        f"Dataset: {report.get('dataset') or report.get('Dataset')}"
      )
      # Append model run and weights information to the interpretation lines.
      lines.append(
        f"Model run: {run.name} | Weights: {runModelPath}"
      )
      # Append an empty line for readability.
      lines.append("")

      # Normalize perturbations key for compatibility with old and new report formats.
      perturbList = report.get("perturbations") or report.get("Perturbations") or []

      # Collect overall and per-perturbation statistics.
      overallAccs = []
      # Initialize the list that will hold per-perturbation summaries.
      perturbSummaries = []
      # Initialize storage for per-perturbation detailed entries.
      perPerturbDetails = []
      # Iterate through perturbations reported by the evaluation tool.
      for perturbEntry in perturbList:
        # Extract the perturbation name from the report entry using fallback keys.
        perturbName = perturbEntry.get("perturbation") or perturbEntry.get("Perturbation")
        # Prepare containers for level-level metrics.
        levelAccs = []
        levelSamples = []
        levelEces = []
        levelDetails = []
        # Determine the list of levels using fallback keys.
        levelsReported = perturbEntry.get("levels") or perturbEntry.get("Levels") or []
        # Iterate through severity levels for this perturbation.
        for levelEntry in levelsReported:
          # Safely extract accuracy and fallback to 0.0 when missing using fallback keys.
          acc = (levelEntry.get("accuracy") if (levelEntry.get("accuracy") is not None) else
                 (levelEntry.get("Accuracy") if (levelEntry.get("Accuracy") is not None) else 0.0))
          # Safely extract sample count and fallback to 0 when missing using fallback keys.
          samples = levelEntry.get("samples") or levelEntry.get("Samples") or 0
          # Safely extract ECE and fallback to None when missing using fallback keys.
          ece = (levelEntry.get("ece") if (levelEntry.get("ece") is not None) else
                 levelEntry.get("ECE") if (levelEntry.get("ECE") is not None) else None)
          # Record the float accuracy for aggregation.
          levelAccs.append(float(acc))
          # Record the integer sample count for aggregation.
          levelSamples.append(int(samples))
          # Append parsed ECE values when present.
          if (ece is not None):
            try:
              # Convert ECE to float for numeric summaries.
              levelEces.append(float(ece))
            except Exception:
              # Ignore ECE parsing errors.
              pass
          # Build a CamelCase-keyed detail dictionary for this level using fallback keys.
          levelDetails.append({
            "Level"         : levelEntry.get("level") or levelEntry.get("Level"),
            "Accuracy"      : float(acc),
            "Samples"       : int(samples),
            "ECE"           : ece,
            # Optional fields that some reports may include (defensive).
            "PerClass"      : levelEntry.get("per_class") or levelEntry.get("PerClass"),
            "MeanConfidence": levelEntry.get("mean_confidence") or levelEntry.get("MeanConfidence"),
            "Confidences"   : levelEntry.get("confidences") or levelEntry.get("Confidences"),
            "LatencyMs"     : levelEntry.get("latency_ms") or levelEntry.get("timing_ms") or levelEntry.get("LatencyMs")
          })
        # Aggregate per-perturbation level numbers when available.
        if (levelAccs):
          # Compute mean accuracy across levels for this perturbation.
          meanAcc = sum(levelAccs) / len(levelAccs)
          # Compute best accuracy observed across levels.
          bestAcc = max(levelAccs)
          # Compute worst accuracy observed across levels.
          worstAcc = min(levelAccs)
          # Record per-perturbation summary for later reporting.
          perturbSummaries.append((perturbName, meanAcc, bestAcc, worstAcc, levelDetails))
          # Extend the global accuracy list with this perturbation's level accuracies.
          overallAccs.extend(levelAccs)

      # Compute baseline and aggregate numbers when we have any accuracies.
      if (overallAccs):
        # Prefer an explicit unperturbed baseline entry produced by the evaluator when available.
        baseline = None
        try:
          for p in perturbList:
            pname = p.get("perturbation") or p.get("Perturbation")
            if (pname and str(pname).lower() == "baseline"):
              levelsReported = p.get("levels") or p.get("Levels") or []
              if (len(levelsReported) > 0):
                firstLevel = levelsReported[0]
                bacc = (firstLevel.get("accuracy") if (firstLevel.get("accuracy") is not None) else
                        firstLevel.get("Accuracy") if (firstLevel.get("Accuracy") is not None) else None)
                if (bacc is not None):
                  baseline = float(bacc)
                  break
        except Exception:
          baseline = None
        # Fallback: if no explicit baseline entry present, use the previously-used heuristic (max accuracy).
        if (baseline is None):
          baseline = max(overallAccs)
        # The average accuracy across all perturbations/levels.
        avg = sum(overallAccs) / len(overallAccs)
        # The worst observed accuracy across all perturbations/levels.
        worst = min(overallAccs)
      else:
        # Default zeros when no accuracies were recorded.
        baseline = avg = worst = 0.0

      extendedMetrics = {}
      try:
        # Prepare list for per-perturbation metrics.
        perPerturbMetrics = []
        # Prepare aggregation container for per-class results.
        perClassAggregate = {}
        # Prepare list to collect baseline confidence estimates.
        baselineConfidences = []
        # Iterate per-perturbation to compute extended metrics.
        for (pname, meanAcc, bestAcc, worstAcc, details) in perturbSummaries:
          try:
            # Assemble severity and accuracy arrays from the per-level details.
            sevAcc = [
              (float(d.get("Level") if (d.get("Level") is not None) else i), float(d.get("Accuracy")))
              for i, d in enumerate(details)
            ]
            # Sort the assembled severity/accuracy pairs by severity.
            sevAcc = sorted(sevAcc, key=lambda x: x[0])
            # Extract severity values.
            sev = [s for s, a in sevAcc]
            # Extract accuracy values.
            accs = [a for s, a in sevAcc]
            # Compute AUC (accuracy vs severity) using trapezoidal rule when possible.
            if (len(sev) >= 2):
              # Compute area under the accuracy-severity curve.
              auc = float(np.trapz(accs, x=sev))
              # Compute a normalization area using the severity span and baseline.
              maxArea = (max(sev) - min(sev)) * (baseline if (baseline > 0) else 1.0)
              # Compute normalized AUC to allow comparison across perturbations.
              normAuc = auc / maxArea if (maxArea > 0) else 0.0
            else:
              # Fallback AUC computation for single-point series.
              auc = accs[0] * 1.0 if accs else 0.0
              # Fallback normalized AUC computation.
              normAuc = (auc / (baseline if baseline > 0 else 1.0)) if (baseline > 0) else 0.0

            # Compute an mCE-like metric per perturbation: mean relative error compared to baseline.
            if (baseline > 0):
              # Compute relative errors clamped at zero.
              relErrs = [max(0.0, (baseline - a) / baseline) for a in accs]
              # Mean relative error across severity levels.
              mceP = float(sum(relErrs) / len(relErrs)) if relErrs else 0.0
            else:
              # Default zero when baseline is not positive.
              mceP = 0.0

            # Compute a confidence/detectability summary if mean confidence is present.
            meanConfs = [d.get("MeanConfidence") for d in details if (d.get("MeanConfidence") is not None)]
            # Compute the mean confidence across levels when available.
            meanConf = float(np.mean(meanConfs)) if meanConfs else None
            # Record baseline confidence candidate when available.
            if (meanConf is not None):
              baselineConfidences.append(meanConf)

            # Samples and ECE summary computation when ECE values are present.
            eces = [d.get("ECE") for d in details if (d.get("ECE") is not None)]
            # Compute mean ECE when ECE values are numeric.
            meanEce = float(np.mean([float(e) for e in eces])) if eces else None

            # Latency summary computation when latency values are present.
            latencies = [d.get("LatencyMs") for d in details if (d.get("LatencyMs") is not None)]
            # Compute mean latency in milliseconds when values exist.
            meanLatency = float(np.mean(latencies)) if latencies else None

            # Per-class aggregation when per-class entries are available.
            for d in details:
              # Extract per-class dictionary if present under original report field.
              pc = d.get("PerClass")
              # Only aggregate when the per-class object is a dictionary.
              if (isinstance(pc, dict)):
                # Append per-class accuracy observations to the aggregate tracker.
                for cls, cls_acc in pc.items():
                  perClassAggregate.setdefault(cls, []).append(float(cls_acc))

            # Append computed per-perturbation metrics using CamelCase keys.
            perPerturbMetrics.append({
              "Perturbation"  : pname,
              "MeanAcc"       : meanAcc,
              "BestAcc"       : bestAcc,
              "WorstAcc"      : worstAcc,
              "MceLike"       : mceP,
              "Auc"           : auc,
              "NormAuc"       : normAuc,
              "MeanEce"       : meanEce,
              "MeanConfidence": meanConf,
              "MeanLatencyMs" : meanLatency
            })
          except Exception:
            # Defensive entry when computation for this perturbation failed.
            perPerturbMetrics.append({"Perturbation": pname})

        # Overall mCE: mean across perturbations when values are present.
        mce_vals = [p.get("MceLike") for p in perPerturbMetrics if (p.get("MceLike") is not None)]
        overallMce = float(np.mean(mce_vals)) if mce_vals else None

        # Baseline confidence selection across perturbations.
        baselineConf = max(baselineConfidences) if baselineConfidences else None

        # Per-class summary computed from aggregated observations.
        perClassSummary = {
          cls: {
            "MeanAcc": float(np.mean(vals)),
            "Samples": len(vals)
          }
          for cls, vals in perClassAggregate.items()
        }

        # Relative drop metrics between baseline and observed averages/worsts.
        relativeDropOverall = {
          "BaselineMinusWorst": float(baseline - worst),
          "BaselineMinusMean" : float(baseline - avg)
        }

        # Populate extended metrics dictionary using CamelCase keys.
        extendedMetrics["PerPerturbMetrics"] = perPerturbMetrics
        extendedMetrics["OverallMce"] = overallMce
        extendedMetrics["PerClassSummary"] = perClassSummary
        extendedMetrics["BaselineConfidence"] = baselineConf
        extendedMetrics["RelativeDropOverall"] = relativeDropOverall
      except Exception as e:
        # Record the error string when extended metric computation fails.
        extendedMetrics["Error"] = str(e)

      # Save extended metrics into a separate JSON file for later inspection.
      try:
        # Build an output filename using CamelCase.
        extPath = storeDir / "RobustnessReportExtended.json"
        # Attach the extended metrics under a CamelCase key in the original report object.
        report["RobustnessMetrics"] = extendedMetrics
        # Write the extended report file.
        with open(extPath, "w", encoding="utf-8") as ef:
          json.dump(report, ef, indent=2)
        # Announce that the extended metrics file was saved.
        # Show the extended metrics path.
        print(
          f"Extended robustness metrics saved to: {extPath}"
        )

        # Export per-perturbation/level results to CSV for easy analysis and Excel consumption.
        # Build list of rows for level-level CSV with canonical columns.
        perLevelRows = []
        # Header for CSV file specifying columns.
        perLevelHeader = ["Perturbation", "Level", "Accuracy", "Samples", "ECE"]
        # Iterate reported perturbations and collect metrics per level.
        for pEntry in perturbList:
          # Extract perturbation name using fallback keys.
          pName = pEntry.get("perturbation") or pEntry.get("Perturbation")
          # Retrieve levels list using fallback keys.
          levelsReported = pEntry.get("levels") or pEntry.get("Levels") or []
          for lvl in levelsReported:
            # Extract level label and accuracy/ece/samples using robust fallbacks.
            lvlLabel = lvl.get("level") or lvl.get("Level")
            accVal = (lvl.get("accuracy") if (lvl.get("accuracy") is not None) else
                      (lvl.get("Accuracy") if (lvl.get("Accuracy") is not None) else None))
            samplesVal = lvl.get("samples") or lvl.get("Samples") or None
            eceVal = (lvl.get("ece") if (lvl.get("ece") is not None) else
                      (lvl.get("Ece") if (lvl.get("Ece") is not None) else
                       (lvl.get("ECE") if (lvl.get("ECE") is not None) else None)))
            perLevelRows.append([pName, lvlLabel, accVal, samplesVal, eceVal])
        # Write per-level CSV if we have rows.
        if (perLevelRows):
          csvPath = storeDir / "RobustnessResults.csv"
          with open(csvPath, "w", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            writer.writerow(perLevelHeader)
            for row in perLevelRows:
              writer.writerow(row)
          print(
            f"Per-level robustness results CSV saved to: {csvPath}"
          )

        # Export per-perturbation summary (using computed extended metrics) to CSV for easy ranking.
        summaryRows = []
        summaryHeader = ["Perturbation", "MeanAcc", "BestAcc", "WorstAcc", "MceLike", "Auc", "NormAuc", "MeanEce",
                         "MeanConfidence", "MeanLatencyMs"]
        for rec in extendedMetrics.get("PerPerturbMetrics", []):
          summaryRows.append([
            rec.get("Perturbation"),
            rec.get("MeanAcc"),
            rec.get("BestAcc"),
            rec.get("WorstAcc"),
            rec.get("MceLike"),
            rec.get("Auc"),
            rec.get("NormAuc"),
            rec.get("MeanEce"),
            rec.get("MeanConfidence"),
            rec.get("MeanLatencyMs"),
          ])
        if (summaryRows):
          summaryCsv = storeDir / "RobustnessSummary.csv"
          with open(summaryCsv, "w", newline="", encoding="utf-8") as sf:
            writer = csv.writer(sf)
            writer.writerow(summaryHeader)
            for r in summaryRows:
              writer.writerow(r)
          print(
            f"Per-perturbation summary CSV saved to: {summaryCsv}"
          )

        # Ensure perturbNames and orderedLevelLabels exist for downstream plots even if heatmap fails.
        perturbNames = [p[0] for p in perturbSummaries] if (perturbSummaries) else [
          (p.get("perturbation") or p.get("Perturbation")) for p in perturbList
        ]
        orderedLevelLabels = [str(x) for x in levels] if (levels) else []
        if (not orderedLevelLabels) and perLevelRows:
          orderedLevelLabels = sorted(list({str(r[1]) for r in perLevelRows}))

        # Create an accuracy heatmap (perturbations x levels) to visualize sensitivity at a glance.
        try:
          # Initialize matrix with NaNs for missing cells.
          heatMat = np.full((len(perturbNames), len(orderedLevelLabels)), np.nan, dtype=float)
          # Populate the matrix using perLevelRows.
          for row in perLevelRows:
            pName, lvlLabel, accVal, _, _ = row
            try:
              i = perturbNames.index(pName)
            except Exception:
              # Skip unknown perturbations.
              continue
            try:
              j = orderedLevelLabels.index(str(lvlLabel))
            except Exception:
              # If level label not found, skip.
              continue
            try:
              heatMat[i, j] = float(accVal) if (accVal is not None) else np.nan
            except Exception:
              heatMat[i, j] = np.nan

          # Plot the heatmap using matplotlib.
          figHeat, axHeat = plt.subplots(
            figsize=(int(max(6, len(orderedLevelLabels) * 0.6)), int(max(4, len(perturbNames) * 0.4))))
          cax = axHeat.imshow(heatMat, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0.0, vmax=1.0)
          # Configure ticks and labels.
          axHeat.set_yticks(np.arange(len(perturbNames)))
          axHeat.set_yticklabels(perturbNames)
          axHeat.set_xticks(np.arange(len(orderedLevelLabels)))
          axHeat.set_xticklabels(orderedLevelLabels, rotation=45, ha="right")
          axHeat.set_xlabel("Level")
          axHeat.set_ylabel("Perturbation")
          axHeat.set_title("Accuracy Heatmap (Top-1) by Perturbation and Level")
          # Add colorbar and annotate cells with values for readability.
          figHeat.colorbar(cax, ax=axHeat, label="Top-1 Accuracy")
          for i in range(heatMat.shape[0]):
            for j in range(heatMat.shape[1]):
              val = heatMat[i, j]
              if (not np.isnan(val)):
                axHeat.text(j, i, f"{val:.2f}", ha="center", va="center", color="white", fontsize=7)
          heatPath = storeDir / "AccuracyHeatmap.png"
          figHeat.tight_layout()
          figHeat.savefig(str(heatPath), dpi=getattr(args, "dpi", 300), bbox_inches="tight")
          plt.close(figHeat)
          print(
            f"Accuracy heatmap saved to: {heatPath}"
          )
        except Exception as heatErr:
          print(
            f"Warning: Failed to generate accuracy heatmap: {heatErr}",
            flush=True
          )

        # Create a bar chart for mCE-like metric per perturbation to prioritize robustness fixes.
        try:
          mceVals = [rec.get("MceLike") if (rec.get("MceLike") is not None) else 0.0 for rec in
                     extendedMetrics.get("PerPerturbMetrics", [])]
          names = [rec.get("Perturbation") for rec in extendedMetrics.get("PerPerturbMetrics", [])]
          if (names and any([v is not None for v in mceVals])):
            figMce, axMce = plt.subplots(figsize=(int(max(6, len(names) * 0.5)), 4))
            axMce.bar(range(len(names)), mceVals, color="tab:orange", alpha=0.9)
            axMce.set_xticks(range(len(names)))
            axMce.set_xticklabels(names, rotation=45, ha="right")
            axMce.set_ylabel("Mean relative error (mCE-like)")
            axMce.set_title("mCE-like Metric by Perturbation")
            mcePath = storeDir / "McePerPerturbation.png"
            figMce.tight_layout()
            figMce.savefig(str(mcePath), dpi=getattr(args, "dpi", 300), bbox_inches="tight")
            plt.close(figMce)
            print(
              f"mCE bar chart saved to: {mcePath}"
            )
        except Exception as mceErr:
          print(
            f"Warning: Failed to generate mCE bar chart: {mceErr}",
            flush=True
          )

        # Create a per-class accuracy bar chart when per-class summary is available.
        try:
          pcSummary = extendedMetrics.get("PerClassSummary") or {}
          if (pcSummary):
            classNamesList = list(pcSummary.keys())
            classMeans = [pcSummary[c]["MeanAcc"] if (pcSummary[c].get("MeanAcc") is not None) else 0.0 for c in
                          classNamesList]
            figCls, axCls = plt.subplots(figsize=(max(6, len(classNamesList) * 0.4), 4))
            axCls.bar(range(len(classNamesList)), classMeans, color="tab:green", alpha=0.85)
            axCls.set_xticks(range(len(classNamesList)))
            axCls.set_xticklabels(classNamesList, rotation=45, ha="right")
            axCls.set_ylabel("Mean Accuracy")
            axCls.set_title("Per-Class Mean Accuracy (Weighted)")
            clsPath = storeDir / "PerClassAccuracy.png"
            figCls.tight_layout()
            figCls.savefig(str(clsPath), dpi=getattr(args, "dpi", 300), bbox_inches="tight")
            plt.close(figCls)
            print(f"Per-class accuracy figure saved to: {clsPath}")
        except Exception as clsErr:
          print(f"Warning: Failed to generate per-class accuracy figure: {clsErr}", flush=True)

        # Create an ECE heatmap analogous to the accuracy heatmap to visualize calibration issues.
        try:
          # Build matrix for ECE using the same perturbNames and orderedLevelLabels.
          if (perLevelRows and perturbNames and orderedLevelLabels):
            eceMat = np.full((len(perturbNames), len(orderedLevelLabels)), np.nan, dtype=float)
            for row in perLevelRows:
              pName, lvlLabel, _accVal, _samples, eceVal = row
              try:
                i = perturbNames.index(pName)
              except Exception:
                continue
              try:
                j = orderedLevelLabels.index(str(lvlLabel))
              except Exception:
                continue
              try:
                eceMat[i, j] = float(eceVal) if (eceVal is not None) else np.nan
              except Exception:
                eceMat[i, j] = np.nan
            figEce, axEce = plt.subplots(
              figsize=(max(6, len(orderedLevelLabels) * 0.6), max(4, len(perturbNames) * 0.4)))
            cax2 = axEce.imshow(eceMat, aspect="auto", interpolation="nearest", cmap="magma")
            axEce.set_yticks(np.arange(len(perturbNames)))
            axEce.set_yticklabels(perturbNames)
            axEce.set_xticks(np.arange(len(orderedLevelLabels)))
            axEce.set_xticklabels(orderedLevelLabels, rotation=45, ha="right")
            axEce.set_xlabel("Level")
            axEce.set_ylabel("Perturbation")
            axEce.set_title("ECE Heatmap by Perturbation and Level")
            figEce.colorbar(cax2, ax=axEce, label="ECE")
            for i in range(eceMat.shape[0]):
              for j in range(eceMat.shape[1]):
                val = eceMat[i, j]
                if (not np.isnan(val)):
                  axEce.text(j, i, f"{val:.3f}", ha="center", va="center", color="white", fontsize=7)
            ecePath = storeDir / "EceHeatmap.png"
            figEce.tight_layout()
            figEce.savefig(str(ecePath), dpi=getattr(args, "dpi", 300), bbox_inches="tight")
            plt.close(figEce)
            print(f"ECE heatmap saved to: {ecePath}")
        except Exception as eceErr:
          print(f"Warning: Failed to generate ECE heatmap: {eceErr}", flush=True)

        # Generate per-perturbation, per-level confusion matrices and reliability diagrams when data available.
        try:
          # Try to read class names from the report if present, fallback to numeric class labels.
          reportClassNames = report.get("classNames") or report.get("ClassNames") or report.get("classes") or None
          for pEntry in perturbList:
            pName = pEntry.get("perturbation") or pEntry.get("Perturbation")
            levelsReported = pEntry.get("levels") or pEntry.get("Levels") or []
            for lvl in levelsReported:
              lvlLabel = lvl.get("level") or lvl.get("Level")
              # CONFUSION MATRIX: generate if ConfusionMatrix present.
              cmRaw = lvl.get("confusionmatrix") or lvl.get("ConfusionMatrix") or lvl.get("ConfMatrix")
              if (cmRaw is not None):
                try:
                  cmArr = np.array(cmRaw)
                  # Determine class names for display.
                  if (reportClassNames and isinstance(reportClassNames, (list, tuple)) and (
                    len(reportClassNames) == cmArr.shape[0])):
                    classNamesForCm = list(reportClassNames)
                  else:
                    classNamesForCm = [str(i) for i in range(cmArr.shape[0])]
                  # Use PlotConfusionMatrix from utils when available; otherwise draw a simple matplotlib heatmap.
                  try:
                    PlotConfusionMatrix(
                      cmArr,
                      classNamesForCm,
                      normalize=False,
                      roundDigits=3,
                      title=f"Confusion Matrix - {pName} - Level {lvlLabel}",
                      cmap=plt.cm.Blues,
                      display=False,
                      save=True,
                      fileName=str(storeDir / f"{pName}_{lvlLabel}_ConfusionMatrix.pdf"),
                      fontSize=10,
                      annotate=True,
                      figSize=(6, 6),
                      colorbar=True,
                      returnFig=False,
                      dpi=getattr(args, "dpi", 300),
                    )
                  except Exception:
                    # Fallback to simple heatmap save.
                    figCm, axCm = plt.subplots(figsize=(6, 6))
                    im = axCm.imshow(cmArr, interpolation="nearest", cmap=plt.cm.Blues)
                    axCm.set_title(f"Confusion Matrix - {pName} - Level {lvlLabel}")
                    figCm.colorbar(im, ax=axCm)
                    tickMarks = np.arange(len(classNamesForCm))
                    axCm.set_xticks(tickMarks)
                    axCm.set_yticks(tickMarks)
                    axCm.set_xticklabels(classNamesForCm, rotation=45, ha="right")
                    axCm.set_yticklabels(classNamesForCm)
                    # Annotate counts
                    fmt = "d"
                    thresh = cmArr.max() / 2.0 if (cmArr.size > 0) else 0
                    for i in range(cmArr.shape[0]):
                      for j in range(cmArr.shape[1]):
                        axCm.text(j, i, int(cmArr[i, j]), ha="center", va="center",
                                  color=("white" if cmArr[i, j] > thresh else "black"))
                    cmPath = storeDir / f"{pName}_{lvlLabel}_ConfusionMatrix.png"
                    figCm.tight_layout()
                    figCm.savefig(str(cmPath), dpi=getattr(args, "dpi", 300), bbox_inches="tight")
                    plt.close(figCm)
                  print(f"Confusion matrix saved for {pName} level {lvlLabel}")
                except Exception as cmEx:
                  print(f"Warning: Failed to save confusion matrix for {pName} level {lvlLabel}: {cmEx}", flush=True)

              # RELIABILITY DIAGRAM: generate if per-level confidences and correctness are available.
              confidences = lvl.get("confidences") or lvl.get("Confidences") or lvl.get("Confid") or None
              correctness = lvl.get("correctness") or lvl.get("Correctness") or lvl.get("Correct") or lvl.get(
                "TrueCorrect") or None
              # Allow correctness to be represented as true labels and predicted labels optionally.
              if ((confidences is not None) and (correctness is not None) and (len(confidences) == len(correctness))):
                try:
                  confArr = np.array(confidences, dtype=float)
                  corrArr = np.array(correctness, dtype=float)
                  # If correctness looks like labels (not 0/1), attempt to convert to binary correctness by comparing pred vs gt if both provided.
                  if (corrArr.ndim == 1 and set(np.unique(corrArr)) - {0.0, 1.0}):
                    # Not binary; assume it's predictions or labels - can't compute reliability directly.
                    # Skip unless user provides explicit binary correctness vector.
                    pass
                  else:
                    # Compute binned accuracies and mean confidences.
                    bins = np.linspace(0.0, 1.0, 11)
                    binAcc = []
                    binConf = []
                    binCounts = []
                    for iBin in range(len(bins) - 1):
                      lo, hi = bins[iBin], bins[iBin + 1]
                      if (iBin == 0):
                        inBin = (confArr >= lo) & (confArr <= hi)
                      else:
                        inBin = (confArr > lo) & (confArr <= hi)
                      cnt = int(np.sum(inBin))
                      if (cnt == 0):
                        binAcc.append(np.nan)
                        binConf.append(np.nan)
                        binCounts.append(0)
                      else:
                        binAcc.append(float(np.mean(corrArr[inBin].astype(float))))
                        binConf.append(float(np.mean(confArr[inBin])))
                        binCounts.append(cnt)
                    # Plot reliability diagram.
                    figRel, axRel = plt.subplots(figsize=(6, 6))
                    # Plot perfect calibration line.
                    axRel.plot([0, 1], [0, 1], linestyle="--", color="gray")
                    # Plot the binned points and optionally connect.
                    x = [b for b in binConf if (not np.isnan(b))]
                    y = [a for a in binAcc if (not np.isnan(a))]
                    if (len(x) > 0):
                      axRel.plot(x, y, marker="o", linestyle="-", color="tab:blue")
                      axRel.set_xlim(0, 1)
                      axRel.set_ylim(0, 1)
                      axRel.set_xlabel("Mean Confidence")
                      axRel.set_ylabel("Accuracy")
                      axRel.set_title(f"Reliability Diagram - {pName} - Level {lvlLabel}")
                      relPath = storeDir / f"{pName}_{lvlLabel}_Reliability.png"
                      figRel.tight_layout()
                      figRel.savefig(str(relPath), dpi=getattr(args, "dpi", 300), bbox_inches="tight")
                      plt.close(figRel)
                      print(f"Reliability diagram saved for {pName} level {lvlLabel}")
                except Exception as relEx:
                  print(f"Warning: Failed to generate reliability diagram for {pName} level {lvlLabel}: {relEx}",
                        flush=True)
        except Exception:
          # Don't fail the rest of the saving process if per-level diagnostics fail.
          pass

      except Exception:
        # Ignore save errors and continue.
        pass

      # Append overall summary lines to the interpretation text.
      lines.append("")
      lines.append("Overall summary:")
      lines.append(
        f"- Best observed accuracy (baseline): {baseline:.3f}"
      )
      lines.append(
        f"- Average accuracy across all perturbations/levels: {avg:.3f}"
      )
      lines.append(
        f"- Worst observed accuracy: {worst:.3f}"
      )

      # If extended metrics available, add a compact summary to interpretation.
      try:
        # Include overall mCE-like metric when present.
        if (extendedMetrics.get("OverallMce") is not None):
          lines.append(
            f"- mean Corruption Error (mCE-like): "
            f"{extendedMetrics.get('OverallMce'):.3f} (fraction of baseline)"
          )
        # Top-level relative drops.
        rd = extendedMetrics.get("RelativeDropOverall")
        if (rd is not None):
          lines.append(
            f"- Relative drops: baseline-worst={rd.get('BaselineMinusWorst'):.3f}, "
            f"baseline-mean={rd.get('BaselineMinusMean'):.3f}"
          )
      except Exception:
        # Ignore formatting errors and continue.
        pass

      # Per-perturbation detailed section.
      lines.append("")
      lines.append("Per-perturbation details:")
      # Iterate through the earlier-built perturbation summaries.
      for (pname, meanAcc, bestAcc, worstAcc, details) in perturbSummaries:
        # Compute drop from baseline for this perturbation's worst level.
        dropFromBaseline = baseline - worstAcc
        # Append header for this perturbation.
        lines.append(f"\n{pname}:")
        # Append a compact summary line for this perturbation.
        lines.append(
          f"  - mean accuracy: {meanAcc:.3f} | best: {bestAcc:.3f} | "
          f"worst: {worstAcc:.3f}"
        )
        # Append a line describing the maximum drop from baseline as a percentage.
        lines.append(
          f"  - max drop from baseline: {dropFromBaseline * 100:.1f}%"
        )
        # Level-by-level breakdown when details are present.
        for detail in details:
          # Extract level, accuracy, samples and ECE from the level detail dictionary.
          levelVal = detail.get("Level")
          acc = detail.get("Accuracy")
          samples = detail.get("Samples")
          ece = detail.get("ECE")
          # Decide whether to add a low-sample warning.
          sampleNote = "" if (samples >= 30) else " (low sample count - interpret with caution)"
          # Build an ECE note string based on available types.
          eceNote = (
            f" | ECE={ece:.3f}"
            if (isinstance(ece, (int, float)))
            else (f" | ECE={ece}" if (ece is not None) else "")
          )
          # Append a line describing this severity level's accuracy and sample count.
          lines.append(
            f"    - Level {levelVal}: acc={acc:.3f}, samples={samples}{sampleNote}{eceNote}"
          )

        # Add compact per-perturbation metrics if available from extended metrics.
        perpm = next(
          (p for p in extendedMetrics.get("PerPerturbMetrics", []) if p.get("Perturbation") == pname),
          None
        )
        # Append computed metrics to the interpretation when available.
        if perpm is not None:
          try:
            # Append AUC and normalized AUC lines.
            lines.append(
              f"  - AUC (accuracy vs severity): {perpm.get('Auc'):.4f} "
              f"| normalized AUC: {perpm.get('NormAuc'):.4f}"
            )
            # Append mean ECE when present.
            if (perpm.get("MeanEce") is not None):
              lines.append(f"  - mean ECE across levels: {perpm.get('MeanEce'):.4f}")
            # Append mean confidence when present.
            if (perpm.get("MeanConfidence") is not None):
              lines.append(f"  - mean confidence: {perpm.get('MeanConfidence'):.4f}")
            # Append mean latency when present.
            if (perpm.get("MeanLatencyMs") is not None):
              lines.append(f"  - mean latency (ms): {perpm.get('MeanLatencyMs'):.2f}")
          except Exception:
            # Ignore errors while formatting per-perturbation metrics.
            pass

        # Actionable recommendation for this perturbation based on drop magnitude.
        if (dropFromBaseline > 0.15):
          lines.append(
            "  => Recommendation: Large drop observed. Strongly consider adding this perturbation "
            "to training augmentation, use adversarial/robust training, monitor calibration, or ensemble models."
          )
        elif (dropFromBaseline > 0.05):
          lines.append(
            "  => Recommendation: Moderate degradation. Try targeted augmentation, "
            "temperature scaling for calibration, or collect more data at problematic levels."
          )
        else:
          lines.append(
            "  => Recommendation: Model performs reasonably; validate on larger sample sizes "
            "and consider expanding perturbation types."
          )

      # High-level recommendations and next steps.
      lines.append("")
      lines.append("High-level recommendations:")
      # Add tiered advice based on the worst-case drop across perturbations.
      if ((baseline - worst) > 0.15):
        lines.append(
          "- Significant robustness issues detected across tested perturbations (>15% drop). "
          "Prioritize: augmentation with specific perturbations, adversarial/robust training, "
          "evaluation on holdout sets, and model ensembling where appropriate."
        )
      elif ((baseline - worst) > 0.05):
        lines.append(
          "- Moderate robustness variation detected. Consider targeted augmentations, "
          "calibration (e.g., temperature scaling or label smoothing), and gathering "
          "more evaluation samples for weak conditions."
        )
      else:
        lines.append(
          "- Minimal robustness degradation observed. Confirm findings by increasing "
          "sample sizes and testing additional perturbation types (e.g., occlusion, blur, domain shifts)."
        )

      # Notes and cautions to help interpret the results.
      lines.append("")
      lines.append("Notes and cautions:")
      lines.append(
        "- ECE (expected calibration error) values, when present, "
        "indicate how well model confidences match accuracy; high ECE suggests recalibration is needed."
      )
      lines.append(
        "- Small sample sizes per level reduce confidence in the measured accuracy; "
        "aim for >=30 samples per level when possible."
      )
      lines.append(
        "- If making deployment decisions, always re-evaluate accuracy on "
        "your target environment and downstream tasks."
      )

      # Add an explanatory section describing the step and benefits.
      lines.append("")
      lines.append("Interpretation Help:")
      lines.append(
        "- What this step does: Evaluates how model accuracy and calibration change under controlled data "
        "perturbations (for example: noise, brightness shifts, JPEG compression). This helps quantify model "
        "sensitivity to input degradations."
      )
      lines.append(
        "- Why it matters: Understanding robustness highlights failure modes that may occur in deployment "
        "(poor lighting, compression artifacts, sensor noise). Addressing these can reduce unexpected model failures."
      )
      lines.append(
        "- Practical next steps: If large drops are observed for a perturbation, augment training data with "
        "that perturbation, consider robust/adversarial training, or apply calibration techniques like "
        "temperature scaling. Validate any mitigation on a held-out test set before deployment."
      )
      lines.append(
        "- How to use results: Use the per-perturbation and per-level breakdown to prioritize which corruptions "
        "to simulate during training and which to collect more real-world data for."
      )

      # Additional decision-oriented guidance and ranking.
      lines.append("")
      lines.append("Decision guide and ranking:")
      lines.append(
        "- Quick decision thresholds (example): <5% worst-drop=OK for deployment, "
        "5-15%=Moderate (fix before high-risk "
        "deployments), >15%=High risk (mitigate before deployment). "
        "Adjust thresholds to your business risk."
      )
      try:
        # Build a simple ranking of perturbations by max drop from baseline for human prioritization.
        ranked = sorted(perturbSummaries, key=lambda x: (baseline - x[3]), reverse=True)
        # Append ranking header.
        lines.append("- Ranked perturbations by worst-case impact (largest drop first):")
        # Append each perturbation's worst-case information to the interpretation.
        for (pname, meanAcc, bestAcc, worstAcc, details) in ranked:
          # Compute the drop from baseline for reporting.
          drop = baseline - worstAcc
          # Append a line describing the worst-case impact for this perturbation.
          lines.append(
            f"  - {pname}: worst acc={worstAcc:.3f}, "
            f"dropFromBaseline={drop * 100:.1f}%"
          )
        # Add a short recommendation on how to prioritize fixes using this ranking.
        lines.append("")
        lines.append("- Prioritization advice:")
        lines.append(
          "  1) Focus on perturbations at the top of the ranking with large drops and reasonable sample counts. "
          " 2) For moderate drops, prototype lightweight augmentations and recalibrate confidence. "
          " 3) For large drops, prefer stronger interventions (robust training or collecting targeted data)."
        )
      except Exception:
        # Ignore ranking errors.
        pass

      # Save interpretation file.
      with open(interpTxt, "w", encoding="utf-8") as f:
        # Write the joined interpretation lines to disk.
        f.write("\n".join(lines))
      # Announce that the interpretation file was written.
      # Show where the interpretation file was written.
      print(
        f"Interpretation written to: {interpTxt}",
        flush=True
      )

      # Bar chart of accuracies if matplotlib is available.
      try:
        # Iterate each perturbation and create a separate figure combining its levels.
        for perturbEntry in perturbList:
          # Wrap plotting per perturbation so one bad plot won't stop the rest.
          try:
            # Extract the perturbation name.
            pname = perturbEntry.get("perturbation") or perturbEntry.get("Perturbation")
            # Prepare a list to hold tuples of (numericLevelOrNone, labelStr, accuracy).
            levelTuples = []
            # Collect level/accuracy pairs from the report entry.
            for levelEntry in (perturbEntry.get("levels") or perturbEntry.get("Levels") or []):
              # Read the raw level label from the report entry.
              rawLevel = levelEntry.get("level") or levelEntry.get("Level")
              # Read the accuracy value or default to 0.0 when missing (handle both key variants).
              accVal = (levelEntry.get("accuracy") if (levelEntry.get("accuracy") is not None) else
                        (levelEntry.get("Accuracy") if (levelEntry.get("Accuracy") is not None) else 0.0))
              # Try to parse a numeric severity from the raw label when possible.
              try:
                # Convert level to float when it represents a numeric severity.
                numLevel = float(rawLevel)
              except Exception:
                # Use None when the level cannot be parsed as a number.
                numLevel = None
              # Append the parsed tuple (numeric candidate, label, accuracy) for later sorting/plotting.
              levelTuples.append((numLevel, str(rawLevel), float(accVal)))

            # Only create and save a figure when we have data for this perturbation.
            if (not levelTuples):
              # Skip empty perturbation entries.
              continue

            # Sort levels by numeric severity when available, otherwise keep original string order.
            levelTuples = sorted(levelTuples, key=lambda x: (x[0] is None, x[0] if (x[0] is not None) else 0.0, x[1]))
            # Build integer X positions for categorical plotting.
            xPositions = list(range(len(levelTuples)))
            # Extract X labels and Y accuracy values from the sorted tuples.
            xLabels = [t[1] for t in levelTuples]
            yAccs = [t[2] for t in levelTuples]

            # Convert perturbation name to CamelCase for the filename by capitalizing the first character when present.
            pertName = (pname[0].upper() + pname[1:]) if (pname) else "Perturbation"
            # Build figure path using CamelCase perturbation name.
            figPath = storeDir / f"{pertName}_Accuracy.png"

            # Compute a dynamic figure width so many levels don't overlap. Use ints to satisfy type checks.
            figWidth = max(6, int(0.6 * len(levelTuples) + 2))
            figHeight = 4

            # Create matplotlib figure and axes.
            fig, ax = plt.subplots(figsize=(figWidth, figHeight))
            # Draw a bar chart for accuracy per level.
            bars = ax.bar(xPositions, yAccs, color="tab:blue", alpha=0.85)
            # Place xtick labels at the integer positions with rotation for readability.
            ax.set_xticks(xPositions)
            ax.set_xticklabels(xLabels, rotation=45, ha="right")
            # Set X-axis label.
            ax.set_xlabel("Level")
            # Set the Y-axis label.
            ax.set_ylabel("Top-1 Accuracy")
            # Set the plot title to include the perturbation name.
            ax.set_title(f"Robustness Accuracy by Level - {pname}")
            # Add a light grid to the figure for readability on the Y-axis.
            ax.grid(True, linestyle="--", alpha=0.4, axis="y")

            # Choose a sensible Y-axis range based on observed accuracies.
            maxAcc = max(yAccs) if yAccs else 1.0
            # If accuracies look like percentages (>1.5), scale to 0..100 range, otherwise use 0..1.
            isPercent = (maxAcc > 1.5)
            if (isPercent):
              ax.set_ylim(0, max(100.0, maxAcc * 1.05))
            else:
              ax.set_ylim(0.0, 1.0)

            # Annotate each bar with its numeric value for quick interpretation.
            for bar, val in zip(bars, yAccs):
              # Decide label formatting based on whether we're in percent mode.
              if (isPercent):
                lbl = f"{val:.1f}%"
              else:
                lbl = f"{val:.3f}"
              # Position the label slightly above the bar.
              ax.annotate(
                lbl, xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8
              )

            # Tighten layout to avoid clipping and overlap.
            fig.tight_layout()

            # Determine DPI with a safe fallback when args.dpi is not present.
            dpiVal = getattr(args, "dpi", 720)
            # Save the figure to disk with the resolved DPI; convert figPath to string for compatibility.
            fig.savefig(str(figPath), dpi=dpiVal)
            # Close the figure to free resources.
            plt.close(fig)
            # Announce that the per-perturbation figure was written.
            # Show the path to the saved figure.
            print(
              f"Interpretation figure written to: {figPath}"
            )
          except Exception as subE:
            # Warn about this perturbation's individual plotting error and continue.
            print(
              f"WARNING: Could not create figure for perturbation '{perturbEntry.get('perturbation')}'.",
              flush=True
            )
            print(
              f"Reason: {subE}",
              flush=True
            )
      except Exception as e:
        # Warn when plotting fails and include the exception message.
        print(
          "WARNING: Unable to generate interpretation figures.",
          flush=True
        )
        # Provide the underlying exception reason for debugging.
        print(
          f"Reason: {e}",
          flush=True
        )
    except Exception as e:
      # Print top-level errors encountered while processing this run.
      # Notify the user about the run-level error.
      print(
        f"ERROR: {e}",
        flush=True
      )


# Run the main function when executed as a script.
if __name__ == "__main__":
  # Invoke the CamelCase main function.
  main()

  # Usage examples for Step_6_Robustness.py.
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3" --batch 16
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3,10" --batch 16
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3" --batch 16 --maxSamples 100
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3,10,20" --batch 16 --maxSamples 100
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3,10,20" --batch 16 --maxSamples 100
