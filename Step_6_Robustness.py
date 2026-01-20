import re
import numpy as np
from datetime import datetime, timezone
from HMB.Initializations import SeedEverything
from Args import Step6Args
from utils.Utils import *
from utils.InputValidation import *
from utils.LoggerConfigurator import ConfigureLogger

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


# Main entry point for robustness evaluation.
def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step6Args()

  # Validate inputs.
  projectDir = ValidateProject(args.project)
  datasetDir = ValidateDatasetDir(args.dataset.strip())
  perturbationsList = ValidateStep6Perturbations(args.perturbations)
  levels = ValidateStep6Levels(args.levels)
  runs, modelPath = ValidateRuns(projectDir, args.model, weightsPath=None, stepName="Step4")

  # Print some context about the run.
  print(f"Dataset directory: {datasetDir}")
  print(f"Project directory: {projectDir}")
  print(f"Perturbations: {perturbationsList}")
  print(f"Levels: {levels}")
  print(f"Number of runs to evaluate: {len(runs)}")

  # Iterate over discovered or specified runs.
  for run in runs[:1]:
    print("\n" + "=" * 60)
    weights = run if (run.is_file()) else SelectWeights(run)
    if (weights is None):
      print(f"Skipping run (no weights found): {run}")
      continue
    print(f"Using weights file: {weights}")

    # Create storage directory for this run after validation.
    storeDir = ValidateCreateStorageDir(projectDir, run, stepName="Step6")

    # Wrap evaluation per run in a try/except to continue on errors.
    try:
      # Run the evaluation across the requested perturbations and levels.
      reportPath = Step6EvaluateOnPerturbations(
        datasetDir,
        str(weights),
        storeDir,
        perturbationsList,
        levels,
        maxSamples=args.maxSamples,
        dpi=getattr(args, "dpi", 300),
      )
      # Announce where the robustness report was saved.
      # Show where the report was saved.
      print(f"Robustness report saved to: {reportPath}")
      report = ReadJsonFile(str(reportPath))

      perturbations = report["Perturbations"]
      baselineRecord = [p for p in perturbations if (p["Perturbation"] == "baseline")]
      if (not baselineRecord):
        raise ValueError("Baseline record not found in robustness report.")
      baselineRecord = baselineRecord[0]["Levels"][0]
      baselineAcc = baselineRecord["Accuracy"]
      robustnessMetrics = report["RobustnessMetrics"]
      overallMCE = robustnessMetrics["OverallMce"]
      relativeDropOverall = robustnessMetrics["RelativeDropOverall"]
      perPerturbMetrics = robustnessMetrics["PerPerturbMetrics"]
      baselineMinusWorst = relativeDropOverall["BaselineMinusWorst"]
      baselineMinusMean = relativeDropOverall["BaselineMinusMean"]
      avg = report["AverageAccuracy"]
      worst = report["WorstAccuracy"]
      perturbSummaries = report["PerturbSummaries"]

      # Build a detailed interpretation report with per-perturbation analysis and actionable guidance.
      lines = [
        "Robustness Interpretation",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",  # UTC timestamp.
        f"Dataset: {report['Dataset']}",  # Dataset name.
        f"Model run: {run.name} | Weights: {str(weights)}",  # Model run and weights.
        "",
        "This report summarizes the robustness evaluation results of the model "
        "across various perturbations and severity levels. It highlights key metrics, "
        "identifies potential weaknesses, and provides actionable recommendations "
        "to improve model robustness.",
        "",
        "Overall summary:",
        f"- Best observed accuracy (baseline): {baselineAcc:.3f}",
        f"- Average accuracy across all perturbations/levels: {avg:.3f}",
        f"- Worst observed accuracy: {worst:.3f}",
        f"- mean Corruption Error (mCE-like): {overallMCE} (fraction of baseline)",
        "- Lower mCE values indicate better robustness; aim for mCE < 0.5 for good robustness.",
        f"- Relative drops: baseline-worst={baselineMinusWorst}, baseline-mean={baselineMinusMean}",
        "",
        "Per-perturbation details:"
      ]

      # Iterate through the earlier-built perturbation summaries.
      for dictRecord in perturbSummaries:
        # Extract perturbation name and level summary details.
        pname = dictRecord["Perturbation"]
        meanAcc = dictRecord["MeanAcc"]
        bestAcc = dictRecord["BestAcc"]
        worstAcc = dictRecord["WorstAcc"]
        details = dictRecord["Details"]
        # Compute drop from baseline for this perturbation's worst level.
        dropFromBaseline = baselineAcc - worstAcc
        # Append header for this perturbation.
        lines.extend([
          f"\n{pname}:",
          f"  - mean accuracy: {meanAcc:.3f} | best: {bestAcc:.3f} | worst: {worstAcc:.3f}",
          f"  - max drop from baseline: {dropFromBaseline * 100:.1f}%"
        ])
        # Level-by-level breakdown when details are present.
        for detail in details:
          # Extract level, accuracy, samples and ECE from the level detail dictionary.
          levelVal = detail["Level"]
          acc = detail["Accuracy"]
          samples = detail["Samples"]
          ece = detail["ECE"]
          # Decide whether to add a low-sample warning.
          sampleNote = "" if (samples >= 30) else " (low sample count - interpret with caution)"
          # Build an ECE note string based on available types.
          eceNote = (
            f" | ECE={ece:.3f}"
            if (isinstance(ece, (int, float)))
            else (f" | ECE={ece}" if (ece is not None) else "")
          )
          # Append a line describing this severity level's accuracy and sample count.
          lines.append(f"    - Level {levelVal}: acc={acc:.3f}, samples={samples}{sampleNote}{eceNote}")

        # Add compact per-perturbation metrics if available from extended metrics.
        perpm = next((p for p in perPerturbMetrics if (p["Perturbation"] == pname)), None)
        # Append computed metrics to the interpretation when available.
        if (perpm is not None):
          try:
            # Append AUC and normalized AUC lines.
            lines.append(
              f"  - AUC (accuracy vs severity): {perpm['AUC']:.4f} | normalized AUC: {perpm['NormAUC']:.4f}"
            )
            # Append mean ECE when present.
            # if (perpm.get("MeanECE") is not None):
            lines.append(f"  - mean ECE across levels: {perpm['MeanEce']:.4f}")
            # Append mean confidence when present.
            #             if (perpm["MeanConfidence"] is not None):
            lines.append(f"  - mean confidence: {perpm['MeanConfidence']:.4f}")
            # Append mean latency when present.
            #             if (perpm.get("MeanDurationSeconds") is not None):
            latencyMs = perpm["MeanDurationSeconds"] * 1000
            lines.append(f"  - mean latency: {latencyMs:.2f} ms")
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
      if ((baselineAcc - worst) > 0.15):
        lines.append(
          "- Significant robustness issues detected across tested perturbations (>15% drop). "
          "Prioritize: augmentation with specific perturbations, adversarial/robust training, "
          "evaluation on holdout sets, and model ensembling where appropriate."
        )
      elif ((baselineAcc - worst) > 0.05):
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

      # Confidence Calibration Insights
      lines.append("")
      lines.append("Confidence Calibration Insights:")
      # Compute average confidence-accuracy gap across non-baseline perturbations
      nonBaselineMetrics = [p for p in perPerturbMetrics if p["Perturbation"] != "baseline"]
      gaps = [p["MeanConfAccGap"] for p in nonBaselineMetrics if (p["MeanConfAccGap"] is not None)]
      if (gaps):
        avgGap = float(np.mean(gaps))
        if (avgGap > 0.05):
          lines.append(
            f"- Model is overconfident under perturbation (mean confidence exceeds accuracy by {avgGap:.3f}).")
          lines.append("  => Consider temperature scaling or recalibration to align confidence with accuracy.")
        elif (avgGap < -0.05):
          lines.append(
            f"- Model is underconfident under perturbation (accuracy exceeds mean confidence by {-avgGap:.3f})."
          )
          lines.append(
            "  => May indicate conservative predictions; consider confidence recalibration or threshold tuning."
          )
        else:
          lines.append(f"- Confidence is well-aligned with accuracy (mean gap: {avgGap:.3f}).")
      else:
        lines.append("- Confidence–accuracy gap data not available.")

      # Brier score insight (if available).
      brierScores = []
      for p in perturbations:
        if (p["Perturbation"] == "baseline"):
          continue
        for lvl in p["Levels"]:
          if "Brier" in lvl and lvl["Brier"] is not None:
            brierScores.append(lvl["Brier"])
      if (brierScores):
        avgBrier = np.mean(brierScores)
        lines.append(f"- Average Brier score across perturbed levels: {avgBrier:.4f} (lower is better).")

      # Classwise Robustness Analysis.
      lines.append("")
      lines.append("Classwise Robustness Analysis:")
      allClassDrops = {}
      for p in nonBaselineMetrics:
        drops = p["ClasswiseDrops"]
        for cls, drop_val in drops.items():
          if (cls not in allClassDrops):
            allClassDrops[cls] = []
          allClassDrops[cls].append(drop_val)

      if (allClassDrops):
        # Compute mean drop per class
        meanDrops = {cls: np.mean(drops) for cls, drops in allClassDrops.items()}
        # Sort by drop (largest first)
        topFragile = sorted(meanDrops.items(), key=lambda x: x[1], reverse=True)[:5]
        lines.append("- Top fragile classes (mean accuracy drop under perturbation):")
        for cls, drop in topFragile:
          lines.append(f"  - Class '{cls}': -{drop:.1%}")
        # Suggest action
        lines.append(
          "  => Recommendation: Inspect misclassifications for these classes, augment training data with "
          "perturbed examples of these classes, or use class-balanced robust training."
        )
      else:
        lines.append("- Classwise robustness data not available (requires per-class predictions).")

      # Notes and cautions to help interpret the results.
      lines.extend([
        # Notes and cautions to help interpret the results.
        "",
        "Notes and cautions:",
        "- ECE (expected calibration error) values, when present, "
        "indicate how well model confidences match accuracy; high ECE suggests recalibration is needed.",
        "- Small sample sizes per level reduce confidence in the measured accuracy; ",
        "aim for >=30 samples per level when possible.",
        "- If making deployment decisions, always re-evaluate accuracy on ",
        "your target environment and downstream tasks.",
        # Add an explanatory section describing the step and benefits.
        "",
        "Interpretation Help:",
        "- What this step does: Evaluates how model accuracy and calibration change under controlled data ",
        "perturbations (for example: noise, brightness shifts, JPEG compression). This helps quantify model ",
        "sensitivity to input degradations.",
        "- Why it matters: Understanding robustness highlights failure modes that may occur in deployment ",
        "(poor lighting, compression artifacts, sensor noise). Addressing these can reduce unexpected model failures.",
        "- Practical next steps: If large drops are observed for a perturbation, augment training data with ",
        "that perturbation, consider robust/adversarial training, or apply calibration techniques like ",
        "temperature scaling. Validate any mitigation on a held-out test set before deployment.",
        "- How to use results: Use the per-perturbation and per-level breakdown to prioritize which corruptions ",
        "to simulate during training and which to collect more real-world data for.",
        # Additional decision-oriented guidance and ranking.
        "",
        "Decision guide and ranking:",
        "- Quick decision thresholds (example): <5% worst-drop=OK for deployment, "
        "5-15%=Moderate (fix before high-risk ",
        "deployments), >15%=High risk (mitigate before deployment). ",
        "Adjust thresholds to your business risk.",
      ])

      # Build a simple ranking of perturbations by max drop from baseline for human prioritization.
      # ranked = sorted(perturbSummaries, key=lambda x: (baselineAcc - x[3]), reverse=True)
      # ranked = sorted(perturbSummaries, key=lambda x: (baselineAcc - (x["WorstAcc"] or 0.0)), reverse=True)
      # Build a simple ranking of perturbations by max drop from baseline.
      ranked = sorted(
        perturbSummaries,
        key=lambda x: baselineAcc - (x["WorstAcc"] if (x["WorstAcc"] is not None) else 0.0),
        reverse=True
      )
      # Append ranking header.
      lines.append("- Ranked perturbations by worst-case impact (largest drop first):")
      # Append each perturbation's worst-case information to the interpretation.
      for dictRecord in ranked:
        # Extract perturbation name and worst accuracy.
        pname = dictRecord["Perturbation"]
        worstAcc = dictRecord["WorstAcc"]
        # Compute the drop from baseline for reporting.
        drop = baselineAcc - worstAcc
        # Append a line describing the worst-case impact for this perturbation.
        lines.append(f"  - {pname}: worst acc={worstAcc:.3f}, dropFromBaseline={drop * 100:.1f}%")
      # Add a short recommendation on how to prioritize fixes using this ranking.
      lines.append("")
      lines.append("- Prioritization advice:")
      lines.append(
        " 1) Focus on perturbations at the top of the ranking with large drops and reasonable sample counts. "
        " 2) For moderate drops, prototype lightweight augmentations and recalibrate confidence. "
        " 3) For large drops, prefer stronger interventions (robust training or collecting targeted data)."
      )

      # Save interpretation file.
      interpTxt = storeDir / "Interpretation.txt"
      with open(interpTxt, "w", encoding="utf-8") as f:
        # Write the joined interpretation lines to disk.
        f.write("\n".join(lines))
      # Announce that the interpretation file was written.
      # Show where the interpretation file was written.
      print(f"Interpretation written to: {interpTxt}")

    except Exception as e:
      # Print top-level errors encountered while processing this run.
      # Notify the user about the run-level error.
      print(f"ERROR: {e}")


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
