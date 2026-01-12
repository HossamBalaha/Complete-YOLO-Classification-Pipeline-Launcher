import numpy as np
import matplotlib.pyplot as plt
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step10Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  # Seed reproducibly for this run.
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step10Args()

  stepDir = Path(args.project) / "Step10"
  stepDir.mkdir(parents=True, exist_ok=True)

  if (args.predictions is None):
    print("ERROR: --predictions path is required for fairness analysis.")
    return

  if (not Path(args.predictions).is_file()):
    print(f"ERROR: Predictions CSV file not found: {args.predictions}")
    return

  predPath = Path(args.predictions)
  if (not predPath.exists()):
    print(f"ERROR: Specified predictions CSV does not exist: {predPath}")
    return

  # Compute group-level metrics using deterministic fallback when necessary.
  report = DeterministicGroupMetrics(str(predPath))
  out = stepDir / "FairnessReport.json"
  with open(out, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
  print(f"Fairness report saved to: {out}")

  # Build a detailed interpretation with used configuration and recommended actions.
  interpTxt = stepDir / "Interpretation.txt"
  lines = []
  lines.append(f"Fairness analysis for predictions: {str(predPath)}")
  lines.append("")
  lines.append("Used configuration:")
  lines.append(f"  predictions: {str(predPath)}")
  lines.append(f"  project: {args.project}")
  lines.append("")

  groups = report.get("groups", {})
  if (len(groups) == 0):
    lines.append(
      "No group metrics found in the report. "
      "Ensure predictions CSV contains a 'group' column and 'label' and 'pred' fields."
    )
  else:
    lines.append("Group-level summary:")
    for g, stats in groups.items():
      acc = stats.get("accuracy")
      cnt = stats.get("count")
      lines.append(f"  Group '{g}': accuracy={acc}, count={cnt}")
    lines.append("")

  disparity = report.get("disparity", 0.0)
  lines.append(f"Disparity metric (max difference between groups): {disparity}")
  lines.append("")

  # Add human-friendly meaning of metrics and recommendations.
  lines.append("Interpretation and recommended actions:")
  if (disparity >= 0.1):
    lines.append("  - High disparity detected (>= 0.1). This indicates potential bias or under-representation.")
    lines.append("  - Investigate dataset labeling, subgroup sizes, and class distribution.")
    lines.append(
      "  - Recommended actions: targeted data collection for "
      "low-performing groups, reweighting, or stratified augmentation."
    )
    lines.append("  - Before retraining: perform label QA and sample audits for the worst-performing groups.")
  elif (disparity >= 0.05):
    lines.append(
      "  - Moderate disparity observed (>= 0.05 and < 0.1). "
      "Consider calibration steps and subgroup-specific augmentation."
    )
    lines.append(
      "  - Monitor for systematic annotation errors and run inter-annotator agreement checks where possible."
    )
  else:
    lines.append("  - Low disparity observed (< 0.05). Continue monitoring as more data is collected.")

  lines.append("")
  lines.append("Quality notes:")
  lines.append(
    "  - If any group has very small sample count (< 30), "
    "treat its accuracy estimate as noisy and perform targeted sampling."
  )
  lines.append("  - Consider multi-trial evaluation to estimate variance for fairness metrics.")
  lines.append("")

  # --- Additional: Group ranking, thresholds, and prioritization ---
  try:
    lines.append("")
    lines.append("Group ranking and prioritization:")
    if (groups):
      # Rank groups by accuracy ascending to prioritize interventions for worst-performing groups.
      ranked = sorted(
        groups.items(),
        key=lambda kv: (kv[1].get('accuracy') if kv[1].get('accuracy') is not None else 1.0)
      )
      lines.append("- Ranked groups (worst accuracy first):")
      for g, stats in ranked:
        acc = stats.get('accuracy')
        cnt = stats.get('count')
        lines.append(f"  - {g}: accuracy={acc}, count={cnt}")

      # Decision thresholds for group action.
      lines.append("")
      lines.append("- Suggested thresholds and quick policy:")
      lines.append("  * Disparity >= 0.10: Immediate action. Prioritize data collection and label QA for worst groups.")
      lines.append(
        "  * Disparity 0.05-0.10: Investigate and apply "
        "calibration/augmentation; schedule remediation work."
      )
      lines.append("  * Disparity < 0.05: Monitor and collect more data for small groups before making large changes.")

      # Prioritization checklist for remediation.
      lines.append("")
      lines.append("- Prioritization checklist:")
      lines.append(
        "  1) Audit labels for the top 1-3 worst-performing groups (check for label noise or mapping issues)."
      )
      lines.append("  2) If counts <30 for a group, collect at least 30-50 additional labeled examples before acting.")
      lines.append("  3) Try subgroup-specific augmentation or reweighting and re-evaluate on a held-out split.")
      lines.append("  4) Consider fairness-aware loss weighting or post-hoc calibration for critical applications.")
    else:
      lines.append("- No group data to rank.")
  except Exception:
    pass

  # Save interpretation text file.
  with open(interpTxt, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
  print(f"Interpretation written to: {interpTxt}")

  # Build a machine-readable interpretation and explicit judgment for stakeholders.
  try:
    interpJson = {
      "usedConfig"        : {
        "predictions": str(predPath),
        "project"    : args.project,
      },
      "metrics"           : {
        "disparity" : float(disparity),
        "groupCount": len(groups),
        "perGroup"  : {},
      },
      "judgment"          : None,
      "recommendedActions": [],
      "confidence"        : "low",
    }

    # Populate per-group metrics.
    minCount = None
    for g, stats in groups.items():
      acc = stats.get("accuracy")
      cnt = stats.get("count", 0)
      interpJson["metrics"]["perGroup"][g] = {"accuracy": acc, "count": cnt}
      if (minCount is None) or (cnt < minCount):
        minCount = cnt

    interpJson["metrics"]["minGroupCount"] = int(minCount) if (minCount is not None) else None

    # Derive judgment and recommendations using clear thresholds.
    try:
      if (disparity >= 0.1):
        interpJson["judgment"] = "High disparity: unreliable for deployment without intervention."
        interpJson["recommendedActions"].extend([
          "Perform targeted data collection for under-represented groups.",
          "Run detailed label QA and inter-annotator agreement checks on worst-performing groups.",
          "Consider reweighting losses or subgroup-specific augmentation before retraining.",
          "Do not deploy adapted model into production until disparity is reduced and verified.",
        ])
      elif (disparity >= 0.05):
        interpJson["judgment"] = "Moderate disparity: proceed with caution."
        interpJson["recommendedActions"].extend([
          "Apply calibration and subgroup-specific augmentation.",
          "Run spot-check audits and increase evaluation dataset size for low-count groups.",
          "Consider monitoring closely after any deployment in a phased manner.",
        ])
      else:
        interpJson["judgment"] = "Low disparity: acceptable currently, continue monitoring."
        interpJson["recommendedActions"].extend([
          "Continue routine monitoring and collect more data for small groups.",
          "Schedule periodic re-evaluation as more target data is collected.",
        ])

      # Adjust judgment/notes when small groups exist.
      if (minCount is None) or (minCount < 30):
        interpJson["recommendedActions"].append(
          "Warning: one or more groups have <30 samples. "
          "Treat group-level metrics as noisy and collect more samples."
        )
        # Lower confidence when small groups are present.
        interpJson["confidence"] = "low"
      else:
        interpJson["confidence"] = "high"

    except Exception:
      interpJson["judgment"] = "Unknown: error computing judgment."
      interpJson["recommendedActions"].append("Inspect fairness computation pipeline and input CSV format.")

    interpJsonPath = stepDir / "Interpretation.json"
    with open(interpJsonPath, "w", encoding="utf-8") as f:
      json.dump(interpJson, f, indent=2)
    print(f"Interpretation JSON written to: {interpJsonPath}")
  except Exception:
    pass

  # Write recommendations file for easy scanning by stakeholders.
  try:
    recOut = stepDir / "Recommendations.txt"
    recLines = []
    if (disparity >= 0.1):
      recLines.append(
        "High disparity detected. Execute dataset audits and "
        "collect targeted samples for underperforming groups."
      )
      recLines.append(
        "Perform label QA and consider reweighting or subgroup-specific augmentation before retraining."
      )
    elif (disparity >= 0.05):
      recLines.append(
        "Moderate disparity observed. Schedule a focused review of subgroup performance and calibration."
      )
    else:
      recLines.append(
        "Disparity is low. Continue routine monitoring and extend evaluation when more data is available."
      )
    # Also append the prioritization checklist when groups exist.
    try:
      if groups:
        recLines.append("")
        recLines.append("Prioritization checklist:")
        recLines.append("1) Audit labels for top worst-performing groups.")
        recLines.append("2) Collect additional labeled samples for groups with count <30.")
        recLines.append("3) Run subgroup-specific augmentation experiments on a small validation set.")
    except Exception:
      pass

    with open(recOut, "w", encoding="utf-8") as f:
      f.write("\n".join(recLines))
    print(f"Fairness recommendations written to: {recOut}")
  except Exception:
    pass

  # Save a small interpretation figure showing per-group accuracies.
  try:
    if (plt is not None):
      figPath = stepDir / "Interpretation.png"
      labels = list(groups.keys())
      accs = [groups[g].get("accuracy", 0.0) for g in labels]
      plt.figure(figsize=(6, 3))
      plt.bar(labels, accs, color="tab:purple")
      plt.ylim(0, 1)
      plt.title("Group accuracies")
      plt.tight_layout()
      plt.savefig(figPath, dpi=args.dpi)
      plt.close()
      print(f"Interpretation figure written to: {figPath}")
  except Exception:
    pass

  print("All done.")


if __name__ == "__main__":
  main()

  # Usage examples for Step_10_Fairness.py:
  # python Step_10_Fairness.py --project Test-Experiments/MyProject --predictions Test-Experiments/MyProject/Step_9_Predictions/predictions.csv
  # python Step_10_Fairness.py --project Test-Experiments/MyProject --predictions Test-Experiments/MyProject/Step_9_Predictions/predictions.csv --dpi 200
