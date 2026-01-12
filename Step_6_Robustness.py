import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timezone
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step6Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step6Args()

  datasetDir = Path(args.dataset)
  projectDir = Path(args.project)
  perturbations = [p.strip() for p in args.perturbations.split(",") if (p.strip())]
  levels = [float(x) for x in args.levels.split(",") if (x.strip())]

  if (not datasetDir.exists()):
    print(f"ERROR: Specified dataset directory does not exist: {datasetDir}")
    return
  if (not projectDir.exists()):
    print(f"ERROR: Specified project directory does not exist: {projectDir}")
    return
  if (not perturbations):
    print("ERROR: No perturbations specified.")
    return
  if (not levels):
    print("ERROR: No perturbation levels specified.")
    return

  print(f"Dataset directory: {datasetDir}")
  print(f"Project directory: {projectDir}")
  print(f"Perturbations: {perturbations}")
  print(f"Levels: {levels}")

  modelPath = Path(args.model) if args.model else None
  if (modelPath is None or not modelPath.exists()):
    print(f"Warning: Specified model weights file does not exist: {modelPath}")
    print("Attempting to work on all runs under the project directory instead.")
    runs = DiscoverRunDirs(projectDir / "Step1", subset="all")
    print(f"Found {len(runs)} run(s) under project directory.")
  elif (modelPath.is_file()):
    print(f"Using specified model weights file: {modelPath}")
    runs = [modelPath]
  else:
    print(f"Using specified run directory: {modelPath}")
    runs = [modelPath]

  for run in runs:
    print("\n" + "=" * 60)
    if (run.is_file()):
      print(f"Processing specified model file: {run}", flush=True)
      weights = run
    else:
      print(f"Processing run directory: {run}", flush=True)
      weights = SelectWeights(run)
    if (weights is None):
      print(f"Skipping run (no weights found): {run}")
      continue
    print(f"Evaluating robustness for run: {run}")
    runModelPath = str(weights)

    # Store under Step6 and name of the run.
    if (modelPath is None):
      storeDir = projectDir / "Step6" / run.name
    elif (modelPath.is_file()):
      # Experiment_BS32/Step1/Tuning/yolov8s-cls_VeryLowLR/weights/best.pt
      # We want: yolov8s-cls_VeryLowLR
      # Another example:
      # Experiment_BS32/Step4/Trial_009/training/weights/best.pt
      # We want: Trial_009
      temp = run
      while ("weights" in temp.name or "training" in temp.name or temp.name.endswith(".pt")):
        temp = temp.parent
      storeDir = projectDir / "Step5" / temp.name
    else:
      storeDir = projectDir / "Step6" / run.name
    storeDir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory for this run: {storeDir}", flush=True)

    try:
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
      print(f"Robustness report saved to: {reportPath}")
      # Write an enhanced textual interpretation with recommendations.
      interpTxt = storeDir / "Interpretation.txt"
      with open(reportPath, "r", encoding="utf-8") as f:
        report = json.load(f)

      # Build a detailed interpretation report with per-perturbation analysis and actionable guidance.
      lines = []
      lines.append("Robustness Interpretation")
      lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
      lines.append(f"Dataset: {report.get('dataset')}")
      lines.append(f"Model run: {run.name} | Weights: {runModelPath}")
      lines.append("")

      # Collect overall and per-perturbation stats.
      overallAccs = []
      perturbSummaries = []
      perPerturbDetails = []
      for perturbEntry in report.get("perturbations", []):
        perturbName = perturbEntry.get("perturbation")
        levelAccs = []
        levelSamples = []
        levelEces = []
        levelDetails = []
        for levelEntry in perturbEntry.get("levels", []):
          acc = levelEntry.get("accuracy") if (levelEntry.get("accuracy") is not None) else 0.0
          samples = levelEntry.get("samples") or 0
          ece = levelEntry.get("ece") if (levelEntry.get("ece") is not None) else None
          levelAccs.append(float(acc))
          levelSamples.append(int(samples))
          if (ece is not None):
            try:
              levelEces.append(float(ece))
            except Exception:
              pass
          levelDetails.append({
            "level"   : levelEntry.get("level"),
            "accuracy": float(acc),
            "samples" : int(samples),
            "ece"     : ece
          })
        if (levelAccs):
          meanAcc = sum(levelAccs) / len(levelAccs)
          bestAcc = max(levelAccs)
          worstAcc = min(levelAccs)
          # Record per-perturbation info for later summary and recommendations.
          perturbSummaries.append((perturbName, meanAcc, bestAcc, worstAcc, levelDetails))
          overallAccs.extend(levelAccs)

      # Baseline and overall numbers.
      if (overallAccs):
        baseline = max(overallAccs)
        avg = sum(overallAccs) / len(overallAccs)
        worst = min(overallAccs)
      else:
        baseline = avg = worst = 0.0

      lines.append("")
      lines.append("Overall summary:")
      lines.append(f"- Best observed accuracy (baseline): {baseline:.3f}")
      lines.append(f"- Average accuracy across all perturbations/levels: {avg:.3f}")
      lines.append(f"- Worst observed accuracy: {worst:.3f}")

      # Per-perturbation detailed section.
      lines.append("")
      lines.append("Per-perturbation details:")
      for (pname, meanAcc, bestAcc, worstAcc, details) in perturbSummaries:
        dropFromBaseline = baseline - worstAcc
        lines.append(f"\n{pname}:")
        lines.append(f"  - mean accuracy: {meanAcc:.3f} | best: {bestAcc:.3f} | worst: {worstAcc:.3f}")
        lines.append(f"  - max drop from baseline: {dropFromBaseline * 100:.1f}%")
        # Level-by-level breakdown.
        for detail in details:
          levelVal = detail.get("level")
          acc = detail.get("accuracy")
          samples = detail.get("samples")
          ece = detail.get("ece")
          sampleNote = "" if (samples >= 30) else " (low sample count - interpret with caution)"
          eceNote = (
            f" | ece={ece:.3f}"
            if (isinstance(ece, (int, float)))
            else (f" | ece={ece}" if (ece is not None) else "")
          )
          lines.append(f"    - Level {levelVal}: acc={acc:.3f}, samples={samples}{sampleNote}{eceNote}")

        # Actionable recommendation for this perturbation.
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

      # --- Additional decision-oriented guidance and ranking ---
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
        lines.append("- Ranked perturbations by worst-case impact (largest drop first):")
        for (pname, meanAcc, bestAcc, worstAcc, details) in ranked:
          drop = baseline - worstAcc
          lines.append(f"  - {pname}: worst acc={worstAcc:.3f}, dropFromBaseline={drop * 100:.1f}%")
        # Add a short recommendation on how to prioritize fixes using this ranking.
        lines.append("")
        lines.append("- Prioritization advice:")
        lines.append(
          "  1) Focus on perturbations at the top of the ranking with large drops and reasonable sample counts. "
          " 2) For moderate drops, prototype lightweight augmentations and recalibrate confidence. "
          "3) For large drops, prefer stronger interventions (robust training or collecting targeted data)."
        )
      except Exception:
        pass

      # Save interpretation file.
      with open(interpTxt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
      print(f"Interpretation written to: {interpTxt}")

      # Bar chart of accuracies if matplotlib is available.
      try:
        accs = []
        labels = []
        for perturbEntry in report.get("perturbations", []):
          for levelEntry in perturbEntry.get("levels", []):
            labels.append(f"{perturbEntry.get('perturbation')}:{levelEntry.get('level')}")
            accs.append(levelEntry.get("accuracy") if (levelEntry.get("accuracy") is not None) else 0.0)
        if (accs):
          figPath = storeDir / "Interpretation.png"
          plt.figure(figsize=(8, 4))
          plt.bar(labels, accs, color="tab:blue")
          plt.xticks(rotation=45, ha="right")
          plt.ylabel("Top-1 Accuracy")
          plt.title("Robustness Accuracy by Perturbation and Level")
          plt.tight_layout()
          plt.savefig(figPath, dpi=args.dpi)
          plt.close()
          print(f"Interpretation figure written to: {figPath}")
      except Exception:
        pass
    except Exception as e:
      print(f"ERROR: {e}")


if __name__ == "__main__":
  main()

  # Usage examples for Step_6_Robustness.py:
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3" --batch 16
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3,10" --batch 16
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3" --batch 16 --maxSamples 100
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3,10,20" --batch 16 --maxSamples 100
  # python Step_6_Robustness.py --dataset "PH2-YOLO" --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --perturbations "gaussian,brightness,jpeg" --levels "0.1,0.2,0.3,10,20" --batch 16 --maxSamples 100
