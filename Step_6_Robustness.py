import numpy as np
import matplotlib.pyplot as plt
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
  else:
    print(f"Using specified model weights file: {modelPath}")
    runs = [modelPath]

  for run in runs:
    print("\n" + "=" * 60)
    weights = SelectWeights(run)
    if (weights is None):
      print(f"Skipping run (no weights found): {run}")
      continue
    print(f"Evaluating robustness for run: {run}")
    modelPath = str(weights)
    # Store under Step6 and name of the run.
    storeDir = projectDir / "Step6" / run.name
    storeDir.mkdir(parents=True, exist_ok=True)
    try:
      reportPath = EvaluateOnPerturbations(
        datasetDir,
        modelPath,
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
      lines = []
      lines.append(f"Robustness Report for dataset: {report.get('dataset')}")
      # Collect stats per perturbation.
      overallAccs = []
      perturbSummaries = []
      for p in report.get("perturbations", []):
        perturbName = p.get("perturbation")
        lvlAccs = []
        lines.append(f"Perturbation: {perturbName}")
        for lvl in p.get("levels", []):
          acc = lvl.get("accuracy") if (lvl.get("accuracy") is not None) else 0.0
          lvlAccs.append(float(acc))
          lines.append(
            f"  Level {lvl.get('level')}: accuracy={acc:.3f}, "
            f"samples={lvl.get('samples')}, "
            f"ece={lvl.get('ece') if (lvl.get('ece') is not None) else 'N/A'}"
          )
        if lvlAccs:
          meanAcc = sum(lvlAccs) / len(lvlAccs)
          worstAcc = min(lvlAccs)
          perturbSummaries.append((perturbName, meanAcc, worstAcc))
          overallAccs.extend(lvlAccs)
      if overallAccs:
        baseline = max(overallAccs)
        avg = sum(overallAccs) / len(overallAccs)
        worst = min(overallAccs)
      else:
        baseline = avg = worst = 0.0
      lines.append("")
      lines.append(
        f"Summary: baseline_best_accuracy={baseline:.3f}, average_accuracy={avg:.3f}, worst_accuracy={worst:.3f}")
      # Recommendations based on observed drops.
      lines.append("")
      lines.append("Recommendations:")
      if ((baseline - worst) > 0.15):
        lines.append(
          "- Significant accuracy drop observed under some perturbations (>15%). "
          "Consider: augmenting training with those perturbations, adversarial/robust training, or model ensembling."
        )
      elif ((baseline - worst) > 0.05):
        lines.append("- Moderate accuracy gap detected. Consider targeted augmentation and calibration improvements.")
      else:
        lines.append(
          "- Model appears relatively robust across tested perturbations. "
          "Consider confirming on larger sample sizes or more perturbation types."
        )
      # Per-perturbation note.
      for name, meanAcc, worstAcc in perturbSummaries:
        lines.append(f"- {name}: mean_acc={meanAcc:.3f}, worst_acc={worstAcc:.3f}.")
      # Save interpretation file.
      with open(interpTxt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
      print(f"Interpretation written to: {interpTxt}")
      # Optional visual: bar chart of accuracies if matplotlib is available.
      try:
        accs = []
        labels = []
        for p in report.get("perturbations", []):
          for lvl in p.get("levels", []):
            labels.append(f"{p.get('perturbation')}:{lvl.get('level')}")
            accs.append(lvl.get("accuracy") if lvl.get("accuracy") is not None else 0.0)
        if accs:
          figPath = storeDir / "Interpretation.png"
          plt.figure(figsize=(8, 4))
          plt.bar(labels, accs, color="tab:blue")
          plt.xticks(rotation=45, ha="right")
          plt.ylabel("Top-1 Accuracy")
          plt.title("Robustness Accuracy by Perturbation and Level")
          plt.tight_layout()
          plt.savefig(figPath, dpi=150)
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
