import numpy as np
import matplotlib.pyplot as plt
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step10Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step10Args()

  stepDir = Path(args.project) / "Step10"
  stepDir.mkdir(parents=True, exist_ok=True)

  if (args.predictions is None):
    print("ERROR: --predictions path is required for fairness analysis.")
    return
  predPath = Path(args.predictions)
  if (not predPath.exists()):
    print(f"ERROR: Specified predictions CSV does not exist: {predPath}")
    return

  report = DeterministicGroupMetrics(str(predPath))
  out = stepDir / "FairnessReport.json"
  with open(out, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
  print(f"Fairness report saved to: {out}")
  # Interpretation.
  interpTxt = stepDir / "Interpretation.txt"
  lines = [f"Fairness report for predictions: {args.predictions}"]
  for g, stats in report.get("groups", {}).items():
    lines.append(f"Group {g}: accuracy={stats.get('accuracy')}, count={stats.get('count')}")
  lines.append(f"Disparity: {report.get('disparity')}")
  with open(interpTxt, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
  print(f"Interpretation written to: {interpTxt}")
  # Additional recommendations.
  try:
    rec = []
    disp = report.get("disparity", 0.0)
    if (disp >= 0.1):
      rec.append(
        "High disparity detected (>0.1). "
        "Investigate dataset labeling, class distribution, and subgroup representation. "
        "Consider targeted data collection or reweighting."
      )
    elif (disp >= 0.05):
      rec.append(
        "Moderate disparity observed. "
        "Review subgroup-specific performance and consider calibration or subgroup-specific augmentation."
      )
    else:
      rec.append(
        "Disparity is low. Continue monitoring on larger test sets and additional subgroups."
      )
    recOut = stepDir / "Recommendations.txt"
    with open(recOut, "w", encoding="utf-8") as f:
      f.write("\n".join(rec))
    print(f"Fairness recommendations written to: {recOut}")
  except Exception:
    pass
  try:
    figPath = stepDir / "Interpretation.png"
    labels = list(report.get("groups", {}).keys())
    accs = [report.get("groups", {})[g]["accuracy"] for g in labels]
    plt.figure(figsize=(6, 3))
    plt.bar(labels, accs, color="tab:purple")
    plt.ylim(0, 1)
    plt.title("Group accuracies")
    plt.tight_layout()
    plt.savefig(figPath, dpi=150)
    plt.close()
    print(f"Interpretation figure written to: {figPath}")
  except Exception:
    pass

  print("All done.")


if __name__ == "__main__":
  main()
