import numpy as np
import matplotlib.pyplot as plt
from HMB.Initializations import SeedEverything
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step8Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step8Args()

  unlabeledPath = Path(args.unlabeled)
  if (not unlabeledPath.exists()):
    print(f"ERROR: Specified unlabeled path does not exist: {unlabeledPath}")
    return

  allImages = [
    p
    for p in Path(unlabeledPath).rglob("*")
    if (p.is_file() and (p.suffix.lower() in IMAGE_SUFFIXES))
  ]
  print(f"Found {len(allImages)} unlabeled image(s) under: {unlabeledPath}")
  if (len(allImages) == 0):
    print("ERROR: No unlabeled images found; aborting active learning process.")
    return

  projectDir = Path(args.project)
  if (not projectDir.exists()):
    print(f"ERROR: Specified project directory does not exist: {projectDir}")
    return

  if (not allImages):
    print(f"No unlabeled images found under: {unlabeledPath}")
    return

  # Determine runs to operate on. If a specific model file was provided and exists, use it.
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
    print(f"Active learning run for model: {weights}")

    stepDir = projectDir / f"Step8" / run.name
    stepDir.mkdir(parents=True, exist_ok=True)

    pool = list(allImages)
    labeledCounts = []
    for it in range(args.iterations):
      selected = SelectUncertainSamples(str(weights), pool, k=args.batch, batchSize=args.selectBatchSize)
      labels = SimulateLabeling(selected, numClasses=args.numClasses)
      outFile = stepDir / f"Iteration_{it + 1}_Labels.json"
      with open(outFile, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)
      print(f"Iteration {it + 1}: labeled {len(labels)} samples -> {outFile}")
      labeledCounts.append(len(labels))
      pool = [p for p in pool if p not in selected]

    # Write interpretation.
    interpTxt = stepDir / "Interpretation.txt"
    lines = [f"Active Learning run. iterations={args.iterations}, batch={args.batch}"]
    totalPool = len(allImages)
    cumulative = 0
    for i, c in enumerate(labeledCounts):
      cumulative += c
      pct = (cumulative / totalPool) * 100 if totalPool > 0 else 0.0
      lines.append(f"Iteration {i + 1}: labeled {c} samples (cumulative {cumulative}, {pct:.1f}% of pool)")
    with open(interpTxt, "w", encoding="utf-8") as f:
      f.write("\n".join(lines))
    print(f"Interpretation written to: {interpTxt}")
    try:
      figPath = stepDir / "Interpretation.png"
      plt.figure(figsize=(6, 3))
      plt.bar([f"it{i + 1}" for i in range(len(labeledCounts))], labeledCounts, color="tab:green")
      plt.title("Labeled samples per iteration")
      plt.tight_layout()
      plt.savefig(figPath, dpi=150)
      plt.close()
      print(f"Interpretation figure written to: {figPath}")
    except Exception:
      pass

    # Recommendations: simple heuristics based on how fast pool shrinks.
    try:
      recLines = []
      if totalPool == 0:
        recLines.append("No unlabeled samples were found; verify the unlabeled path.")
      else:
        if (cumulative / totalPool) > 0.5:
          recLines.append(
            "Over 50% of the pool was labeled during these iterations. "
            "Consider reducing batch size or increasing model confidence threshold to prioritize high-uncertainty samples."
          )
        else:
          recLines.append(
            "Less than 50% of the pool was labeled; "
            "consider increasing iterations or batch size if labeling budget allows."
          )
        recLines.append(
          "If using the model for selection, consider mixing uncertainty sampling "
          "with diversity (clustering) to avoid redundant samples."
        )
        recLines.append(
          "Validate newly labeled samples on a small held-out set before retraining at scale."
        )
      recOut = stepDir / "Recommendations.txt"
      with open(recOut, "w", encoding="utf-8") as f:
        f.write("\n".join(recLines))
      print(f"Recommendations written to: {recOut}")
    except Exception:
      pass
    print(f"Active learning run for {run} complete.")

  print("All done.")


if __name__ == "__main__":
  main()

  # Usage examples for Step_8_ActiveLearning.py:
  # python Step_8_ActiveLearning.py --project "Test" --unlabeled "UnlabeledData" --iterations 3 --batch 5 --numClasses 2
  # python Step_8_ActiveLearning.py --project "Test" --model "Test/Step1/yolov8m-cls_LightAug/best.pt" --unlabeled "UnlabeledData" --iterations 4 --batch 10 --numClasses 3 --selectBatchSize 8
#   # python Step_8_ActiveLearning.py --project "Test" --model "Test/Step1/yolov8m-cls_LightAug/best.pt" --unlabeled "UnlabeledData" --iterations 2 --batch 20 --numClasses 2
