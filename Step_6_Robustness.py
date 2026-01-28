import numpy as np
from ultralytics import YOLO
from Args import Step6Args
from utils.Utils import SelectWeights
from utils.LoggerConfigurator import ConfigureLogger
from utils.InputValidation import (
  ValidateProject, ValidateDatasetDir, ValidateDPI,
  ValidateMaxSamples, ValidateStep6Perturbations,
  ValidateStep6Levels, ValidateRuns, ValidateCreateStorageDir
)
from HMB.Initializations import SeedEverything
from HMB.PyTorchHelper import EvaluateModelOnPerturbations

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
  dpi = ValidateDPI(args.dpi)
  maxSamples = ValidateMaxSamples(args.maxSamples)
  perturbationsList = ValidateStep6Perturbations(args.perturbations)
  levels = ValidateStep6Levels(args.levels)
  runs, modelPath = ValidateRuns(projectDir, args.model, weightsPath=None, stepName="Step4-MultiTrial")

  for run in runs:
    print("\n" + "=" * 60)
    weights = run if (run.is_file()) else SelectWeights(run)
    if (weights is None):
      print(f"Skipping run (no weights found): {run}")
      continue
    print(f"Using weights file: {weights}")

    # Create storage directory for this run after validation.
    storeDir = ValidateCreateStorageDir(projectDir, run, stepName="Step6-Robustness")

    model = YOLO(str(weights), task="classify", verbose=False)
    print("Model loaded successfully for evaluation.")
    print("Loaded from:", modelPath)

    if (model is None):
      print("ERROR: Failed to load model; skipping this run.")
      continue

    EvaluateModelOnPerturbations(
      model,  # PyTorch model to evaluate.
      run,  # Current run path.
      datasetDir,  # Dataset directory for evaluation.
      storeDir,  # Directory to store evaluation results.
      perturbationsList,  # List of perturbations to apply.
      levels,  # Levels of perturbations to test.
      maxSamples=maxSamples,  # Max samples to evaluate.
      dpi=dpi,  # DPI for saved figures.
      subset="test",  # Dataset subset to evaluate on.
      eps=1e-10,  # Small epsilon for numerical stability.
    )


if __name__ == "__main__":
  main()
