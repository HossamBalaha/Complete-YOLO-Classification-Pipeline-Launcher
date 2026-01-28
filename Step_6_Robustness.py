import numpy as np
from HMB.Initializations import SeedEverything
from Args import Step6Args
from utils.Utils import *
from utils.InputValidation import *
from utils.LoggerConfigurator import ConfigureLogger

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def Step6Robustness(datasetDir, levels, perturbationsList, run, storeDir, weights, maxSamples, dpi):
  # Wrap evaluation per run in a try/except to continue on errors.
  try:
    # Run the evaluation across the requested perturbations and levels.
    reportPath = Step6EvaluateOnPerturbations(
      run,
      datasetDir,
      str(weights),
      storeDir,
      perturbationsList,
      levels,
      maxSamples=maxSamples,
      dpi=dpi,
    )

  except Exception as e:
    # Print top-level errors encountered while processing this run.
    # Notify the user about the run-level error.
    print(f"ERROR: {e}")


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
  runs, modelPath = ValidateRuns(projectDir, args.model, weightsPath=None, stepName="Step4")

  # Print some context about the run.
  print(f"Dataset directory: {datasetDir}")
  print(f"Project directory: {projectDir}")
  print(f"Perturbations: {perturbationsList}")
  print(f"Levels: {levels}")
  print(f"Number of runs to evaluate: {len(runs)}")

  # Iterate over discovered or specified runs.
  for run in runs:
    print("\n" + "=" * 60)
    weights = run if (run.is_file()) else SelectWeights(run)
    if (weights is None):
      print(f"Skipping run (no weights found): {run}")
      continue
    print(f"Using weights file: {weights}")

    # Create storage directory for this run after validation.
    storeDir = ValidateCreateStorageDir(projectDir, run, stepName="Step6-Robustness")

    Step6EvaluateOnPerturbations(
      run,
      datasetDir,
      str(weights),
      storeDir,
      perturbationsList,
      levels,
      maxSamples=maxSamples,
      dpi=dpi,
    )


if __name__ == "__main__":
  main()
