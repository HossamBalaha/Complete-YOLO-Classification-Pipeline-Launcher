import numpy as np
from utils.Utils import *
from utils.LoggerConfigurator import ConfigureLogger
from utils.InputValidation import *
from Args import Step0Args
from HMB.Initializations import SeedEverything
from HMB.DatasetsHelper import GenericImagesDatasetHandler

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step0Args()

  datasetPath = ValidateDatasetDir(args.dataset)
  dpi = ValidateDPI(args.dpi)
  preSplitNames = ValidatePreSplitNames(args.preSplitNames)
  # Determine output path for config file.
  outPath = Path(args.output) if (args.output) else datasetPath / "DatasetConfig.json"

  # Instantiate handler which auto-detects structure and class mappings.
  handler = GenericImagesDatasetHandler(datasetPath, requiredSplits=set(preSplitNames))

  if (handler.DetectPreSplitStructure()):
    print("Detected pre-split dataset structure.")
    print("No splits will be applied during config generation.")
    splits = None
  else:
    splits = ParseSplits(args.splits) if (args.splits) else None
    if (splits is None):
      print("No splits provided, will use default splitting strategy.")
      splits = {"train": 0.70, "val": 0.15, "test": 0.15}
    ValidateSplitsRatios(splits)

  configPath = handler.CreateConfigFile(
    outputPath=outPath,  # Path to write config file to.
    splits=splits,  # Optional dict of splits to use.
    minSamplesPerClass=args.minSamples,  # Minimum samples per class in training
    description=args.description,  # Optional description text.
  )
  print(f"Generated dataset config: {configPath}")
  handler.PrintSummary()

  # Write a short interpretation text for quick consumption.
  interpPath = Path(configPath).parent / "Interpretation.txt"
  configs = handler.GetConfig()
  lines = []
  lines.append(f"Dataset Configuration Interpretation")
  lines.append(f"------------------------------------")
  for k, v in configs.items():
    if (type(configs[k]) == dict):
      for k2, v2 in configs[k].items():
        lines.append(f"{k}.{k2}: {v2}")
    else:
      lines.append(f"{k}: {v}")
  lines.append(f"------------------------------------")
  WriteTextFile(str(interpPath), "\n".join(lines))
  print(f"Interpretation written to: {interpPath}")

  handler.PlotClassDistribution(
    fileName=str(Path(configPath).parent / "ClassDistribution.png"),
    title="Class Distribution",
    save=True,
    display=False,
    fontSize=14,
    dpi=dpi,
  )
  print(f"Class distribution plot saved.")


if __name__ == "__main__":
  main()
