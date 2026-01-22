import numpy as np
from utils.Utils import *
from utils.LoggerConfigurator import ConfigureLogger
from utils.InputValidation import ValidateDPI
from Args import Step0Args
from HMB.Initializations import SeedEverything
from HMB.DatasetsHelper import GenericImagesDatasetHandler

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step0Args()

  # Verify dataset path exists.
  datasetPath = Path(args.dataset)
  if (not datasetPath.exists()):
    print(f"ERROR: Dataset directory does not exist: {datasetPath}", flush=True)
    sys.exit(1)

  dpi = ValidateDPI(args.dpi)

  # Determine output path for config file.
  if (args.output):
    outPath = Path(args.output)
  else:
    outPath = datasetPath / "DatasetConfig.json"

  # Instantiate handler which auto-detects structure and class mappings.
  handler = GenericImagesDatasetHandler(datasetPath)
  # Print a summary of detected structure.
  handler.PrintSummary()

  splits = ParseSplits(args.splits) if (args.splits) else None
  if (splits is None):
    print("No splits provided, will use default splitting strategy.")
    splits = {
      "train": 0.70,
      "val"  : 0.15,
      "test" : 0.15,
    }

  # Validate splits sum to 1.0.
  total = sum(splits.values())
  if (not np.isclose(total, 1.0)):
    print(f"ERROR: Provided splits do not sum to 1.0 (sum={total}). Provided splits: {splits}", flush=True)
    sys.exit(1)

  configPath = handler.CreateConfigFile(
    outputPath=outPath,  # Path to write config file to.
    splits=splits,  # Optional dict of splits to use.
    minSamplesPerClass=args.minSamples,  # Minimum samples per class in training
    description=args.description,  # Optional description text.
  )
  print(f"Generated dataset config: {configPath}")

  # Write a short interpretation text for quick consumption.
  try:
    interpPath = Path(configPath).parent / "Interpretation.txt"
    report = {
      "dataset"           : str(datasetPath),
      "config"            : str(configPath),
      "splits"            : splits,
      "minSamplesPerClass": args.minSamples,
      "description"       : args.description,
      **handler.CollectSummary(),
    }
    lines = [
      f"DatasetConfig generated for: {report['dataset']}",
      f"ConfigFile: {report['config']}",
      f"Description: {report['description']}",
      f"Splits:",
      f"  " + ", ".join([f"{k}: {v:.2f}" for k, v in report['splits'].items()]),
    ]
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
  except Exception:
    pass


if __name__ == "__main__":
  main()

  # Usage examples for Step_0_GenerateConfig.py:
  # python Step_0_GenerateConfig.py --dataset "PH2 Dataset"
  # python Step_0_GenerateConfig.py --dataset "PH2 Dataset" --output "PH2 Dataset\DatasetConfig.json"
  # python Step_0_GenerateConfig.py --dataset "PH2 Dataset" --output "PH2 Dataset\DatasetConfig.json" --splits "train:0.7,val:0.15,test:0.15"
  # python Step_0_GenerateConfig.py --dataset "PH2 Dataset" --output "PH2 Dataset\DatasetConfig.json" --splits "train:0.7,val:0.15,test:0.15" --minSamples 20
  # python Step_0_GenerateConfig.py --dataset "PH2 Dataset" --output "PH2 Dataset\DatasetConfig.json" --splits "train:0.7,val:0.15,test:0.15" --minSamples 20 --description "PH2 Dermoscopic Image Dataset"
