from utils.LoggerConfigurator import ConfigureLogger
from HMB.DatasetsHelper import GenericImagesDatasetHandler
from utils.Utils import *
from Args import Step0Args

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  args = Step0Args()

  # Verify dataset path exists.
  datasetPath = Path(args.dataset)
  if (not datasetPath.exists()):
    raise SystemExit(f"Dataset path does not exist: {datasetPath}")

  # Instantiate handler which auto-detects structure and class mappings.
  handler = GenericImagesDatasetHandler(datasetPath)
  # Print a summary of detected structure.
  handler.PrintSummary()

  splits = ParseSplits(args.splits) if (args.splits) else None

  if (args.output):
    outPath = Path(args.output)
  else:
    outPath = datasetPath / "DatasetConfig.json"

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
      "dataset": str(datasetPath),
      "config" : str(configPath)
    }
    lines = [
      f"DatasetConfig generated for: {report['dataset']}",
      f"ConfigFile: {report['config']}",
    ]
    with open(interpPath, "w", encoding="utf-8") as f:
      f.write("\n".join(lines))
    print(f"Interpretation written to: {interpPath}")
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
