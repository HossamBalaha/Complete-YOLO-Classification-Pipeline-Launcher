#!/usr/bin/env python3
"""Step_0_GenerateConfig.py
Utility to auto-generate a complete dataset config JSON for the pipeline.
"""

from pathlib import Path
import argparse
import json

from GenericDatasetHandler import GenericDatasetHandler


def parseSplits(s: str):
  """Parse split string like 'train=0.8,val=0.1,test=0.1' into a dict."""
  if (not s):
    return None
  result = {}
  for part in s.split(","):
    if ("=" in part):
      k, v = part.split("=", 1)
      try:
        result[k.strip()] = float(v.strip())
      except Exception:
        pass
  return result


def main():
  """Main entrypoint for the Step0 config generator."""
  parser = argparse.ArgumentParser(description="Generate dataset config JSON for the pipeline.")
  parser.add_argument("--dataset", required=True, help="Path to the raw dataset root.")
  parser.add_argument(
    "--output", required=False,
    help="Output config file path. Defaults to <dataset>/DatasetConfig.json."
  )
  parser.add_argument(
    "--splits", required=False,
    help="Comma-separated splits, e.g. train=0.8,val=0.1,test=0.1."
  )
  parser.add_argument("--minSamples", type=int, required=False, help="Minimum samples per class override.")
  parser.add_argument("--description", required=False, help="Optional description/name for the dataset.")
  args = parser.parse_args()

  datasetPath = Path(args.dataset)
  if (not datasetPath.exists()):
    raise SystemExit(f"Dataset path does not exist: {datasetPath}")

  # Instantiate handler which auto-detects structure and class mappings.
  handler = GenericDatasetHandler(datasetPath)

  splits = parseSplits(args.splits) if (args.splits) else None

  outPath = Path(args.output) if (args.output) else None

  # Default output location: <dataset>/Step_0/DatasetConfig.json unless --output provided.
  if (args.output):
    outPath = Path(args.output)
  else:
    step0Dir = datasetPath / "Step0"
    step0Dir.mkdir(parents=True, exist_ok=True)
    outPath = step0Dir / "DatasetConfig.json"

  configPath = handler.CreateConfigFile(
    outputPath=outPath, splits=splits,
    minSamplesPerClass=args.minSamples, description=args.description
  )

  print(f"Generated dataset config: {configPath}")


if (__name__ == "__main__"):
  main()
