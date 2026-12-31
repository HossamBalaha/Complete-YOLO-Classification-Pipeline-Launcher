#!/usr/bin/env python3
"""Configuration validation for the pipeline's model, hyperparameter, and dataset catalogs.

Validates the shipped configuration files without importing the heavy
training stack (torch, ultralytics, HMB): the model identifiers in
ModelsToTest.json are checked against the classification catalog embedded
in utils/SimpleUtils.py (parsed with ast, not imported), every
hyperparameter entry in hyperparameters-yolo.json must carry the required
keys with sane types, and the three dataset_config_*.json fixtures are
checked against the DatasetConfig.json contract Step 0 emits and Step 1
consumes (the required keys, the class/mapping consistency, and the split
shares).

Usage (from the repository root):

    python scripts/VerifyConfig.py
"""

# Import the abstract syntax tree module for catalog extraction.
import ast
# Import the JSON reader for the configuration files.
import json
# Import the path-manipulation module for filesystem checks.
from pathlib import Path

# Resolve the repository root as the parent of the scripts folder.
RepoRoot = Path(__file__).resolve().parents[1]

# Define the keys every hyperparameter entry must carry.
RequiredHparamKeys = [
  "name", "active", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "batch",
  "degrees", "translate", "scale", "shear", "hsv_h", "hsv_s", "hsv_v", "flipud",
  "fliplr", "mosaic", "mixup",
]

# Define the dataset-config fixtures shipped as worked examples of the Step 0 output.
DatasetConfigFiles = [
  "dataset_config_template.json",
  "dataset_config_ct_scan.json",
  "dataset_config_iq_othnccd.json",
]

# Define the keys every dataset-config fixture must carry.
RequiredDatasetConfigKeys = [
  "name", "description", "datasetFormat", "classes", "classMappings", "splits",
]


def ExtractCatalog():
  """Extract the classification model registry from utils/SimpleUtils.py via ast."""
  # Parse the utils module without importing its heavy dependencies.
  tree = ast.parse((RepoRoot / "utils" / "SimpleUtils.py").read_text(encoding="utf-8"))
  # Walk the top-level assignments for the registry and the sweep.
  registry, sweep = None, None
  for node in tree.body:
    if (isinstance(node, ast.Assign)):
      for target in node.targets:
        if (getattr(target, "id", "") == "YOLO_CLASSIFICATION_MODEL_REGISTRY"):
          registry = node.value
        if (getattr(target, "id", "") == "DEFAULT_YOLO_MODELS_SWEEP"):
          sweep = node.value
  # Fail loudly when the registry is absent.
  assert (registry is not None), "YOLO_CLASSIFICATION_MODEL_REGISTRY not found in utils/SimpleUtils.py"
  # Collect the catalog: every pretrained weight and every scratch YAML across generations.
  catalog = set()
  for generation in registry.values:
    for key, value in zip(generation.keys, generation.values):
      keyName = key.value if (hasattr(key, "value")) else None
      if (keyName in ("PretrainedWeights", "ScratchYamlOnly")):
        for element in value.elts:
          catalog.add(element.value)
  # Collect the sweep entries, unwrapping starred expressions to the underlying registry keys.
  sweepNames = []
  if (sweep is not None):
    for element in sweep.elts:
      # Unwrap the starred form (*YOLO_CLASSIFICATION_MODEL_REGISTRY["YOLO26"]["PretrainedWeights"]).
      if (isinstance(element, ast.Starred)):
        node = element.value
        # Extract the trailing two subscript keys (generation name and column name) as strings.
        keys = []
        while (isinstance(node, ast.Subscript)):
          try:
            keys.append(node.slice.value)
          except Exception:
            keys.append(str(node.slice))
          node = node.value
        generationName, columnName = keys[-2], keys[-1]
        # Recover the literal lists from the registry node by generation and column name.
        for generation in registry.values:
          genKey = generation.keys[0].value
          if (genKey == generationName):
            for key, value in zip(generation.keys, generation.values):
              if (key.value == columnName):
                sweepNames.extend([e.value for e in value.elts])
      else:
        sweepNames.append(element.value)
  return catalog, sweepNames


def ValidateDatasetConfigs(problems):
  """Validate the shipped dataset-config fixtures against the Step 0 output contract."""
  # Iterate every shipped fixture and check its structural contract.
  for fileName in DatasetConfigFiles:
    # Load the fixture with a guarded parse so a broken file reports as a problem.
    try:
      config = json.loads((RepoRoot / fileName).read_text(encoding="utf-8"))
    except Exception as parseError:
      problems.append(f"{fileName} does not parse as JSON: {parseError}")
      continue
    # Every required key must be present.
    missingKeys = [key for key in RequiredDatasetConfigKeys if (key not in config)]
    if (missingKeys):
      problems.append(f"{fileName} missing keys: {missingKeys}")
      continue
    # The class list must be a non-empty list of non-empty strings.
    classes = config["classes"]
    if (not isinstance(classes, list) or (not classes) or any(((not isinstance(c, str)) or (not c)) for c in classes)):
      problems.append(f"{fileName} carries no usable classes list")
      continue
    # The class mappings must map every folder onto a declared class.
    classMappings = config["classMappings"]
    if (not isinstance(classMappings, dict) or (not classMappings)):
      problems.append(f"{fileName} carries no usable classMappings")
    else:
      # Collect the mapping targets that fall outside the declared class list.
      unknownTargets = sorted(set(classMappings.values()) - set(classes))
      if (unknownTargets):
        problems.append(f"{fileName} maps folders onto undeclared classes: {unknownTargets}")
    # The splits must carry the three standard shares and sum to one.
    splits = config["splits"]
    if (not isinstance(splits, dict) or (not {"train", "val", "test"}.issubset(splits))):
      problems.append(f"{fileName} splits must carry train/val/test shares")
    else:
      try:
        # Sum the three split shares as floats for the ratio check.
        totalShare = float(splits["train"]) + float(splits["val"]) + float(splits["test"])
        if (abs(totalShare - 1.0) > 1e-6):
          problems.append(f"{fileName} splits sum to {totalShare}, not 1.0")
      except Exception:
        problems.append(f"{fileName} splits are not numeric")


def main():
  """Validate the model list, the hyperparameter sets, and the dataset-config fixtures."""
  # Initialize the problem collector.
  problems = []

  # Extract the catalog from the utils source.
  catalog, sweepNames = ExtractCatalog()

  # Load the shipped model list.
  models = json.loads((RepoRoot / "ModelsToTest.json").read_text(encoding="utf-8"))
  # Every shipped entry must be covered by the registry catalog.
  for modelName in models:
    if (modelName not in catalog):
      problems.append(f"ModelsToTest.json entry outside the catalog: {modelName}")
  # Every sweep entry must be covered by the catalog too.
  for sweepName in sweepNames:
    if (sweepName not in catalog):
      problems.append(f"DEFAULT_YOLO_MODELS_SWEEP entry outside the catalog: {sweepName}")
  # The shipped list must contain the full default sweep.
  for sweepName in sweepNames:
    if (sweepName not in models):
      problems.append(f"ModelsToTest.json is missing the sweep entry: {sweepName}")

  # Load the shipped hyperparameter sets.
  hparams = json.loads((RepoRoot / "hyperparameters-yolo.json").read_text(encoding="utf-8"))
  # Every entry must carry the required keys.
  for index, entry in enumerate(hparams):
    missingKeys = [key for key in RequiredHparamKeys if (key not in entry)]
    if (missingKeys):
      problems.append(f"hyperparameters entry #{index} missing keys: {missingKeys}")
    # The name must be a non-empty string.
    if (not isinstance(entry.get("name", ""), str) or (not entry.get("name"))):
      problems.append(f"hyperparameters entry #{index} has no usable name")
    # Exactly one entry should be active for the default tuning behavior.
  activeCount = sum(1 for entry in hparams if (entry.get("active") is True))
  if (activeCount == 0):
    problems.append("hyperparameters file marks no set active — the default tuning sweep would be empty")

  # Validate the shipped dataset-config fixtures against the Step 0 output contract.
  ValidateDatasetConfigs(problems)

  # Report the collected problems and exit with the matching status.
  if (problems):
    print("Configuration check FAILED:")
    for problem in problems:
      print(f"  - {problem}")
    raise SystemExit(1)
  print(
    f"Configuration check passed: {len(models)} model entries validated against the catalog; {len(hparams)} hyperparameter sets carry the required keys ({activeCount} active); {len(DatasetConfigFiles)} dataset-config fixtures match the Step 0 contract.")


# Execute the configuration check when run as a script.
if (__name__ == "__main__"):
  main()
