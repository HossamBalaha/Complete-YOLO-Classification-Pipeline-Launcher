"""ConfigManager: load and validate JSON/YAML configuration files.

Functions:
- LoadConfig(pathOrDict) -> dict.
- ValidateDatasetConfig(config) -> None (raises ValueError on missing required keys).
"""
import json, yaml
from pathlib import Path


def LoadConfig(pathOrDict):
  """Load configuration from a dict or a JSON/YAML file path.

  Args:
      pathOrDict: dict or path-like to JSON/YAML file.

  Returns:
      dict: loaded configuration mapping.

  Raises:
      FileNotFoundError: if given path does not exist.
      ValueError: if file cannot be parsed.
  """
  if (isinstance(pathOrDict, dict)):
    return pathOrDict
  path = Path(pathOrDict)
  if (not path.exists()):
    raise FileNotFoundError(f"Config file not found: {path}")
  text = path.read_text(encoding="utf-8")
  try:
    return json.loads(text)
  except Exception:
    try:
      return yaml.safe_load(text)
    except Exception as exc:
      raise ValueError(f"Failed to parse config file: {exc}")


def ValidateDatasetConfig(config: dict):
  """Validate keys expected in a dataset config. Raises ValueError on problems.

  The minimal expected keys are: 'datasetFormat' and 'name'.
  """
  if (not isinstance(config, dict)):
    raise ValueError("Config must be a mapping/dict.")
  required = ["datasetFormat", "name"]
  missing = [k for k in required if (k not in config)]
  if (missing):
    raise ValueError(f"Dataset config missing required keys: {missing}")
  return None
