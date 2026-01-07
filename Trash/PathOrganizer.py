import shutil
from pathlib import Path


def EnsureStepOutput(baseDir, stepNumber: int, runName: str = None):
  """Ensure a step-specific output folder exists and return its path.

  Args:
      baseDir: base directory where step folders are created. Can be str or Path.
      stepNumber: integer step number.
      runName: optional run name to nest under the step folder.

  Returns:
      pathlib.Path: created directory path.

  Raises:
      ValueError: if stepNumber is not positive.
  """
  basePath = Path(baseDir)
  if ((not isinstance(stepNumber, int)) or (stepNumber <= 0)):
    raise ValueError("`stepNumber` must be a positive integer.")
  stepFolderName = f"Step{stepNumber}"
  if (runName):
    target = basePath / stepFolderName / runName
  else:
    target = basePath / stepFolderName
  target.mkdir(parents=True, exist_ok=True)
  return target


def PromoteBestCheckpoint(runDir: Path, destName: str = "best.pt"):
  """Promote a best checkpoint from runDir/weights to a top-level file under runDir.

  Args:
      runDir: run folder path.
      destName: destination filename to copy to at runDir/destName.

  Returns:
      Path or None: destination path if copied, otherwise None.
  """
  runPath = Path(runDir)
  weightsDir = runPath / "weights"
  if (not weightsDir.exists()):
    return None
  candidates = [
    weightsDir / "best.pt",
    weightsDir / "last.pt",
  ]
  for c in candidates:
    if (c.exists()):
      dest = runPath / destName
      try:
        shutil.copy2(c, dest)
        return dest
      except Exception:
        return None
  # fallback to any .pt under weights.
  for p in weightsDir.glob("*.pt"):
    try:
      dest = runPath / destName
      shutil.copy2(p, dest)
      return dest
    except Exception:
      continue
  return None
