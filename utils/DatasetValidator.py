"""DatasetValidator: quick checks for dataset structure and basic readability.

Functions:
- ValidateDatasetStructure(datasetPath) -> list of issue strings.
"""
from pathlib import Path
from PIL import Image


def ValidateDatasetStructure(datasetPath, minSamplesPerClass: int = 1):
    """Validate basic nested dataset structure and return issues found.

    Args:
        datasetPath: path to dataset root containing train/val/test subfolders.
        minSamplesPerClass: minimal images per class expected in train.

    Returns:
        list[str]: list of issue messages. Empty if no issues found.
    """
    issues = []
    base = Path(datasetPath)
    if (not base.exists()):
        issues.append(f"Dataset path does not exist: {base}")
        return issues
    for split in ("train", "val", "test"):
        splitPath = base / split
        if (not splitPath.exists()):
            issues.append(f"Missing split folder: {split}")
            continue
        classDirs = [d for d in splitPath.iterdir() if d.is_dir()]
        if (len(classDirs) == 0):
            issues.append(f"No class subfolders found under {split}")
            continue
        for classDir in classDirs:
            count = len(list(classDir.glob("*.jpg"))) + len(list(classDir.glob("*.png")))
            if (count < minSamplesPerClass):
                issues.append(f"Too few images in {split}/{classDir.name}: {count} (<{minSamplesPerClass})")
            else:
                # try opening one sample to ensure readability.
                try:
                    sample = next(classDir.glob("*.jpg"), None) or next(classDir.glob("*.png"), None)
                    if (sample is not None):
                        Image.open(sample).verify()
                except Exception:
                    issues.append(f"Unreadable image file in {classDir}")
    return issues
