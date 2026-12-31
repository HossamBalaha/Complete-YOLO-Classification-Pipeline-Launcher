#!/usr/bin/env python3
"""Deterministic release packaging for the pipeline repository.

Builds a byte-stable ZIP of the repository tree into ReleaseArtifacts/,
excluding version-control internals, CI configuration, bytecode caches,
and the packaging output itself. Two runs of the same tree produce
byte-identical archives (fixed file order, fixed timestamp).

Usage (from the repository root):

    python tools/PackageRelease.py
"""

# Import the ZIP archive module for packaging.
import zipfile
# Import the path-manipulation module for filesystem checks.
from pathlib import Path

# Resolve the repository root as the parent of the tools folder.
RepoRoot = Path(__file__).resolve().parents[1]

# Define the directories excluded from the release archive.
ExcludedDirs = {".git", ".github", "__pycache__", "ReleaseArtifacts", "venv", ".venv"}

# Define the file patterns excluded from the release archive.
ExcludedSuffixes = {".pyc", ".sha256"}


def CollectFiles():
  """Collect every repository file that belongs in the release archive."""
  # Walk the tree and keep the files outside the excluded surfaces.
  collected = []
  for path in sorted(RepoRoot.rglob("*")):
    if (path.is_file()):
      relativeParts = path.relative_to(RepoRoot).parts
      if (any(part in ExcludedDirs for part in relativeParts)):
        continue
      if (path.suffix in ExcludedSuffixes):
        continue
      collected.append(path)
  return collected


def main():
  """Build the deterministic release archive."""
  # Read the release version from the citation file (the single source of truth).
  import re
  cffText = (RepoRoot / "CITATION.cff").read_text(encoding="utf-8")
  match = re.search(r'^version:\s*"?([^"\n]+)"?', cffText, re.M)
  version = match.group(1).strip() if (match) else "unversioned"
  # Prepare the output directory and the archive path.
  outputDir = RepoRoot / "ReleaseArtifacts"
  outputDir.mkdir(exist_ok=True)
  archivePath = outputDir / f"Complete-YOLO-Classification-Pipeline-Launcher_{version}.zip"
  # Build the archive with a fixed entry order and a fixed timestamp.
  with zipfile.ZipFile(archivePath, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in CollectFiles():
      info = zipfile.ZipInfo(path.relative_to(RepoRoot).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
      info.compress_type = zipfile.ZIP_DEFLATED
      info.external_attr = 0o644 << 16
      archive.writestr(info, path.read_bytes())
  print(f"Release archive written: {archivePath} ({len(CollectFiles())} files)")


# Execute the packaging when run as a script.
if (__name__ == "__main__"):
  main()
