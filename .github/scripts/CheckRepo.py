#!/usr/bin/env python3
"""CI repository structure check.

Validates the pipeline repository's governance surface so a broken link, a
placeholder left behind, or a stray bytecode file fails the build loudly
instead of shipping to the public repository.

Checks:
  1. Required files exist (the root governance files, the model and
     hyperparameter configuration surface, the ReadTheDocs sources, the
     project-site bundle, and the workflow definitions).
  2. Every YAML file that must parse does parse (CITATION.cff, every
     workflow under .github/workflows/, .github/dependabot.yml,
     .github/FUNDING.yml, and the issue templates).
  3. No tracked bytecode (__pycache__/, *.pyc) — .gitignore exists
     precisely so these never enter version control.
  4. No placeholder text ("your-username", "your-repo", "TODO") in the
     markdown governance files.

Usage (from the repository root):

    python .github/scripts/CheckRepo.py
"""

# Import the regular expression module for the placeholder scan.
import re
# Import the path-manipulation module for filesystem checks.
from pathlib import Path

# Resolve the repository root as the parent of the .github folder.
RepoRoot = Path(__file__).resolve().parents[2]

# Define the governance files that must exist in every release.
RequiredFiles = [
  "README.md",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "CODE_OF_CONDUCT.md",
  "SECURITY.md",
  "KNOWN-ISSUES.md",
  "DISCLAIMER.md",
  "IP_NOTICE.md",
  "ATTRIBUTION.md",
  "FEATURE-MATRIX.md",
  "ARCHITECTURE.md",
  "Commands.md",
  "CITATION.cff",
  "LICENCE",
  ".gitignore",
  ".env.example",
  ".lint-warning-budget",
  ".readthedocs.yaml",
  "requirements.txt",
  "ModelsToTest.json",
  "hyperparameters-yolo.json",
  "RunPipeline.sh",
  "RunPipeline.bat",
  "docs/index.html",
  "docs/index.md",
  "docs/getting-started.md",
  "docs/steps.md",
  "docs/step-00.md",
  "docs/step-01.md",
  "docs/step-02.md",
  "docs/step-03.md",
  "docs/step-04.md",
  "docs/step-05.md",
  "docs/step-06.md",
  "docs/step-07.md",
  "docs/step-08.md",
  "docs/step-09.md",
  "docs/step-10.md",
  "docs/step-11.md",
  "docs/step-12.md",
  "docs/step-13.md",
  "docs/step-14.md",
  "docs/configuration.md",
  "docs/outputs.md",
  "docs/resources.md",
  "docs/conf.py",
  "docs/requirements.txt",
  "docs/.nojekyll",
  "docs/robots.txt",
  "docs/sitemap.xml",
  "docs/qr-code.png",
  "scripts/VerifyConfig.py",
  "tools/RunLintBudget.py",
  "tools/PackageRelease.py",
  ".github/FUNDING.yml",
  ".github/dependabot.yml",
  ".github/scripts/CheckRepo.py",
  ".github/workflows/ci.yml",
  ".github/workflows/gh-pages.yml",
  ".github/workflows/release.yml",
  ".github/ISSUE_TEMPLATE/config.yml",
  ".github/ISSUE_TEMPLATE/pipeline-issue.yml",
  ".github/ISSUE_TEMPLATE/documentation-report.yml",
]

# Define the text pattern that must never appear in the governance files.
PlaceholderPattern = re.compile(r"your-username|your-repo-slug|TODO\b|TBD\b")

# Define the markdown files scanned for leftover placeholders.
MarkdownFiles = [
  "README.md",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "DISCLAIMER.md",
  "IP_NOTICE.md",
  "SECURITY.md",
  "KNOWN-ISSUES.md",
  "ATTRIBUTION.md",
  "FEATURE-MATRIX.md",
  "ARCHITECTURE.md",
  "Commands.md",
]


def CollectYamlTargets():
  """Collect every YAML file that must parse cleanly."""
  # Start the list with the citation metadata file.
  yamlTargets = [RepoRoot / "CITATION.cff"]
  # Extend the list with every workflow definition.
  yamlTargets += sorted((RepoRoot / ".github" / "workflows").glob("*.yml"))
  # Extend the list with the bot configuration files.
  yamlTargets += [
    RepoRoot / ".github" / "dependabot.yml",
    RepoRoot / ".github" / "FUNDING.yml",
  ]
  # Extend the list with every issue template definition.
  yamlTargets += sorted((RepoRoot / ".github" / "ISSUE_TEMPLATE").glob("*.yml"))
  # Extend the list with the ReadTheDocs build wiring.
  yamlTargets += [RepoRoot / ".readthedocs.yaml"]
  # Return the collected target list.
  return yamlTargets


def main():
  """Run every governance check and report the failures."""
  # Initialize the problem collector.
  problems = []

  # Check that every required file exists.
  for rel in RequiredFiles:
    if (not (RepoRoot / rel).exists()):
      problems.append(f"missing required file: {rel}")

  # Check that every YAML target parses.
  try:
    # Import the YAML reader for the governance files.
    import yaml
    for target in CollectYamlTargets():
      if (not target.exists()):
        continue
      try:
        # Load the YAML content with the safe reader.
        yaml.safe_load(target.read_text(encoding="utf-8"))
      except Exception as parseError:
        problems.append(f"YAML parse failure in {target.name}: {parseError}")
  except ImportError:
    # Flag the missing reader instead of silently skipping the check.
    problems.append("pyyaml is not installed — the YAML checks did not run")

  # Check that no bytecode is tracked.
  for cacheDir in RepoRoot.rglob("__pycache__"):
    problems.append(f"tracked bytecode directory: {cacheDir.relative_to(RepoRoot)}")
  for pycFile in RepoRoot.rglob("*.pyc"):
    problems.append(f"tracked bytecode file: {pycFile.relative_to(RepoRoot)}")

  # Check the governance markdown files for placeholder text.
  for rel in MarkdownFiles:
    target = RepoRoot / rel
    if (not target.exists()):
      continue
    # Scan the file content for the placeholder pattern.
    match = PlaceholderPattern.search(target.read_text(encoding="utf-8"))
    if (match):
      problems.append(f"placeholder text {match.group(0)!r} in {rel}")

  # Report the collected problems and exit with the matching status.
  if (problems):
    print("Repository check FAILED:")
    for problem in problems:
      print(f"  - {problem}")
    raise SystemExit(1)
  print(f"Repository check passed: {len(RequiredFiles)} required files, YAML surfaces parsed, no placeholders.")


# Execute the governance check when run as a script.
if (__name__ == "__main__"):
  main()
