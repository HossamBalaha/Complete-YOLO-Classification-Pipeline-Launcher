#!/usr/bin/env python3
"""CI repository structure check.

Validates the pipeline repository's governance surface so a broken link, a
placeholder left behind, or a stray bytecode file fails the build loudly
instead of shipping to the public repository.

Checks:
  1. Required files exist (the root governance files, the 15 step scripts
     and the shared argument surface, the shared utils and the test suite,
     the per-step reference READMEs, the model, hyperparameter, and
     dataset configuration surface, the ReadTheDocs sources, the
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

# Define the files that must exist in every release.
RequiredFiles = [
  # The root governance files.
  "README.md",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "CODE_OF_CONDUCT.md",
  "SECURITY.md",
  "UPDATES.md",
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
  "robots.txt",
  # The step scripts (the whole engine) and the shared argument surface.
  "Args.py",
  "Step_0_GenerateConfig.py",
  "Step_1_Train.py",
  "Step_2_Evaluate.py",
  "Step_3_Visualize.py",
  "Step_4_MultiTrial.py",
  "Step_5_Explainability.py",
  "Step_6_Robustness.py",
  "Step_7_Compression.py",
  "Step_8_ActiveLearning.py",
  "Step_9_DomainAdaptation.py",
  "Step_10_FairnessX.py",
  "Step_11_DriftDetection.py",
  "Step_12_ModelCalibration.py",
  "Step_13_FederatedLearning_and_Privacy.py",
  "Step_14_ContinualLearning.py",
  # The shared code and the test suite.
  "utils/__init__.py",
  "utils/Utils.py",
  "utils/SimpleUtils.py",
  "utils/InputValidation.py",
  "utils/LoggerConfigurator.py",
  "tests/__init__.py",
  "tests/Test_Utils.py",
  "tests/TestPipeline.py",
  "pytest.ini",
  # The per-step reference READMEs shipped beside the scripts.
  "READMEs/README_Step0.md",
  "READMEs/README_Step1.md",
  "READMEs/README_Step2.md",
  "READMEs/README_Step3.md",
  "READMEs/README_Step4.md",
  "READMEs/README_Step5.md",
  "READMEs/README_Step6.md",
  "READMEs/README_Step7.md",
  "READMEs/README_Step8.md",
  "READMEs/README_Step9.md",
  "READMEs/README_Step10.md",
  "READMEs/README_Step11.md",
  "READMEs/README_Step12.md",
  "READMEs/README_Step13.md",
  "READMEs/README_Step14.md",
  "READMEs/README_Suggestions.md",
  # The model, hyperparameter, and dataset configuration surface.
  "ModelsToTest.json",
  "hyperparameters-yolo.json",
  "dataset_config_template.json",
  "dataset_config_ct_scan.json",
  "dataset_config_iq_othnccd.json",
  # The launchers.
  "RunPipeline.sh",
  "RunPipeline.bat",
  # The ReadTheDocs sources and the project-site bundle.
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
  # The tooling and the repository automation.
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

# Exempt the updates tracker from the placeholder scan because it legitimately holds TBD markers.
PlaceholderExempt = {"UPDATES.md"}

# Define the markdown files scanned for leftover placeholders.
MarkdownFiles = [
  "README.md",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "DISCLAIMER.md",
  "IP_NOTICE.md",
  "SECURITY.md",
  "UPDATES.md",
  "KNOWN-ISSUES.md",
  "ATTRIBUTION.md",
  "FEATURE-MATRIX.md",
  "ARCHITECTURE.md",
  "Commands.md",
  "READMEs/README_Step0.md",
  "READMEs/README_Step1.md",
  "READMEs/README_Step2.md",
  "READMEs/README_Step3.md",
  "READMEs/README_Step4.md",
  "READMEs/README_Step5.md",
  "READMEs/README_Step6.md",
  "READMEs/README_Step7.md",
  "READMEs/README_Step8.md",
  "READMEs/README_Step9.md",
  "READMEs/README_Step10.md",
  "READMEs/README_Step11.md",
  "READMEs/README_Step12.md",
  "READMEs/README_Step13.md",
  "READMEs/README_Step14.md",
  "READMEs/README_Suggestions.md",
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

  # Track whether the YAML parse checks actually ran for the final status line.
  yamlChecked = False

  # Parse every YAML target when the YAML reader is installed.
  try:
    # Import the YAML parser provided by the CI job's pip install.
    import yaml
  except ImportError:
    # Announce the skip when the parser is unavailable instead of failing a check the caller can fix with one pip install.
    print("PyYAML not installed — skipping YAML parse checks.")
  else:
    # Record that the YAML parse checks are running.
    yamlChecked = True
    # Iterate the collected YAML targets.
    for target in CollectYamlTargets():
      if (not target.exists()):
        continue
      try:
        # Load the YAML content with the safe reader.
        yaml.safe_load(target.read_text(encoding="utf-8"))
      except Exception as parseError:
        problems.append(f"YAML parse failure in {target.name}: {parseError}")

  # Check that no bytecode is tracked.
  for cacheDir in RepoRoot.rglob("__pycache__"):
    problems.append(f"tracked bytecode directory: {cacheDir.relative_to(RepoRoot)}")
  for pycFile in RepoRoot.rglob("*.pyc"):
    problems.append(f"tracked bytecode file: {pycFile.relative_to(RepoRoot)}")

  # Check the governance markdown files for placeholder text.
  for rel in MarkdownFiles:
    target = RepoRoot / rel
    if (not target.exists()) or (rel in PlaceholderExempt):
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
  # Describe the YAML status accurately for the mode that actually ran.
  yamlStatus = "YAML surfaces parsed" if (yamlChecked) else "YAML checks skipped (PyYAML not installed)"
  print(f"Repository check passed: {len(RequiredFiles)} required files, {yamlStatus}, no placeholders.")


# Execute the governance check when run as a script.
if (__name__ == "__main__"):
  main()
