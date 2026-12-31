#!/usr/bin/env python3
"""Lint warning budget — the ratchet contract for the pipeline repository.

Runs the lint pass (pyflakes when installed, compileall otherwise) over the
repository's Python sources and compares the warning count against the
number on the last non-comment line of .lint-warning-budget. The contract:

  - Errors ALWAYS fail the run, budget or no budget.
  - Warnings fail the run only when the total count EXCEEDS this budget —
    which means zero NEW warnings are allowed, ever.
  - The budget may only move DOWN: fix some warnings, verify this script
    reports the new lower count, then lower the number in the file to
    match. Raising it requires explicit justification in the change.

Usage (from the repository root):

    python tools/RunLintBudget.py
"""

# Import the subprocess module for lint invocation.
import subprocess
# Import the system module for exit codes.
import sys
# Import the path-manipulation module for filesystem checks.
from pathlib import Path

# Resolve the repository root as the parent of the tools folder.
RepoRoot = Path(__file__).resolve().parents[1]


def ReadBudget():
  """Read the warning budget from the last non-comment line of the file."""
  # Read every non-empty, non-comment line of the budget file.
  lines = [line.strip() for line in (RepoRoot / ".lint-warning-budget").read_text().splitlines() if
           (line.strip() and (not line.strip().startswith("#")))]
  # Parse the trailing integer as the budget.
  return int(lines[-1])


def RunLint():
  """Run the lint pass and return the (errors, warnings) counts."""
  # Prefer pyflakes when it is installed; fall back to compileall.
  try:
    import pyflakes  # noqa: F401
    runner = [sys.executable, "-m", "pyflakes"]
    process = subprocess.run(runner, cwd=RepoRoot, capture_output=True, text=True)
    # Parse the pyflakes output lines into errors and warnings.
    errors, warnings = 0, 0
    for line in process.stdout.splitlines():
      if ("undefined name" in line):
        errors += 1
      else:
        warnings += 1
    return errors, warnings
  except ImportError:
    # compileall reports syntax errors only; warnings stay at zero.
    process = subprocess.run([sys.executable, "-m", "compileall", "-q", "."], cwd=RepoRoot, capture_output=True,
                             text=True)
    errors = 1 if (process.returncode != 0) else 0
    return errors, 0


def main():
  """Run the lint pass against the budget and report the verdict."""
  # Run the lint pass over the repository.
  errors, warnings = RunLint()
  # Errors always fail the run.
  if (errors > 0):
    print(f"Lint budget FAILED: {errors} error(s) — errors fail the run regardless of the budget.")
    raise SystemExit(1)
  # Read the budget and compare.
  budget = ReadBudget()
  if (warnings > budget):
    print(f"Lint budget FAILED: {warnings} warnings exceed the budget of {budget}.")
    raise SystemExit(1)
  print(f"Lint budget passed: {warnings} warning(s) within the budget of {budget}.")


# Execute the lint budget when run as a script.
if (__name__ == "__main__"):
  main()
