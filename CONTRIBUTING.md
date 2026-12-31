# Contributing to the Complete YOLO Classification Pipeline Launcher

Thank you for your interest in contributing. This document explains how to propose changes to this repository.
By participating in this project, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

## How Can I Contribute?

- **Reporting a bug:** open a GitHub Issue with the *Pipeline issue* template — the affected step script, the
  model identifier in use, the exact command line, the relevant launcher configuration (with dataset paths
  removed), the observed versus expected behavior, and the environment (Python, torch, ultralytics, and
  hmb-helpers versions, plus GPU availability).
- **Reporting a documentation inaccuracy:** open a GitHub Issue with the *Documentation report* template —
  the affected page or file, the inaccurate sentence, and the shipped file and line that contradict it.
- **Suggesting an enhancement:** open a GitHub Issue describing the motivation, the affected step, and the
  expected behavior.
- **Proposing a change:** open a pull request. Keep one logical change per pull request and reference the
  related issue when one exists.

## Getting Started

1. Clone the repository, create a virtual environment, and install the dependencies (Python 3.10 or newer):

   ```bash
   git clone https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher.git
   cd Complete-YOLO-Classification-Pipeline-Launcher
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

   The launcher (`RunPipeline.sh` / `RunPipeline.bat`) auto-detects a repository-local venv and prefers it
   whenever one is present.
2. Use a small dataset and a reduced `--epochs` (or a reduced `--numTrials` for Step 4) when iterating, so a
   full run stays fast.
3. Reproduce the behavior you want to change before writing code, so you can verify your fix against it.

## Project Conventions

This repository follows a strict one-step-one-script architecture. Read [ARCHITECTURE.md](ARCHITECTURE.md)
before changing anything structural. The non-negotiable rules:

1. **One step, one standalone script.** Each pipeline stage lives in exactly one `Step_*.py` script with its
   arguments defined in `Args.py` and its helpers in `utils/`. Keep that boundary: cross-step logic goes into
   `utils/`, never into another step's script, and step scripts never import each other.
2. **A single model-catalog source.** The catalog lives only in `YOLO_CLASSIFICATION_MODEL_REGISTRY` in
   `utils/SimpleUtils.py`. Every entry point (Step 1 training, the tuning sweep, the multi-trial path)
   resolves model identifiers through `ResolveClassificationModel` and rejects invalid ones through
   `ValidateClassificationModel` before any Ultralytics call; new entry points must do the same.
3. **The launcher is the orchestration surface.** Per-step toggles (`RUN_STEP_0..14`), the dry-run mode, and
   the catalog listing mode belong to `RunPipeline.sh` / `RunPipeline.bat`; a step's behavior belongs to its
   script.

### Code Style

- Two-space indentation.
- `camelCase` for variables and `CamelCase` for functions, classes, and dictionary keys.
- Parentheses `()` with every `if` statement.
- Double quotes `""` instead of single quotes `''`.
- A descriptive comment above each statement or block, and every comment ends with a period.
- No hard wrapping of code lines or configuration strings.

### Model Catalog Changes

Adding a generation means, in the same change: extend `YOLO_CLASSIFICATION_MODEL_REGISTRY` in
`utils/SimpleUtils.py`, extend `ModelsToTest.json`, add the catalog tests in `tests/Test_Utils.py`, and update
the tables in `README.md`, `docs/configuration.md`, and `docs/index.md`.

### Documentation

A change is not complete until its documentation is updated. The documentation surface has three layers:

- **The `docs/` pages** — update the relevant page (the step reference `step-00.md` … `step-14.md`, the
  getting-started guide, the configuration reference, the outputs page, or the resources page) whenever a
  step, a flag, or an artifact changes, so the ReadTheDocs handbook never drifts from the repository.
- **The per-step references in `READMEs/`** — update `README_Step<N>.md` for the affected step (flags,
  defaults, artifacts), and `README_Suggestions.md` when a future direction changes.
- **The satellite `.md` files at the root** — update `README.md` (the model catalog and verification
  tables), `Commands.md` (the execution walk-through), `ARCHITECTURE.md` (the step inventory and artifact
  flow), `FEATURE-MATRIX.md` (the per-step feature matrix), and `KNOWN-ISSUES.md` (a new limitation or
  workaround) when they are affected.
- Add an entry to `CHANGELOG.md` under the single dated release heading (newest entries first, one section
  per release); never record the same change in two categories. Record known-issue workarounds in
  `KNOWN-ISSUES.md` and fixes in `UPDATES.md` when the maintainer merges them.

## Submitting Changes

1. Verify your change with the gates (the same checks CI runs):

   | Gate               | Command                               |
   |--------------------|---------------------------------------|
   | Syntax             | `python -m compileall -q .`           |
   | Tests              | `python -m pytest tests/`             |
   | Configuration      | `python scripts/VerifyConfig.py`      |
   | Governance surface | `python .github/scripts/CheckRepo.py` |
   | Model catalog      | `python Step_1_Train.py --listModels` |

   When your change touches the model catalog or the argument surface, also run
   `python Step_1_Train.py --listHparams` and the affected step end to end on a small dataset, and confirm
   the outputs are as described.
2. Make sure you have not committed experiment outputs, checkpoints (`*.pt`, `*.pth`, `*.onnx`), datasets,
   or local paths. The `.gitignore` covers the common cases; check `git status` before committing.
3. Write a clear commit message describing what changed and why.
4. Open the pull request with a short summary, the verification you performed, and any output tables or
   screenshots that demonstrate the change.

Unless you specify otherwise, contributions will be accepted under the terms of the repository
[LICENCE](LICENCE) (CC BY-NC 4.0).
