# Pipeline — Updates, Known Issues & Fixes

## Purpose

This file is the single canonical tracker for planned updates, reported bugs, step-script
fixes, small improvements, and known-issue workarounds for the **Complete YOLO
Classification Pipeline Launcher**.

We use this file to record all changes that affect step scripts, the model catalog
contract, and artifact handling to ensure maximum reproducibility for researchers.

Two other pages carry related, non-overlapping records:

- [CHANGELOG.md](CHANGELOG.md) — the per-release record of what shipped (new features, fixes, changes).
- [KNOWN-ISSUES.md](KNOWN-ISSUES.md) — the standing limitations and environment quirks with their
  workarounds; items live there as long as they are true, not only until the next release.

## IMPORTANT: Single-Writer Policy

- This file is intended to be edited **only by the primary maintainer/author (Hossam Magdy
  Balaha)**. All official updates and fixes will be recorded here.
- **Contributors:** Please open GitHub Issues (or PRs) to propose changes. Do not edit this
  file or core step scripts directly without a linked entry here and explicit approval
  from the maintainer.
- If a PR modifies code that affects statistical reproducibility (for example, changing a
  selection rule, an aggregation rule, or a metric definition), the maintainer will add
  an entry under `Open` or `Fixed` documenting the change and its rationale.

## How to Use This File (Recommended Workflow)

1. **Reporting:** When an issue is reported (through the *Pipeline issue* template), an
   `Open` entry is added with a concise title, the affected step script(s), and
   reproduction steps.
2. **Fixing:** When a fix is implemented and merged, the entry is moved to `Fixed` with
   the date, a short description of the fix, and a commit/PR reference.
3. **Workarounds:** For recurring environmental problems or library-specific quirks, use
   the `Known Issues / Workarounds` section below.

This keeps the pipeline transparent, reproducible, and easy to audit.

## Entry Format (Template)

- **[YYYY-MM-DD]** (Status) Short title
    - **Files:** `<PathToScript.py>`
    - **Description:** One-sentence summary of the problem or planned change.
    - **Details / Steps to reproduce:** (Optional) Steps, error trace, or short command.
    - **Fix / Notes:** (For Fixed items) Brief note about the fix, PR/commit hash, or link.

---

## Open / Upcoming

| Date  | Status | Title                       | Files | Description                                               | Details / Steps to reproduce | Proposed fix / Notes |
|-------|--------|-----------------------------|-------|-----------------------------------------------------------|------------------------------|----------------------|
| *TBD* | Open   | *No open issues currently.* | *N/A* | *The pipeline is up to date with the 2027-01-01 release.* | *N/A*                        | *N/A*                |

---

## Fixed

| Date         | Title                                     | Files                    | Fix / Notes                                                                                                                                                                                                                                                                                    | Commit / PR            |
|--------------|-------------------------------------------|--------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------|
| *2026-12-31* | *Uncertainty ordering in active learning* | *`utils/Utils.py`*       | *`Step8SelectUncertainSamples` sorted entropy ascending and returned the least-uncertain samples; the sort is now descending so the most uncertain samples are selected first.*                                                                                                                | *CHANGELOG 2026-12-31* |
| *2026-12-31* | *Run discovery scope*                     | *`utils/SimpleUtils.py`* | *`DiscoverRunDirs` accepted a `subset` keyword from three call sites but the parameter was absent from the signature (a `TypeError` on every discovery call); the signature now honors `subset="all"\|"tuning"\|"runs"` and merges and deduplicates step-root runs with the Tuning-tree walk.* | *CHANGELOG 2026-12-31* |
| *2026-12-31* | *Missing `PrintHyperParamsList`*          | *`utils/SimpleUtils.py`* | *Step 1's `--listHparams` path referenced a function that was never shipped (a `NameError` on every invocation); the function now loads the hyperparameter sets and prints each set's name and active flag.*                                                                                   | *CHANGELOG 2026-12-31* |
| *2026-12-31* | *Batch prediction alignment*              | *`utils/SimpleUtils.py`* | *`BatchPredict` could return more entries than inputs (a fallback path fed `np.array(image)` to a model whose fake `predict` multiplied by input length); it now chunks by `batchSize`, passes each chunk as a list, and returns exactly one entry per input image.*                           | *CHANGELOG 2026-12-31* |
| *2026-12-31* | *Broken shipped tests*                    | *`tests/Test_Utils.py`*  | *The test file referenced `DeterministicScoreForPath` (never shipped) and a stale `EvaluateModelOnPerturbations(dataset, modelPath=...)` signature; both were rewritten against the shipped contracts, and the suite now passes (26 tests) with the new catalog coverage.*                     | *CHANGELOG 2026-12-31* |

---

## Known Issues / Workarounds

| Issue                             | Files                    | Symptoms                                                                                              | Workaround                                                                                           |
|-----------------------------------|--------------------------|-------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------|
| **First-run weight downloads**    | Step 1, the tuning sweep | Ultralytics fetches `-cls.pt` checkpoints on first use; timeouts on machines without outbound access. | Pre-download on a connected machine; the weights are cached locally afterward.                       |
| **YOLO12 scratch convergence**    | Step 1                   | YOLO12 ships no pretrained classification weights; `yolo12n-cls.yaml` runs take longer to converge.   | Expect longer convergence, or seed from a YOLO26 checkpoint.                                         |
| **Step 4 dataset copies**         | `Step_4_MultiTrial.py`   | Each trial materializes an independent prepared-dataset copy for honest splits.                       | Keep datasets on fast storage; reduce `--numTrials` for smoke runs.                                  |
| **`cache="ram"` memory pressure** | `Step_1_Train.py`        | Ultralytics RAM caching can exceed memory on small hosts.                                             | Reduce `--batch`, or edit the constant on memory-constrained hosts.                                  |
| **Windows path quirks**           | `utils/SimpleUtils.py`   | `PosixPath`/`WindowsPath` normalization differences across platforms.                                 | The patch in `utils/SimpleUtils.py` handles it; keep the launcher's Python from the repository venv. |

---

## Contribution & Reporting Guidelines

- **Found a bug?** Open a GitHub Issue with the *Pipeline issue* template — the affected
  step script, the exact command line, the relevant launcher configuration (with dataset
  paths removed), the full traceback, and the environment (Python, torch, ultralytics,
  and hmb-helpers versions, plus GPU availability). Tag the maintainer (`@hossambalaha`).
- **Found a documentation inaccuracy?** Open a GitHub Issue with the *Documentation
  report* template.
- **Proposing an improvement?** If you provide a Pull Request, reference the Issue and
  include the proposed `UPDATES.md` entry in the PR description. The maintainer will
  review, approve, and officially log the entry before merging.
- **Dataset issues:** The repository ships no datasets by design — point the launcher's
  `DATASET_PATH` (or a step's `--dataset` argument) at your own folder-based image
  dataset (see the docs getting-started page).

---

*Last updated: Jan 1, 2027*
*Maintainer: Hossam Magdy Balaha*
