# Changelog

All notable changes to this project are documented in this file. The format follows a simplified Keep-a-Changelog
convention: newest entries first, one section per release.

## [2027-01-01] — Documentation Alignment and Total Package Update

### Added

- **Launcher coverage for Steps 13 and 14**: `RunPipeline.sh` and `RunPipeline.bat` now wire the full fifteen-step
  pipeline — `RUN_STEP_13` / `RUN_STEP_14` toggles, `STEP13_*` and `STEP14_*` configuration groups (clients directory,
  rounds, local epochs, DP accounting with epsilon/delta; strategy, replay size, stream batches, simulate), execution
  blocks, and the banner, help, pre-flight, and end-of-run summaries. Previously the launchers stopped at Step 12 while
  the documentation claimed `RUN_STEP_0..14`.
- **`UPDATES.md`**: the updates, known-issues, and fixes tracker (single-writer policy, the reporting workflow, the
  entry template, the Fixed history seeded from the 2026-12-31 release, and the recurring workarounds), joining the
  governance surface and the repository gate.
- **Step 13/14 smoke runners in `tests/TestPipeline.py`**: the end-to-end smoke runner now exercises steps 0 through 14
  (Step 13 as a per-client evaluation pass, Step 14 in simulation mode).
- **`CITATION.cff` abstract and keywords**: the machine-readable citation now carries an abstract describing the
  fifteen-step pipeline and two additional keywords (domain adaptation, active learning).

### Changed

- **Documentation aligned to the classification-pipeline standard**: `README.md` restructured to the full reference
  layout (introduction, author, documentation surfaces, environment setup, dataset organization, configuration guide,
  execution instructions, "Advanced Features & Architectures", "The Analysis Suite at a Glance" with one ReadTheDocs
  link per step, XAI, verification gates, featured projects, support with the coffee QR code embedded from
  `docs/qr-code.png`, license, citation); `ARCHITECTURE.md`, `FEATURE-MATRIX.md`, and `Commands.md` expanded to the
  sibling project's depth (design principles, artifact flow, the code-first feature inventory, the numbered command
  walk-through); the five ReadTheDocs handbook pages (`getting-started`, `configuration`, `outputs`, `steps`,
  `resources`) rebuilt with the real defaults and output directories; all fifteen per-step pages deepened to the
  per-phase standard; the governance set (`CODE_OF_CONDUCT`, `CONTRIBUTING`, `DISCLAIMER`, `IP_NOTICE`, `ATTRIBUTION`,
  `KNOWN-ISSUES`) expanded; and the GitHub Pages landing page rebuilt to the full section structure.
- **Launcher defaults now point at discovery, not at directories the pipeline never writes**: `STEP5_EXPL_RUN`,
  `STEP5_EXPL_INPUT_DIR`, `STEP6_MODEL`, `STEP7_MODEL`, `STEP10_PREDICTIONS`, `STEP11_PREDICTIONS`, and
  `STEP12_PREDICTIONS` ship empty so Steps 5-7 discover runs under `Step4-MultiTrial` and Steps 10-12 discover
  prediction CSVs themselves (the old defaults referenced `Step4/Trial_009/...`, `Step1/Predictions.csv`, and a
  dataset-specific input directory that do not exist in a generic run).
- **Run-discovery scopes corrected to the directories the code actually writes**: Steps 5, 7, 10, 11, and 12 now
  discover under `Step4-MultiTrial` (was `Step4`), Step 8 under `Step1-Training` (was `Step1`), Step 9 under
  `Step1-Training`, and Step 13's fallback chain through `Step2-Evaluation` and `Step1-Training`; `ValidateRuns`'
  dynamic step-name mapping resolves to the same real names. Previously those default discoveries found zero runs.
- **Launcher pointers corrected**: the Step 3/4 evaluation-CSV fallbacks resolve to
  `Step2-Evaluation/EvaluationResults.csv`; Step 4 passes `--output` only when configured (its auto path lands under
  `Step4-MultiTrial`); the Step 5 run resolution walks `Step1-Training[/Tuning]/<run>`; the end-of-run "Generated files"
  and "Next steps" text names the real output directories; and the Step 1 balancing-method comment documents the actual
  choices (`duplication`, `augmentation`).
- **Release version swept to 2027-01-01** across `CITATION.cff`, the README BibTeX, the `docs/conf.py` fallback,
  `docs/sitemap.xml` `lastmod`, the `SECURITY.md` supported-versions row, the `release.yml` tag examples, and the
  `.lint-warning-budget` baseline note.

### Fixed

- **The repository-check CI failure (`pyyaml is not installed — the YAML checks did not run`)**: the CI workflow's
  config-check job now installs the YAML readers before running the gates (with pip caching), and
  `.github/scripts/CheckRepo.py` announces a graceful skip when PyYAML is absent instead of failing the check — the
  pattern the classification pipeline already ships. The governance gate also requires `UPDATES.md` (109 required files)
  and exempts it from the placeholder scan (the tracker's open-entry placeholders are intentional).
- **Step 7's own default was rejected by its validator**: `--method quantize` (the parser default) is now accepted as an
  alias of `dynamic` — both drive the same dynamic-quantization code path; previously the validator dropped it, leaving
  an empty method list and no reports.
- **Step 12 `--method all`**: the argparse choices now include `all`, which the validator already understood; omitting
  the flag remains the other way to run every calibration method.
- **Step 5 `--camType`**: comma-separated technique lists now parse (the choices restriction is gone; the validator
  gates the request), and the help text lists exactly the seven supported CAM techniques instead of advertising six
  names the runtime would skip.
- **Validation functions no longer mutate lists while iterating**: `ValidateStep6Perturbations`, `ValidateStep6Levels`,
  `ValidateStep7Levels`, and `ValidateStep7Methods` build validated copies instead of removing entries from the list
  under iteration (a single invalid entry could previously survive removal).
- **Windows launcher parity**: `.bat` steps 0-5 now invoke the detected `%PYTHON_CMD%` instead of a hardcoded `python`
  (a repository venv was bypassed for those steps); the `.bat` Step-4 reeval wiring reads the defined
  `STEP2_MULTITRIAL_REEVAL_ONLY` variable (it previously tested an undefined `STEP4_REEVAL_ONLY`, so `--reevalOnly`
  never triggered); and the `.bat` Step-10 block no longer falls back to the nonexistent `Step1/Predictions.csv`.
- **`DRY_RUN` semantics**: the environment form (`DRY_RUN=1 ./RunPipeline.sh`) now works like `LIST_MODELS` /
  `LIST_HPARAMS`, and the help text describes what actually happens (the pre-flight summary prints and the launcher
  exits before any step).
- **`tests/TestPipeline.py` invocations repaired**: Step 10 now calls the real `Step_10_FairnessX.py` (it called a
  nonexistent `Step_10_Fairness.py`, so the smoke test always failed); Step 2 passes `--outputFileName` (it passed a
  nonexistent `--output`); Step 1 no longer appends a nonexistent `--preprocessOutput`; Step 4 writes under
  `Step4-MultiTrial`; and the expected-output summary names the real directories.
- **Launcher end-of-run summary filename**: both launchers' "Review … for best model" line referenced an undefined
  `EVAL_OUTPUT` variable (printing an empty filename); it now reads the defined `STEP2_EVAL_OUTPUT` and prints
  `Step2-Evaluation/EvaluationResults.csv` (verified live through the full fifteen-step harness).
- **Windows clean-start warning**: the `.bat` OUTPUT_DIR reuse warning read the undefined `CLEAN_START` (the
  configuration variable is `STEP1_CLEAN_START`), so the deletion warning never displayed on Windows; the `.bat` warning
  now reads the defined variable, and every launcher reference (help text, comments, and prompts in both files) uses the
  `STEP1_CLEAN_START` name consistently.
- **README badge URL**: the Buy Me A Coffee badge linked to a mistyped handle (`hossammmmbalaha`); it now matches the
  canonical `hossammbalaha` used by `.github/FUNDING.yml`, the support section, and the project site.
- **Launcher clean-start note**: the OUTPUT_DIR reuse warning reads the defined `STEP1_CLEAN_START` variable (it tested
  an undefined `CLEAN_START`, so the deletion warning never displayed).
- **Documentation factual corrections** (code wins): the tuning progress file is `TuningProgress.json` (not
  `Tuning_Progress.json`); the launcher defaults are 5 epochs at 640 px with a 0.1 validation split and a
  three-experiment tuning cap (the docs previously showed the argparse defaults); the per-step output directories are
  the suffixed names for Steps 1-7 (`Step1-Training` … `Step7-Compression`) and the plain `StepN/` names for Steps 8-14;
  Steps 13 and 14 are documented as the evaluation/privacy-accounting and simulation/scaffold steps they are; and every
  per-step `READMEs/` link now names the real script files.

### Housekeeping

- **Lint baseline re-recorded**: `python tools/RunLintBudget.py` passes with 0 warnings within the budget of 0 on the
  updated tree (the `.lint-warning-budget` note now carries the 2027-01-01 date).
- The `READMEs/` flag tables were re-verified against the `Args.py` parsers (optional flags no longer marked "required";
  the Step 0 split example uses the `train=...,val=...,test=...` format; the Step 6 examples use validated perturbation
  names).

## [2026-12-31] — Multi-Generation YOLO Catalog and HMB 0.8.0 Migration

### Added

- **Multi-generation model catalog**: `YOLO_CLASSIFICATION_MODEL_REGISTRY` in `utils/SimpleUtils.py` covers every
  classification-capable YOLO generation — YOLO26, YOLO11, and YOLOv8 pretrained ImageNet weights (`yolo26n`-`x`,
  `yolo11n`-`x`, `yolov8n`-`x`, all `-cls.pt`) and YOLO12 scratch configs (`yolo12n`-`x` `-cls.yaml`, detection weights
  only). `ModelsToTest.json` ships all twenty identifiers; the default tuning sweep (`DEFAULT_YOLO_MODELS_SWEEP`) covers
  all fifteen pretrained checkpoints.
- **Identifier resolution and validation**: `ResolveClassificationModel` maps bare stems (`yolo26n`) onto the `-cls.pt`
  naming contract and passes through local paths, scratch YAMLs, and torchvision backbone names;
  `ValidateClassificationModel` rejects unknown generations (`yolo13n-cls.pt`), non-classification task suffixes
  (`-seg`, `-pose`), and detection-only families (RT-DETR, YOLO-World, YOLOE, SAM weights) with a clear message before
  Ultralytics raises an opaque download error. Step 1 prints the resolved identifier and exits on invalid seeds.
- **Precise scale extraction**: `ExtractClassificationScale` in `utils/SimpleUtils.py` maps `-cls` names to
  Nano/Small/Medium/Large/XLarge by matching the scale letter on the isolated stem; Step 3's bubble chart switched to it
  (the HMB substring scan misclassifies `yolo11m-cls.pt` as "Small" because the `-cls` suffix itself contains "s" and
  "l").
- **Repository and documentation surface**: `.github/` (CI, GitHub Pages, release workflows; dependabot; funding;
  pipeline-issue and documentation-report templates), `docs/` (Sphinx/MyST set: index, getting-started, steps,
  configuration, outputs, resources — plus the ReadTheDocs wiring and the GitHub Pages landing site with robots.txt,
  sitemap.xml, and the support QR code), and the governance files (README overhaul, KNOWN-ISSUES, ATTRIBUTION,
  IP_NOTICE, DISCLAIMER, SECURITY, CONTRIBUTING, CODE_OF_CONDUCT, FEATURE-MATRIX, ARCHITECTURE, Commands).
- **Configuration gates**: `scripts/VerifyConfig.py` (validates the model catalog and hyperparameter sets without
  importing the training stack) and `.github/scripts/CheckRepo.py` (governance surface gate), both wired into CI;
  `tools/PackageRelease.py` (deterministic release archive) and `tools/RunLintBudget.py` (the warning-budget ratchet)
  with the `.lint-warning-budget` baseline.
- **Dataset-config fixture validation**: `scripts/VerifyConfig.py` now also validates the three shipped
  `dataset_config_*.json` fixtures — the worked examples of the `DatasetConfig.json` contract Step 0 emits and Step 1
  consumes — checking the required keys, the class/mapping consistency, and the train/val/test split shares, and
  the [step-00 documentation page](docs/step-00.md) now references the three fixtures as the format's worked examples.

### Changed

- **The governance gate validates the full shipped surface**: `.github/scripts/CheckRepo.py`'s required-file list grew
  from 63 to 108 entries, organized into commented groups — the 15 step scripts and the shared `Args.py`, the `utils/`
  modules, the test suite with `pytest.ini`, the 16 per-step reference `READMEs/`, the three dataset-config fixtures,
  and the root `robots.txt` join the previously covered governance, configuration, documentation, and workflow files as
  fail-the-build files, and the placeholder scan now also covers the 16 per-step reference READMEs.
- **Documentation vocabulary**: two inflated-vocabulary markers were replaced with precise wording (the step-04 page's
  "robust reported number" became "trustworthy reported number", and `READMEs/README_Step1.md`'s "comprehensive tuning"
  became "the tuning sweep").
- **HMB Helpers 0.8.0 migration**: the retired umbrella `HMB.Utils` module imports moved to the 0.8.0 layout —
  `DumpJsonFile`/`SaveYaml`/`WritePickleFile` from `HMB.SerializationHelper`, `GroupImagesByClass`/
  `SelectBalancedImages` from `HMB.ImagesHelper`, `EnsureCUDAAvailable` from `HMB.GPUHelper` (relocated from
  `HMB.Initializations`). `requirements.txt` pins `hmb-helpers[cv,pytorch]>=0.8.0` and raises the toolchain floors to
  match (Python 3.10+, torch 2.7.1+, ultralytics 8.3+). Verified against the installed 0.8.0 package.

### Fixed

- **Uncertainty ordering in active learning**: `Step8SelectUncertainSamples` sorted entropy ascending and returned the
  LEAST uncertain samples; the sort is now descending so the most uncertain samples are selected first.
- **Run discovery scope**: `DiscoverRunDirs` accepted a `subset` keyword from three call sites but the parameter was
  absent from the signature (a `TypeError` on every discovery call); the signature now honors
  `subset="all"|"tuning"|"runs"`, and the "all"/"runs" modes merge step-root runs (`Proj/RunRoot`, `Proj/Step1/RunStep`)
  with the Tuning-tree walk and deduplicate.
- **Missing `PrintHyperParamsList`**: Step 1's `--listHparams` path referenced a function that was never shipped (a
  `NameError` on every invocation); the function now loads the hyperparameter sets and prints each set's name and active
  flag.
- **Batch prediction alignment**: `BatchPredict` could return more entries than inputs (a fallback path fed
  `np.array(image)` — length 4 for a 4x4 image — to a model whose fake `predict` multiplied by input length); it now
  chunks by `batchSize`, passes each chunk as a list, and returns exactly one entry per input image.
- **Broken shipped tests**: `tests/Test_Utils.py` referenced `DeterministicScoreForPath` (never shipped) and a stale
  `EvaluateModelOnPerturbations(dataset, modelPath=...)` signature; both were rewritten against the shipped contracts,
  and the suite now passes (26 tests) with the new catalog coverage.

### Dependencies

- `requirements.txt`: `hmb-helpers[cv,pytorch]>=0.8.0`, `ultralytics>=8.3.0`, `torch>=2.7.1`, `torchvision>=0.22.1`,
  `numpy>=1.26.4,<3`, `pandas>=2.3.3`, `scikit-learn>=1.7.2`, `matplotlib>=3.9`, `pyyaml>=6.0.3`; the Python floor moved
  from 3.8 to 3.10.

### Housekeeping

- **Release date alignment**: the release version and every surface that references it — `CITATION.cff` (`version` and
  `date-released`), this changelog's heading, the BibTeX entries in `README.md` and `docs/index.html`, the Sphinx
  version fallback in `docs/conf.py`, the `lastmod` stamp in `docs/sitemap.xml`, the supported-versions table in
  `SECURITY.md`, the tag examples in `.github/workflows/release.yml`, and the baseline note in `.lint-warning-budget` —
  now carry the single release date 2026-12-31; stale draft dates from earlier sessions no longer appear anywhere in the
  tree, and the IDE-local `.idea/` folder is no longer shipped in the source archive (it stays ignored by `.gitignore`).
