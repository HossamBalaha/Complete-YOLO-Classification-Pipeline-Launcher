# Changelog

All notable changes to this project are documented in this file. The format follows a simplified Keep-a-Changelog
convention: newest entries first, one section per release.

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
