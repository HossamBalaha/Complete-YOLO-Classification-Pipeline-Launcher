# Known Issues

This page tracks the currently known limitations of the **Complete YOLO Classification Pipeline Launcher**
(release 2027-01-01) and their workarounds. It is maintained by the author; confirmed bug reports and their
fixes are recorded in [UPDATES.md](UPDATES.md) and [CHANGELOG.md](CHANGELOG.md). Nothing on this page is a
security issue; see [SECURITY.md](SECURITY.md) for the reporting channel for those.

---

## KI-1. YOLO12 trains from scratch

- **Symptom.** A YOLO12 run (`yolo12n-cls.yaml` and its scale variants) converges noticeably slower than the
  pretrained generations, and no classification checkpoint is ever downloaded for it.
- **Cause.** Ultralytics ships YOLO12 detection weights only; no pretrained YOLO12 classification
  checkpoints exist, so the catalog lists the generation under scratch `-cls.yaml` configs.
- **Workaround.** Expect longer convergence on `yolo12n-cls.yaml`, or seed the run from a YOLO26 checkpoint.
- **Status.** Upstream catalog fact, not a defect.

## KI-2. Detection-only families are rejected

- **Symptom.** Model identifiers from the detection-only families (RT-DETR, YOLO-World, YOLOE, SAM) fail
  catalog validation with a clear error before training starts.
- **Cause.** Those families have no classification heads, so they cannot serve as classification seeds; the
  catalog rejects them up front instead of letting Ultralytics raise an opaque download failure.
- **Workaround.** Use a classification-capable generation (YOLO26, YOLO11, YOLOv8 pretrained weights, or the
  YOLO12 scratch configs) for this pipeline.
- **Status.** By design; the rejection is the documented catalog contract.

## KI-3. First run downloads weights

- **Symptom.** The first training or tuning run pauses while Ultralytics fetches the `-cls.pt` checkpoints,
  and machines without outbound access to the Ultralytics assets release time out.
- **Cause.** The pretrained checkpoints download automatically on first use; the weights are cached locally
  afterward.
- **Workaround.** Pre-download the checkpoints on a connected machine and reuse the local cache.
- **Status.** Environment quirk; this download is the only network egress the pipeline performs.

## KI-4. The steps are not run in CI

- **Symptom.** A green CI run does not mean the training steps executed.
- **Cause.** Training needs GPUs and minutes-long runs on real data, so CI byte-compiles every script and
  validates the configuration (the model catalog, the hyperparameter sets, and the governance surface)
  instead; the researcher runs the steps on their own data.
- **Workaround.** Run the verification gates locally (`python -m compileall -q .`, `python -m pytest tests/`,
  `python scripts/VerifyConfig.py`, `python .github/scripts/CheckRepo.py`) and the affected step on a small
  dataset before relying on a change.
- **Status.** Deliberate CI design, documented so users know what a green build certifies.

## KI-5. Step 4 multi-trial copies the dataset per trial

- **Symptom.** A multi-trial run (Step 4) consumes several dataset-sized copies of disk space.
- **Cause.** Each trial needs an independent prepared-dataset copy for honest splits, so the step
  materializes one copy per trial rather than sharing a mutable one.
- **Workaround.** Keep datasets on fast storage, and reduce `--numTrials` for smoke runs.
- **Status.** By design (independent copies are the point of multi-trial statistics); the disk cost is
  documented here.

## KI-6. `cache="ram"` in Step 1 training

- **Symptom.** Memory pressure or out-of-memory errors on small hosts during Step 1 training.
- **Cause.** Ultralytics RAM caching speeds epochs on small datasets, and the Step 1 training path enables
  it.
- **Workaround.** Reduce `--batch`, or edit the constant on memory-constrained hosts.
- **Status.** Expected resource ceiling of the workload; the two levers are the documented controls.

## KI-7. Windows path quirks

- **Symptom.** `pathlib` picks different concrete path classes (`PosixPath` vs `WindowsPath`) on different
  platforms, which breaks naive path handling in forks and notebooks that bypass the shipped helpers.
- **Cause.** The platform-dependent concrete classes are a `pathlib` behavior, not a pipeline bug.
- **Workaround.** The `PosixPath`/`WindowsPath` normalization is patched in `utils/SimpleUtils.py`; keep the
  launcher's Python from the repository venv so the patch always loads.
- **Status.** Patched in the shipped code; listed because code that bypasses `utils/` loses the patch.

---

## Verification limits

- The full training path (Step 1 on a real dataset) was not executed as part of the release verification;
  the model catalog, identifier resolution, and configuration gates were verified live (26 unit tests,
  `scripts/VerifyConfig.py`, `Step_1_Train.py --listModels`/`--listHparams`, and direct
  `YOLO("yolo26n-cls.pt")` / `YOLO("yolo12n-cls.yaml")` instantiation).

---

## Reporting

Believe you found a new issue not listed above? Open a GitHub Issue with the *Pipeline issue* template — the
affected step script, the exact command line, the relevant launcher configuration (with dataset paths
removed), the full traceback, and your environment (Python, torch, ultralytics, and hmb-helpers versions,
plus GPU availability). For an inaccuracy in the documentation, the docs pages, the project site, or the
per-step READMEs, use the *Documentation report* template instead. See [UPDATES.md](UPDATES.md) for the
process and [CONTRIBUTING.md](CONTRIBUTING.md) for the full contribution guide.

---

*Last reviewed: Jan 1, 2027 — release 2027-01-01.*
*Maintainer: Hossam Magdy Balaha (hmbala01@louisville.edu)*
