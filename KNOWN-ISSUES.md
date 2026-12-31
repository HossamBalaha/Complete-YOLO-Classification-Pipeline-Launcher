# Known Issues & Design Decisions

Deliberate design decisions and platform limits, each with its reason and, where one applies, the workaround.

| Behavior                           | Reason                                                                                        | Workaround                                                                        |
|------------------------------------|-----------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| YOLO12 trains from scratch         | Ultralytics ships YOLO12 detection weights only; classification has no pretrained checkpoints | Expect longer convergence on `yolo12n-cls.yaml`; or seed from a YOLO26 checkpoint |
| Detection-only families rejected   | RT-DETR, YOLO-World, YOLOE, SAM have no classification heads                                  | Use a classification-capable generation for this pipeline                         |
| First run downloads weights        | Ultralytics fetches `-cls.pt` checkpoints on first use                                        | Pre-download on a connected machine; weights are cached locally                   |
| Steps are not run in CI            | Training needs GPUs and minutes-long runs on real data                                        | CI byte-compiles and validates configuration; the researcher runs the steps       |
| Step 4 multi-trial copies datasets | Each trial needs an independent prepared-dataset copy for honest splits                       | Keep datasets on fast storage; reduce `numTrials` for smoke runs                  |
| `cache="ram"` in Step 1 training   | Ultralytics RAM caching speeds epochs on small datasets                                       | Reduce `--batch` or edit the constant for memory-constrained hosts                |
| Windows path quirks                | `PosixPath`/`WindowsPath` normalization is patched in `utils/SimpleUtils.py`                  | Keep the launcher's Python from the repository venv                               |

## Verification limits

- The full training path (Step 1 on a real dataset) was not executed in this delivery; the model catalog, identifier
  resolution, and configuration gates were verified live (26 unit tests, `scripts/VerifyConfig.py`,
  `Step_1_Train.py --listModels/--listHparams`, and direct `YOLO('yolo26n-cls.pt')` / `YOLO('yolo12n-cls.yaml')`
  instantiation).
