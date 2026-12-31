# Step 6 — Robustness Evaluation

> **TL;DR** — This page is the extended reference for `Step_6` (`Step_6_Robustness.py`): what it does, when to run it,
> the command, all 8 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-06.md`; the full pipeline map lives in the repository README.

## What the step does

Applies the perturbation suite (gaussian noise, brightness, JPEG compression, and the rest of the 19 built-in types) at
severity levels to the test images and measures how the model's accuracy degrades per perturbation and level, producing
the degradation curves and the severity heatmap.

## When to run it

After the model meets the accuracy target — robustness is what survives deployment. Also before Step 7, so compression
candidates are compared at a known operating point.

## How to run it

```bash
python Step_6_Robustness.py --dataset ./data --model Experiments/Step1-Training/Run1/weights/best.pt --project Experiments --perturbations gaussian,speckle,saltPepper --levels 5,10,20 --batch 8 --maxSamples 200
```

Or through the launcher: set `RUN_STEP_6=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                              | Content                                           |
|---------------------------------------|---------------------------------------------------|
| `Experiments/Step6-Robustness/<run>/` | The degradation report per perturbation and level |

## Flags

| Flag              | Default                    | Meaning                                                                                                                                                                                                                                                                                                                                                                                                |
|-------------------|----------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--dataset`       | required                   | Path to the prepared dataset root (train/val/test). Step_6_Robustness.py applies perturbations to test images found under this path                                                                                                                                                                                                                                                                    |
| `--model`         | None                       | Path to trained model weights to evaluate under perturbations                                                                                                                                                                                                                                                                                                                                          |
| `--project`       | 'Experiments'              | Project directory to store robustness reports (default: Experiments)                                                                                                                                                                                                                                                                                                                                   |
| `--perturbations` | 'gaussian,brightness,jpeg' | Comma-separated perturbations to run from the 19 built-in types (gaussian, brightness, jpeg, speckle, saltPepper, contrast, shotNoise, motionBlur, downscale, occlusion, colorJitter, fog, snow, spatter, glassBlur, pixelate, saturate, zoomBlur, shadow). Example: 'gaussian,brightness,jpeg' to test those three types. Use 'all' to run all built-in perturbations; unrecognized names are dropped |
| `--levels`        | '5,10,20'                  | Comma-separated numeric levels for each perturbation (interpretation depends on perturbation type). Example: '5,10,20' for gaussian sigma or JPEG quality values. Use 'all' to run all built-in levels for each perturbation                                                                                                                                                                           |
| `--batch`         | 8                          | Batch size used for batched model inference during robustness evaluation                                                                                                                                                                                                                                                                                                                               |
| `--maxSamples`    | 200                        | Maximum number of test images to use (helps keep runtime bounded)                                                                                                                                                                                                                                                                                                                                      |
| `--dpi`           | 720                        | DPI for any saved figures in robustness reports                                                                                                                                                                                                                                                                                                                                                        |

## Notes and limits

`--perturbations` is the comma-separated list; `--levels` is the severity ladder; `--maxSamples` bounds the evaluation;
`--batch` sizes the batched inference. The report lands under the project's Step6-Robustness directory.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_6_Robustness.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_6_Robustness.py).
