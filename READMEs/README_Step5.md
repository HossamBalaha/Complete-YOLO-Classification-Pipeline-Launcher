# Step 5 — Explainability and Saliency Analysis

> **TL;DR** — This page is the extended reference for `Step_5` (`Step_5_Explainability.py`): what it does, when to run
> it, the command, all 17 flags with their defaults, and the artifacts it writes. The one-screen version lives in
> `docs/step-05.md`; the full pipeline map lives in the repository README.

## What the step does

Runs the saliency battery (Grad-CAM by default; the CAM family selectable through `--camType`) over a trained model's
images and writes the overlay grids: original, heatmap, and overlay per image, plus the top-N most confident and most
uncertain images in the `TopNSummary.json` for review.

## When to run it

After a candidate model exists — before trusting it. The overlays answer where the model looks when it decides.

## How to run it

```bash
python Step_5_Explainability.py --project Experiments --model Experiments/Step1-Training/Run1/weights/best.pt --split test --camType gradcam --maxImages 200 --alpha 0.45
```

Or through the launcher: set `RUN_STEP_5=1` in the CONFIGURATION section of `RunPipeline.sh` (Linux/macOS) or
`RunPipeline.bat` (Windows) and run the launcher; `DRY_RUN=1` prints the pre-flight summary and exits without running
any step.

## Outputs

| Artifact                                  | Content                                                             |
|-------------------------------------------|---------------------------------------------------------------------|
| `Experiments/Step5-Explainability/<run>/` | The overlay grids and the per-image CAM figures                     |
| `TopNSummary.json`                        | The most confident and most uncertain images with their predictions |

## Flags

| Flag          | Default        | Meaning                                                                                                                                                                                                     |
|---------------|----------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--project`   | 'Experiments'  | Project folder containing runs. Explainability reads runs under this folder when --model/--weights not provided                                                                                             |
| `--model`     | None           | Path to a model run directory containing weights/args.yaml. When provided the script attempts to explain that run. Prefer pointing to the run folder rather than a loose .pt for full args metadata         |
| `--weights`   | None           | Direct path to a .pt weights file to explain (overrides --model when set). Example: Experiments/MyRun/weights/best.pt                                                                                       |
| `--inputDir`  | None           | Directory of images to process. If omitted, the script will use the evaluation/test split under the run's dataset                                                                                           |
| `--split`     | 'test'         | Dataset split to use when inputDir is not provided                                                                                                                                                          |
| `--device`    | 'cpu'          | Device to run explainability on. Use 'cuda' for GPU when available                                                                                                                                          |
| `--maxImages` | 200            | Maximum number of images to process for explainability in a single run (helps bound runtime)                                                                                                                |
| `--imgSize`   | 640            | Image size (maps to --imgSize used by some explainability internals)                                                                                                                                        |
| `--outputDir` | None           | Optional output directory for generated overlays; defaults to run-specific explainability folder                                                                                                            |
| `--alpha`     | 0.45           | Transparency for overlay visualizations (0.0-1.0)                                                                                                                                                           |
| `--balanced`  | off by default | Select images in a class-balanced way for explainability when sampling a subset                                                                                                                             |
| `--camType`   | 'gradcam'      | CAM technique to apply. Supported: gradcam, gradcampp, xgradcam, eigencam, layercam, scorecam, ablationcam. Comma-separated lists run several techniques; 'all' runs every supported technique sequentially |
| `--figsize`   | '14x12'        | Figure size as WIDTHxHEIGHT for saved annotation grids                                                                                                                                                      |
| `--dpi`       | 720            | DPI for saved figures                                                                                                                                                                                       |
| `--fontSize`  | 14             | Base font size used in overlays/figures                                                                                                                                                                     |
| `--topN`      | 20             | Top-N uncertain/confident images to include in summary CSVs                                                                                                                                                 |
| `--contrast`  | off by default | Enable class-contrast CAM (targets highest non-predicted class) when available                                                                                                                              |

## Notes and limits

`--camType` selects the CAM family; `--contrast` enables class-contrast CAM against the highest non-predicted class;
`--balanced` samples classes evenly so a majority class does not dominate the 200-image budget; `--maxImages` bounds the
run. The device defaults to CPU — pass `--device cuda` for GPU.

## Downstream

| Consumer                        | What it reads from this step                         |
|---------------------------------|------------------------------------------------------|
| Steps that rank or compare runs | The CSVs and run directories this step writes        |
| The interpretation steps        | The run artifacts under the project's step directory |
| The reports                     | The JSON summaries and figures this step emits       |

The script reference: [
`Step_5_Explainability.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_5_Explainability.py).
