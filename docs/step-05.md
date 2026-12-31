# Step 5 — Explainability (Grad-CAM Family)

> Script: [
>
> `Step_5_Explainability.py`](https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher/blob/master/Step_5_Explainability.py)
> · Configuration: the CLI flags below (launcher variables `RUN_STEP_5`, `STEP5_EXPL_*`) · Prerequisites:
> a trained run with weights and a folder of images to explain.

## What it does

Step 5 produces saliency overlays over an image sample, showing where the classifier looks when it decides.
For each discovered run it loads the checkpoint as a YOLO classification model, resolves the class names
from the run's `args.yaml` (falling back to the model's own metadata), and groups the input images by class
folder through `GroupImagesByClass`. With `--balanced` the sample is drawn evenly across classes
(`SelectBalancedImages`, seeded so the selection is reproducible); without it the first `--maxImages` images
in sorted order are processed — a majority class can dominate that budget, which is why the launcher ships
with balancing on.

The saliency computation is delegated to HMB Helpers' `CAMExplainerPyTorch`, one instance per requested
technique. The technique list comes from `--camType` and is validated against the seven supported CAM
variants — `gradcam` (the default), `gradcampp`, `xgradcam`, `eigencam`, `layercam`, `scorecam`, and
`ablationcam`; `all` runs the seven sequentially, and unknown names are skipped with a warning. Each
technique writes into its own subfolder under the run's explainability directory, keeping the overlays of
different methods comparable side by side.

While processing, the script maintains two bounded heaps — the least-confident and the most-confident images
— and writes them out as the `TopNSummary.json` (top-N uncertain and top-N confident, with their
confidences), alongside the per-image `ExplainabilityResults.csv` and a `Params.json` echo of the
invocation. `--contrast` flips the CAM target to the highest non-predicted class, useful for interrogating
near-misses.

## When to run it

After a candidate model exists — the {doc}`Step 4 <step-04>` trial checkpoints are the default discovery
source, and any run (or loose `.pt` through `--weights`) can be named explicitly. Run it before trusting a
model: the overlays answer whether decisions rest on the object or the background.

## How to run it

```bash
# Explain the discovered Step 4 trial checkpoints with Grad-CAM over a balanced sample.
python Step_5_Explainability.py --project Experiments --inputDir ./data/test --balanced --camType gradcam

# Explain one specific checkpoint with two CAM variants on GPU.
python Step_5_Explainability.py --project Experiments \
  --weights Experiments/Step4-MultiTrial/Trial_001/Training/weights/best.pt \
  --inputDir ./data/test --device cuda --camType gradcam,eigencam

# The full battery over a bounded sample.
python Step_5_Explainability.py --project Experiments --inputDir ./data/test --camType all --maxImages 50 --topN 20

# Through the launcher (RUN_STEP_5=1; STEP5_EXPL_* variables shape the command).
```

## Inputs

| Input       | Source                                                                                                                                                                              |
|-------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Weights     | Discovered runs under `Step4-MultiTrial/` by default, `--model` run directory, or `--weights` `.pt` path (a path containing `Step1` switches discovery to the Step 1 training tree) |
| Images      | `--inputDir` (validated at startup — the script exits without it); class folders drive the grouping                                                                                 |
| Class names | The run's `args.yaml` `names` mapping, or the model's embedded metadata                                                                                                             |

## Outputs

```text
Experiments/Step5-Explainability/<run>/
 └── <technique>/               # One subfolder per requested CAM variant
     ├── ExplainabilityResults.csv   # One row per image: prediction, confidence, output paths
     ├── Params.json                 # The exact invocation echo
     ├── TopNSummary.json            # The top-N most uncertain and most confident images
     └── …                           # The overlay and heatmap figures written by the explainer
```

## Configuration keys

The full surface is the 17-flag `Step5Args` parser; the ones that shape most runs:

| Flag                                 | Default                | Meaning                                                                |
|--------------------------------------|------------------------|------------------------------------------------------------------------|
| `--project`                          | `Experiments`          | Project folder whose runs are explained                                |
| `--model` / `--weights`              | discovery              | A run directory, or a direct `.pt` path (overrides `--model`)          |
| `--inputDir`                         | required in practice   | Folder of images to process (class subfolders group the sample)        |
| `--camType`                          | `gradcam`              | CAM variant(s), comma-separated, or `all` for the seven supported ones |
| `--balanced`                         | off                    | Class-balanced sampling of the `--maxImages` budget                    |
| `--maxImages`                        | `200`                  | Upper bound on processed images per run                                |
| `--topN`                             | `20`                   | Size of the uncertain/confident summary lists                          |
| `--device`                           | `cpu`                  | `cpu` or `cuda`                                                        |
| `--imgSize`                          | `640`                  | Image size used by the explainer internals                             |
| `--alpha`                            | `0.45`                 | Overlay transparency (0.0-1.0)                                         |
| `--contrast`                         | off                    | Class-contrast CAM against the highest non-predicted class             |
| `--figsize` / `--dpi` / `--fontSize` | `14x12` / `720` / `14` | Figure geometry and rendering                                          |

See `READMEs/README_Step5.md` for the complete table and the interpretation guidance.

```{note} Seven supported CAM variants
The supported CAM techniques are exactly the seven listed above (the same list the CLI help advertises).
Comma-separated lists run several techniques in one pass; a name outside the supported set is skipped with a
warning, and a list with no valid entry exits. `all` runs the seven supported techniques.
```

```{admonition} Per-step deep dive
The `READMEs/README_Step*.md` companions shipped beside the scripts carry the extended walkthroughs — arguments,
outputs, and the interpretation guidance for this step.
```
