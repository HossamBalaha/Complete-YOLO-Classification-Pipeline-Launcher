# Step 8 — Active Learning (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_8_ActiveLearning.py` — a human-in-the-loop,
uncertainty- and diversity-driven sample selection module designed to **maximize labeling efficiency** and **accelerate
model improvement**, especially in high-stakes domains like medical imaging.

> 🔔 **Key Philosophy**:  
> *“Label smarter, not harder.”*  
> Instead of labeling randomly or exhaustively, this step uses your *current model* to identify where human effort will
> yield the greatest performance gain.

---

## 📌 When & Why to Use This Step

| Stage                                                          | Purpose                                                      | Why Step 8 Fits Here                                                                                                                                            |
|----------------------------------------------------------------|--------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ✅ **After model training & hyperparameter tuning** (Steps 1–7) | You now have a *calibrated, reasonably accurate classifier*. | Uncertainty estimates (e.g., entropy, margin) are only meaningful when the model is stable. Active learning leverages this to guide *strategic* data expansion. |
| ⚠️ **Not before tuning**                                       | Early models produce noisy uncertainty → poor selection.     | Avoid wasting labeling budget on uninformative samples.                                                                                                         |

> 💡 **Bottom Line**: Step 8 answers:  
> *“Given my current model and unlabeled pool — which images should experts label *next* to maximize improvement per
label?”*

---

## ✅ Core Benefits

| Benefit                                 | Mechanism                                                                   | Impact                                                                    |
|-----------------------------------------|-----------------------------------------------------------------------------|---------------------------------------------------------------------------|
| **📉 30–70% labeling cost reduction**   | Prioritizes high-uncertainty + high-diversity samples                       | Achieve target performance with far fewer labels vs. random sampling      |
| **🚀 Faster model convergence**         | Each batch resolves blind spots and covers underrepresented visual patterns | Steeper learning curves; fewer retraining cycles                          |
| **🛡️ Robustness against redundancy**   | Embedding-based clustering prevents selecting near-duplicates               | Improves generalization, especially critical for medical variant coverage |
| **🔍 Full traceability & auditability** | Human-readable `Interpretation.txt`, machine-readable `Interpretation.json` | Meets regulatory (e.g., FDA AI/ML SaMD) and reproducibility requirements  |
| **🔄 Closed-loop refinement**           | Iterative selection → labeling → retraining → re-selection                  | Turns static training into adaptive, data-efficient model evolution       |

---

## 🧠 Technical Approach: How Selection Works

Each iteration performs a **two-stage filtering process**:

### 1. **Uncertainty Filtering (Model-Guided)**

- Runs inference (forward pass) on unlabeled images using your trained classifier.
- Computes uncertainty metrics (e.g., prediction entropy, margin) — *not for labeling, but for ranking*.
- Selects top `batch × candidateMultiplier` (e.g., 50 × 5 = 250) most uncertain candidates.

### 2. **Diversity Filtering (Embedding-Guided, Optional)**

- **If `--diversitySampling=True` (Recommended)**:
    - Extracts semantic embeddings via **ResNet18** (ImageNet-pretrained); falls back to normalized grayscale vectors if
      GPU/memory constrained.
    - Performs **K-means clustering** (default `clusterCount=10`) on candidate embeddings.
    - Selects up to `batch` images — *one per cluster* (prioritized by deterministic `HashScore`), ensuring broad visual
      coverage.
- **If disabled**: Uses top-`batch` uncertain images directly (risk: redundancy).

> 🔍 **Key Insight**: Uncertainty finds *where the model struggles*; diversity ensures *those struggles span the data
distribution*.

---

## 📂 What the Script Outputs (Per Run)

| File                          | Format                 | Purpose                                                      | Critical Notes                                                                                                                 |
|-------------------------------|------------------------|--------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------|
| `Iteration_<n>_Selected.csv`  | CSV (`imagePath`)      | **Labeling work order** for annotators                       | ✅ Standard input for Label Studio, CVAT, etc.<br>✅ Use absolute paths for reliable ingestion                                   |
| `Iteration_<n>_Selected.json` | JSON (list of paths)   | Programmatic consumption (e.g., custom tools)                | Same content as CSV, machine-friendly                                                                                          |
| `Iteration_<n>_Ingested.json` | JSON (`{path: label}`) | **Only if `--autoIngest=True`** — trace of *received* labels | Includes `null` for missing labels; enables audit                                                                              |
| `Interpretation.txt`          | Plain text             | **Human-readable summary & action plan**                     | Includes: benefit scores, cluster coverage, judgements, and concrete recommendations (e.g., *“Inspect top 20 for duplicates”*) |
| `Interpretation.json`         | JSON                   | Machine-readable run summary                                 | Used for automated reporting, dashboarding                                                                                     |
| `Interpretation.png`          | PNG                    | Visual: labeled samples per iteration                        | Generated only if `matplotlib` available                                                                                       |
| `Recommendations.txt`         | Plain text             | **Condensed to-do list**                                     | Prioritizes high-benefit batches; ideal for annotator briefings                                                                |

> 📝 `Interpretation.txt` always includes:  
> *“This active learning step selects real unlabeled images for manual
labeling. **No labels are simulated or generated automatically.**”*

---

## ⚙️ Full Parameter Reference

| Argument                 | Type    | Default            | Description                                                                     | Best Practice                                                                 |
|--------------------------|---------|--------------------|---------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| `--unlabeled`            | `str`   | *required*         | Path to folder of unlabeled images (scans recursively for `.jpg`, `.png`, etc.) | Use absolute path; ensure no labeled images remain                            |
| `--model`                | `str`   | `None`             | Path to `.pt` model weights for uncertainty scoring                             | If omitted, script scans `project/Step1` for runs                             |
| `--project`              | `str`   | `"Experiments"`    | Root project directory for output artifacts                                     | Organize experiments consistently                                             |
| `--iterations`           | `int`   | `3`                | Number of active learning iterations to run                                     | Start small (3–5); increase as labeling capacity allows                       |
| `--batch`                | `int`   | `10`               | Number of images to select per iteration                                        | Medical imaging: 10–50; crowdsourcing: 100+                                   |
| `--selectBatchSize`      | `int`   | `8`                | Inference batch size during uncertainty scoring                                 | Increase (16–32) on GPUs with ≥16GB VRAM                                      |
| `--numClasses`           | `int`   | `3`                | Number of expected classes (used for fallback labeling logic)                   | Must match your classification task                                           |
| `--dpi`                  | `int`   | `300`              | DPI for `Interpretation.png` figure                                             | Adjust for report embedding (e.g., `150` for web)                             |
| `--candidateMultiplier`  | `int`   | `5`                | Multiplier for candidate pool: `batch × candidateMultiplier`                    | Typical range: `3–7`; higher = more diversity options                         |
| `--diversitySampling`    | `flag`  | `False`            | Enable embedding-based clustering for diversity                                 | ✅ **Enable for medical imaging** to avoid redundancy                          |
| `--clusterCount`         | `int`   | `10`               | Target number of clusters when diversity is enabled                             | Set to `≈ √(candidate count)` or domain-informed (e.g., 5–8 for 3-class task) |
| `--autoIngest`           | `flag`  | `False`            | Pause and wait for human labels before next iteration                           | ⚠️ Use only with robust QA; otherwise keep `False`                            |
| `--ingestSignalPath`     | `str`   | `./ingest.signal`  | Path to signal file created to indicate labeling complete                       | Human creates empty file: `touch ingest.signal`                               |
| `--ingestLabeledFolder`  | `str`   | `./IngestedLabels` | Folder where `labels.csv` is placed for auto-ingest                             | Ensure write permissions; use absolute paths                                  |
| `--ingestTimeout`        | `int`   | `86400` (24h)      | Max seconds to wait for ingestion before aborting                               | Reduce for fast-turnaround teams (e.g., `3600` = 1h)                          |
| `--continueOnPartial`    | `flag`  | `False`            | Proceed even if not all selected images are labeled                             | ❌ Avoid in clinical settings; leads to inconsistent training                  |
| `--benefitThreshold`     | `float` | `0.4`              | Threshold to classify benefit as "Moderate"/"High"                              | Calibrate using `Interpretation.txt`; >0.4 = label                            |
| `--benefitWeightCluster` | `float` | `0.4`              | Weight of cluster coverage in `benefitScore`                                    | Increase to `0.6–0.8` if diversity is critical                                |

---

## 🚀 Usage Examples (Directly from Code)

The following examples are validated against actual command-line usage in the codebase:

### 🔬 Basic Exploration (Minimal Flags)

```bash
# Uses default model discovery (scans project/Step1), batch=10, iterations=3
python Step_8_ActiveLearning.py --project "Test" --unlabeled "All" --iterations 3 --numClasses 3
```

### 📦 Standard Batch Mode

```bash
# Explicit batch size, still uses discovered models
python Step_8_ActiveLearning.py --project "Test" --unlabeled "All" --iterations 3 --batch 50 --numClasses 3
```

### 🏭 Full-Scale Run

```bash
# 10 iterations, 50 images each — total 500 prioritized samples
python Step_8_ActiveLearning.py --project "Test" --unlabeled "All" --iterations 10 --batch 50 --numClasses 3
```

### ⚙️ Model-Specific + Tuned Inference

```bash
# Uses specific tuned model + larger inference batch (faster on GPU)
python Step_8_ActiveLearning.py \
  --project "Test" \
  --model "Test/Step1/Tuning/yolov8m-cls_LightAug" \
  --unlabeled "All" \
  --iterations 4 \
  --batch 10 \
  --numClasses 3 \
  --selectBatchSize 8
```

### 📊 Small Pilot Run (Fast Validation)

```bash
# Quick 2-iteration test with moderate batch
python Step_8_ActiveLearning.py \
  --project "Test" \
  --model "Test/Step1/Tuning/yolov8m-cls_LightAug" \
  --unlabeled "All" \
  --iterations 2 \
  --batch 20 \
  --numClasses 3
```

### 🌐 Diversity-Enabled (Recommended for Medical Imaging)

```bash
# Adds embedding-based clustering (10 clusters) to avoid redundancy
python Step_8_ActiveLearning.py \
  --project "Test" \
  --unlabeled "All" \
  --iterations 10 \
  --batch 10 \
  --numClasses 3 \
  --diversitySampling
```

> 💡 **Pro Tip**: Always start with a **small, diversity-enabled run** (e.g., `iterations=3`, `batch=20`,
`--diversitySampling`) to inspect `Interpretation.txt` before scaling.

---

## 🔄 Per-Iteration Workflow (10,000-ft View)

```mermaid
graph TD
A[Start: Unlabeled Pool] --> B["Score Uncertainty<br>(Model Inference)"]
B --> C["Top-K Candidates<br>(K = batch × multiplier)"]
C --> D{diversitySampling?}
D -->|Yes| E["Embed → Cluster → Pick Representatives"]
D -->|No| F["Top-batch Uncertain"]
E --> G["Score: benefit, coverage"]
F --> G
G --> H["Export Iteration_n_Selected.{csv,json}"]
H --> I{autoIngest?}
I -->|No| J["Remove from Pool → Next Iteration"]
I -->|Yes| K["Wait: labels.csv OR ingest.signal"]
K --> L["Validate: paths match?<br>file readable?"]
L --> M["Write Iteration_n_Ingested.json"]
M --> J
```

> 🔁 **Note**: Selected images are **immediately removed from the pool** (unless `autoIngest=True` delays removal until
> ingestion succeeds), ensuring no re-selection.

---

## 📥 Label Ingestion: `labels.csv` Specification

### ✅ Required Format

```csv
imagePath,label
/full/path/to/img_042.jpg,Melanoma
/full/path/to/img_119.jpg,Nevus
/full/path/to/img_205.jpg,Seborrheic
```

### 🔑 Critical Requirements

- **Header required**: `imagePath,label`
- **Absolute paths strongly recommended**: Relative paths or filenames only risk mismatches.
- **Class names must match training schema**: e.g., `"Melanoma"` (not `"melanoma"`, `"MEL"`, or `"melanoma "`).
- **No extra columns**: Parser expects exactly 2 columns.

### ⚠️ Path Matching Reality

- The script **string-matches** `imagePath` in CSV to paths in `Iteration_n_Selected.json`.
- If your labeling tool outputs relative paths (e.g., `img_042.jpg`), **normalize paths** before ingestion:
  ```python
  # During preprocessing (not in this script):
  df["imagePath"] = df["filename"].apply(lambda f: str(unlabeledRoot / f))
  ```

---

## ⚠️ The Truth About `autoIngest`: What It *Does* and *Does Not* Validate

| Validation Type                | Performed? | Details                                                                                                  |
|--------------------------------|------------|----------------------------------------------------------------------------------------------------------|
| ✅ **File existence & parsing** | Yes        | Checks `labels.csv` can be read as CSV.                                                                  |
| ✅ **Path overlap**             | Yes        | Confirms *some* paths in CSV match selected list (fails if `0` matches and `--continueOnPartial=False`). |
| ❌ **Label correctness**        | **No**     | Cannot detect medical mislabeling (e.g., Melanoma → Nevus).                                              |
| ❌ **Class validity**           | **No**     | Accepts `"melanoma "` (trailing space), `"Unknown"`, or misspellings.                                    |
| ❌ **Label-image alignment**    | Partial    | Only if path strings match — swapped labels in logic are undetected.                                     |
| ❌ **Annotator reliability**    | **No**     | No statistical QA (e.g., inter-rater agreement).                                                         |

> 🔐 **Clinical Imperative**:  
> **`autoIngest` is a *workflow automation* tool — not a quality assurance system.**  
> In medical AI, treat all ingested labels as *provisional* until validated.

---

## 🛡️ Recommended QA Protocol (For High-Stakes Domains)

Implement these *before* merging labels into training

| Layer                        | Action                                                                                  | Tooling Example                                   |
|------------------------------|-----------------------------------------------------------------------------------------|---------------------------------------------------|
| **1. Prevention**            | Use labeling UI with dropdowns (no free text), image preview, mandatory fields          | Label Studio templates with `Choices` and `Image` |
| **2. Schema Guardrails**     | Validate classes: `assert label.strip().title() in {"Melanoma", "Nevus", "Seborrheic"}` | Pre-ingestion script                              |
| **3. Statistical QA**        | Compute inter-annotator agreement (Cohen’s κ) on 10% overlap                            | `sklearn.metrics.cohen_kappa_score`               |
| **4. Model-Assisted Review** | Retrain on new batch → flag high-confidence model-human disagreements                   | Custom script using `ultralytics predict`         |
| **5. Expert Audit**          | Senior dermatologist reviews 5–10% random sample + all flagged items                    | Clinical review workflow                          |

> 📌 **Golden Rule**: If model performance *drops* after adding a new batch, suspect label noise — **do not proceed**
> without investigation.

---

## ⚡ Performance & Scalability Tips

| Scenario                     | Recommendation                                                                                                                                                                              |
|------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Large pool (>10k images)** | • Precompute & cache embeddings to disk (e.g., `embeddings.json`)<br>• Use `selectBatchSize=32` for faster inference<br>• Disable diversity for initial screening; enable for final batches |
| **GPU memory constrained**   | • Fallback to grayscale embeddings is automatic<br>• Reduce `selectBatchSize` (e.g., `4–8`)                                                                                                 |
| **Repeated experiments**     | • Reuse embeddings across runs (modify script to load from cache)<br>• Store `Interpretation.json` for meta-analysis                                                                        |

---

## 🔄 The Full Active Learning Cycle (Recommended Workflow)

1. **Dry Run**:
   ```bash
   python Step_8_ActiveLearning.py --unlabeled ./unlabeled --model best.pt --iterations 3 --batch 20 --dryRun
   ```
   → Inspect `Interpretation.txt`; verify selections make sense.

2. **Human Labeling (HITL Mode)**:
    - Label `Iteration_1_Selected.csv` first (highest benefit score).
    - Perform QA (expert spot-check, class balance review).

3. **Retrain & Validate**:
    - Merge new labels → retrain (Step 1 or fine-tune).
    - Run evaluation (Step 2) and robustness checks (Step 6).

4. **Iterate**:
    - Re-run Step 8 — uncertainty landscape has shifted; new high-value samples emerge.

> 📈 **Exit Criterion**: Stop when `benefitScore` < `benefitThreshold` *consistently* across iterations (diminishing
> returns).

---

## 📚 References & Next Steps

- **After labeling & retraining**:  
  → Re-run **Step 2 (Evaluation)** to quantify gains.  
  → Re-run **Step 6 (Robustness)** to ensure improvements generalize.  
  → Consider **Step 4 (Multi-Trial Validation)** for statistical confidence.
