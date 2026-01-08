# Step 2 — Comprehensive Model Evaluation (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_2_Evaluate.py` — a **rigorous, multi-metric
validation module** that quantifies model performance across accuracy, robustness, calibration, and failure modes. This
is the *foundation* for all downstream steps and clinical deployment decisions.

> 🔔 **Key Philosophy**:  
> *“If you haven’t measured it, you can’t improve it — and you certainly can’t deploy it.”*  
> In medical AI, evaluation isn’t a checkbox — it’s the evidence base for clinical safety and efficacy.

---

## 📌 When & Why to Use This Step

| Stage                                          | Purpose                                                          | Why Step 2 Fits Here                                                            |
|------------------------------------------------|------------------------------------------------------------------|---------------------------------------------------------------------------------|
| ✅ **After model training/tuning (Step 1)**     | You have candidate models — now measure their *true* performance | Training metrics (e.g., train loss) are poor proxies for real-world performance |
| ✅ **Before any advanced analysis (Steps 3–8)** | All downstream steps depend on reliable evaluation metrics       | Garbage in → garbage out: flawed evaluation invalidates all subsequent steps    |
| ✅ **For regulatory submissions (FDA, CE)**     | Requires comprehensive performance characterization              | Step 2 generates auditable, standardized metrics required for SaMD approval     |
| ⚠️ **Not before training is complete**         | Evaluating incomplete models wastes resources                    | Always ensure training converged first (check Step 1 logs).                     

> 💡 **Bottom Line**: Step 2 answers:  
> *“How well does this model *actually* perform on unseen data — and where does it fail?”*

---

## ✅ Core Benefits

| Benefit                            | Mechanism                                                            | Impact                                                                         |
|------------------------------------|----------------------------------------------------------------------|--------------------------------------------------------------------------------|
| **📊 Multi-metric profiling**      | Accuracy, F1, precision, recall, ECE, confusion matrices             | Reveals hidden weaknesses (e.g., high accuracy but poor recall for malignancy) |
| **🔍 Failure mode analysis**       | Export misclassified samples to CSV for root-cause analysis          | Enables targeted data collection (Step 8) and augmentation fixes               |
| **🛡️ Calibration quantification** | Expected Calibration Error (ECE) + reliability curves                | Critical for clinical trust: “95% confident” should mean 95% accurate          |
| **📈 Standardized benchmarking**   | Aggregates runs → `EvaluationResults.csv` + `EvaluationSummary.json` | Enables fair comparisons across architectures/hyperparameters                  |
| **📜 Auditability & compliance**   | Machine-readable results + human-readable summary                    | Meets FDA AI/ML SaMD requirements for performance documentation                |

---

## 🧠 Supported Evaluation Modes

Step 2 operates in two tiers — select based on your needs:

### 📏 **Light Evaluation** (Default, `--heavy False`)

- **Metrics**: Top-1/Top-3 accuracy, latency, model size
- **Speed**: ~5–10 sec/run
- **Use case**: Quick iteration during development

### 📊 **Heavy Evaluation** (`--heavy --ece --exportFailures`)

- **All light metrics PLUS**:
    - Per-class precision/recall/F1
    - Confusion matrix (with figure)
    - Expected Calibration Error (ECE)
    - Misclassified samples export (`failures.csv`)
    - Reliability diagrams (if `--ece`)
- **Speed**: ~30–60 sec/run
- **Use case**: Final validation, regulatory submissions, clinical review

> 📝 **Critical Note**:  
> **Always use heavy evaluation for clinical models** — light evaluation misses critical failure modes.

---

## ⚙️ Full Parameter Reference

| Argument           | Type   | Default                   | Description                           | Best Practice                                                      |
|--------------------|--------|---------------------------|---------------------------------------|--------------------------------------------------------------------|
| `--project`        | `str`  | `"Experiments"`           | Root project directory                | Keep consistent with Step 1                                        |
| `--subset`         | `str`  | `"tuning"`                | Run subset: `tuning`, `runs`, `all`   | `"tuning"` for hyperparameter sweeps; `"all"` for final comparison |
| `--split`          | `str`  | `"test"`                  | Evaluation split: `"test"` or `"val"` | ✅ **Always use `"test"`** for unbiased final metrics               |
| `--outputFileName` | `str`  | `"EvaluationResults.csv"` | Output CSV name                       | Explicitly version (e.g., `Eval_v2_2025.csv`)                      |
| `--figuresDir`     | `str`  | `"EvaluationFigures"`     | Confusion matrix output folder        | Set to `Figures` for publication-ready plots                       |
| `--heavy`          | `flag` | `False`                   | Enable deep metrics                   | ✅ **Enable for clinical models**                                   |
| `--ece`            | `flag` | `False`                   | Compute Expected Calibration Error    | ✅ **Mandatory for medical AI**                                     |
| `--exportFailures` | `flag` | `False`                   | Export misclassifications to CSV      | ✅ **Enable to drive Step 8 Active Learning**                       |
| `--failFast`       | `flag` | `False`                   | Stop on first error                   | Use during debugging; disable for full runs                        |

> 💡 **Pro Tip**: Always run with:  
> `--heavy --ece --exportFailures --split test` for clinical validation.

---

## 🚀 Usage Examples (Directly from Code)

Validated against the script’s implementation:

### 🔬 Quick Development Check

```bash
# Light evaluation on tuning runs
python Step_2_Evaluate.py --project "Test" --subset "tuning"
```

### 📊 Clinical Validation (Recommended)

```bash
# Heavy evaluation on test set with failure analysis
python Step_2_Evaluate.py \
  --project "Test" \
  --subset "tuning" \
  --split "test" \
  --heavy \
  --ece \
  --exportFailures \
  --figuresDir "Figures" \
  --output "ClinicalValidation.csv"
```

### 📈 Publication-Ready Analysis

```bash
# Full evaluation + figures for all runs
python Step_2_Evaluate.py \
  --project "Test" \
  --subset "all" \
  --split "test" \
  --heavy \
  --ece \
  --exportFailures \
  --figuresDir "paper/figures" \
  --output "paper/EvaluationResults.csv"
```

### 🛠️ Debugging Workflow

```bash
# Fail fast on errors during development
python Step_2_Evaluate.py \
  --project "Test" \
  --subset "tuning" \
  --failFast
```

> 📌 **Clinical Recommendation**: Always use `--split test` — val set metrics are optimistically biased.

---

## 📂 What the Script Outputs

| File                     | Format                        | Purpose                                                              | Critical Notes                                     |
|--------------------------|-------------------------------|----------------------------------------------------------------------|----------------------------------------------------|
| `EvaluationResults.csv`  | CSV                           | **Master metrics table**: accuracy, latency, ECE, etc. for all runs  | Import into Excel/R for analysis; input for Step 3 |
| `EvaluationSummary.json` | JSON                          | Aggregated stats + top-5 models + failures                           | Machine-readable for dashboards                    |
| `failures.csv`           | CSV *(if `--exportFailures`)* | Misclassified samples: `imagePath, trueClass, predClass, confidence` | Drives Step 8 Active Learning prioritization       |
| `confusion_matrix.png`   | PNG *(if `--heavy`)*          | Visual confusion matrix per run                                      | Ready for reports/presentations                    |
| `runName/figures/`       | Folder                        | Per-run figures (CM, calibration if `--ece`)                         | Enables deep dive into individual models           |

> 📝 **Key Insight**: `EvaluationResults.csv` is the **single source of truth** for model selection.

---

## 📊 Interpreting `EvaluationResults.csv`: Clinical Decision Framework

### 1. **Primary Metrics (Must-Have)**

| Column            | Clinical Significance                                                   |
|-------------------|-------------------------------------------------------------------------|
| `top1_accuracy`   | Overall correctness — but insufficient alone                            |
| `melanoma_recall` | % of true melanomas correctly identified — **critical safety metric**   |
| `nevus_precision` | % of predicted nevi that are truly benign — avoids unnecessary biopsies |
| `ece`             | Expected Calibration Error — **must be <0.1 for clinical use**          |
| `latency_ms`      | Inference speed — affects clinical workflow                             |

### 2. **Red Flags (Automatic Rejection)**

- ❌ `melanoma_recall < 0.90` → Misses >10% of malignancies
- ❌ `ece > 0.15` → Dangerously overconfident predictions
- ❌ High `nevus → melanoma` errors → Unnecessary patient anxiety/procedures
- ❌ `latency_ms > 500` → Disrupts clinical workflow (for real-time use)

### 3. **Failure Analysis (`failures.csv`)**

```csv
imagePath,trueClass,predClass,confidence
test/Melanoma/img_042.jpg,Melanoma,Nevus,0.87
test/Nevus/img_119.jpg,Nevus,Melanoma,0.92
```

→ **Action triggers**:

- Cluster misclassifications by pattern (e.g., “all missed melanomas are amelanotic”)
- Feed hardest cases to Step 8 Active Learning

---

## 🔄 Workflow: Evaluation Process

```mermaid
graph TD
A["Trained Models from Step 1"] --> B{"Evaluation Mode?"}
B -->|"Light"| C1["Measure:<br>accuracy, latency, size"]
B -->|"Heavy"| C2["Measure all metrics +<br>confusion matrix, ECE"]
C2 --> D["Export failures.csv<br>(if --exportFailures)"]
C2 --> E["Generate figures/<br>confusion_matrix.png"]
C1 & C2 --> F["Aggregate -&gt;<br>EvaluationResults.csv"]
F --> G["Top-5 ranking +<br>EvaluationSummary.json"]
G --> H["Clinical decision:<br>Deploy? Retrain? Collect data?"]
```

> 🔁 **Note**: All evaluation uses **deterministic seeds** — results are reproducible.

---

## ⚠️ Critical Cautions & Best Practices

| Risk                         | Mitigation                                                |
|------------------------------|-----------------------------------------------------------|
| **Val set evaluation**       | Overestimates performance due to tuning leakage           | ✅ **Always use `--split test`** for final metrics |
| **Ignoring class imbalance** | High accuracy but poor minority-class performance         | ✅ Check per-class recall/precision — melanoma recall is non-negotiable |
| **ECE without context**      | ECE=0.05 is good for ImageNet but may be poor for medical | ✅ Compare to clinical requirements (e.g., FDA guidance) |
| **No failure analysis**      | Blind to systematic errors                                | ✅ **Always run `--exportFailures`** for clinical models |
| **Single-run evaluation**    | Vulnerable to split bias                                  | ✅ Follow with Step 4 (Multi-Trial) for statistical confidence |

> 📌 **Golden Rule for Medical AI**:  
> **If melanoma recall is not >95% *and* ECE < 0.1, the model is not safe for clinical use — regardless of overall
accuracy.**

---

## 🛡️ Recommended Evaluation Workflow

1. **After Step 1 training**: Run light evaluation (`--subset tuning`) for quick feedback.
2. **For top candidates**: Run heavy evaluation (`--heavy --ece --exportFailures --split test`).
3. **Analyze `EvaluationResults.csv`**:
    - ✅ Proceed if: `melanoma_recall ≥ 0.95`, `ece ≤ 0.10`, `latency ≤ 200ms`
    - ⚠️ Investigate if: any class recall < 0.90 or ECE > 0.12
    - ❌ Reject if: `melanoma_recall < 0.90` or ECE > 0.15
4. **Review `failures.csv`**: Prioritize patterns for Step 8 Active Learning.
5. **Document**: Include top metrics and failure analysis in validation report.

---

## 📈 Example Clinical Interpretation

| Model             | Top-1 Acc | Melanoma Recall | Nevus Precision | ECE      | Verdict                          |
|-------------------|-----------|-----------------|-----------------|----------|----------------------------------|
| yolov8m-LightAug  | 92.1%     | **96.3%**       | 89.2%           | 0.08     | ✅ **Deploy candidate**           |
| resnet50-HeavyAug | 93.7%     | 88.1%           | **94.5%**       | 0.12     | ⚠️ Unsafe — misses 12% melanomas |
| yolov8n-Baseline  | 89.3%     | 91.2%           | 85.7%           | **0.05** | ⚠️ Low accuracy — needs tuning   |

**Action**: Deploy yolov8m-LightAug; collect more amelanotic melanoma cases (from `failures.csv`) for next iteration.

---

## 📚 References & Next Steps

- **After evaluation**:  
  → **Step 3 (Visualization)**: Create bubble plots + calibration curves for review  
  → **Step 4 (Multi-Trial)**: Quantify stability of top candidates  
  → **Step 5 (Explainability)**: Verify top models attend to lesions, not artifacts  
  → **Step 8 (Active Learning)**: Prioritize collecting hard examples from `failures.csv`
