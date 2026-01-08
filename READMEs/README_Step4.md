# Step 4 — Multi-Trial Validation & Statistical Confidence (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_4_MultiTrial.py` — a **statistically rigorous
validation module** designed to quantify the *true performance variability* of your model across data splits, moving
beyond single-run evaluation to establish **confidence intervals, stability metrics, and deployment readiness**.

> 🔔 **Key Philosophy**:  
> *“One evaluation run is an anecdote. Ten trials are evidence.”*  
> In medical AI, you cannot deploy based on a lucky data split — Step 4 quantifies uncertainty, exposes instability, and
> ensures your model generalizes reliably.

---

## 📌 When & Why to Use This Step

| Stage                                              | Purpose                                                                           | Why Step 4 Fits Here                                                                                     |
|----------------------------------------------------|-----------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| ✅ **After single-run evaluation (Step 2)**         | You have a point estimate (e.g., 92.1% accuracy) — now measure its *reliability*. | A single test set may over/under-estimate performance due to split bias (e.g., easy/hard cases in test). |
| ✅ **Before clinical deployment or publication**    | Regulatory bodies (FDA, CE) and journals demand statistical rigor.                | Provides confidence intervals, p-values, and effect sizes for claims.                                    |
| ✅ **When comparing architectures/hyperparameters** | Is Model A *truly* better than Model B, or just lucky?                            | Enables statistically significant comparisons (e.g., paired t-tests).                                    |
| ⚠️ **Not before tuning (Steps 1, 3)**              | Early models are too unstable for meaningful statistics.                          | Always finalize architecture/hyperparameters first.                                                      

> 💡 **Bottom Line**: Step 4 answers:  
> *“How much does my model’s performance *vary* across plausible data splits — and can I trust this model in
production?”*

---

## ✅ Core Benefits

| Benefit                           | Mechanism                                                          | Impact                                                                        |
|-----------------------------------|--------------------------------------------------------------------|-------------------------------------------------------------------------------|
| **📊 Statistical confidence**     | 10+ trials with random stratified splits → mean ± std, 95% CIs     | Replaces fragile point estimates with robust intervals (e.g., “92.1% ± 1.8%”) |
| **🔍 Stability assessment**       | Quantifies performance variance (e.g., accuracy std < 2% = stable) | Flags overfit or dataset-sensitive models before deployment                   |
| **⚖️ Fair model comparison**      | Paired trials on identical splits → eliminates split bias          | Enables apples-to-apples comparisons (critical for ablation studies)          |
| **📜 Regulatory compliance**      | Meets FDA AI/ML SaMD requirements for performance characterization | Supports pre-cert submissions with auditable statistics                       |
| **📉 Risk-aware decision making** | Worst-case performance across trials (e.g., min accuracy = 88.3%)  | Informs clinical safety thresholds (e.g., “Do not deploy if min < 90%”)       |

---

## 🧠 How Multi-Trial Validation Works

Step 4 executes two distinct modes — select based on your goal:

### 🔄 **Full Retraining Mode** (`--reevalOnly False`, default)

For each of `N` trials:

1. **Stratified split** of full dataset into `trainSplit` / `(1−trainSplit)`  
   → Ensures class balance across splits (critical for medical datasets).
2. **Retrain model** from scratch (same architecture/hyperparams) on training split.
3. **Evaluate** on held-out test split → record metrics (accuracy, F1, confusion matrix, etc.).
4. **Aggregate** results across trials → statistics, confidence intervals, worst-case.

> ⚠️ **Computationally expensive** but gold standard — measures *full pipeline* variability.

### 📏 **Re-Evaluation Only Mode** (`--reevalOnly`)

1. **Load best model** from Step 2 (no retraining).
2. **Evaluate on N different test splits** (same training data, new test sets).
3. **Aggregate** → metrics reflect *test set variability only*.

> ✅ **10–100× faster** — ideal for quick stability checks or large models.

---

## ⚙️ Full Parameter Reference

| Argument       | Type    | Default                               | Description                            | Best Practice                                               |
|----------------|---------|---------------------------------------|----------------------------------------|-------------------------------------------------------------|
| `--evalCsv`    | `str`   | `"Experiments/EvaluationResults.csv"` | Path to Step 2 `EvaluationResults.csv` | Must contain top-1 model path, arch, batch size             |
| `--dataset`    | `str`   | `"IQ-OTHNCCD-YOLO"`                   | Root of full dataset (train+val+test)  | Use *original* prepared dataset — not split subsets         |
| `--numTrials`  | `int`   | `10`                                  | Number of random splits to test        | ≥10 for stable stats; 30+ for publication                   |
| `--output`     | `str`   | *auto*                                | Output directory for results           | Explicitly set for reproducibility (e.g., `Test/Step4`)     |
| `--trainSplit` | `float` | `0.8`                                 | Train/test ratio (0.0–1.0)             | Match deployment scenario (e.g., `0.9` for small test sets) |
| `--epochs`     | `int`   | `50`                                  | Epochs per trial (retraining mode)     | Use same as Step 1 tuning; avoid overfitting                |
| `--batchSize`  | `int`   | *from evalCsv*                        | Override batch size                    | Keep consistent with original training                      |
| `--hparams`    | `str`   | `"hyperparameters.json"`              | Hyperparameters file path              | Must match architecture used in Step 2                      |
| `--reevalOnly` | `flag`  | `False`                               | Skip retraining; evaluate only         | ✅ Use for quick checks; ❌ Not for final validation          |

> 📌 **Pro Tip**: Start with `--reevalOnly --numTrials 5` for rapid feedback, then run full `--numTrials 30` for final
> validation.

---

## 🚀 Usage Examples (Directly from Code)

Validated against the script’s implementation:

### 🔬 Quick Stability Check (Recommended Start)

```bash
# Re-evaluate best model on 5 random test splits (fast)
python Step_4_MultiTrial.py \
  --evalCsv "Test/Step2/EvaluationResults.csv" \
  --dataset "PH2-YOLO" \
  --numTrials 5 \
  --reevalOnly
```

### 📊 Full Statistical Validation

```bash
# Retrain 10 times on 80/20 splits (gold standard)
python Step_4_MultiTrial.py \
  --evalCsv "Test/Step2/EvaluationResults.csv" \
  --dataset "PH2-YOLO" \
  --numTrials 10 \
  --output "Test/Step4" \
  --trainSplit 0.8 \
  --epochs 50
```

### 📈 Publication-Ready Analysis

```bash
# 30 trials, match original training config
python Step_4_MultiTrial.py \
  --evalCsv "Test/Step2/EvaluationResults.csv" \
  --dataset "PH2-YOLO" \
  --numTrials 30 \
  --output "Test/Step4_Paper" \
  --trainSplit 0.9 \
  --epochs 100 \
  --batchSize 32
```

### 🛠️ Debugging Workflow

```bash
# Test sensitivity to split ratio
python Step_4_MultiTrial.py \
  --evalCsv "Test/Step2/EvaluationResults.csv" \
  --dataset "PH2-YOLO" \
  --numTrials 5 \
  --trainSplit 0.5 \  # Stress test with small train set
  --reevalOnly
```

> 💡 **Clinical Recommendation**: Always report **mean ± std** and **min/max** — regulatory reviewers prioritize
> worst-case performance.

---

## 📂 What the Script Outputs (Per Run)

| File                                                                | Format | Purpose                                                        | Critical Notes                                                                           |
|---------------------------------------------------------------------|--------|----------------------------------------------------------------|------------------------------------------------------------------------------------------|
| `SummaryStatistics.json`                                            | JSON   | **Key metrics**: mean, std, min, max, 95% CI for all metrics   | Use for reports: `"accuracy": {"mean": 0.921, "std": 0.018, "min": 0.883, "max": 0.947}` |
| `TrialResults.json`                                                 | JSON   | Full per-trial metrics (accuracy, precision, recall, F1, etc.) | Enables deep dives into outlier trials                                                   |
| `TrialResults.csv`                                                  | CSV    | Tabular trial results                                          | Import into Excel/R/Python for custom analysis                                           |
| `WeightedMetrics.csv`                                               | CSV    | Per-class weighted metrics (precision, recall, F1)             | Critical for imbalanced medical datasets                                                 |
| `AllPredictions.npy`, `AllGroundTruths.npy`, `AllProbabilities.npy` | NumPy  | Raw arrays for custom analysis                                 | Compute custom metrics (e.g., sensitivity@95% specificity)                               |
| `CompleteResults.pkl`                                               | Pickle | Full Python object dump                                        | For programmatic access in notebooks                                                     |

> 📝 **Key Insight**: `SummaryStatistics.json` is your **single source of truth** for deployment decisions.

---

## 📊 Interpreting `SummaryStatistics.json`: Clinical Decision Framework

### 1. **Stability Assessment**

```json
"accuracy": {
"mean": 0.921,
"std": 0.018,
"cv": 0.0195,
"min": 0.883,
"max": 0.947
}
```

- ✅ **Stable**: `std < 0.02` and `cv (std/mean) < 0.02`
- ⚠️ **Unstable**: `std > 0.03` → investigate data quality or model architecture
- ❌ **Unsafe**: `min < clinical_threshold` (e.g., <0.90 for melanoma triage)

### 2. **Confidence Intervals (95%)**

```json
"95ci_lower": 0.905,
"95ci_upper": 0.937
```

→ Report as: *“Accuracy: 92.1% (95% CI: 90.5–93.7%)”* — required for publications.

### 3. **Worst-Case Performance**

```json
"min": 0.883
```

→ **Regulatory focus**: FDA wants to know the *floor*, not the ceiling.

### 4. **Class-Specific Variability**

Check `WeightedMetrics.csv` for per-class std:

| Class    | Precision (mean ± std) |
|----------|------------------------|
| Melanoma | 0.89 ± 0.05            |
| Nevus    | 0.95 ± 0.02            |
| SK       | 0.91 ± 0.04            |

→ High std for Melanoma? Prioritize collecting more malignant examples (Step 8).

---

## 🔄 Workflow: Multi-Trial Validation Process

```mermaid
graph TD
A[Best Model from Step 2] --> B{Mode?}
B -->|Full Retraining| C1[For each trial:<br>- Stratified split<br>- Retrain model<br>- Evaluate on test]
B -->|Re-eval Only| C2[For each trial:<br>- New test split<br>- Evaluate fixed model]
C1 --> D[Aggregate metrics<br>across trials]
C2 --> D
D --> E[Compute:<br>mean, std, min, max, 95% CI]
E --> F[Generate:<br>SummaryStatistics.json,<br>TrialResults.*, etc.]
F --> G[Clinical decision:<br>Stable? Safe? Deployable?]
```

> 🔁 **Note**: All splits are **stratified by class** — critical for medical datasets with rare conditions.

---

## ⚠️ Critical Cautions & Best Practices

| Risk                      | Mitigation                                            |
|---------------------------|-------------------------------------------------------|
| **Non-stratified splits** | Causes class imbalance in test sets → invalid metrics | ✅ Script uses `train_test_split(stratify=y)` — verified |
| **Data leakage**          | Accidental inclusion of test images in training       | ✅ Always use full original dataset (`--dataset`); script handles splitting |
| **Overfit trials**        | Evaluating on same split multiple times               | ✅ Each trial uses *new random seed* (fixed global seed + trial index) |
| **Ignoring worst-case**   | Reporting only mean accuracy                          | ✅ **Always report min/max** — clinical decisions depend on worst performance |
| **Small trial counts**    | `numTrials=3` → wide confidence intervals             | ✅ Use `numTrials≥10`; 30 for final validation |

> 📌 **Golden Rule for Medical AI**:  
> **If the 95% confidence interval includes your clinical decision threshold (e.g., 90%), the model is not ready for
deployment — collect more data or improve architecture.**

---

## 🛡️ Recommended Multi-Trial Workflow

1. **Quick check**: `--reevalOnly --numTrials 5` → assess stability.
2. **If stable (std < 0.02)**: Run full `--numTrials 30` for final validation.
3. **Analyze `SummaryStatistics.json`**:
    - ✅ Proceed if: `min > 0.90` and `std < 0.02`
    - ⚠️ Investigate if: `std > 0.03` or class-specific std high
    - ❌ Reject if: `min < clinical_threshold`
4. **Document**: Include mean ± std and 95% CI in all reports.

---

## 📈 Example Clinical Interpretation

| Metric                | Result                                                   | Clinical Assessment                                       |
|-----------------------|----------------------------------------------------------|-----------------------------------------------------------|
| Accuracy (mean ± std) | 92.1% ± 1.8%                                             | Good stability (std < 2%)                                 |
| Accuracy (min)        | 88.3%                                                    | ⚠️ **Below 90% triage threshold** — unsafe for deployment |
| Melanoma Recall (min) | 82.1%                                                    | ❌ Unacceptable — misses 1 in 5 malignancies               |
| **Action**            | **Collect more melanoma cases (Step 8 Active Learning)** | Prioritize high-uncertainty malignant images              |

---

## 📚 References & Next Steps

- **After multi-trial validation**:  
  → **Step 5 (Explainability)**: Check if low-performing trials share explanation patterns  
  → **Step 6 (Robustness)**: Test if stability holds under perturbations  
  → **Step 8 (Active Learning)**: Target data collection to reduce worst-case variance
