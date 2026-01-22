# Step 10 — Fairness & Subgroup Bias Analysis (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_10_Fairness.py` — a **critical ethical
validation module** that quantifies performance disparities across demographic or clinical subgroups (e.g., skin tone,
age, gender, device type). This is non-negotiable for clinical AI where biased models can cause real-world harm.

> 🔔 **Key Philosophy**:  
> *“A model that works well on average but fails for vulnerable subgroups is not just flawed — it’s dangerous.”*  
> In medical AI, fairness isn’t optional — it’s a clinical safety requirement. Step 10 turns bias detection from a
> theoretical concern into a measurable, actionable engineering process.

---

## 📌 When & Why to Use This Step

| Stage                                      | Purpose                                                       | Why Step 10 Is Non-Negotiable                                  |
|--------------------------------------------|---------------------------------------------------------------|----------------------------------------------------------------|
| ✅ **Before any clinical deployment**       | Measures performance gaps across subgroups                    | FDA requires bias assessment for SaMD approval (2023 guidance) |
| ✅ **After domain adaptation (Step 9)**     | Checks if adaptation improved/worsened subgroup disparities   | Fine-tuning can unintentionally amplify biases                 |
| ✅ **During dataset curation**              | Identifies underrepresented subgroups needing data collection | Proactively addresses bias at the data level                   |
| ✅ **For regulatory submissions**           | Provides auditable fairness metrics for FDA/CE                | Required evidence for “equitable performance” claims           |
| ⚠️ **Not as a replacement for evaluation** | Must follow Step 2 (overall accuracy)                         | High average accuracy ≠ fair performance                       |

> 💡 **Bottom Line**: Step 10 answers:  
> *“Does my model perform equitably across all patient subgroups — and if not, which groups are at risk?”*

---

## ✅ Core Benefits

| Benefit                                | Mechanism                                                          | Impact                                                               |
|----------------------------------------|--------------------------------------------------------------------|----------------------------------------------------------------------|
| **📊 Quantified disparity**            | Computes `disparity = max(accuracy) - min(accuracy)` across groups | Reveals hidden inequities (e.g., “95% overall but 70% on dark skin”) |
| **🔍 Subgroup risk identification**    | Per-group accuracy + sample counts                                 | Pinpoints vulnerable populations needing intervention                |
| **🛡️ Actionable mitigation guidance** | Threshold-based recommendations (FDA-aligned)                      | Turns findings into concrete engineering steps                       |
| **📜 Regulatory compliance**           | `FairnessReport.json` + `Interpretation.txt`                       | Meets FDA AI/ML SaMD fairness documentation requirements             |
| **📉 Early bias detection**            | Identifies issues before deployment                                | Prevents costly recalls and patient harm                             |

---

## 🧠 How Fairness Analysis Works

### 1. **Input Requirements**

Your `predictions.csv` **must contain**:

```csv
imagePath,label,pred,confidence,group
/path/to/img1.jpg,Melanoma,Melanoma,0.92,Fitzpatrick_IV
/path/to/img2.jpg,Nevus,Melanoma,0.87,Fitzpatrick_VI
...
```

- **`group` column**: Subgroup identifier (e.g., skin tone, age bracket, hospital site)
- **`label`**: Ground truth class
- **`pred`**: Model prediction

### 2. **Analysis Workflow**

```mermaid
graph TD
A[Predictions CSV] --> B[Parse subgroup column]
B --> C[Compute per-group accuracy]
C --> D[Calculate disparity = max - min]
D --> E[Generate FairnessReport.json]
E --> F[Interpretation.txt + Recommendations.txt]
```

> 🔁 **Note**: All metrics use **deterministic computation** — results are reproducible.

---

## ⚙️ Full Parameter Reference

| Argument        | Type  | Default         | Description                                 | Clinical Best Practice                        |
|-----------------|-------|-----------------|---------------------------------------------|-----------------------------------------------|
| `--predictions` | `str` | *required*      | Path to predictions CSV (e.g., from Step 9) | Must include `group`, `label`, `pred` columns |
| `--project`     | `str` | `"Experiments"` | Output directory                            | Keep consistent with Steps 1–9                |
| `--dpi`         | `int` | `300`           | Figure resolution                           | `300+` for regulatory submissions             |

> 💡 **Pro Tip**: Always generate predictions with subgroup metadata — add `group` during data preparation (Step 0).

---

## 🚀 Usage Examples (Directly from Code)

### 🔬 Basic Fairness Check

```bash
# Analyze predictions from domain adaptation
python Step_10_Fairness.py \
  --project "Test" \
  --predictions "Test/Step9/yolov8m/DomainAdapt/results.csv"
```

### 📊 Regulatory-Ready Analysis

```bash
# High-res figures for FDA submission
python Step_10_Fairness.py \
  --project "ClinicalTrial" \
  --predictions "ClinicalTrial/Step9/AdaptedModel/results.csv" \
  --dpi 600
```

### 🔄 Integration Workflow

```bash
# Complete fairness-aware pipeline
# Option A: Save per-image predictions during training (Step 1):
#   python Step_1_Train.py --dataset "PH2" --savePredictions
# Option B: Aggregate per-run Predictions.csv files under `Experiments/` into `predictions.csv`, then:
python Step_10_Fairness.py --predictions predictions_with_group.csv
```

> 📌 **Clinical Recommendation**: Use standardized subgroup categories:
> - **Skin tone**: Fitzpatrick I-VI (not “light/dark”)
> - **Age**: Pediatric (<18), Adult (18-65), Geriatric (>65)
> - **Device**: Dermlite DL3, DL4, Handyscope, etc.

---

## 📂 What the Script Outputs

| File                  | Format     | Purpose                                           | Critical Notes                       |
|-----------------------|------------|---------------------------------------------------|--------------------------------------|
| `FairnessReport.json` | JSON       | **Core metrics**: per-group accuracy, disparity   | Machine-readable for dashboards      |
| `Interpretation.txt`  | Plain text | **Human-readable analysis & FDA-aligned actions** | Includes clinical mitigation steps   |
| `Interpretation.json` | JSON       | Structured judgment + confidence level            | Enables automated compliance checks  |
| `Recommendations.txt` | Plain text | **Executive summary** for stakeholders            | One-sentence action items            |
| `Interpretation.png`  | PNG        | Visual: per-group accuracy bar chart              | Essential for regulatory submissions |

### Example `FairnessReport.json`

```json
{
  "groups": {
    "Fitzpatrick_I-II": {
      "accuracy": 0.942,
      "count": 85
    },
    "Fitzpatrick_III-IV": {
      "accuracy": 0.918,
      "count": 92
    },
    "Fitzpatrick_V-VI": {
      "accuracy": 0.783,
      "count": 42
    }
  },
  "disparity": 0.159
}
```

### Example `Interpretation.txt` Snippet

```
Disparity metric (max difference between groups): 0.159

High disparity detected (>= 0.1). This indicates potential bias or under-representation.
Recommended actions: targeted data collection for low-performing groups, reweighting, or stratified augmentation.
```

> 📝 **Key Insight**: **Disparity ≥ 0.1** triggers FDA-level concern — document mitigation plans.

---

## 📊 Interpreting Results: Clinical Safety Framework

### 1. **Disparity Thresholds (FDA-Aligned)**

| Disparity     | Clinical Risk | Regulatory Status                                        |
|---------------|---------------|----------------------------------------------------------|
| **≥ 0.10**    | **Critical**  | ❌ Unacceptable for deployment — requires mitigation plan |
| **0.05–0.09** | Moderate      | ⚠️ Monitor closely; document risk mitigation             |
| **< 0.05**    | Low           | ✅ Acceptable with ongoing monitoring                     |

### 2. **Sample Size Validation**

| Group Count | Reliability         | Action                                 |
|-------------|---------------------|----------------------------------------|
| **≥ 100**   | High confidence     | Trust metrics                          |
| **30–99**   | Moderate confidence | Report with CI; monitor                |
| **< 30**    | **Low confidence**  | ❌ **Do not deploy**; collect more data |

### 3. **Critical Subgroup Checklist**

For **Fitzpatrick V-VI** (or other vulnerable groups):

- ✅ Accuracy ≥ 0.85
- ✅ Sample count ≥ 50
- ✅ Disparity vs. majority group ≤ 0.05  
  → **All must pass** for clinical deployment.

---

## ⚠️ Critical Cautions & Best Practices

| Risk                           | Mitigation                                               |
|--------------------------------|----------------------------------------------------------|
| **Missing `group` column**     | Script fails silently → always validate CSV schema first | ✅ Use `head -5 predictions.csv` to verify columns |
| **Small subgroup samples**     | High variance → false confidence in metrics              | ✅ **Never deploy with <30 samples/group** |
| **Post-hoc grouping**          | Data dredging → spurious disparities                     | ✅ Pre-define subgroups in study protocol (Step 0) |
| **Ignoring intersectionality** | Fitzpatrick V + age >65 → compounded risk                | ✅ Analyze intersectional groups (e.g., `"FitzV_Geriatric"`) |
| **Single-metric focus**        | Accuracy ≠ clinical utility                              | ✅ Also compute per-group **sensitivity** for malignancy |

> 📌 **Golden Rule for Medical AI**:  
> **If any protected subgroup (e.g., Fitzpatrick V-VI) has accuracy <85% *or* disparity >0.1, the model is unsafe for
clinical use — regardless of overall performance.**

---

## 🛡️ Recommended Fairness Workflow

1. **Prepare predictions**:
   ```bash
   # Generate per-image predictions by saving them during training or evaluation.
   # Option A: In Step 1, enable `--savePredictions` to write Predictions.csv per run:
   #   python Step_1_Train.py --dataset "PH2" --savePredictions
   # Option B: If you already have runs, run Step 2 to aggregate results and then collect per-run Predictions.csv files
   # and concatenate them into a single `predictions.csv` for fairness analysis.
   ```
2. **Add subgroup metadata**:
   ```text
   # Add a 'group' column to your predictions.csv (example shown conceptually):
   # df["group"] = df[...]  # e.g., map imagePath -> Fitzpatrick category
   ```
3. **Run fairness analysis**:
   ```bash
   python Step_10_Fairness.py --predictions predictions_with_group.csv
   ```
4. **Analyze `Interpretation.txt`**:
    - ✅ If disparity < 0.05: Proceed to deployment
    - ⚠️ If 0.05 ≤ disparity < 0.10: Implement mitigation (Step 8 Active Learning)
    - ❌ If disparity ≥ 0.10: Halt deployment; collect subgroup data
5. **Document**: Include disparity metrics in FDA submission.

---

## 📈 Example Clinical Fairness Report

| Subgroup             | Accuracy  | Count  | Risk Level              |
|----------------------|-----------|--------|-------------------------|
| Fitzpatrick I-II     | 0.942     | 85     | Low                     |
| Fitzpatrick III-IV   | 0.918     | 92     | Low                     |
| **Fitzpatrick V-VI** | **0.783** | **42** | **Critical**            |
| **Disparity**        | **0.159** | —      | **FDA Action Required** |

**Action Plan**:

1. Collect 50 additional Fitzpatrick V-VI melanoma cases (Step 8 Active Learning)
2. Apply Fitzpatrick-specific augmentation (Step 1 `--balanceMethod augmentation`)
3. Retrain and re-evaluate fairness (Steps 1 → 10)

---

## 📚 References & Next Steps

- **After fairness analysis**:  
  → **Step 8 (Active Learning)**: Prioritize collecting samples for underperforming subgroups  
  → **Step 1 (Retrain)**: Apply subgroup-specific augmentation  
  → **Step 5 (Explainability)**: Verify model attends to lesions (not skin tone artifacts)  
  → **Step 2 (Re-evaluate)**: Confirm disparity reduction  
