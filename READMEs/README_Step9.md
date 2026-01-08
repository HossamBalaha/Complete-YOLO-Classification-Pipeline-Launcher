# Step 9 — Domain Adaptation & Cross-Dataset Generalization (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_9_DomainAdaptation.py` — a **critical validation
module** that quantifies how well your model generalizes across data distributions (e.g., different hospitals, devices,
or populations) and provides actionable strategies to bridge performance gaps. This is essential for real-world clinical
deployment where "lab performance" ≠ "field performance."

> 🔔 **Key Philosophy**:  
> *“A model that only works on the data it was trained on is a lab curiosity — not a clinical tool.”*  
> In medical AI, domain shift (e.g., new dermoscope, skin tone variation, acquisition protocol) is the norm — not the
> exception. Step 9 turns generalization from a hope into a measurable engineering objective.

---

## 📌 When & Why to Use This Step

| Stage                                      | Purpose                                                       | Why Step 9 Is Mission-Critical                                                    |
|--------------------------------------------|---------------------------------------------------------------|-----------------------------------------------------------------------------------|
| ✅ **Before multi-site deployment**         | Tests model robustness to real-world distribution shifts      | A 95% accurate model dropping to 70% on new hospital data is clinically dangerous |
| ✅ **After collecting new data**            | Quantifies value of target-domain data for fine-tuning        | Answers: *“Is 50 new images from Hospital B worth labeling?”*                     |
| ✅ **For regulatory submissions**           | Demonstrates generalization capability (FDA SaMD requirement) | Required evidence for “real-world performance” claims                             |
| ✅ **During model lifecycle management**    | Monitors performance drift across sites/time                  | Enables proactive model updates before failures occur                             |
| ⚠️ **Not as a replacement for evaluation** | Must follow Step 2 (baseline evaluation)                      | Always establish source-domain performance first.                                 

> 💡 **Bottom Line**: Step 9 answers:  
> *“How much does my model’s performance degrade on this new target dataset — and can fine-tuning recover it?”*

---

## ✅ Core Benefits

| Benefit                                    | Mechanism                                                       | Impact                                                                         |
|--------------------------------------------|-----------------------------------------------------------------|--------------------------------------------------------------------------------|
| **📊 Quantified domain gap**               | Measures accuracy drop: *source → target (before adaptation)*   | Reveals hidden deployment risks (e.g., “Model drops 25% on darker skin tones”) |
| **📈 Adaptation ROI analysis**             | Tracks recovery: *target (before) → target (after fine-tuning)* | Justifies data collection costs (e.g., “10 target images → +15% accuracy”)     |
| **🛡️ Failure mode diagnosis**             | Interprets negative deltas (performance degradation)            | Pinpoints root causes: label mismatch, overfitting, architecture limitations   |
| **📜 Audit trail for regulators**          | `AdaptationReport.json` + `Interpretation.txt`                  | Meets FDA requirements for real-world performance characterization             |
| **🔄 Simulation mode for rapid iteration** | Deterministic fallback when GPU/training unavailable            | Enables quick experiments during development                                   |

---

## 🧠 How Domain Adaptation Works

### 1. **Evaluation Phase**

```mermaid
graph TD
A["Source Model<br>(e.g., PH2-trained)"] --> B{"Evaluate on Target Test Set"}
B --> C1["Before Adaptation Accuracy"]
C1 --> D["Fine-tune on Target Train/Val"]
D --> E["Evaluate on Target Test Set"]
E --> C2["After Adaptation Accuracy"]
C1 & C2 --> F["Delta = after - before"]
```

> 🔁 **Note**: All evaluation uses **target-domain test set only** — no data leakage.

### 2. **Adaptation Strategies**

| Strategy                       | When to Use                           | Clinical Example                      |
|--------------------------------|---------------------------------------|---------------------------------------|
| **Full fine-tuning** (default) | Ample target data (≥100 images/class) | Hospital B has full dataset           |
| **Head-only tuning**           | Limited target data (20–100 images)   | Only biopsy-confirmed cases available |
| **Freeze backbone**            | Very limited data (<20 images)        | Pilot study with 5 melanoma cases     |
| **Simulation mode**            | Rapid iteration (no GPU)              | Early exploration of domain gaps      |

---

## ⚙️ Full Parameter Reference

| Argument        | Type  | Default         | Description                                          | Clinical Best Practice                               |
|-----------------|-------|-----------------|------------------------------------------------------|------------------------------------------------------|
| `--sourceModel` | `str` | *auto-discover* | Path to source weights (e.g., `Step1/run/best.pt`)   | Explicitly specify for controlled experiments        |
| `--sourceData`  | `str` | *required*      | Source dataset path (for metadata)                   | Use same as Step 1 training data                     |
| `--targetData`  | `str` | *required*      | **Target dataset path** (must have `train/val/test`) | Critical: Must match clinical deployment environment |
| `--epochs`      | `int` | `5`             | Fine-tuning epochs                                   | Start with 5–10; avoid overfitting on small targets  |
| `--imgsz`       | `int` | `224`           | Input resolution                                     | Match source model; don’t change unless necessary    |
| `--batch`       | `int` | `8`             | Batch size                                           | Reduce for small GPU memory (e.g., `4` on 8GB VRAM)  |
| `--project`     | `str` | `"Experiments"` | Output directory                                     | Keep consistent with Steps 1–8                       |

> 💡 **Pro Tip**: Always run with explicit `--sourceModel` and `--targetData` — auto-discovery is for exploration only.

---

## 🚀 Usage Examples (Directly from Code)

### 🔬 Quick Domain Gap Assessment

```bash
# Measure performance drop on target data (no fine-tuning)
python Step_9_DomainAdaptation.py \
  --project "Test" \
  --sourceModel "Test/Step1/Tuning/yolov8m-cls_LightAug/best.pt" \
  --sourceData "PH2-YOLO" \
  --targetData "DERM7PT-YOLO"
```

### 📊 Full Adaptation Study (Recommended)

```bash
# Fine-tune + quantify recovery
python Step_9_DomainAdaptation.py \
  --project "Test" \
  --sourceModel "Test/Step1/Tuning/yolov8m-cls_LightAug/best.pt" \
  --sourceData "PH2-YOLO" \
  --targetData "DERM7PT-YOLO" \
  --epochs 10 \
  --batch 16 \
  --imgsz 224
```

### 📈 Multi-Site Validation

```bash
# Test generalization across 3 hospitals
python Step_9_DomainAdaptation.py \
  --sourceModel "CentralHospital/best.pt" \
  --sourceData "Central-YOLO" \
  --targetData "HospitalA-YOLO"
python Step_9_DomainAdaptation.py \
  --sourceModel "CentralHospital/best.pt" \
  --sourceData "Central-YOLO" \
  --targetData "HospitalB-YOLO"
python Step_9_DomainAdaptation.py \
  --sourceModel "CentralHospital/best.pt" \
  --sourceData "Central-YOLO" \
  --targetData "HospitalC-YOLO"
```

### ⚡ Rapid Simulation (Development)

```bash
# Deterministic estimate without GPU
python Step_9_DomainAdaptation.py \
  --sourceModel "dummy" \  # Triggers fallback
  --sourceData "PH2-YOLO" \
  --targetData "DERM7PT-YOLO" \
  --epochs 5
```

> 📌 **Clinical Recommendation**: Always include **demographic metadata** in target dataset names (e.g.,
`DERM7PT-DarkSkin-YOLO`) to track bias.

---

## 📂 What the Script Outputs (Per Run)

| File                          | Format     | Purpose                                        | Critical Notes                        |
|-------------------------------|------------|------------------------------------------------|---------------------------------------|
| `AdaptationReport.json`       | JSON       | **Core metrics**: before/after accuracy, delta | Machine-readable for dashboards       |
| `Interpretation.txt`          | Plain text | **Human-readable analysis & recommendations**  | Includes clinical action items        |
| `Interpretation.json`         | JSON       | Structured judgment + confidence level         | Enables automated decision pipelines  |
| `Interpretation.png`          | PNG        | Visual: before vs. after accuracy bar chart    | Great for stakeholder presentations   |
| `Step9/run_name/DomainAdapt/` | Folder     | Fine-tuned weights (if successful)             | Contains `best.pt` for downstream use |

### Example `AdaptationReport.json`

```json
{
  "sourceModel": "PH2-YOLO/Step1/yolov8m/best.pt",
  "sourceData": "PH2-YOLO",
  "targetData": "DERM7PT-YOLO",
  "epochs": 5,
  "beforeACC": 0.6821,
  "afterACC": 0.8934,
  "delta": 0.2113
}
```

### Example `Interpretation.txt` Snippet

```
Before adaptation accuracy: 0.6821
After adaptation accuracy: 0.8934
Delta (after - before): 0.2113

Improvement observed after adaptation.
Recommendation: validate on held-out target subsets and consider saving adapted weights.

Suggested next steps:
  - If improved: run Step_6_Robustness and Step_2_Evaluate on the adapted model
  - Consider multi-trial adaptation to estimate variance.
```

> 📝 **Key Insight**: The `delta` value is your **domain adaptation ROI** — track it across sites.

---

## 📊 Interpreting Results: Clinical Decision Framework

### 1. **Delta (Δ) Interpretation**

| Delta Range           | Clinical Assessment  | Action                                              |
|-----------------------|----------------------|-----------------------------------------------------|
| **Δ ≥ +0.05**         | Strong recovery      | ✅ Deploy adapted model; document improvement        |
| **+0.01 ≤ Δ < +0.05** | Moderate recovery    | ⚠️ Validate on critical subgroups (e.g., dark skin) |
| **-0.01 < Δ < +0.01** | No meaningful change | 🔍 Collect more target data; try head-only tuning   |
| **Δ ≤ -0.01**         | **Degradation**      | ❌ **Do not deploy**; investigate root cause         |

### 2. **Root Cause Diagnosis (For Δ ≤ -0.01)**

| Symptom                     | Likely Cause                                                               | Clinical Mitigation                                     |
|-----------------------------|----------------------------------------------------------------------------|---------------------------------------------------------|
| Large Δ drop + high overfit | Small target dataset                                                       | → Collect ≥20 samples/class; use head-only tuning       |
| Δ negative + label mismatch | Class name inconsistency (e.g., "Melanoma" vs "Malignant")                 | → Standardize labels with `DatasetConfig.json` (Step 0) |
| Δ negative + high variance  | Target domain fundamentally different (e.g., histopathology vs dermoscopy) | → Retrain from scratch; collect bridging data           |

### 3. **Confidence Assessment**

| Confidence Level | When                                 | Trust Level                                |
|------------------|--------------------------------------|--------------------------------------------|
| **High**         | Real training + evaluation completed | ✅ Use for deployment decisions             |
| **Low**          | Deterministic simulation used        | ⚠️ Treat as estimate; validate empirically |

---

## ⚠️ Critical Cautions & Best Practices

| Risk                              | Mitigation                                       |
|-----------------------------------|--------------------------------------------------|
| **Test set leakage**              | Target train/val/test contamination              | ✅ Verify target dataset has strict separation |
| **Label space mismatch**          | Source: 3 classes, Target: 2 classes             | ✅ Use Step 0 to standardize class mappings |
| **Overfitting on small targets**  | 5 epochs on 20 images → perfect train, poor test | ✅ Start with `--epochs 3`; monitor val loss |
| **Ignoring subgroup performance** | Overall Δ positive but drops on dark skin        | ✅ Stratify target test set by demographics |
| **Single-run evaluation**         | One split → unreliable Δ                         | ✅ Follow with Step 4 (Multi-Trial) for confidence intervals |

> 📌 **Golden Rule for Medical AI**:  
> **If accuracy drops >15% on any demographic subgroup (e.g., Fitzpatrick V-VI), the model is unsafe for deployment —
regardless of overall metrics.**

---

## 🛡️ Recommended Domain Adaptation Workflow

1. **Baseline measurement**:
   ```bash
   python Step_9_DomainAdaptation.py --sourceModel X --targetData Y
   ```
2. **Analyze `Interpretation.txt`**:
    - ✅ If Δ ≥ +0.05: Proceed to Step 2 (re-evaluate)
    - ⚠️ If -0.01 < Δ < +0.05: Try head-only tuning (`--epochs 20` with frozen backbone)
    - ❌ If Δ ≤ -0.01: Diagnose with label audit + subgroup analysis
3. **Validate adapted model**:
    - Run Step 2 (Evaluation) on target test set
    - Run Step 6 (Robustness) on target data
    - Run Step 5 (Explainability) to verify attention remains lesion-focused
4. **Document**: Include Δ metrics in model validation report.

---

## 📈 Example Clinical Domain Adaptation Report

| Target Site                | Before ACC | After ACC | Δ          | Verdict                          |
|----------------------------|------------|-----------|------------|----------------------------------|
| Hospital A (same device)   | 0.921      | 0.937     | +0.016     | ✅ Deploy                         |
| Hospital B (new device)    | 0.783      | 0.892     | +0.109     | ✅ Deploy after validation        |
| **Hospital C (dark skin)** | **0.621**  | **0.683** | **+0.062** | ⚠️ **Investigate subgroup drop** |

**Action**: For Hospital C, collect 50 additional dark-skin melanoma cases (Step 8 Active Learning) before deployment.

---

## 📚 References & Next Steps

- **After domain adaptation**:  
  → **Step 2 (Re-evaluation)**: Validate adapted model on target test set  
  → **Step 6 (Robustness)**: Test adapted model under target-domain perturbations  
  → **Step 5 (Explainability)**: Verify attention remains clinically plausible  
  → **Step 1 (Retrain)**: If Δ ≤ -0.05, consider full retraining on combined data
