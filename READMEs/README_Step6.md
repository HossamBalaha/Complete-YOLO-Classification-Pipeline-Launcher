# Step 6 — Robustness Evaluation (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_6_Robustness.py` — a systematic stress-testing
module designed to **quantify how your model performs under realistic input degradations**, simulating real-world
challenges like poor lighting, compression artifacts, sensor noise, or image quality variations. This is *essential* for
clinical AI where model failures can have serious consequences.

> 🔔 **Key Philosophy**:  
> *“A model that only works on clean lab data is not ready for the real world.”*  
> Robustness testing exposes hidden failure modes *before* deployment — turning defensive engineering into proactive
> risk mitigation.

---

## 📌 When & Why to Use This Step

| Stage                                                           | Purpose                                                                 | Why Step 6 Fits Here                                                                               |
|-----------------------------------------------------------------|-------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------|
| ✅ **After model evaluation (Step 2) and tuning (Steps 1, 3–5)** | You know baseline performance — now test *stability* under stress.      | A high-accuracy model that collapses under minor perturbations is unsafe for clinical use.         |
| ✅ **Before active learning (Step 8) or compression (Step 7)**   | Robustness gaps guide *where* to collect more data or *how* to augment. | If brightness shifts cause >15% accuracy drop, prioritize collecting images under varied lighting. |
| ⚠️ **Not as a replacement for evaluation**                      | Robustness ≠ accuracy — both must be measured.                          | Always run Step 2 first on clean data.                                                             

> 💡 **Bottom Line**: Step 6 answers:  
> *“How much does my model’s performance degrade when inputs deviate from ideal lab conditions — and which degradations
are most dangerous?”*

---

## ✅ Core Benefits

| Benefit                          | Mechanism                                                                   | Impact                                                                  |
|----------------------------------|-----------------------------------------------------------------------------|-------------------------------------------------------------------------|
| **🔍 Failure mode detection**    | Controlled perturbation sweeps (e.g., noise, brightness, JPEG)              | Reveals hidden weaknesses invisible on clean test sets                  |
| **📊 Quantified sensitivity**    | Accuracy & ECE per perturbation × level                                     | Objective metrics to prioritize mitigation efforts                      |
| **🛡️ Risk-aware deployment**    | Identifies unsafe operating conditions (e.g., “avoid if JPEG quality < 70”) | Enables guardrails, fallback logic, or user warnings                    |
| **📈 Data & training guidance**  | Pinpoints which augmentations would help most                               | Informs Step 8 (active learning) or Step 1 (retraining with robust aug) |
| **📜 Auditability & compliance** | `Interpretation.txt` provides evidence of stress testing                    | Meets regulatory expectations (e.g., FDA AI/ML SaMD pre-cert)           |

---

## 🧠 Supported Perturbations & Interpretation of `levels`

Step 6 applies *deterministic, reproducible* image perturbations. The meaning of `levels` is **perturbation-specific**:

| Perturbation     | Description                              | Typical `levels`                            | Clinical Relevance                          |
|------------------|------------------------------------------|---------------------------------------------|---------------------------------------------|
| **`gaussian`**   | Additive Gaussian noise (σ = level)      | `[5, 10, 20]` → σ=5,10,20 (pixel intensity) | Simulates sensor noise, low-light grain     |
| **`brightness`** | Adjust brightness (factor = 1 ± level)   | `[0.1, 0.2, 0.3]` → ±10%, ±20%, ±30%        | Simulates under/over-exposure in dermoscopy |
| **`jpeg`**       | JPEG compression (quality = 100 − level) | `[10, 20, 30]` → QF=90, 80, 70              | Simulates telemedicine upload artifacts     |
| **`blur`**       | Gaussian blur (σ = level)                | `[0.5, 1.0, 1.5]`                           | Simulates motion blur or focus errors       |
| **`contrast`**   | Adjust contrast (factor = 1 ± level)     | `[0.1, 0.2, 0.3]`                           | Simulates uneven illumination               |
| **`rotate`**     | Random rotation (±level degrees)         | `[5, 10, 15]`                               | Tests orientation invariance                |

> 📝 **Critical Note**:
> - Levels are **absolute**, not relative — `jpeg:30` always means JPEG quality 70.
> - Always validate perturbations visually (e.g., `level=30` JPEG should look realistically compressed).

---

## ⚙️ Full Parameter Reference

| Argument          | Type  | Default                      | Description                            | Best Practice                                  |
|-------------------|-------|------------------------------|----------------------------------------|------------------------------------------------|
| `--dataset`       | `str` | *required*                   | Root of dataset (must contain `test/`) | Use same as Step 2 (ensures fair comparison)   |
| `--model`         | `str` | `None`                       | Path to `.pt` weights                  | If omitted, scans `project/Step1` for all runs |
| `--project`       | `str` | `"Experiments"`              | Output directory                       | Keep consistent with Steps 1–5                 |
| `--perturbations` | `str` | `"gaussian,brightness,blur"` | Comma-separated perturbation names     | Start with 3–4 clinically relevant ones        |
| `--levels`        | `str` | `"5,10,20"`                  | Comma-separated numeric levels         | Match perturbation semantics (see table above) |
| `--batch`         | `int` | `8`                          | Inference batch size                   | Increase (16–32) on GPUs; reduce if OOM        |
| `--maxSamples`    | `int` | `200`                        | Max test images to perturb/evaluate    | ≥100 for stable stats; 500+ for publication    |
| `--dpi`           | `int` | `300`                        | DPI for `Interpretation.png`           | `150` for web; `300+` for reports              |

> 📌 **Pro Tip**: Use `--maxSamples 500` for final validation — small samples (<50) hide variance.

---

## 🚀 Usage Examples (Directly from Code)

Validated against the script’s implementation:

### 🔬 Basic Robustness Scan

```bash
# Test 3 perturbations (noise, brightness, JPEG) at light/moderate levels
python Step_6_Robustness.py \
  --dataset "PH2-YOLO" \
  --project "Test" \
  --perturbations "gaussian,brightness,jpeg" \
  --levels "5,10,20" \
  --batch 16
```

### 🎯 Model-Specific Deep Dive

```bash
# Evaluate tuned model on extended perturbation levels
python Step_6_Robustness.py \
  --dataset "PH2-YOLO" \
  --project "Test" \
  --model "Test/Step1/Tuning/yolov8m-cls_LightAug" \
  --perturbations "gaussian,brightness,jpeg,blur" \
  --levels "5,10,20,30" \
  --batch 16 \
  --maxSamples 500
```

### ⚡ Fast Iteration (Development)

```bash
# Quick check with 100 samples for rapid feedback
python Step_6_Robustness.py \
  --dataset "PH2-YOLO" \
  --project "Test" \
  --model "Test/Step1/Tuning/yolov8m-cls_LightAug" \
  --perturbations "brightness,jpeg" \
  --levels "10,20" \
  --batch 32 \
  --maxSamples 100
```

> 💡 **Clinical Recommendation**: Always include `jpeg` and `brightness` — they model the most common telemedicine
> artifacts.

---

## 📂 What the Script Outputs (Per Run)

| File                 | Format     | Purpose                                                                       | Critical Notes                                                  |
|----------------------|------------|-------------------------------------------------------------------------------|-----------------------------------------------------------------|
| `Robustness.json`    | JSON       | Full machine-readable report: accuracy, samples, ECE per perturbation × level | Use for dashboards, regression testing                          |
| `Interpretation.txt` | Plain text | **Human-readable analysis, risk assessment, and actionable recommendations**  | Includes: per-perturbation breakdown, drop %, mitigation advice |
| `Interpretation.png` | PNG        | Visual: accuracy bar chart across perturbations/levels                        | Great for stakeholder presentations                             |
| `Step6/run_name/`    | Folder     | Isolated artifacts per model run                                              | Enables comparative analysis across models                      |

> 📝 `Interpretation.txt` always includes:  
> *“Small sample sizes per level reduce confidence in the measured accuracy; aim for ≥30 samples per level when
possible.”*

---

## 🔄 Workflow: How Robustness Testing Works

```mermaid
graph TD
A["Clean Test Set"] --> B{"For each perturbation"}
B --> C1["gaussian @ levels: 5,10,20"]
B --> C2["brightness @ levels: 0.1,0.2,0.3"]
B --> C3["jpeg @ levels: 10,20,30"]
C1 --> D["Perturb images"]
C2 --> D
C3 --> D
D --> E["Run inference<br>(batched, maxSamples)"]
E --> F["Compute: accuracy, ECE"]
F --> G["Aggregate -&gt; Robustness.json"]
G --> H["Generate Interpretation.txt + .png"]
```

> 🔁 **Note**: Perturbations are applied *on-the-fly* — no permanent dataset modification.

---

## 📊 Interpreting `Interpretation.txt`: Key Sections

### 1. **Overall Summary**

```
- Best observed accuracy (baseline): 0.921
- Average accuracy across all perturbations/levels: 0.842
- Worst observed accuracy: 0.687
```

→ Focus on **worst-case drop** (`baseline - worst = 23.4%`).

### 2. **Per-Perturbation Deep Dive**

```
jpeg:
  - mean accuracy: 0.792 | best: 0.881 | worst: 0.687
  - max drop from baseline: 23.4%
    - Level 30: acc=0.687, samples=200
  => Recommendation: Large drop observed. Strongly consider adding this perturbation to training augmentation...
```

→ **Action trigger**:

- **>15% drop** → urgent mitigation (augmentation, robust training)
- **5–15% drop** → targeted fixes (calibration, data collection)
- **<5% drop** → acceptable; monitor in deployment

### 3. **Calibration Insight (ECE)**

```
    - Level 20: acc=0.752, samples=200 | ece=0.128
```

→ **ECE > 0.1** = poorly calibrated (over/under-confident); apply temperature scaling.

### 4. **High-Level Guidance**

```
- Significant robustness issues detected (>15% drop). Prioritize: augmentation with specific perturbations...
```

→ Directs engineering effort.

---

## ⚠️ Critical Cautions & Best Practices

| Risk                                  | Mitigation                                                                                    |
|---------------------------------------|-----------------------------------------------------------------------------------------------|
| **Small sample bias**                 | Use `--maxSamples ≥ 200`; avoid drawing conclusions from <50 samples                          |
| **Unrepresentative perturbations**    | Validate perturbed images visually — does `jpeg:30` look like real phone uploads?             |
| **Ignoring calibration (ECE)**        | High accuracy + high ECE = dangerous overconfidence; always check both                        |
| **Testing only on train-domain data** | Add *domain-shift* perturbations (e.g., `color_shift`, `stain_variation`) for medical imaging |
| **No clinical correlation**           | Map perturbations to real-world causes: `brightness:0.3` = “flash too close”                  |

> 📌 **Golden Rule for Medical AI**:  
> **If worst-case accuracy falls below clinical decision threshold (e.g., <85% for melanoma triage), the model is not
safe to deploy — regardless of clean-test performance.**

---

## 🛡️ Recommended Robustness Workflow

1. **Run Step 6** with clinically relevant perturbations (`jpeg`, `brightness`, `blur`).
2. **Identify top risk**: Which perturbation causes largest accuracy drop?
3. **Mitigate**:
    - ✅ **Short-term**: Add perturbation to training augmentation (Step 1)
    - ✅ **Medium-term**: Collect real-world degraded images (Step 8 active learning)
    - ✅ **Long-term**: Adversarial/robust training, ensemble models
4. **Re-evaluate**: Run Step 6 again — did mitigation reduce the drop?
5. **Document**: Include `Interpretation.txt` in model validation report.

---

## 📈 Example Clinical Interpretation

| Perturbation      | Worst Accuracy | Clinical Risk                        | Action                                                                     |
|-------------------|----------------|--------------------------------------|----------------------------------------------------------------------------|
| `jpeg:30` (QF=70) | 68.7%          | Unacceptable for triage (needs >85%) | → Add JPEG augmentation at QF=70–90 during training                        |
| `brightness:0.3`  | 82.1%          | Borderline — may miss subtle lesions | → Collect more images under varied lighting; apply histogram normalization |
| `gaussian:10`     | 89.3%          | Acceptable                           | → Monitor in deployment; no immediate action                               |

---

## 📚 References & Next Steps

- **After robustness testing**:  
  → **Step 1 (Retrain)**: Add weak perturbations to augmentation pipeline.  
  → **Step 8 (Active Learning)**: Prioritize collecting real degraded images matching failure modes.  
  → **Step 2 (Re-evaluate)**: Confirm clean-test accuracy is preserved after robustness fixes.
