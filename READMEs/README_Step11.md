# Step 11 — Production Drift Monitoring & Covariate Shift Detection (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_11_DriftDetection.py` — a **critical operational
module** that quantifies performance degradation in deployed models by detecting *data drift* (input distribution
shifts) and *concept drift* (label relationship changes). This is the guardian of your model’s real-world reliability.

> 🔔 **Key Philosophy**:  
> *“A model that worked yesterday may fail today — not because it changed, but because the world did.”*  
> In production AI systems, drift is inevitable — Step 11 turns reactive firefighting into proactive monitoring.

---

## 📌 When & Why to Use This Step

| Stage                                   | Purpose                                              | Why Step 11 Is Mission-Critical                               |
|-----------------------------------------|------------------------------------------------------|---------------------------------------------------------------|
| ✅ **In production monitoring**          | Detect performance degradation before users notice   | Catches issues 24–72h earlier than complaint-based monitoring |
| ✅ **After domain adaptation (Step 9)**  | Verify adaptation stability over time                | Ensures fine-tuned models don’t degrade in new environments   |
| ✅ **During model lifecycle management** | Trigger retraining when drift exceeds thresholds     | Automates model refresh cycles — no manual oversight needed   |
| ✅ **For regulatory compliance**         | Document real-world performance stability (FDA SaMD) | Required evidence for post-market surveillance                |
| ⚠️ **Not for initial validation**       | Requires baseline predictions from stable period     | Always establish baseline *before* deployment                 |

> 💡 **Bottom Line**: Step 11 answers:  
> *“Has my model’s input data or output behavior shifted significantly since deployment — and which classes need
attention?”*

---

## ✅ Core Benefits

| Benefit                           | Mechanism                                                                        | Impact                                                                       |
|-----------------------------------|----------------------------------------------------------------------------------|------------------------------------------------------------------------------|
| **📊 Quantified drift metrics**   | PSI (Population Stability Index), JSD (Jensen-Shannon Divergence), KL divergence | Objectively measures distribution shifts (0.0 = identical, >0.25 = critical) |
| **🔍 Class-specific alerts**      | Per-class drift detection (not just global)                                      | Pinpoints vulnerable classes (e.g., “Melanoma drift detected, Nevus stable”) |
| **🛡️ Actionable thresholds**     | Configurable `watch`/`action` levels with visual indicators                      | Enables automated alerting without false positives                           |
| **📈 Baseline flexibility**       | Compare against historical data *or* synthetic baseline                          | Works for new deployments (no historical data needed)                        |
| **📜 Audit trail for regulators** | `DriftReport.json` + `Interpretation.txt`                                        | Meets FDA post-market surveillance requirements                              |

---

## 🧠 How Drift Detection Works

### 1. **Input Requirements**

Your `predictions.csv` **must contain**:

```csv
imagePath,label,pred,confidence,prob_0,prob_1,prob_2
/path/to/img1.jpg,Melanoma,Melanoma,0.92,0.05,0.03,0.92
/path/to/img2.jpg,Nevus,Melanoma,0.87,0.10,0.03,0.87
...
```

- **`confidence`**: Model’s predicted class probability
- **`prob_*`**: Full probability distribution (required for JSD/KL)

### 2. **Drift Analysis Workflow**

```mermaid
graph TD
A[Current Predictions] --> B{Baseline?}
B -->|Provided| C1[Load historical baseline]
B -->|None| C2[Synthesize from current]
C1 & C2 --> D[Extract class distributions]
D --> E{Metric Selection}
E -->|PSI| F1[Compare predicted class frequencies]
E -->|JSD/KL| F2[Compare full probability distributions]
F1 & F2 --> G[Compute per-class drift]
G --> H[Apply thresholds: Safe/Watch/Action]
H --> I[Generate DriftReport.json]
```

> 🔁 **Note**: All metrics use **deterministic computation** — results are reproducible.

---

## ⚙️ Full Parameter Reference

| Argument       | Type    | Default         | Description                            | Best Practice                                                                     |
|----------------|---------|-----------------|----------------------------------------|-----------------------------------------------------------------------------------|
| `--current`    | `str`   | *required*      | Path to current predictions CSV        | Must include `confidence` and `prob_*` columns                                    |
| `--baseline`   | `str`   | `None`          | Path to baseline predictions CSV       | Use historical data from stable period                                            |
| `--project`    | `str`   | `"Experiments"` | Output directory                       | Keep consistent with Steps 1–10                                                   |
| `--metric`     | `str`   | `"psi"`         | `"psi"`, `"jsd"`, or `"kl"`            | ✅ `psi` for class frequency shifts<br>✅ `jsd` for probability distribution shifts |
| `--threshold`  | `float` | `0.1`           | Action threshold (watch = 50% of this) | Domain-specific tuning (see table below)                                          |
| `--maxSamples` | `int`   | `2000`          | Max samples to load                    | ≥500 for stable metrics; ≤5000 for speed                                          |
| `--dpi`        | `int`   | `300`           | Figure resolution                      | `300` for reports; `600` for regulatory submissions                               |

### 📊 Recommended Thresholds by Domain

| Domain                      | PSI (Action) | JSD (Action) | Rationale                                        |
|-----------------------------|--------------|--------------|--------------------------------------------------|
| **Medical Diagnostics**     | 0.15         | 0.10         | High stakes → conservative thresholds            |
| **Industrial QA**           | 0.25         | 0.15         | Tolerate minor shifts; focus on critical defects |
| **Agricultural Monitoring** | 0.30         | 0.20         | Seasonal variations expected                     |
| **General Purpose**         | 0.25         | 0.15         | Balanced sensitivity/specificity                 |

> 💡 **Pro Tip**: Start with defaults, then tune using historical drift events.

---

## 🚀 Usage Examples (Directly from Code)

### 🔬 Basic Drift Check (New Deployment)

```bash
# Compare current predictions against synthetic baseline
python Step_11_DriftDetection.py \
  --project "Production" \
  --current "prod/predictions_20260108.csv"
```

### 📊 Production Monitoring (Recommended)

```bash
# Compare against historical baseline (stable period)
python Step_11_DriftDetection.py \
  --project "Production" \
  --current "prod/predictions_20260108.csv" \
  --baseline "prod/baseline_stable_dec2025.csv" \
  --metric jsd \
  --threshold 0.10 \
  --maxSamples 1000
```

### 📈 Regulatory-Ready Analysis

```bash
# High-res figures for FDA submission
python Step_11_DriftDetection.py \
  --project "ClinicalTrial" \
  --current "trial/predictions_week12.csv" \
  --baseline "trial/baseline_week1.csv" \
  --metric psi \
  --threshold 0.15 \
  --dpi 600
```

### ⚡ Rapid Screening (Development)

```bash
# Quick check with 50 samples
python Step_11_DriftDetection.py \
  --current "debug/preds.csv" \
  --metric psi \
  --threshold 0.1 \
  --maxSamples 50
```

> 📌 **Production Recommendation**: Run daily via cron job; alert when `DRIFT_SUMMARY` shows `alerted > 0`.

---

## 📂 What the Script Outputs

| File                 | Format     | Purpose                                                   | Critical Notes                           |
|----------------------|------------|-----------------------------------------------------------|------------------------------------------|
| `DriftReport.json`   | JSON       | **Core metrics**: per-class drift, thresholds, judgements | Machine-readable for dashboards/alerting |
| `DriftPerClass.csv`  | CSV        | Tabular per-class results                                 | Easy import into Excel/monitoring tools  |
| `Interpretation.txt` | Plain text | **Human-readable analysis & actions**                     | Includes clinical/regulatory guidance    |
| `DriftPlot.png`      | PNG        | Visual: per-class metric bar chart                        | Red/yellow lines show thresholds         |

### Example `DriftReport.json`

```json
{
  "usedConfig": {
    "current": "prod/predictions_20260108.csv",
    "baseline": "prod/baseline_stable_dec2025.csv",
    "metric": "psi",
    "thresholds": {
      "watch": 0.075,
      "action": 0.15
    }
  },
  "numClasses": 3,
  "perClass": {
    "0": {
      "metric": 0.082,
      "baseCount": 120,
      "currentCount": 115,
      "judgement": "Watch"
    },
    "1": {
      "metric": 0.041,
      "baseCount": 180,
      "currentCount": 175,
      "judgement": "Safe"
    },
    "2": {
      "metric": 0.217,
      "baseCount": 60,
      "currentCount": 85,
      "judgement": "Action"
    }
  },
  "globalMetricMean": 0.113,
  "alertedClasses": [
    2
  ]
}
```

### Example Console Output

```
DRIFT_SUMMARY: metric=psi; global=0.113; alerted=1
```

> 📝 **Key Insight**: `alertedClasses` enables automated retraining triggers.

---

## 📊 Interpreting Results: Operational Decision Framework

### 1. **Judgement Levels**

| Level      | Threshold                   | Action                          |
|------------|-----------------------------|---------------------------------|
| **SAFE**   | metric < `watch`            | Continue routine monitoring     |
| **WATCH**  | `watch` ≤ metric < `action` | Investigate; collect more data  |
| **ACTION** | metric ≥ `action`           | **Trigger retraining pipeline** |

### 2. **Root Cause Diagnosis (For ACTION Classes)**

| Symptom          | Likely Cause                                           | Mitigation                                    |
|------------------|--------------------------------------------------------|-----------------------------------------------|
| **PSI ↑, JSD ↓** | Class frequency shift (e.g., more melanomas in summer) | → Adjust class weights; collect seasonal data |
| **PSI ↑, JSD ↑** | Input distribution shift (e.g., new camera model)      | → Apply domain adaptation (Step 9)            |
| **JSD ↑, PSI ↓** | Confidence calibration drift (e.g., overconfidence)    | → Recalibrate with temperature scaling        |

### 3. **Production Response Protocol**

1. **Automated alert** when `DRIFT_SUMMARY` shows `alerted > 0`
2. **Human review** of `Interpretation.txt` and `DriftPlot.png`
3. **Root cause analysis** using symptom table above
4. **Execute mitigation**:
    - ✅ **Class frequency shift**: Step 8 Active Learning + Step 1 retraining
    - ✅ **Input shift**: Step 9 Domain Adaptation
    - ✅ **Confidence drift**: Step 1 recalibration

---

## ⚠️ Critical Cautions & Best Practices

| Risk                            | Mitigation                                         |
|---------------------------------|----------------------------------------------------|
| **Missing probability columns** | Script fails silently → always validate CSV schema | ✅ Run `head -2 predictions.csv` to verify `prob_*` columns |
| **Small sample sizes**          | High variance → false alerts                       | ✅ Use `--maxSamples ≥ 500`; never alert on n < 100/class |
| **Seasonal patterns**           | Natural cycles mistaken for drift                  | ✅ Use rolling baselines (e.g., "same week last year") |
| **Label space changes**         | New classes break metric computation               | ✅ Monitor `numClasses` in report; handle gracefully |
| **Over-alerting**               | Threshold too sensitive                            | ✅ Start conservative (PSI=0.25), tune based on false positives |

> 📌 **Golden Rule for Production**:  
> **Never act on a single drift alert — require 2 consecutive days of ACTION status before triggering retraining.**

---

## 🛡️ Recommended Drift Monitoring Workflow

1. **Establish baseline**:
   ```bash
   # After model validation, capture stable period and produce a consolidated predictions CSV.
   # Option A: Ensure Step 1 was run with `--savePredictions` to produce per-run Predictions.csv and then concatenate them.
   # Option B: Collect per-run Predictions.csv files from Experiments/ and merge into `baseline_stable.csv`.
   ```
2. **Daily monitoring**:
   ```bash
   python Step_11_DriftDetection.py \
     --current predictions_today.csv \
     --baseline baseline_stable.csv
   ```
3. **Alert on ACTION classes**:
   ```bash
   # In monitoring script
   if [ "$(python step11.py | grep 'DRIFT_SUMMARY' | awk -F';' '{print $4}' | cut -d'=' -f2)" -gt 0 ]; then
     trigger_retraining_pipeline
   fi
   ```
4. **Monthly review**:
    - Analyze `DriftPerClass.csv` trends
    - Adjust thresholds based on false positive rate
    - Update baseline quarterly (rolling window)

---

## 📈 Example Production Drift Report

| Class        | PSI       | Baseline Count | Current Count | Status     | Action                        |
|--------------|-----------|----------------|---------------|------------|-------------------------------|
| Nevus        | 0.041     | 180            | 175           | SAFE       | —                             |
| SK           | 0.082     | 120            | 115           | **WATCH**  | Investigate seasonal trend    |
| **Melanoma** | **0.217** | **60**         | **85**        | **ACTION** | **Trigger Step 9 adaptation** |

**Root Cause**: 42% increase in melanoma cases (summer season) → model undertrained for high-prevalence scenarios.

**Mitigation Plan**:

1. Collect 50 additional summer melanoma images (Step 8)
2. Fine-tune with class weighting (Step 1)
3. Re-evaluate drift in 7 days

---

## 🔮 Future Enhancements (Suggested)

| Idea                            | Impact                                                            |
|---------------------------------|-------------------------------------------------------------------|
| **Automated baseline rotation** | Rolling 30-day baselines to handle seasonality                    |
| **Drift explainability**        | Highlight input features causing drift (e.g., "brightness shift") |
| **Regulatory drift templates**  | Auto-generate FDA post-market surveillance reports                |
| **Multi-metric fusion**         | Combine PSI, JSD, accuracy drop into unified risk score           |
| **Cloud-native integration**    | AWS CloudWatch/Sagemaker Model Monitor integration                |

---

## 📚 References & Next Steps

- **After drift detection**:  
  → **Step 9 (Domain Adaptation)**: Adapt to new data distribution  
  → **Step 8 (Active Learning)**: Collect samples for drifted classes  
  → **Step 1 (Retrain)**: Full retraining with drifted data  
  → **Step 2 (Re-evaluate)**: Confirm performance recovery  
