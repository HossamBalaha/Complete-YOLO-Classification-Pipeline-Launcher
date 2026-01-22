# Step 12 — Model Calibration & Probability Refinement (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_12_ModelCalibration.py` — a **critical
reliability module** that transforms raw model outputs into *trustworthy, well-calibrated probabilities*. In high-stakes
applications, knowing *how confident* a model is matters as much as its prediction — Step 12 ensures those confidence
scores reflect reality.

> 🔔 **Key Philosophy**:  
> *“A 95% confident prediction should be correct 95% of the time — not 60%.”*  
> In production AI, uncalibrated models create dangerous overconfidence — Step 12 turns probabilistic outputs into
reliable decision-support tools.

---

## 📌 When & Why to Use This Step

| Stage | Purpose | Why Step 12 Is Non-Negotiable |
|-------|---------|-------------------------------|
| ✅ **Before uncertainty-aware deployment** | Ensure confidence scores match observed accuracy | Prevents dangerous overconfidence (e.g., 95% confident but only 70% accurate) |
| ✅ **After domain adaptation (Step 9)** | Recalibrate models fine-tuned on new data | Adaptation often degrades calibration — Step 12 restores reliability |
| ✅ **For regulatory submissions** | Meet FDA requirements for probabilistic outputs (SaMD) | Required evidence for "confidence = reliability" claims |
| ✅ **In human-AI collaboration** | Enable clinicians/operators to trust uncertainty signals | Builds trust through statistical honesty |
| ⚠️ **Not for non-probabilistic models** | Requires probability outputs (softmax/confidence) | Always run after Step 2 (`--savePredictions` or aggregate per-run Predictions.csv) |

> 💡 **Bottom Line**: Step 12 answers:  
> *“Do my model’s confidence scores reflect reality — and which calibration method best fixes the mismatch?”*

---

## ✅ Core Benefits

| Benefit | Mechanism | Impact |
|--------|-----------|--------|
| **📊 Quantified calibration error** | Computes ECE (Expected Calibration Error) and log loss | Measures miscalibration objectively (0.0 = perfect, >0.1 = clinically unsafe) |
| **🔍 Multiple calibration strategies** | Temperature scaling, Platt scaling, Isotonic regression | Matches method to data size and problem complexity |
| **🛡️ Automated acceptance criteria** | Heuristic-based `Accept`/`Reject` decisions | Prevents harmful over-calibration; ensures only beneficial fixes are applied |
| **📈 Visual validation** | Reliability diagrams (before/after) | Enables intuitive clinician/engineer review |
| **📜 Production-ready outputs** | Calibrated CSVs + machine-readable reports | Integrates seamlessly into deployment pipelines |

---

## 🧠 How Calibration Works

### 1. **Input Requirements**

Your `predictions.csv` **must contain**:

```csv
imagePath,label,pred,confidence,prob_0,prob_1,prob_2
/path/to/img1.jpg,Melanoma,Melanoma,0.92,0.05,0.03,0.92
/path/to/img2.jpg,Nevus,Melanoma,0.87,0.10,0.03,0.87
...
```

- **`confidence`**: Model’s predicted class probability
- **`prob_*` or `probs`**: Full probability distribution (as JSON array)
- **`label` or `true`**: Ground truth class

### 2. **Calibration Workflow**

```mermaid
graph TD
A[Predictions CSV] --> B[Extract probabilities & labels]
B --> C{Calibration Method?}
C -->|Temperature| D1[Optimize single scalar T]
C -->|Platt| D2[Train multiclass logistic regression]
C -->|Isotonic| D3[Fit per-class monotonic functions]
D1 & D2 & D3 --> E[Apply calibration]
E --> F[Evaluate: ECE, log_loss]
F --> G[Judgement: Accept/Reject]
G --> H[Generate calibrated outputs]
```

> 🔁 **Note**: All methods use **deterministic optimization** — results are reproducible.

---

## ⚙️ Full Parameter Reference

| Argument        | Type    | Default         | Description                                                | Best Practice                                                                                                                                           |
|-----------------|---------|-----------------|------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--predictions` | `str`   | *required*      | Path to predictions CSV                                    | Must include probabilities and true labels                                                                                                              |
| `--method`      | `str`   | `"temperature"` | `"temperature"`, `"platt"`, `"isotonic"`, `"all"`          | ✅ `temperature` for most cases (robust, data-efficient)<br>✅ `isotonic` for large datasets (>1k samples)<br>✅ `platt` for multiclass with moderate data |
| `--project`     | `str`   | `"Experiments"` | Output directory                                           | Keep consistent with Steps 1–11                                                                                                                         |
| `--valFraction` | `float` | `0.2`           | Fraction for calibrator fitting (when no separate val set) | 0.1–0.3 typical; ≥100 samples needed for stable fitting                                                                                                 |
| `--maxSamples`  | `int`   | `20000`         | Max samples for calibration                                | 500–5000 optimal; >10k offers diminishing returns                                                                                                       |
| `--dpi`         | `int`   | `300`           | Figure resolution                                          | `300` for reports; `600` for regulatory submissions                                                                                                     |

### 📊 Method Selection Guide

| Scenario                            | Recommended Method | Why                                                |
|-------------------------------------|--------------------|----------------------------------------------------|
| **Small dataset (<500 samples)**    | `temperature`      | Robust to overfitting; only 1 parameter            |
| **Medium dataset (500–5k samples)** | `platt`            | Handles multiclass complexity better than isotonic |
| **Large dataset (>5k samples)**     | `isotonic`         | Most flexible; no parametric assumptions           |
| **Production deployment**           | `temperature`      | Fastest inference; minimal runtime overhead        |

> 💡 **Pro Tip**: Always run `--method all` first to compare methods, then deploy the `Accept`-judged method.

---

## 🚀 Usage Examples (Directly from Code)

### 🔬 Basic Calibration (Recommended Start)

```bash
# Apply temperature scaling (most robust method)
python Step_12_ModelCalibration.py \
  --project "Production" \
  --predictions "prod/predictions.csv"
```

### 📊 Method Comparison (Evaluation)

```bash
# Compare all methods to select best
python Step_12_ModelCalibration.py \
  --project "Evaluation" \
  --predictions "eval/predictions.csv" \
  --method all \
  --valFraction 0.2 \
  --maxSamples 2000
```

### 📈 Production-Ready Calibration

```bash
# High-res figures for regulatory submission
python Step_12_ModelCalibration.py \
  --project "ClinicalTrial" \
  --predictions "trial/final_predictions.csv" \
  --method temperature \
  --dpi 600
```

### ⚡ Rapid Development Check

```bash
# Fast calibration with 100 samples
python Step_12_ModelCalibration.py \
  --predictions "debug/preds.csv" \
  --method isotonic \
  --maxSamples 100
```

> 📌 **Production Tip**: Integrate into CI/CD:
> ```bash
> python Step_12_ModelCalibration.py --predictions $PREDICTIONS && \
> if grep -q '"judgement":"Accept"' CalibrationReport.json; then
>   deploy_calibrated_model
> else
>   alert_team
> fi
> ```

---

## 📂 What the Script Outputs

| File                                | Format     | Purpose                                                  | Critical Notes                                      |
|-------------------------------------|------------|----------------------------------------------------------|-----------------------------------------------------|
| `*_CalibrationReport.json`          | JSON       | **Core metrics**: before/after ECE, log loss, judgements | Machine-readable for automated deployment decisions |
| `*_CalibrationInterpretation.txt`   | Plain text | **Human-readable analysis & actions**                    | Includes clinical/regulatory guidance               |
| `*_Temperature_Calibrated.csv`      | CSV        | Calibrated probabilities for deployment                  | Ready for downstream systems                        |
| `*_Temperature_CalibrationPlot.png` | PNG        | Visual: reliability diagram (before/after)               | Red diagonal = perfect calibration                  |

### Example `CalibrationReport.json`

```json
{
  "summary": {
    "input": "prod/predictions.csv",
    "method": "all",
    "samples": 1250
  },
  "results": {
    "temperature": {
      "temperature": 1.32,
      "metrics_before": {
        "log_loss": 0.482,
        "ece": 0.142
      },
      "metrics_after": {
        "log_loss": 0.315,
        "ece": 0.031
      },
      "judgement": "Accept",
      "calibrated_csv": "Step12/predictions_Temperature_Calibrated.csv"
    },
    "platt": {
      "PlattCoeffShape": [
        3,
        3
      ],
      "metrics_before": {
        "log_loss": 0.482,
        "ece": 0.142
      },
      "metrics_after": {
        "log_loss": 0.328,
        "ece": 0.045
      },
      "judgement": "Accept"
    },
    "isotonic": {
      "NontrivialIsotonic": 3,
      "metrics_before": {
        "log_loss": 0.482,
        "ece": 0.142
      },
      "metrics_after": {
        "log_loss": 0.298,
        "ece": 0.028
      },
      "judgement": "Accept"
    }
  }
}
```

### Example `CalibrationInterpretation.txt` Snippet

```
Method: temperature.
  - After log_loss: 0.315
  - After ECE: 0.031
  - Judgement: Accept
    Recommended action: Use this calibrated probabilities in downstream systems.

Method: isotonic.
  - After log_loss: 0.298
  - After ECE: 0.028
  - Judgement: Accept
    Recommended action: Use this calibrated probabilities in downstream systems.
```

> 📝 **Key Insight**: `judgement: "Accept"` means the method reduced ECE by ≥0.002 *or* log loss by ≥1% — safe for
> deployment.

---

## 📊 Interpreting Results: Calibration Decision Framework

### 1. **Calibration Quality Metrics**

| Metric       | Safe Threshold  | Risk Level   | Action                                       |
|--------------|-----------------|--------------|----------------------------------------------|
| **ECE**      | < 0.05          | Low          | ✅ Deploy calibrated model                    |
|              | 0.05–0.10       | Moderate     | ⚠️ Monitor closely; consider re-calibration  |
|              | > 0.10          | **Critical** | ❌ Do not deploy; recalibrate or collect data |
| **Log Loss** | Improvement ≥1% | Beneficial   | ✅ Accept calibration                         |
|              | Improvement <1% | Marginal     | ⚠️ Manual review required                    |

### 2. **Method Selection Criteria**

| Criteria               | Temperature           | Platt             | Isotonic          |
|------------------------|-----------------------|-------------------|-------------------|
| **Data Efficiency**    | ★★★ (50+ samples)     | ★★ (200+ samples) | ★ (1000+ samples) |
| **Overfitting Risk**   | Very Low              | Low               | Medium            |
| **Inference Speed**    | ★★★ (scalar multiply) | ★★ (matrix mult)  | ★ (table lookup)  |
| **Multiclass Support** | Yes                   | Yes               | Yes               |

### 3. **Production Acceptance Protocol**

1. **Check `judgement` field** in report:
    - ✅ `Accept`: Deploy calibrated model
    - ⚠️ `Reject`: Investigate data quality; collect more calibration samples
    - ❓ `ManualReview`: Human expert review required
2. **Verify reliability diagram**:
    - Calibrated curve should be closer to diagonal
    - No over-correction (curve crossing diagonal multiple times)
3. **Validate on holdout set**:
    - Run Step 2 evaluation on calibrated probabilities
    - Confirm no accuracy degradation

---

## ⚠️ Critical Cautions & Best Practices

| Risk                            | Mitigation                                                |
|---------------------------------|-----------------------------------------------------------|
| **Missing probability columns** | Script synthesizes one-hot vectors — but accuracy suffers | ✅ Always export full probabilities from Step 1 (`--savePredictions`) or aggregate per-run Predictions.csv |
| **Small calibration sets**      | <100 samples → unstable calibration                       | ✅ Use `--valFraction 0.2` with ≥500 total samples |
| **Over-calibration**            | ECE reduction but accuracy drop                           | ✅ Always validate calibrated model with Step 2 |
| **Class imbalance**             | Rare classes poorly calibrated                            | ✅ Use stratified splitting (`--valFraction` handles this) |
| **Domain shift**                | Calibration degrades on new data                          | ✅ Recalibrate after Step 9 domain adaptation |

> 📌 **Golden Rule for Production**:  
> **Never deploy a calibrated model without verifying that accuracy is preserved — calibration should fix confidence,
not predictions.**

---

## 🛡️ Recommended Calibration Workflow

1. **Generate predictions**:
   ```bash
   python Step_2_Evaluate.py --exportPredictions --output predictions.csv
   ```
2. **Compare methods**:
   ```bash
   python Step_12_ModelCalibration.py --predictions predictions.csv --method all
   ```
3. **Select best method**:
    - Choose highest-accuracy `Accept`-judged method
    - Prefer `temperature` for production (speed + robustness)
4. **Validate calibrated model**:
   ```bash
   python Step_2_Evaluate.py --predictions predictions_Temperature_Calibrated.csv
   ```
5. **Deploy to production**:
    - Use calibrated probabilities for uncertainty-aware decisions
    - Monitor ECE in production (Step 11 Drift Detection)

---

## 📈 Example Clinical Calibration Report

| Method          | ECE (Before) | ECE (After) | ΔECE       | Judgement | Action            |
|-----------------|--------------|-------------|------------|-----------|-------------------|
| **Temperature** | 0.142        | **0.031**   | -0.111     | ✅ Accept  | **Deploy**        |
| Platt           | 0.142        | 0.045       | -0.097     | ✅ Accept  | Backup option     |
| Isotonic        | 0.142        | 0.028       | **-0.114** | ✅ Accept  | Research use only |

**Root Cause**: Model was overconfident (95% predictions only 80% accurate) due to aggressive augmentation during
training.

**Production Decision**: Deploy temperature-scaled model — 3.7× calibration improvement with minimal runtime overhead.

---

## 🔮 Future Enhancements (Suggested)

| Idea                                 | Impact                                           |
|--------------------------------------|--------------------------------------------------|
| **Ensemble calibration**             | Combine multiple calibrators for robustness      |
| **Uncertainty-aware calibration**    | Calibrate only high-uncertainty predictions      |
| **Regulatory calibration templates** | Auto-generate FDA SaMD calibration reports       |
| **Online calibration**               | Continuously update calibrators in production    |
| **Domain-adaptive calibration**      | Auto-select method based on data characteristics |

---

## 📚 References & Next Steps

- **After calibration**:  
  → **Step 2 (Re-evaluate)**: Confirm accuracy preservation with calibrated probabilities  
  → **Step 11 (Drift Detection)**: Monitor calibrated model stability in production  
  → **Step 5 (Explainability)**: Verify explanations remain plausible with calibrated outputs  
  → **Deployment**: Use calibrated probabilities for uncertainty-aware decision thresholds
