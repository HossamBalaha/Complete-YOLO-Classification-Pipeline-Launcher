# Step 3 — Visual Analytics (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_3_Visualize.py` — a **diagnostic visualization
module** that transforms raw evaluation metrics into intuitive, publication-ready plots to reveal performance
trade-offs, identify outliers, and assess the models — critical for clinical decision-making.

> 🔔 **Key Philosophy**:  
> *“Numbers tell you *what* — visuals tell you *why*.”*  
> In medical AI, a single accuracy number hides critical nuances (e.g., high accuracy but poor calibration can be
> deadly). Step 3 makes hidden patterns visible.

---

## 📌 When & Why to Use This Step

| Stage                                       | Purpose                                                  | Why Step 3 Fits Here                                                             |
|---------------------------------------------|----------------------------------------------------------|----------------------------------------------------------------------------------|
| ✅ **Immediately after evaluation (Step 2)** | Convert `EvaluationResults.csv` into actionable insights | Raw CSVs are hard to interpret; visuals expose outliers and trends instantly     |
| ✅ **During model selection**                | Compare architectures/hyperparameters at a glance        | Bubble plots reveal trade-offs (e.g., accuracy vs. latency) impossible in tables |
| ⚠️ **Not before evaluation**                | Requires Step 2 output as input                          | Always run Step 2 first.                                                         

> 💡 **Bottom Line**: Step 3 answers:  
> *“Which models balance accuracy, speed, and reliability best — and are any dangerously overconfident?”*

---

## ✅ Core Benefits

| Benefit                          | Mechanism                                                                  | Impact                                                                               |
|----------------------------------|----------------------------------------------------------------------------|--------------------------------------------------------------------------------------|
| **🔍 Outlier detection**         | Bubble plot highlights anomalous runs (e.g., high accuracy + high latency) | Flags misconfigurations or data leaks before deep analysis                           |
| **⚖️ Trade-off visualization**   | X/Y axes + bubble size show 3D metric relationships                        | Reveals Pareto-optimal models (e.g., “Model A dominates: higher acc, lower latency”) |
| **🛡️ Calibration assessment**   | Reliability diagrams + ECE quantify confidence-reliability alignment       | Critical for clinical use: a 95% confident but wrong prediction is dangerous         |
| **📈 Publication-ready figures** | High-DPI, customizable visuals (300+ DPI)                                  | Meets journal requirements without manual editing                                    |
| **⚡ Rapid iteration**            | `--fast` mode for quick feedback during development                        | Accelerates tuning cycles without waiting for heavy plots                            |

---

## 🧠 Supported Visualizations

### 1. **Primary Bubble Plot** (Always Generated)

- **X-axis**: Model size (MB) or latency (ms) — *efficiency metric*
- **Y-axis**: Accuracy or F1-score — *performance metric*
- **Bubble size**: ECE (Expected Calibration Error) or epochs — *reliability/complexity*
- **Color**: Model architecture (e.g., `yolov8n`, `yolov8m`, `resnet50`)
- **Annotations**: Top-3 models labeled by run name

> ✅ **Key Insight**: The *ideal model* is **top-right, small bubble, warm color** (high accuracy, efficient,
> well-calibrated).

---

## ⚙️ Full Parameter Reference

| Argument    | Type  | Default                   | Description                            | Best Practice                                                                |
|-------------|-------|---------------------------|----------------------------------------|------------------------------------------------------------------------------|
| `--csv`     | `str` | *required*                | Path to Step 2 `EvaluationResults.csv` | Must contain columns: `accuracy`, `latency`, `modelSizeMB`, `ece`, `runName` |
| `--output`  | `str` | *auto* (`BubblePlot.png`) | Output figure path                     | Explicitly set for reports (e.g., `Test/Step3/FinalResults.png`)             |
| `--figsize` | `str` | `"12x6"`                  | Figure size `WIDTHxHEIGHT` (inches)    | `10x8` for presentations; `6x4` for papers                                   |
| `--dpi`     | `int` | `300`                     | Output resolution                      | `150` for screen; `300+` for print/publication                               |

---

## 🚀 Usage Examples (Directly from Code)

Validated against the script’s implementation:

### 🔬 Quick Development Check

```bash
# Fast bubble plot
python Step_3_Visualize.py \
  --csv "Test/Step2/EvaluationResults.csv" \
  --figsize "10x6" \
  --dpi 150 \
  --fast
```

### 📈 Publication-Ready Figure

```bash
# High-res, labeled outliers
python Step_3_Visualize.py \
  --csv "Test/Step2/EvaluationResults.csv" \
  --figsize "8x6" \
  --dpi 600 \
  --output "paper/figures/model_comparison.png"
```

---

## 📂 What the Script Outputs

| File             | Format | Purpose                                           | Critical Notes                  |
|------------------|--------|---------------------------------------------------|---------------------------------|
| `BubblePlot.png` | PNG    | Primary bubble plot (size: `figsize`, res: `dpi`) | Ready for reports/presentations |

> 📝 **Key Insight**: The bubble plot is designed for **single-glance decision making** — ideal for stakeholder reviews.

---

## 📊 Interpreting the Bubble Plot: Clinical Decision Framework

### 1. **Quadrant Analysis**

```
High Accuracy
    ↑
    |  ● Model_B (yolov8m)     ● Model_C (resnet50)
    |      small bubble             large bubble
    |
    |  ● Model_A (yolov8n) 
    |      medium bubble
    +--------------------------------→ Low Latency / Small Size
```

- ✅ **Top-right, small bubble**: Ideal candidate (high accuracy, efficient, well-calibrated)
- ⚠️ **Top-right, large bubble**: High accuracy but poorly calibrated (e.g., ECE=0.15) → risky
- ❌ **Bottom-left**: Avoid (low accuracy, slow, large)

---

## 🔄 Workflow: Visualization Generation Process

```mermaid
graph TD
A[Step 2 EvaluationResults.csv] --> B[Parse metrics:<br>accuracy, latency, size, ECE]
B --> C{Generate bubble plot?}
C --> D[X: latency/size<br>Y: accuracy<br>Size: ECE<br>Color: architecture]
D --> E[Annotate top-3 models]
E --> F[Save BubblePlot.png]
```

> 🔁 **Note**: All plots use **publication-quality styling** (sans-serif fonts, grid lines, colorblind-safe palette).

---

## 🛡️ Recommended Visualization Workflow

1. **After Step 2**: Run quick `--fast` bubble plot to spot outliers.
3. **Clinician review**:
    - Show bubble plot: “These 3 models balance speed and accuracy best”
4. **Document**: Include both figures in model validation report.

---

## 📈 Example Clinical Interpretation

| Observation                                                | Risk                                      | Action                                                 |
|------------------------------------------------------------|-------------------------------------------|--------------------------------------------------------|
| Bubble plot: yolov8m top-right but large bubble (ECE=0.12) | High (overconfidence in malignancy calls) | → Apply temperature scaling; re-run Step 2 & 3         |
| yolov8n: slightly lower accuracy but ECE=0.03              | Low (conservative, reliable)              | → Deploy for screening; use yolov8m for second opinion |

---

## 📚 References & Next Steps

- **After visualization**:  
  → **Step 4 (Multi-Trial)**: Quantify stability of top candidates  
  → **Step 5 (Explainability)**: Verify top models attend to lesions, not artifacts  
  → **Step 1 (Retrain)**: Apply calibration fixes (e.g., temperature scaling)  
