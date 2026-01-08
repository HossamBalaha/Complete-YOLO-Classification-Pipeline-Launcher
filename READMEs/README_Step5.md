# Step 5 — Model Explainability & Saliency Analysis (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_5_Explainability.py` — a **clinically critical**
module that generates human-interpretable visual explanations (saliency maps) for classification decisions, enabling *
*trust, validation, and error diagnosis** in medical AI systems.

> 🔔 **Key Philosophy**:  
> *“A black-box diagnosis is not a diagnosis — it’s a guess.”*  
> In dermatology and other high-stakes domains, clinicians must understand *why* a model made a decision before acting
> on it. Step 5 bridges the gap between algorithmic output and clinical reasoning.

---

## 📌 When & Why to Use This Step

| Stage                                                       | Purpose                                                                      | Why Step 5 Fits Here                                                                              |
|-------------------------------------------------------------|------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------|
| ✅ **After model evaluation (Step 2) and before deployment** | You know *what* the model predicts — now understand *why*.                   | High accuracy ≠ trustworthy reasoning (e.g., a melanoma classifier using rulers or hair as cues). |
| ✅ **During model debugging**                                | Diagnose failure modes: Is the model focusing on lesions or artifacts?       | Reveals dataset biases (e.g., “Nevus” images always contain gel bubbles).                         |
| ✅ **For clinician onboarding & trust-building**             | Provide visual evidence to support AI recommendations.                       | Facilitates human-AI collaboration — the core of clinical decision support.                       |
| ⚠️ **Not as a replacement for evaluation**                  | Explainability ≠ correctness — a confidently wrong explanation is dangerous. | Always pair with Step 2 (accuracy) and Step 6 (robustness).                                       

> 💡 **Bottom Line**: Step 5 answers:  
> *“Which regions of the image did the model use to make this prediction — and do they align with clinical knowledge?”*

---

## ✅ Core Benefits

| Benefit                       | Mechanism                                                   | Impact                                                                                             |
|-------------------------------|-------------------------------------------------------------|----------------------------------------------------------------------------------------------------|
| **🔍 Clinical validation**    | Visual saliency maps overlaid on dermoscopic images         | Enables dermatologists to verify the model attends to *lesions*, not artifacts (rulers, hair, gel) |
| **🛡️ Bias detection**        | Contrast-mode highlights reliance on spurious correlations  | Exposes dangerous shortcuts (e.g., “Melanoma = presence of scale bar”)                             |
| **📈 Model debugging**        | Top-N uncertainty/confidence reports + visualizations       | Pinpoints misclassified cases where explanations reveal root cause                                 |
| **📜 Regulatory compliance**  | Audit trail of model reasoning (required by FDA AI/ML SaMD) | Supports transparency requirements for clinical AI approval                                        |
| **🤝 Human-AI collaboration** | Explainable outputs build clinician trust and adoption      | Turns AI from a “black box” into a consultative tool                                               |

---

## 🧠 Supported Explainability Techniques

Step 5 implements **15+ state-of-the-art attribution methods**, grouped by principle:

| Category               | Techniques                                                    | When to Use                        | Medical Imaging Notes                                                                      |
|------------------------|---------------------------------------------------------------|------------------------------------|--------------------------------------------------------------------------------------------|
| **Gradient CAM**       | `gradcam`, `gradcampp`, `xgradcam`, `eigencam`, `layercam`    | ✅ **First choice for CNNs (YOLO)** | `gradcampp` often best for lesion localization; `eigencam` handles multi-lesion cases well |
| **Perturbation-Based** | `scorecam`, `ablationcam`, `occlusion`                        | When gradients are unstable        | Computationally expensive but robust to noise                                              |
| **Backprop Variants**  | `saliency`, `smoothgrad`, `integratedgradients`, `gradxinput` | For fine-grained attribution       | `smoothgrad` reduces noise; use with `--contrast` for clinical relevance                   |
| **Ensemble Methods**   | `smoothgradcampp`                                             | Best balance of stability & detail | Recommended for publication-quality figures                                                |

> 📝 **Critical Note**:
> - **`--contrast` mode** (highly recommended for clinical use): Instead of highlighting features for the *predicted*
    class, it highlights features that *distinguish* the top prediction from the *next most likely* class (e.g., “What
    makes this look like Melanoma *vs.* Nevus?”).
> - Always validate explanations *clinically* — does the heatmap cover the lesion border, pigment network, or blue-white
    veil as expected?

---

## ⚙️ Full Parameter Reference

| Argument                           | Type      | Default                | Description                               | Best Practice                                      |
|------------------------------------|-----------|------------------------|-------------------------------------------|----------------------------------------------------|
| `--project`                        | `str`     | `"Experiments"`        | Root project directory                    | Keep consistent with Steps 1–4                     |
| `--model`                          | `str`     | `None`                 | Path to `.pt` weights                     | If omitted, scans `project/Step1`                  |
| `--inputDir`                       | `str`     | *required*             | Images to explain (e.g., `PH2-YOLO/test`) | Use *clean test set* for fair assessment           |
| `--device`                         | `str`     | `"cpu"`                | `"cpu"` or `"cuda"`                       | Use `"cuda"` for speed (10–20× faster)             |
| `--maxImages`                      | `int`     | `200`                  | Max images to process                     | ≥50 for statistical insight; 5–10 for quick review |
| `--imgSize`                        | `int`     | `640`                  | Model input resolution                    | Must match training `imgsz`                        |
| `--camType`                        | `str`     | `"gradcam"`            | Technique or `"all"`                      | Start with `"gradcampp"` or `"smoothgradcampp"`    |
| `--alpha`                          | `float`   | `0.45`                 | Overlay transparency (0.0–1.0)            | `0.4–0.5` ideal: lesion visible under heatmap      |
| `--balanced`                       | `flag`    | `False`                | Sample equal images per class             | ✅ **Enable for multi-class fairness**              |
| `--topN`                           | `int`     | `20`                   | Top uncertain/confident images to report  | 5–10 sufficient for clinical review                |
| `--contrast`                       | `flag`    | `False`                | Enable class-contrast mode                | ✅ **Strongly recommended for medical use**         |
| `--figsize`, `--dpi`, `--fontSize` | `str/int` | `"14x12"`, `300`, `14` | Figure rendering quality                  | `dpi=150` for screen; `300+` for print/publication |

> 💡 **Pro Tip**: Always run with `--contrast --camType gradcampp --balanced` for clinical validation.

---

## 🚀 Usage Examples (Directly from Code)

Validated against the script’s implementation:

### 🔬 Quick Clinical Validation (Recommended Start)

```bash
# Balanced sampling, contrast mode, Grad-CAM++
python Step_5_Explainability.py \
  --project "Test" \
  --inputDir "PH2-YOLO/test" \
  --maxImages 20 \
  --balanced \
  --topN 5 \
  --camType "gradcampp" \
  --contrast
```

### 📊 Comprehensive Benchmarking

```bash
# Generate all 15+ techniques for publication
python Step_5_Explainability.py \
  --project "Test" \
  --inputDir "PH2-YOLO/test" \
  --maxImages 10 \
  --balanced \
  --camType "all" \
  --contrast \
  --dpi 300 \
  --fontSize 16
```

### 🎯 Model-Specific Deep Dive

```bash
# High-res explanations for tuned model
python Step_5_Explainability.py \
  --model "Test/Step1/Tuning/yolov8m-cls_LightAug" \
  --project "Test" \
  --inputDir "PH2-YOLO/test" \
  --maxImages 30 \
  --balanced \
  --topN 10 \
  --camType "smoothgradcampp" \
  --contrast \
  --alpha 0.5 \
  --dpi 300
```

### ⚡ Fast Debugging (Development)

```bash
# CPU-only, low-res, 5 images
python Step_5_Explainability.py \
  --project "Test" \
  --inputDir "PH2-YOLO/test" \
  --maxImages 5 \
  --camType "gradcam" \
  --device cpu \
  --dpi 150
```

> 📌 **Clinical Recommendation**: Always include `--contrast` — it answers the *clinically relevant question*: “What
> distinguishes this diagnosis from the closest alternative?”

---

## 📂 What the Script Outputs (Per Run & Technique)

| File/Folder                       | Format  | Purpose                                                  | Critical Notes                                              |
|-----------------------------------|---------|----------------------------------------------------------|-------------------------------------------------------------|
| `overlays/`                       | PNG     | Original image + saliency heatmap overlay                | `alpha=0.45` ensures lesion remains visible                 |
| `heatmaps/`                       | PNG     | Standalone saliency map (grayscale)                      | Useful for quantitative analysis                            |
| `ExplainabilityResults.csv`       | CSV     | Per-image: path, pred class, confidence, CAM stats       | Enables programmatic filtering (e.g., low-confidence cases) |
| `TopNSummary.json`                | JSON    | Paths + confidences for top-N uncertain/confident images | Directs clinical review to high-impact cases                |
| `Params.json`                     | JSON    | Full CLI args used                                       | Ensures reproducibility                                     |
| `Step5/run_name/gradcampp/`, etc. | Folders | Isolated outputs per technique                           | Enables comparative analysis                                |

> 📝 **Key Insight**: The `overlays/` images are **ready for clinician review** — no post-processing needed.

---

## 🔄 Workflow: How Explainability Generation Works

```mermaid
graph TD
A["Input Images"] --> B{"For each image"}
B --> C["Run YOLO inference<br>(get prediction, confidence)"]
C --> D{"Generate saliency map<br>via selected CAM technique"}
D --> E["Apply contrast mode?<br>(highlight vs. next class)"]
E --> F["Create overlay: image + heatmap<br>(alpha=0.45)"]
F --> G["Save: overlays/, heatmaps/"]
G --> H["Record metrics -&gt; ExplainabilityResults.csv"]
H --> I["Track top-N uncertain/confident"]
I --> J["Write TopNSummary.json + Params.json"]
```

> 🔁 **Note**: All processing is **deterministic** (fixed seed) — results are reproducible.

---

## 📊 Interpreting Outputs: Clinical Review Protocol

### 1. **Start with `TopNSummary.json`**

```json
{
  "topUncertain": [
    {
      "confidence": 0.52,
      "image": "test/Melanoma/img_042.jpg"
    }
  ],
  "topConfident": [
    {
      "confidence": 0.98,
      "image": "test/Nevus/img_119.jpg"
    }
  ]
}
```

→ Prioritize reviewing **low-confidence predictions** first — highest risk of error.

### 2. **Examine `overlays/img_042.jpg`**

- ✅ **Good explanation**: Heatmap covers lesion asymmetry, border irregularity, pigment network.
- ⚠️ **Suspicious explanation**: Heatmap highlights ruler, hair, gel bubbles, or image borders.
- ❌ **Dangerous explanation**: Heatmap *avoids* the lesion entirely.

### 3. **Use `--contrast` mode critically**

- The overlay shows: *“Features that make this look like **Melanoma** vs. **Nevus**”*
- Clinically, this should highlight **diagnostic differentiators**:
    - Melanoma: blue-white veil, atypical vessels, regression structures
    - Nevus: symmetric pigment network, uniform color

### 4. **Check `ExplainabilityResults.csv` for patterns**

```csv
imagePath,predClass,confidence,mean_saliency,stdev_saliency
test/Melanoma/img_042.jpg,Melanoma,0.52,0.31,0.12
```

→ Low `mean_saliency` + high `stdev_saliency` = noisy/unfocused attention → potential mislabel or artifact.

---

## ⚠️ Critical Cautions & Best Practices

| Risk                       | Mitigation                                                     |
|----------------------------|----------------------------------------------------------------|
| **“Clever Hans” behavior** | Model uses spurious correlations (e.g., hospital ID in corner) | ✅ Use `--contrast`; manually inspect 20+ overlays; remove metadata from images |
| **Over-smoothed heatmaps** | `gradcam` may miss fine details (e.g., vessels)                | ✅ Try `smoothgradcampp` or `eigencam` for lesion substructures |
| **Confirmation bias**      | Clinicians see what they expect in heatmaps                    | ✅ Blind review: hide ground truth during explanation assessment |
| **False confidence**       | High-confidence + clean heatmap ≠ correct prediction           | ✅ Always cross-check with ground truth and Step 2 metrics |
| **Hardware artifacts**     | CAMs may highlight JPEG blocking or sensor noise               | ✅ Run Step 6 (Robustness) first to quantify degradation sensitivity |

> 📌 **Golden Rule for Medical AI**:  
> **If the explanation does not align with clinical dermatology knowledge, the model should not be deployed — even if
accuracy is high.**

---

## 🛡️ Recommended Explainability Workflow

1. **Run Step 5** on test set with `--contrast --camType gradcampp --balanced`.
2. **Clinician review**:
    - Examine top-5 uncertain predictions + overlays
    - Flag cases where heatmaps highlight non-lesion regions
3. **Debug & iterate**:
    - ✅ If heatmaps align with lesions: proceed to Step 6 (Robustness)
    - ⚠️ If artifacts dominate:
        - Retrain with artifact removal (e.g., hair inpainting)
        - Add adversarial augmentation (e.g., random rulers)
        - Collect more diverse data (Step 8 Active Learning)
4. **Document**: Include sample overlays in model validation report.

---

## 📈 Example Clinical Findings & Actions

| Observation                                                            | Risk                                             | Action                                                                        |
|------------------------------------------------------------------------|--------------------------------------------------|-------------------------------------------------------------------------------|
| Heatmap consistently highlights scale bars in “Melanoma” images        | High (model learned scale bar = malignancy)      | → Retrain with scale bar removal/augmentation; audit data collection protocol |
| Heatmap avoids lesion in 30% of low-confidence cases                   | Medium (possible mislabels or poor segmentation) | → Review ground truth; consider segmentation pre-processing                   |
| Heatmap precisely outlines blue-white veil in high-confidence Melanoma | Low (clinically plausible)                       | → Proceed to robustness testing (Step 6)                                      |

---

## 📚 References & Next Steps

- **After explainability analysis**:  
  → **Step 6 (Robustness)**: Test if explanations hold under perturbations (e.g., does heatmap stay on lesion under JPEG
  compression?)  
  → **Step 8 (Active Learning)**: Prioritize collecting images where explanations reveal knowledge gaps  
  → **Step 1 (Retrain)**: Add artifact-removal or robust augmentation based on findings
