# Step 1 — Model Training & Hyperparameter Tuning (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_1_Train.py` — the **foundational engine** of
your pipeline that transforms raw image datasets into trained classification models through automated dataset
preparation, class balancing, and systematic hyperparameter tuning. This is where *all clinical AI models begin*.

> 🔔 **Key Philosophy**:  
> *“Garbage in, gospel out.”*  
> In medical AI, model quality is determined at training time — not during evaluation. Step 1 ensures your models are
> built on clean, balanced, representative data with rigorously optimized hyperparameters.

---

## 📌 When & Why to Use This Step

| Stage                                       | Purpose                                                                 | Why Step 1 Is Critical                                                                  |
|---------------------------------------------|-------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| ✅ **Start of every project**                | Converts raw images into YOLO-compatible datasets + trains models       | Without Step 1, no downstream steps (2–8) can execute                                   |
| ✅ **Dataset onboarding**                    | Handles arbitrary folder structures (flat, nested, custom)              | Eliminates manual data wrangling — critical for clinical datasets from multiple sources |
| ✅ **Class imbalance mitigation**            | Addresses skewed medical datasets (e.g., 90% benign, 10% malignant)     | Prevents models from learning “always predict benign” shortcuts                         |
| ✅ **Architecture/hyperparameter selection** | Systematic tuning across models (YOLO26n→x) and augmentation strategies | Finds optimal balance of accuracy, speed, and robustness for clinical constraints       |
| ⚠️ **Not for inference/deployment**         | Training-only step — use Step 2+ for evaluation                         | Never deploy models without validation (Steps 2–6).                                     

> 💡 **Bottom Line**: Step 1 answers:  
> *“How do I transform this raw clinical image dataset into a rigorously trained, balanced, and optimized diagnostic
model?”*

---

## ✅ Core Benefits

| Benefit                                 | Mechanism                                                                     | Impact                                                                                 |
|-----------------------------------------|-------------------------------------------------------------------------------|----------------------------------------------------------------------------------------|
| **🔄 Automated dataset conversion**     | `GenericImagesDatasetHandler` standardizes any folder structure → YOLO format | Saves 10–50 hours of manual annotation/formatting per dataset                          |
| **⚖️ Intelligent class balancing**      | `--balanceDataset` with `duplication` or `augmentation` methods               | Prevents bias toward majority classes (critical for rare malignancies)                 |
| **🔬 Systematic hyperparameter tuning** | `--tune` sweeps models, augmentations, and training configs                   | Finds optimal architecture for clinical constraints (e.g., mobile speed + high recall) |
| **📁 Reproducible project structure**   | Organized `Step1/run_name/` outputs with weights, logs, predictions           | Meets regulatory requirements for auditability and version control                     |
| **⚡ GPU-accelerated training**          | `--cuda` with optimized YOLO26 training loop                                  | 5–10× faster than CPU — enables rapid iteration                                        |

---

## 🧠 Training Workflow: From Raw Images to Models

### 1. **Dataset Preparation Phase**

```mermaid
graph TD
    A["Raw Images<br>(e.g., PH2 Dataset/)"] --> B{"Folder Structure?"}
    B -->|" Nested<br>Class/Subclass/ "| C1["Auto-detect classes"]
    B -->|" Flat<br>img1.jpg, img2.jpg "| C2["Use DatasetConfig.json"]
    B -->|" Custom "| C3["Custom handler"]
    C1 & C2 & C3 --> D["Split: train/val/test<br>(--valSplit, --testSplit)"]
    D --> E{"Balance dataset?<br>--balanceDataset"}
    E -->|" No "| F["YOLO dataset YAML"]
    E -->|" Yes "| G["Apply balancing:<br>duplication/augmentation"]
    G --> F
    F --> H["PH2-YOLO/<br>train/, val/, test/"]
```

### 2. **Model Training Phase**

```mermaid
graph TD
    H[Prepared Dataset] --> I{Training Mode?}
    I -->|Single Model| J1[Train: yolo26n-cls.pt<br>+ default aug]
    I -->|Hyperparameter Tuning| J2[Tune: models × hparams<br>(--tune)]
J1 --> K[Step1/run_name/weights/best.pt]
J2 --> K
K --> L[Ready for Step 2 Evaluation]
```

> 🔁 **Note**: All operations use **deterministic seeds** — results are reproducible.

---

## ⚙️ Full Parameter Reference

| Argument             | Type    | Default                | Description                                 | Clinical Best Practice                               |
|----------------------|---------|------------------------|---------------------------------------------|------------------------------------------------------|
| `--dataset`          | `str`   | *required*             | Raw image directory (e.g., `"PH2 Dataset"`) | Must contain ≥2 classes; supports nested folders     |
| `--outputDatasetDir` | `str`   | *auto* (`{name}-YOLO`) | YOLO-formatted output directory             | Explicitly version (e.g., `PH2-YOLO-v2`)             |
| `--balanceDataset`   | `flag`  | `False`                | Enable class balancing                      | ✅ **Mandatory for medical datasets**                 |
| `--balanceMethod`    | `str`   | `"duplication"`        | `"duplication"` or `"augmentation"`         | ✅ `augmentation` (preserves natural variation)       |
| `--balanceTarget`    | `str`   | `"max"`                | `"max"` or integer samples/class            | `"max"` for rare classes; `500` for resource-limited |
| `--valSplit`         | `float` | `0.2`                  | Validation ratio (0.0–1.0)                  | `0.15–0.2` typical; ensure ≥50 val samples/class     |
| `--testSplit`        | `float` | `0.1`                  | Test ratio (0.0–1.0)                        | ✅ **Keep ≥10% for unbiased evaluation**              |
| `--model`            | `str`   | `"yolo26n-cls.pt"`     | Base model: `n/s/m/l/x`                     | Start with `yolo26m` for balance; `n` for mobile     |
| `--epochs`           | `int`   | `50`                   | Training epochs                             | 50–100 typical; monitor val loss for early stop      |
| `--imgsz`            | `int`   | `224`                  | Input resolution                            | `224` for speed; `448` for lesion detail             |
| `--batch`            | `int`   | `16`                   | Batch size                                  | Maximize GPU memory (e.g., `32` on 16GB VRAM)        |
| `--tune`             | `flag`  | `False`                | Enable hyperparameter tuning                | ✅ **Use for final model selection**                  |
| `--tuneEpochs`       | `int`   | `30`                   | Epochs per tuning trial                     | 20–50; shorter for rapid screening                   |
| `--cuda`             | `flag`  | `False`                | Enable GPU training                         | ✅ **Always enable for medical datasets**             |

> 💡 **Pro Tip**: Always run with:  
> `--balanceDataset --balanceMethod augmentation --tune --cuda` for clinical projects.

---

## 🚀 Usage Examples (Directly from Code)

### 🔬 Quick Training (Development)

```bash
# Train yolo26n on balanced dataset (fast)
python Step_1_Train.py \
  --dataset "PH2 Dataset" \
  --balanceDataset \
  --balanceMethod augmentation \
  --model "yolo26n-cls.pt" \
  --epochs 10 \
  --batch 32 \
  --cuda
```

### 📊 Production-Ready Tuning (Recommended)

```bash
# Comprehensive tuning across 5 YOLO models + augmentations
python Step_1_Train.py \
  --dataset "PH2 Dataset" \
  --outputDatasetDir "PH2-YOLO-v2" \
  --balanceDataset \
  --balanceMethod augmentation \
  --tune \
  --tuneEpochs 50 \
  --maxExperiments 20 \
  --cuda \
  --project "ClinicalTrials" \
  --name "MelanomaDetection"
```

### 🧪 Dataset Preparation Only

```bash
# Convert dataset without training (for inspection)
python Step_1_Train.py \
  --dataset "PH2 Dataset" \
  --outputDatasetDir "PH2-YOLO" \
  --balanceDataset \
  --balanceMethod augmentation \
  --valSplit 0.2 \
  --testSplit 0.2
```

### 🧹 Clean Restart

```bash
# Delete previous experiments + start fresh
python Step_1_Train.py \
  --dataset "PH2 Dataset" \
  --clean \
  --balanceDataset \
  --cuda
```

> 📌 **Clinical Recommendation**: Always use `--balanceMethod augmentation` — duplication creates identical samples that
> inflate validation metrics artificially.

---

## 📂 What the Script Outputs

| File/Folder                                  | Purpose                    | Critical Notes                                             |
|----------------------------------------------|----------------------------|------------------------------------------------------------|
| `PH2-YOLO/`                                  | YOLO-formatted dataset     | Contains `train/`, `val/`, `test/` with images + `labels/` |
| `PH2-YOLO/dataset.yaml`                      | Dataset config for YOLO    | Auto-generated; lists classes, paths                       |
| `Experiments/Step1/run_name/`                | Training outputs           | Organized by experiment name                               |
| `Experiments/Step1/run_name/weights/best.pt` | **Best model weights**     | Input for Steps 2–8                                        |
| `Experiments/Step1/run_name/results.csv`     | Training metrics           | Loss, accuracy per epoch                                   |
| `Experiments/Step1/run_name/Predictions.csv` | *(if `--savePredictions`)* | Per-image predictions for analysis                         |
| `Tuning_Progress.json`                       | *(if `--tune`)*            | Tuning state (enables `--resume`)                          |

> 📝 **Key Insight**: `best.pt` is the **single most important artifact** — all downstream steps depend on it.

---

## 📊 Class Balancing: Why It Matters in Medical AI

### Problem: Natural Class Imbalance

| Class        | Raw Samples | % of Dataset |
|--------------|-------------|--------------|
| Nevus        | 1,200       | 75%          |
| Seborrheic   | 300         | 19%          |
| **Melanoma** | **100**     | **6%**       |

→ Without balancing, model learns: *“If unsure, predict Nevus”*.

### Solution: `--balanceDataset --balanceMethod augmentation`

| Class        | Balanced Samples | Method                                     |
|--------------|------------------|--------------------------------------------|
| Nevus        | 1,200            | Original + augmentations                   |
| Seborrheic   | 1,200            | Augmentations (rotate, zoom, color jitter) |
| **Melanoma** | **1,200**        | **Augmentations + synthetic generation**   |

→ Forces model to learn *discriminative features*, not class priors.

> ⚠️ **Critical Warning**:  
> `--balanceMethod duplication` creates identical copies → **overfitting risk** and **inflated validation metrics**.
> Always prefer `augmentation`.

---

## 🔬 Hyperparameter Tuning: Clinical Optimization Strategy

When `--tune` is enabled, Step 1 systematically evaluates:

### 1. **Architecture Sweep**

| Model     | Params (M) | Speed (CPU) | Clinical Use Case                         |
|-----------|------------|-------------|-------------------------------------------|
| `yolo26n` | 2.8M       | 45 ms       | Mobile apps, low-resource clinics         |
| `yolo26s` | 6.7M       | 78 ms       | Tablet-based dermoscopy                   |
| `yolo26m` | 11.6M      | 142 ms      | **Recommended for balance**               |
| `yolo26l` | 14.1M      | 265 ms      | High-accuracy workstations                |
| `yolo26x` | 29.6M      | 410 ms      | Research-only (overkill for most clinics) |

### 2. **Augmentation Strategies** (From `hyperparameters.json`)

| Strategy      | Key Parameters                 | Clinical Benefit                                |
|---------------|--------------------------------|-------------------------------------------------|
| `LightAug`    | Mild HSV, flip                 | Preserves natural appearance                    |
| `HeavyAug`    | Strong rotation, shear, mixup  | Improves robustness to positioning              |
| `DermAug`     | Hair occlusion, gel simulation | **Best for dermoscopy** — mimics real artifacts |
| `ColorJitter` | Extreme HSV shifts             | Helps with lighting variations                  |

### 3. **Tuning Output**

`Tuning_Progress.json` ranks experiments by:

```json
{
  "experiment_12": {
    "model": "yolo26m-cls.pt",
    "hparams": "DermAug",
    "top1_accuracy": 0.921,
    "melanoma_recall": 0.96,
    "latency_ms": 142,
    "status": "completed"
  }
}
```

→ Directly informs model selection for Step 2.

---

## ⚠️ Critical Cautions & Best Practices

| Risk                       | Mitigation                                      |
|----------------------------|-------------------------------------------------|
| **Insufficient test set**  | `--testSplit < 0.1` → unreliable evaluation     | ✅ Ensure ≥100 test samples/class (e.g., `--testSplit 0.15`) |
| **Over-augmentation**      | Extreme augmentations create unrealistic images | ✅ Use `DermAug` (clinically plausible) not `HeavyAug` |
| **GPU memory overflow**    | Large `--batch` on small VRAM                   | ✅ Start with `--batch 8`, increase until OOM |
| **Data leakage**           | Test images in training set                     | ✅ Verify `PH2-YOLO/test/` contains no train/val images |
| **Ignoring class balance** | Training on raw imbalanced data                 | ✅ **Always use `--balanceDataset --balanceMethod augmentation`** |

> 📌 **Golden Rule for Medical AI**:  
> **If melanoma samples are not balanced to ≥80% of the largest class, the model will be biased toward benign
predictions — rendering it clinically useless.**

---

## 🛡️ Recommended Training Workflow

1. **Prepare dataset**:
   ```bash
   python Step_1_Train.py --dataset "PH2" --balanceDataset --balanceMethod augmentation
   ```
2. **Quick tune**:
   ```bash
   python Step_1_Train.py --tune --tuneEpochs 20 --maxExperiments 10 --cuda
   ```
3. **Analyze `Tuning_Progress.json`**:
    - ✅ Select model with: `melanoma_recall ≥ 0.95`, `latency ≤ 200ms`
    - ⚠️ Reject if: any class recall < 0.90
4. **Full training**:  
   Retrain top candidate with `--epochs 100` (not just `tuneEpochs 30`).
5. **Validate**: Proceed to Step 2 Evaluation.

---

## 📈 Example Clinical Tuning Results

| Model   | Aug      | Top-1 Acc | Melanoma Recall | Nevus Precision | Latency  | Verdict                |
|---------|----------|-----------|-----------------|-----------------|----------|------------------------|
| yolo26n | LightAug | 88.2%     | 82.1%           | **94.3%**       | **45ms** | ❌ Unsafe — low recall  |
| yolo26m | DermAug  | **92.1%** | **96.3%**       | 89.2%           | 142ms    | ✅ **Deploy candidate** |
| yolo26x | HeavyAug | 93.7%     | 91.2%           | 92.1%           | 410ms    | ⚠️ Too slow for clinic |

**Action**: Deploy yolo26m-DermAug; collect more amelanotic melanoma cases for next iteration.

---

## 📚 References & Next Steps

- **After training**:  
  → **Step 2 (Evaluation)**: Validate on test set — *never skip this*  
  → **Step 5 (Explainability)**: Verify model attends to lesions, not artifacts  
  → **Step 8 (Active Learning)**: Prioritize collecting hard examples from failures
