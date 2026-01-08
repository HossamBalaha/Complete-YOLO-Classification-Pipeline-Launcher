# Step 0 — Dataset Configuration & Metadata Standardization (Comprehensive Guide)

This document provides a complete, production-ready reference for `Step_0_GenerateConfig.py` — the **critical first step
** in your pipeline that transforms raw clinical image collections into *structured, standardized, and reproducible
datasets* through automated metadata extraction and configuration generation. This is where dataset *trustworthiness*
begins.

> 🔔 **Key Philosophy**:  
> *“A model is only as good as its data — and data is only as good as its documentation.”*  
> In medical AI, unstructured datasets lead to irreproducible research and unsafe models. Step 0 ensures every dataset
> has auditable, machine-readable metadata from day one.

---

## 📌 When & Why to Use This Step

| Stage                                 | Purpose                                                                           | Why Step 0 Is Foundational                                                               |
|---------------------------------------|-----------------------------------------------------------------------------------|------------------------------------------------------------------------------------------|
| ✅ **Before any processing (Step 1+)** | Converts raw folders into structured, self-documenting datasets                   | Without Step 0, dataset assumptions are hidden in code → irreproducible results          |
| ✅ **Dataset onboarding**              | Auto-detects class structure from arbitrary folder layouts                        | Eliminates manual annotation of class mappings — critical for multi-source clinical data |
| ✅ **Regulatory compliance**           | Generates machine-readable `DatasetConfig.json` required for FDA SaMD submissions | Provides auditable record of data provenance, splits, and constraints                    |
| ✅ **Collaboration & sharing**         | Standardizes datasets across teams/institutions                                   | Enables reliable benchmarking and model sharing                                          |
| ⚠️ **Not for trained models**         | Pure dataset preparation — no model involvement                                   | Always run *before* Step 1 training.                                                     

> 💡 **Bottom Line**: Step 0 answers:  
> *“How do I document this raw clinical image collection so it’s reproducible, auditable, and ready for rigorous AI
development?”*

---

## ✅ Core Benefits

| Benefit                              | Mechanism                                                          | Impact                                                                       |
|--------------------------------------|--------------------------------------------------------------------|------------------------------------------------------------------------------|
| **🔍 Automatic structure detection** | `GenericImagesDatasetHandler` infers classes from folder hierarchy | Saves 2–10 hours of manual class mapping per dataset                         |
| **📜 Standardized metadata**         | Generates `DatasetConfig.json` with classes, splits, constraints   | Meets FAIR principles (Findable, Accessible, Interoperable, Reusable)        |
| **⚖️ Class constraint enforcement**  | `--minSamples` ensures minimum representation per class            | Prevents training on classes with insufficient examples (e.g., <5 melanomas) |
| **🔄 Reproducible splits**           | Explicit `train:0.7,val:0.15,test:0.15` definitions                | Eliminates split randomness — critical for fair model comparisons            |
| **📝 Human-readable summary**        | `Interpretation.txt` provides quick overview                       | Enables rapid dataset assessment by clinicians and engineers                 |

---

## 🧠 How Dataset Configuration Works

### 1. **Structure Detection Phase**

```mermaid
graph TD
A["Raw Dataset<br>(e.g., PH2 Dataset/)"] --> B{"Analyze Folder Structure"}
B -->|"Nested Folders"| C1["Class = folder name<br>e.g., PH2/Melanoma/img1.jpg"]
B -->|"Flat Files"| C2["Require DatasetConfig.json<br>(manual class mapping)"]
B -->|"Mixed"| C3["Hybrid detection<br>+ warnings"]
C1 & C2 & C3 --> D["Class Mapping:<br>Melanoma→0, Nevus→1, SK→2"]
D --> E["Sample Counts per Class"]
```

### 2. **Configuration Generation Phase**

```mermaid
graph TD
E[Class Mapping + Counts] --> F{User Constraints?}
F -->|Splits| G1[Define: train=0.7, val=0.15, test=0.15]
F -->|minSamples| G2[Enforce ≥20 samples/class]
F -->|description| G3[Add clinical context]
G1 & G2 & G3 --> H[DatasetConfig.json]
H --> I[Interpretation.txt]
```

> 🔁 **Note**: All detection uses **deterministic logic** — results are reproducible across runs.

---

## ⚙️ Full Parameter Reference

| Argument        | Type  | Default                      | Description                                        | Clinical Best Practice                                 |
|-----------------|-------|------------------------------|----------------------------------------------------|--------------------------------------------------------|
| `--dataset`     | `str` | *required*                   | Raw dataset root (e.g., `"PH2 Dataset"`)           | Must contain ≥2 image classes                          |
| `--output`      | `str` | `dataset/DatasetConfig.json` | Config file path                                   | Explicitly version (e.g., `PH2-v2-DatasetConfig.json`) |
| `--splits`      | `str` | *auto-detect*                | `train:0.7,val:0.15,test:0.15`                     | ✅ **Explicitly define** to ensure reproducibility      |
| `--minSamples`  | `int` | *none*                       | Minimum samples per class                          | ✅ Set to `≥20` for medical classes (prevents overfit)  |
| `--description` | `str` | *none*                       | Dataset context (e.g., `"PH2 Dermoscopic Images"`) | ✅ Include acquisition protocol, device, population     |

> 💡 **Pro Tip**: Always run with:  
> `--splits "train:0.7,val:0.15,test:0.15" --minSamples 20 --description "..."` for clinical datasets.

---

## 🚀 Usage Examples (Directly from Code)

### 🔬 Quick Configuration (Default)

```bash
# Auto-detect structure + generate config
python Step_0_GenerateConfig.py --dataset "PH2 Dataset"
```

### 📊 Production-Ready Configuration (Recommended)

```bash
# Explicit splits, min samples, description
python Step_0_GenerateConfig.py \
  --dataset "PH2 Dataset" \
  --output "PH2 Dataset/PH2-Clinical-DatasetConfig.json" \
  --splits "train:0.7,val:0.15,test:0.15" \
  --minSamples 20 \
  --description "PH2 Dermoscopic Image Dataset v2: 200 melanocytic lesions from Hospital X, acquired with Dermlite DL4"
```

### 🧪 Validation-Only (Dry Run)

```bash
# Just print summary (no config file)
python Step_0_GenerateConfig.py --dataset "PH2 Dataset"
# Check output for warnings (e.g., "Class 'Unknown' has only 3 samples")
```

> 📌 **Clinical Recommendation**: Always include acquisition details in `--description` — FDA reviewers require this.

---

## 📂 What the Script Outputs

| File                 | Format     | Purpose                           | Critical Notes                       |
|----------------------|------------|-----------------------------------|--------------------------------------|
| `DatasetConfig.json` | JSON       | **Machine-readable dataset spec** | Input for Step 1 (`--datasetConfig`) |
| `Interpretation.txt` | Plain text | **Human-readable summary**        | Quick overview for clinicians/team   |
| *(No images moved)*  | —          | Pure metadata generation          | Original dataset remains untouched   |

### Example `DatasetConfig.json`

```json
{
  "datasetName": "PH2 Dermoscopic Image Dataset",
  "classes": [
    "Melanoma",
    "Nevus",
    "Seborrheic"
  ],
  "classMapping": {
    "Melanoma": 0,
    "Nevus": 1,
    "Seborrheic": 2
  },
  "sampleCounts": {
    "Melanoma": 80,
    "Nevus": 120,
    "Seborrheic": 40
  },
  "splits": {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15
  },
  "minSamplesPerClass": 20,
  "warnings": [
    "Class 'Seborrheic' has only 40 samples (consider augmentation)"
  ]
}
```

### Example `Interpretation.txt`

```
DatasetConfig generated for: PH2 Dataset
ConfigFile: PH2 Dataset/DatasetConfig.json
```

> 📝 **Key Insight**: `DatasetConfig.json` is the **single source of truth** for dataset structure — referenced by all
> downstream steps.

---

## 📊 Interpreting Output: Clinical Data Quality Assessment

### 1. **Critical Warnings to Address**

| Warning                          | Risk                       | Action                                                              |
|----------------------------------|----------------------------|---------------------------------------------------------------------|
| `"Class 'X' has only N samples"` | High variance, overfitting | ✅ Set `--minSamples 20`; use Step 8 Active Learning to collect more |
| `"Inconsistent file extensions"` | Broken images in pipeline  | ✅ Clean dataset before Step 1                                       |
| `"Nested subfolders detected"`   | Ambiguous class mapping    | ✅ Review folder structure; use explicit `DatasetConfig.json`        |

### 2. **Split Validation Checklist**

- ✅ Train ≥60% (ensures sufficient learning data)
- ✅ Val ≥10% (enables reliable hyperparameter tuning)
- ✅ Test ≥10% (unbiased final evaluation)
- ✅ All classes represented in all splits (no zero-count classes)

### 3. **Class Balance Assessment**

| Class    | Samples | % of Dataset | Clinical Action                                      |
|----------|---------|--------------|------------------------------------------------------|
| Melanoma | 80      | 33%          | ✅ Acceptable                                         |
| Nevus    | 120     | 50%          | —                                                    |
| **SK**   | **40**  | **17%**      | ⚠️ Consider augmentation (Step 1 `--balanceDataset`) |

---

## ⚠️ Critical Cautions & Best Practices

| Risk                          | Mitigation                                                    |
|-------------------------------|---------------------------------------------------------------|
| **Hidden classes**            | Subfolders like `PH2/Melanoma/Atypical/` → mis-mapped classes | ✅ Run Step 0 first; inspect `Interpretation.txt` warnings |
| **Insufficient rare classes** | Melanoma: 5 samples → model cannot learn features             | ✅ **Always use `--minSamples 20`** for medical classes |
| **Unbalanced splits**         | Test set has 0 melanomas → invalid evaluation                 | ✅ Use `--splits` to enforce stratification |
| **Missing metadata**          | No acquisition details → irreproducible research              | ✅ **Always include `--description`** with clinical context |
| **File corruption**           | Broken JPEGs → training failures                              | ✅ Pre-validate images with `imghdr` or PIL before Step 0 |

> 📌 **Golden Rule for Medical AI**:  
> **If any clinical class has <20 samples, the dataset is not ready for model training — collect more data or use
synthetic augmentation first.**

---

## 🛡️ Recommended Configuration Workflow

1. **Run Step 0** on raw dataset:
   ```bash
   python Step_0_GenerateConfig.py --dataset "PH2" --minSamples 20
   ```
2. **Review `Interpretation.txt` and `DatasetConfig.json`**:
    - ✅ Address all warnings (e.g., small classes)
    - ✅ Verify class mappings match clinical labels
3. **Adjust if needed**:
    - Add `--splits` for explicit train/val/test ratios
    - Enhance `--description` with clinical metadata
4. **Proceed to Step 1** with `--datasetConfig DatasetConfig.json`.

---

## 📈 Example Clinical Configuration Report

| Metric             | Value                                         | Assessment                   |
|--------------------|-----------------------------------------------|------------------------------|
| Total Images       | 240                                           | Adequate for pilot study     |
| Melanoma Samples   | 80                                            | ✅ Sufficient (≥20)           |
| Seborrheic Samples | 40                                            | ⚠️ Monitor for overfit       |
| Class Balance      | 33%/50%/17%                                   | Acceptable with augmentation |
| **Action**         | **Proceed to Step 1 with `--balanceDataset`** | Prioritize SK augmentation   |

---

## 📚 References & Next Steps

- **After configuration**:  
  → **Step 1 (Training)**: Use `--datasetConfig DatasetConfig.json` for reproducible training  
  → **Step 8 (Active Learning)**: Prioritize collecting samples for underrepresented classes  
  → **Dataset documentation**: Include `DatasetConfig.json` in model validation reports
