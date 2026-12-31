# Attribution

This file credits the author of this repository, the third-party components it depends on, and the resources
it builds upon. It complements the `LICENCE` file (the CC BY-NC 4.0 policy of this project) and the
`CITATION.cff` file (the machine-readable citation metadata). It is written from the repository's own
manifests (`requirements.txt`, `docs/requirements.txt`, and the shipped assets), not from samples.

## Author

This repository is designed and maintained by **Hossam Magdy Balaha**.

- **Role:** Ph.D. Candidate and Graduate Teaching Assistant, Bioengineering Department, J.B. Speed School of
  Engineering, University of Louisville, USA.
- **Online CV (contact and full profiles):** [https://hossambalaha.github.io/](https://hossambalaha.github.io/)
- **GitHub:** [https://github.com/HossamBalaha](https://github.com/HossamBalaha)
- **ORCiD:** [https://orcid.org/0000-0002-0686-4411](https://orcid.org/0000-0002-0686-4411)
- **Contact:** hmbala01@louisville.edu

## Citing This Work

If you use this pipeline, or any part of it, in your research, please cite it using the metadata in the
[CITATION.cff](CITATION.cff) file. The preferred citation:

```bibtex
@software{Balaha_Complete_YOLO_Classification_Pipeline,
  author  = {Balaha, Hossam Magdy},
  title   = {Complete YOLO Classification Pipeline Launcher},
  year    = {2027},
  version = {2027-01-01},
  url     = {https://github.com/HossamBalaha/Complete-YOLO-Classification-Pipeline-Launcher}
}
```

## Third-Party Libraries

This pipeline is built on top of open-source libraries. Each library remains the property of its respective
authors and is governed by its own upstream license. The main dependencies (matching the install instructions
in the [README](README.md) and `requirements.txt`) are:

| Package                                                                                                                               | Role in this pipeline                                                                                                            |
|---------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|
| [ultralytics](https://docs.ultralytics.com/) (8.3+)                                                                                   | The YOLO training/validation/prediction engine and the pretrained classification checkpoints (AGPL-3.0 / Ultralytics Enterprise) |
| [torch](https://pytorch.org/) / torchvision                                                                                           | The tensor backend underneath Ultralytics and the perturbation helpers (BSD-3)                                                   |
| [hmb-helpers](https://github.com/HossamBalaha/HMB-Helpers-Package) 0.8.0 ([MIT](https://github.com/HossamBalaha/HMB-Helpers-Package)) | Dataset preparation, evaluation metrics, XAI, statistical analysis, exports — by the same author                                 |
| [numpy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/)                          | Array math, result tables, calibration and clustering (BSD-3-Clause)                                                             |
| [matplotlib](https://matplotlib.org/)                                                                                                 | Figures (bubble plots, confusion matrices, calibration curves) (Matplotlib license)                                              |
| [pyyaml](https://pyyaml.org/)                                                                                                         | Dataset YAML and configuration parsing                                                                                           |
| [captum](https://captum.ai/)                                                                                                          | Gradient-based explainability support (BSD-3)                                                                                    |
| opencv-python / opencv-contrib-python                                                                                                 | Image transforms and corruption perturbations (Apache-2.0)                                                                       |
| betacal 1.1.0                                                                                                                         | Beta calibration in Step 12 (MIT)                                                                                                |

Pillow, scipy, and tqdm arrive automatically with the packages above and need no separate install, as the
comments in `requirements.txt` record.

The documentation toolchain (`docs/requirements.txt`) that renders the ReadTheDocs handbook:

| Package                   | Role                            |
|---------------------------|---------------------------------|
| sphinx, furo, myst-parser | The ReadTheDocs build and theme |
| sphinxcontrib-mermaid     | The step-inventory flow diagram |

License labels above are informational; the authoritative terms are always the license text shipped with each
upstream repository. If you redistribute this pipeline, you must comply with each dependency's license.

## Pretrained Model Weights

The pipeline downloads Ultralytics classification checkpoints (`yolo26*-cls.pt`, `yolo11*-cls.pt`,
`yolov8*-cls.pt`) from the Ultralytics assets release on first use. The weights are governed by the
AGPL-3.0 / Ultralytics Enterprise License terms, which are separate from the source-code licenses above, and
they are not redistributed in this repository (`.gitignore` excludes `*.pt`). YOLO12 ships no pretrained
classification weights — its catalog entries are scratch `-cls.yaml` configurations. Users are responsible
for verifying that the terms of each checkpoint permit their intended use.

## Datasets

The repository ships **no datasets**. The three `dataset_config_*.json` files at the root
(`dataset_config_ct_scan.json`, `dataset_config_iq_othnccd.json`, and `dataset_config_template.json`) are
format examples — worked fixtures of the `DatasetConfig.json` contract Step 0 emits and Step 1 consumes — not
data. When using any dataset, including private or medical data, you must comply with the dataset's own
license, citation requirements, and ethical or privacy obligations. The dataset owners are not affiliated
with, nor do they endorse, this project.

## Educational Resources

The curated links on the [resources](docs/resources.md) documentation page — the official Ultralytics
classification and model guides, the HMB Helpers documentation, and the papers behind the calibration,
explainability, drift, and privacy techniques — belong to their respective creators and are referenced for
educational purposes only.

## Documentation Surface

The repository's `docs/` directory renders
the [ReadTheDocs handbook](https://complete-yolo-classification-pipeline-launcher.readthedocs.io/) and serves
the [GitHub Pages project site](https://hossambalaha.github.io/Complete-YOLO-Classification-Pipeline-Launcher/).
The per-step references in `READMEs/` are part of the same documentation surface. The badges in the README
come from [Shields.io](https://shields.io/), and the `docs/qr-code.png` QR code was generated programmatically
for the author's Buy Me A Coffee page.
