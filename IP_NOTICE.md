# Intellectual Property & Ideas Protection Notice

**Project:** Complete YOLO Classification Pipeline Launcher — the 15-step YOLO classification research
launcher **Author & rights holder:** Hossam Magdy Balaha (hmbala01@louisville.edu)
**Effective:** 2027 (applies to every release, tag and distribution from the first commit
forward)

---

## 1. Plain-language summary

The launcher is **open for research, not open invention**.

The **source code** is published for academic, scientific, research, educational, and
other non-commercial use under the [LICENCE](./LICENCE) (Creative Commons
Attribution-NonCommercial 4.0 International) — you may read it, run it, learn
from it, fork it privately, and share proper attribution.

The **ideas** behind it — the 15-step launcher design, the multi-generation model-catalog
contract, the tuning and lifecycle machinery, the naming and design language summarized
in §4 — are **not** licensed. They remain the exclusive intellectual property of the
author. Openness of the implementation is a donation of *access*, not a donation of *authorship*, and it is never a
waiver of the authorship itself.

Stated plainly, because it is the most misunderstood point about this repository: **the
launcher is open for research; the ideas are not open merchandise.** Reading this code
grants understanding, not a license to re-express the same inventions in another
codebase, another product, or another paper. Creativity is investment — the author
invested years of design decisions into these ideas, and this notice reserves that
investment the same way a closed codebase would, while still letting everyone study,
teach with, and build on top of the open implementation *for non-commercial purposes*.

If you want to use any of this commercially — in a product, a service, a paper's claimed
contribution, or a derivative work — you need separate written permission first (§7).

---

## 2. The two layers, precisely

| Layer                                    | What it is                                                                                                     | Status                                                                         |
|------------------------------------------|----------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| **The implementation**                   | Source code, launcher scripts, catalog and configuration fixtures, documentation as shipped here               | Open for academic and non-commercial use, with attribution (CC BY-NC 4.0)      |
| **The ideas & expression of authorship** | The concepts, the launcher design, the catalog contract, the lifecycle machinery, and trade dress listed in §4 | **All rights reserved.** Not licensed by the code license, and deliberately so |

A code license answers one question only: *what may you do with the bytes?* It does not —
and cannot — transfer the inventive substance those bytes embody. This notice states that
boundary explicitly so no reader can mistake the first layer for the second.

---

## 3. No patent license — express reservation

Nothing in this repository, its documentation, its README, its comments, its commit
history, or any communication around it shall be construed as a license, assignment,
covenant, or implied waiver of any **patent, utility model, or design right** owned,
controlled, or licensable by the author.

**All such rights are expressly reserved.** If you implement, or are thinking of
implementing, any of the mechanisms described in this repository inside another product,
and you have not obtained a separate written license or a signed NDA before your
disclosure, you are doing so without the author's permission — regardless of what the
code license says about the code.

The author is under no obligation to file, publish, list, or enumerate any patent
application in order for this reservation to be meaningful and enforceable to the
fullest extent the applicable law allows.

---

## 4. What is reserved (the protected ideas, non-exhaustive)

The list below is **illustrative, not exhaustive** — it is included so the scope of the
reservation is legible, not so it can be lawyered around. Reserved **ideas and design
decisions** include, among others (and the list is **not limited to** these):

1. **The 15-step launcher design** — the numbered, standalone step-script architecture (`Step_0_GenerateConfig.py`
   through `Step_14_ContinualLearning.py`, one pipeline stage
   per script, no cross-step imports), the shared argument surface in `Args.py`, the
   helper layer in `utils/`, the portable `DatasetConfig.json` contract that Step 0 emits
   and Step 1 consumes, and the launcher orchestration in `RunPipeline.sh` /
   `RunPipeline.bat` (per-step toggles, the dry-run mode, the catalog listing mode).
2. **The multi-generation catalog contract** — `YOLO_CLASSIFICATION_MODEL_REGISTRY` as
   the single source of truth for every classification-capable YOLO generation (YOLO26,
   YOLO11, and YOLOv8 pretrained ImageNet checkpoints plus YOLO12 scratch configs), the
   bare-stem resolution onto the `-cls.pt` naming contract through
   `ResolveClassificationModel`, and the up-front rejection of unknown generations,
   non-classification task suffixes, and detection-only families through
   `ValidateClassificationModel` before any Ultralytics call.
3. **The tuning and lifecycle machinery** — the resumable tuning sweep over the model
   catalog and the hyperparameter sets (`ModelsToTest.json`,
   `hyperparameters-yolo.json`), the run-discovery and multi-trial statistics design (independent prepared-dataset
   copies per trial, confidence intervals), and the
   production lifecycle suite — explainability, Robustness perturbations, compression
   and export, active learning, domain adaptation, fairness auditing, drift detection,
   calibration, federated learning with privacy training, and continual class extension
   — as conceived, named, sequenced, and arranged here.
4. **Trade dress & identity** — the launcher's name, the `Step_N` naming convention, the
   documentation voice, the project site's look-and-feel, and the overall presentation
   of the pipeline.
5. **The written record** — this documentation, the README, the per-step references in
   `READMEs/`, the guides, the CHANGELOG narrative, and the figures, as authored works.

Reproducing, imitating, or re-deriving any of the above into a competing or commercial
product — even with the code rewritten — is outside the license. Clean-room
re-implementation does **not** launder the idea: the reservation follows the concept,
not the bytes.

---

## 5. Trademark & branding

"YOLO" and the Ultralytics marks belong to Ultralytics. This repository is an
independent research launcher for those models and is not affiliated with or endorsed by
Ultralytics; you may reference those marks for identification, review, teaching, and
citation.

The launcher's own name, the step naming scheme, the project site design, and the
release identity are marks of the author. You may reference them for identification,
review, teaching, and citation. You may **not**:

- use them in a product, service, domain, package name, store listing, or repository
  name of your own;
- distribute modified builds under the same name or marks;
- imply endorsement, partnership, or certification by the author or by Ultralytics.

Forks that remain genuinely private, educational and non-commercial may keep the
attribution; anything that ships to others must be renamed and must state prominently
that it is an unofficial derivative.

---

## 6. What you *may* do (good faith, no permission needed)

- **Read, run, and learn** — study the launcher design, run the steps on your own
  datasets and coursework.
- **Teach with it** — use it in lectures, tutorials and papers as the subject, with
  citation and a link.
- **Report and fix** — file issues and submit patches under
  [CONTRIBUTING.md](./CONTRIBUTING.md) (see §8 for the IP terms of contributions).
- **Quote it** — reproduce limited excerpts in reviews, academic works and technical
  writing, with attribution.
- **Cite it** — use the machine-readable [CITATION.cff](./CITATION.cff) entry in your
  publications that build on the launcher's methods.

## 7. What you may *not* do without written permission

- **Commercial use** of the launcher, its code, or any reserved idea — including paid
  hosting, paid courses built on it, bundled distribution, or use inside a commercial
  product or service.
- **Building a competing product** — including services or "inspired-by" offerings
  whose value derives from the reserved ideas in §4, whether hand-written or
  code-generated.
- **Training commercial models on this repository** — the repository may be read by
  humans for learning; it may not be used as corpus, distillation source, or evaluation
  asset to train, tune, or benchmark a product (or a model behind a product) that
  competes with, or replicates the ideas of, this launcher. Research benchmarking of *this project itself*, with
  citation, is fine.
- **Removing or obscuring** this notice, the LICENCE terms, or the attribution
  requirements when redistributing anything derived from the repository.

## 8. Contributions

Pull requests are welcome. By submitting one you grant the author a perpetual, worldwide,
non-exclusive, royalty-free right to use, modify, and redistribute your contribution **as
part of the launcher under its license terms** — but you **retain** your own copyright in
it, and you assert it is yours to give. The author's reserved rights (§3–§5) are **not**
transferred, diluted, or waived by accepting contributions, and the merged work as a
whole remains under this notice.

## 9. Enforcement, fairness, and prior art

- This notice asserts what IP law actually gives: **copyright, trade secrets, and
  trademark/trade dress** — and it *reserves* patent rights rather than grants them. It
  is a boundary, not a weapon.
- The author respects genuine independent invention and established prior art: if you
  built the same idea independently and can show it, say so and we will talk.
- Mistakes get a conversation first (hmbala01@louisville.edu); deliberate commercial
  strip-mining gets the full weight of the above.

## 10. Licensing & contact

The code license is the [LICENCE](./LICENCE) — Creative Commons Attribution-NonCommercial
4.0 International (CC BY-NC 4.0); the full license text is available at
[https://creativecommons.org/licenses/by-nc/4.0/legalcode](https://creativecommons.org/licenses/by-nc/4.0/legalcode).

Third-party rights are untouched by this notice. The Ultralytics engine and its
checkpoints are AGPL-3.0/Enterprise-licensed — training with the Ultralytics package
binds AGPL-3.0 obligations on the produced models, and commercial use of that engine
needs the Ultralytics enterprise license. PyTorch and torchvision are BSD-3; the HMB
Helpers Package is MIT (by the same author); scikit-learn, NumPy, pandas, and PyYAML
carry their BSD/PSF-style licenses; Matplotlib uses the Matplotlib license; Captum is
BSD-3; betacal is MIT; OpenCV is Apache-2.0. Models you train on your own datasets, and
the experiment artifacts under `Experiments/`, belong to you — subject to the Ultralytics
engine's obligations when you redistribute trained models. The full dependency table is
in [ATTRIBUTION.md](ATTRIBUTION.md).

For commercial licenses, partnerships, permissions, NDAs, or anything the LICENCE and
this notice do not clearly answer:

**Hossam Magdy Balaha — hmbala01@louisville.edu**

---

*This notice is part of the project's legal documentation and travels with every copy of
the repository. Where this notice and the LICENCE appear to conflict, the reading is: the
license governs the code; this notice governs everything the license was never meant to
give away.*
