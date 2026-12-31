# Disclaimer

This software is provided for research and educational purposes only. The [LICENCE](LICENCE) is the
authoritative statement of the usage terms; this page explains them in plain language and adds important
domain-specific warnings.

## 1. Research Software, No Warranty

The Complete YOLO Classification Pipeline Launcher is academic research software provided "as is", without
warranty of any kind, express or implied. While the step scripts are exercised by the shipped test suite and
the verification gates run before every release, correctness of every output on every dataset, hardware, and
library combination is not guaranteed. You are solely responsible for verifying any result before relying on
it, and for the conclusions you draw from it.

## 2. Not a Medical Device

The pipeline is built for research and educational use on image datasets, including the medical imaging
datasets its example configurations reference. It is a research tool only. It is **not** a medical device, is
not certified or approved by any regulatory body (for example, the FDA or the EMA), and must **not** be used
for clinical diagnosis, treatment planning, patient care, or any other medical or safety-critical
decision-making. Any clinical or safety-critical application requires independent validation, regulatory
review, and professional oversight. The fairness (Step 10), Robustness (Step 6), and calibration (Step 12)
steps support such validation, but they do not constitute it.

## 3. Statistical Results Are Estimates

The pipeline reports metrics, multi-trial confidence intervals, expected calibration error, fairness and
disparity statistics, and drift scores. These are statistical estimates conditioned on the dataset, the
seeds, and the configuration used; a statistically significant or well-calibrated-looking result is not a
proof of scientific validity. Do not treat any reported number as a definitive benchmark without independent
verification.

## 4. Data Privacy

The pipeline processes only the local data you supply through the command line or the launcher
configuration: it authenticates with no service, uploads nothing, and collects no telemetry. The only network
egress is Ultralytics downloading model checkpoints on first use. `.env` is gitignored, and `.env.example`
documents that no secrets are required. If your datasets contain human, medical, or otherwise sensitive
data, you are responsible for the lawful basis of processing, de-identification, and compliance with
applicable privacy regulations (for example, HIPAA or GDPR), including any obligations tied to your
institutional review board or data use agreements.

## 5. AI-Generated Code and Assistance

Parts of this codebase, its documentation, and its analyses were drafted or refined with the assistance of AI
tools. Such assistance is reviewed by the author, and the step scripts, gates, and tests have been executed
against the shipped test suite, but automated tooling can introduce subtle errors that survive review. Treat
the code with the same professional skepticism you would apply to any other research code, and verify results
independently before relying on them in published research or production.

## 6. Third-Party Components and Pretrained Weights

The pipeline depends on third-party libraries and downloads pretrained model weights, each governed by its
own upstream license and terms (see [ATTRIBUTION.md](ATTRIBUTION.md)). In particular, the Ultralytics engine
and its classification checkpoints are AGPL-3.0/Enterprise-licensed: training with the Ultralytics package
binds AGPL-3.0 obligations on the produced models, and commercial use of that engine requires the
Ultralytics enterprise license (see [IP_NOTICE.md](IP_NOTICE.md)). The author is not affiliated with,
endorsed by, or responsible for those components. You are responsible for complying with their licenses and
for verifying that the pretrained weights and the datasets you use permit your intended application.

## 7. External Links

The README, the docs pages, and the project site link to external resources (documentation, articles,
datasets, and package repositories) for educational convenience. The author does not control those resources
and is not responsible for their content, availability, or their own terms of use.

## 8. Limitation of Liability

To the maximum extent permitted by applicable law, the author shall not be liable for any claim or damages
arising from the use, misuse, inability to use, or consequences of using this software, including any direct,
indirect, incidental, or consequential damages. See the [LICENCE](LICENCE) for the full limitation of
liability.

## 9. Contact

Questions, corrections, and permission inquiries: **hmbala01@louisville.edu** or the contact information
published at [https://hossambalaha.github.io/](https://hossambalaha.github.io/).
