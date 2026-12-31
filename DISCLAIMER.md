# Disclaimer

The Complete YOLO Classification Pipeline Launcher is research software provided "as is", without warranty of any kind,
express or implied. The author is not liable for any claim, damages, or other liability arising from, out of, or in
connection with the software or its use.

## Medical and safety-critical use

The pipeline is built for research and educational use. It is NOT a certified medical device and has not been evaluated
by the FDA or any other regulator. Any clinical or safety-critical application requires independent validation,
regulatory review, and professional oversight. The fairness (Step 10), robustness (Step 6), and calibration (Step 12)
steps support such validation but do not constitute it.

## Data privacy

The pipeline processes only local data supplied through the command line or the launcher configuration: it authenticates
with no service, uploads nothing, and collects no telemetry. The only network egress is Ultralytics downloading model
checkpoints on first use. `.env` is gitignored and `.env.example` documents that no secrets are required.

## AI-generated code

Parts of this repository were produced with AI assistance. The step scripts, gates, and tests have been executed against
the shipped test suite, but automated tooling cannot guarantee the absence of defects. Verify results independently
before relying on them in published research.

## Model weights

Ultralytics classification checkpoints are third-party artifacts downloaded from the Ultralytics assets release; their
AGPL-3.0/Enterprise licensing applies to models trained with them. See IP_NOTICE.md.
