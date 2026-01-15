import json
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step14Args
from HMB.Initializations import SeedEverything

# Silence noisy logs.
ConfigureLogger("ERROR")


def ComputeForgetting(accHistory):
  """Compute a simple forgetting metri  c: drop from max seen to final."""
  # Return zero when history is empty.
  if (not accHistory):
    return 0.0
  # Compute difference between max and last value.
  return float(max(accHistory) - accHistory[-1])


def Main():
  # Generate a random seed number between 0 and 9999.
  randomNumber = np.random.randint(0, 10000)
  # Seed global RNGs for reproducibility.
  SeedEverything(seed=randomNumber)
  # Parse command-line arguments for this step.
  args = Step14Args()

  # Build project directory path from arguments.
  projectDir = Path(args.project)
  # Validate that project directory exists.
  if (not projectDir.exists()):
    # Print an error when the project directory is missing.
    print(f"ERROR: Specified project directory does not exist: {projectDir}")
    # Exit the step early when project folder is missing.
    return

  # Build a run-specific output folder name using timestamp.
  runName = f"Continual_Sim_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
  # Determine store directory from args.output or default path.
  if (args.output):
    storeDir = Path(args.output)
  else:
    storeDir = projectDir / "Step14" / runName
  # Ensure the output directory exists.
  storeDir.mkdir(parents=True, exist_ok=True)

  # Prepare the base report dictionary using CamelCase keys.
  report = {
    "Run"             : runName,
    "Project"         : str(projectDir),
    "Timestamp"       : datetime.now(timezone.utc).isoformat(),
    "Strategy"        : args.strategy,
    "UpdatesProcessed": 0,
    "PerUpdateMetrics": [],
    "ReplaySize"      : int(args.replaySize) if (args.strategy == "replay") else None,
  }

  # Decide whether to run simulation mode when requested or when model/stream are not provided.
  if (args.simulate or ((args.model is None) and (args.streamDir is None))):
    # Announce the simulation strategy.
    print(f"Simulating continual learning using strategy={args.strategy}")
    # Create a deterministic RNG for simulation.
    rng = np.random.RandomState(seed=randomNumber)
    # Simulate number of classes in the stream.
    numClasses = rng.randint(2, 10)
    # Simulate a base accuracy value.
    baseAcc = 0.75 + 0.1 * rng.rand()
    # Initialize the accuracy history list.
    accHistory = [float(round(baseAcc, 4))]

    # Iterate over a bounded number of stream updates.
    for upd in range(int(min(args.updates, args.streamBatches))):
      # Draw a change value; positive means improvement, negative means forgetting.
      change = rng.normal(loc=(0.005 if (rng.rand() > 0.3) else -0.01), scale=0.02)
      # Compute the new accuracy after applying the change.
      newAcc = float(round(max(0.0, min(1.0, accHistory[-1] + change)), 4))
      # Append new accuracy into history for later metrics.
      accHistory.append(newAcc)
      # Provide a placeholder for replay effect calcs.
      replayEffect = None
      # When using replay strategy, apply a stabilization factor.
      if (args.strategy == "replay"):
        # Compute a stabilization factor proportional to sqrt of replay size.
        stabil = min(0.02, 0.002 * np.sqrt(max(1, args.replaySize)))
        # Reduce negative drops proportionally when stabilization applies.
        if (newAcc < accHistory[-2]):
          # Adjust the newAcc to reflect replay buffer mitigation.
          newAcc = float(round(min(1.0, accHistory[-2] - (accHistory[-2] - newAcc) * (1.0 - stabil)), 4))
      # Append per-update metrics to the report.
      report["PerUpdateMetrics"].append({
        "Update"      : upd + 1,
        "SimulatedAcc": float(newAcc),
        "Change"      : float(round(newAcc - accHistory[-2], 4)),
      })
      # Ensure the last entry in history matches the possibly adjusted newAcc.
      accHistory[-1] = newAcc

    # Record the number of updates processed.
    report["UpdatesProcessed"] = len(report["PerUpdateMetrics"])
    # Record final accuracy in the report.
    report["FinalAcc"] = accHistory[-1]
    # Record initial accuracy in the report.
    report["InitialAcc"] = accHistory[0]
    # Compute forgetting metric and store it in the report.
    report["Forgetting"] = ComputeForgetting(accHistory)

    # Write the JSON report to disk.
    outPath = storeDir / "ContinualReport.json"
    with open(outPath, "w", encoding="utf-8") as f:
      # Dump the report object as JSON with indentation.
      json.dump(report, f, indent=2)
    # Announce saved report path.
    print(f"Continual learning simulation report written to: {outPath}")

    # Build a human-readable interpretation text file.
    interp = []
    # Append the report title.
    interp.append("Continual Learning Simulation Report")
    # Append the generation timestamp.
    interp.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    # Append the project path.
    interp.append(f"Project: {projectDir}")
    # Add a blank line for readability.
    interp.append("")
    # Append high-level strategy information.
    interp.append(f"Strategy: {args.strategy}")
    # Append updates processed.
    interp.append(f"Updates processed: {report['UpdatesProcessed']}")
    # Append initial accuracy.
    interp.append(f"Initial accuracy: {report.get('InitialAcc')}")
    # Append final accuracy.
    interp.append(f"Final accuracy: {report.get('FinalAcc')}")
    # Append forgetting metric.
    interp.append(f"Forgetting (max->final): {report.get('Forgetting')}")
    # Add a blank separating line.
    interp.append("")
    # Append per-update summary header.
    interp.append("Per-update summary:")
    # Iterate per-update metrics and append a short summary line for each.
    for u in report["PerUpdateMetrics"]:
      interp.append(f" - Update {u['Update']}: acc={u['SimulatedAcc']} (Δ={u['Change']})")

    # Add recommendations section.
    interp.append("")
    interp.append("Recommendations:")
    interp.append(
      "- If forgetting is large, consider increasing replay buffer size or using regularization-based methods like EWC.")
    interp.append(
      "- For real continual experiments, integrate a small held-out set to measure long-term retention and perform teacher-student rehearsal if needed.")

    # Save the interpretation text file to disk.
    with open(storeDir / "Interpretation.txt", "w", encoding="utf-8") as f:
      # Join lines with newlines and write the text content.
      f.write("\n".join(interp))
    # Announce saved interpretation path.
    print(f"Interpretation written to: {storeDir / 'Interpretation.txt'}")

  else:
    # When not simulating, validate provided stream directory.
    if (args.streamDir):
      # Build Path object for provided streamDir.
      sd = Path(args.streamDir)
      # Validate that the stream directory exists and is a directory.
      if (not sd.exists() or not sd.is_dir()):
        # Print an error when the streamDir is missing or invalid.
        print(f"ERROR: streamDir does not exist or is not a directory: {sd}")
        # Exit early when input is invalid.
        return
      # Detect subfolders representing sequential batches.
      batches = [d for d in sd.iterdir() if d.is_dir()]
      # Validate that at least one batch folder was found.
      if (not batches):
        # Print an error when no batch subfolders are present.
        print(f"ERROR: No batch subfolders found under: {sd}")
        # Exit early on invalid stream layout.
        return
      # Announce discovered batches and scaffold writing.
      print(f"Found {len(batches)} stream batches; writing scaffolded report (no training performed).")
      # Iterate over the first N batches and collect sample counts.
      for i, b in enumerate(sorted(batches)[:args.updates]):
        report["PerUpdateMetrics"].append({"Update"    : i + 1, "Batch": b.name, "NumSamples": sum(
          1 for _ in b.rglob("*") if _.suffix.lower() in IMAGE_SUFFIXES)})
      # Write the scaffolded report to disk.
      reportPath = storeDir / "ContinualReport_Scaffold.json"
      with open(reportPath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
      # Announce saved scaffold report path.
      print(f"Scaffolded continual report written to: {reportPath}")


# Run the CamelCase Main function when executed as a script.
if __name__ == "__main__":
  Main()

  # Usage examples:
  # python Step_14_ContinualLearning.py --project Experiments --simulate --strategy replay --replaySize 500 --updates 20
  # python Step_14_ContinualLearning.py --project Experiments --streamDir ./stream_batches --strategy ewc --updates 10
