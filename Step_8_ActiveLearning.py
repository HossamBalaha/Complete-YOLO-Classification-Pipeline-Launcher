import torch
import matplotlib.pyplot as plt
import numpy as np
import torchvision.transforms as T
from HMB.Initializations import SeedEverything
from sklearn.cluster import KMeans
from torchvision.models import resnet18
from Args import Step8Args
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def ComputeEmbedding(imagePath):
  """Compute an embedding vector for an image.

  Attempts to use a pretrained ResNet18 for semantic embeddings. If ResNet18
  cannot be used for any reason, falls back to a compact normalized grayscale
  vector which is padded or truncated to a stable feature dimension.
  """
  try:
    # Initialize model singleton and related attributes if not already cached.
    if (not hasattr(ComputeEmbedding, "_model")):
      device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
      # Load a small pretrained ResNet for semantic features.
      model = resnet18(pretrained=True)
      # Replace classification head with identity to extract features.
      model.fc = torch.nn.Identity()
      model.to(device)
      model.eval()
      # Standard ImageNet preprocessing transform.
      transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
      ])
      # Cache model, transform, device, and expected feature dimension.
      ComputeEmbedding._model = model
      ComputeEmbedding._transform = transform
      ComputeEmbedding._device = device
      # ResNet18 feature dimension after removing head is 512.
      ComputeEmbedding._featDim = 512

    # Local references to cached objects.
    model = ComputeEmbedding._model
    transform = ComputeEmbedding._transform
    device = ComputeEmbedding._device

    # Open image and build input tensor.
    img = Image.open(imagePath).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    # Run forward pass without computing gradients and return flattened vector.
    with torch.no_grad():
      feat = model(tensor)
    if (isinstance(feat, torch.Tensor)):
      featArr = feat.cpu().numpy().flatten()
    else:
      featArr = np.asarray(feat).flatten()

    # Ensure a stable length by truncating or padding to _featDim.
    featDim = getattr(ComputeEmbedding, "_featDim", featArr.size)
    if (featArr.size < featDim):
      padded = np.zeros((featDim,), dtype=float)
      padded[: featArr.size] = featArr
      featArr = padded
    else:
      featArr = featArr[:featDim]

    return featArr.tolist()

  except Exception as e:
    # Fallback: compute a compact grayscale downsampled vector if ResNet fails.
    print(f"Warning: Using fallback embedding method for image: {imagePath}. Error: {e}")
    try:
      img = Image.open(imagePath).convert("L")
      img = img.resize((32, 32))
      arr = np.asarray(img, dtype=np.float32).flatten()
      # Normalize values to [0,1] range if possible.
      if (arr.max() > 0):
        arr = arr / 255.0

      # Pad or truncate to the cached feature dimension for consistency.
      featDim = getattr(ComputeEmbedding, "_featDim", 32 * 32)
      if (arr.size < featDim):
        padded = np.zeros((featDim,), dtype=float)
        padded[: arr.size] = arr
        arr = padded
      else:
        arr = arr[:featDim]
      return arr.tolist()
    except Exception:
      # As a last resort, return a zero vector of stable length.
      return [0.0] * getattr(ComputeEmbedding, "_featDim", (32 * 32))


def ClusterCoverage(selectedPaths, allEmbeddings, nClusters=10):
  """Return fraction of clusters covered by selectedPaths.

  allEmbeddings: dict path->embedding
  selectedPaths: list of paths
  """

  # Build an array of embeddings in deterministic order and pad/truncate to uniform length.
  paths = list(allEmbeddings.keys())
  # Collect embeddings, compute max length.
  embeddingsList = [allEmbeddings[p] for p in paths]
  lengths = [len(e) for e in embeddingsList]
  maxLen = max(lengths) if lengths else 0
  # Create a 2D array with shape (n_samples, maxLen) and fill with zeros.
  X = np.zeros((len(embeddingsList), maxLen), dtype=float)
  for i, e in enumerate(embeddingsList):
    eArr = np.asarray(e, dtype=float)
    if (eArr.size >= maxLen):
      X[i, :] = eArr[:maxLen]
    else:
      X[i, : eArr.size] = eArr
  # Choose number of clusters proportional to sqrt of pool size but cap.
  k = min(max(2, int(np.sqrt(len(paths)))), nClusters)
  try:
    kmeans = KMeans(n_clusters=k, random_state=0)
    labels = kmeans.fit_predict(X)
  except Exception:
    labels = np.zeros(len(paths), dtype=int)

  pathToLabel = {p: int(l) for p, l in zip(paths, labels)}
  selectedLabels = set()
  for s in selectedPaths:
    # selectedPaths may be string paths; ensure we compare string keys.
    key = str(s)
    if (key in pathToLabel):
      selectedLabels.add(pathToLabel[key])
  coverage = (len(selectedLabels) / float(k)) if k > 0 else 0.0
  return coverage, int(k), len(selectedLabels)


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step8Args()

  unlabeledPath = Path(args.unlabeled)
  if (not unlabeledPath.exists()):
    print(f"ERROR: Specified unlabeled path does not exist: {unlabeledPath}")
    return

  allImages = [
    p
    for p in Path(unlabeledPath).rglob("*")
    if (p.is_file() and (p.suffix.lower() in IMAGE_SUFFIXES))
  ]
  print(f"Found {len(allImages)} unlabeled image(s) under: {unlabeledPath}")
  if (len(allImages) == 0):
    print("ERROR: No unlabeled images found; aborting active learning process.")
    return

  projectDir = Path(args.project)
  if (not projectDir.exists()):
    print(f"ERROR: Specified project directory does not exist: {projectDir}")
    return

  if (not allImages):
    print(f"No unlabeled images found under: {unlabeledPath}")
    return

  # Determine runs to operate on. If a specific model file was provided and exists, use it.
  modelPath = Path(args.model) if args.model else None
  if (modelPath is None or not modelPath.exists()):
    print(f"Warning: Specified model weights file does not exist: {modelPath}")
    print("Attempting to work on all runs under the project directory instead.")
    runs = DiscoverRunDirs(projectDir / "Step1", subset="all")
    print(f"Found {len(runs)} run(s) under project directory.")
  else:
    print(f"Using specified model weights file: {modelPath}")
    runs = [modelPath]

  for run in runs:
    print("\n" + "=" * 60)
    if (run.is_file()):
      print(f"Processing specified model file: {run}", flush=True)
      weights = run
    else:
      print(f"Processing run directory: {run}", flush=True)
      weights = SelectWeights(run)
    if (weights is None):
      print(f"Skipping run (no weights found): {run}")
      continue
    print(f"Active learning run for model: {weights}")

    # Store under Step8 and name of the run.
    if (modelPath is None):
      storeDir = projectDir / "Step8" / run.name
    elif (modelPath.is_file()):
      # Experiment_BS32/Step1/Tuning/yolov8s-cls_VeryLowLR/weights/best.pt
      # We want: yolov8s-cls_VeryLowLR
      # Another example:
      # Experiment_BS32/Step4/Trial_009/training/weights/best.pt
      # We want: Trial_009
      temp = run
      while ("weights" in temp.name or "training" in temp.name or temp.name.endswith(".pt")):
        temp = temp.parent
      storeDir = projectDir / "Step5" / temp.name
    else:
      storeDir = projectDir / "Step8" / run.name
    storeDir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory for this run: {storeDir}", flush=True)

    pool = list(allImages)
    totalPool = len(allImages)
    labeledCounts = []
    # Keep the list of selected image path lists for later per-iteration analysis.
    selectedLists = []
    # Precompute embeddings for the entire unlabeled pool to use for diversity/clustering.
    try:
      allEmbeddings = {str(p): ComputeEmbedding(str(p)) for p in allImages}
    except Exception:
      allEmbeddings = {str(p): [0.0] * (32 * 32) for p in allImages}

    # Candidate multiplier controls how many uncertain samples to fetch before diversity selection.
    candidateMultiplier = getattr(args, "candidateMultiplier", 5)
    diversitySampling = getattr(args, "diversitySampling", False)
    clusterCount = getattr(args, "clusterCount", 10)
    autoIngest = getattr(args, "autoIngest", False)
    ingestSignalPath = Path(getattr(args, "ingestSignalPath", str(storeDir / "ingest.signal")))
    ingestLabeledFolder = Path(getattr(args, "ingestLabeledFolder", str(storeDir / "IngestedLabels")))
    ingestTimeout = int(getattr(args, "ingestTimeout", 86400))
    continueOnPartial = getattr(args, "continueOnPartial", False)

    for it in range(args.iterations):
      # If pool is empty, stop further iterations early.
      if (not pool):
        print(f"Unlabeled pool exhausted before iteration {it + 1}; stopping further iterations.")
        break

      # Determine candidate set size for initial uncertainty scoring.
      candSize = min(len(pool), max(1, args.batch * candidateMultiplier))

      # Select uncertain candidates. This returns up to candSize candidate paths.
      try:
        initialCandidates = SelectUncertainSamples(
          str(weights),
          [str(p) for p in pool],
          k=candSize,
          batchSize=args.selectBatchSize
        )
      except Exception:
        initialCandidates = pool[:candSize]

      # If diversity sampling is enabled, cluster the candidates in embedding space and pick
      # up to args.batch representatives across clusters to maximize coverage.
      if (diversitySampling and initialCandidates):
        # Build embedding matrix for candidates and fall back to per-path hash score when needed.
        Xcand = []
        candPaths = []
        for p in initialCandidates:
          key = str(p)
          emb = allEmbeddings.get(key)
          if (emb is None):
            try:
              emb = ComputeEmbedding(key)
            except Exception:
              emb = None
          if (emb is not None):
            Xcand.append(np.asarray(emb, dtype=float))
            candPaths.append(key)
        # If we have no embeddings, fall back to the initial candidate list.
        if (len(Xcand) == 0):
          print("Warning: No embeddings available for candidates; skipping diversity sampling.")
          finalSelected = initialCandidates[: args.batch]
        else:
          # Pad/truncate embeddings to uniform length for clustering.
          maxLen = max(e.shape[0] for e in Xcand)
          X = np.zeros((len(Xcand), maxLen), dtype=float)
          for i, e in enumerate(Xcand):
            if (e.size >= maxLen):
              X[i, :] = e[:maxLen]
            else:
              X[i, : e.size] = e

          k = min(max(2, int(np.sqrt(len(candPaths)))), min(clusterCount, len(candPaths)))
          try:
            kmeans = KMeans(n_clusters=k, random_state=0)
            labels = kmeans.fit_predict(X)
          except Exception:
            labels = np.zeros(len(candPaths), dtype=int)

          # Group candidate paths by cluster label.
          clusters = {}
          for pth, lab in zip(candPaths, labels):
            clusters.setdefault(int(lab), []).append(pth)

          # Pick one representative per cluster using HashScore to be deterministic.
          reps = []
          for lab in sorted(clusters.keys()):
            members = clusters[lab]
            members.sort(key=lambda x: HashScore(x), reverse=True)
            reps.append(members[0])

          # Fill the final selected list by cycling through representatives until batch size reached.
          finalSelected = []
          repIdx = 0
          while (len(finalSelected) < args.batch) and (repIdx < len(reps)):
            finalSelected.append(reps[repIdx])
            repIdx += 1
          # If not enough reps to fill batch, append top initial candidates.
          if (len(finalSelected) < args.batch):
            extras = [p for p in initialCandidates if p not in finalSelected]
            finalSelected.extend(extras[: (args.batch - len(finalSelected))])
      else:
        # No diversity sampling; use top uncertain samples as final selection.
        finalSelected = initialCandidates[: args.batch]

      # Save the list of selected image paths for human labeling, rather than simulating labels.
      selectedOut = storeDir / f"Iteration_{it + 1}_Selected.json"
      selectedList = [str(p) for p in finalSelected]
      try:
        with open(selectedOut, "w", encoding="utf-8") as f:
          json.dump(selectedList, f, indent=2)
        print(f"Iteration {it + 1}: selected {len(selectedList)} samples for manual labeling -> {selectedOut}")
      except Exception as e:
        print(f"ERROR: Failed to write selected file: {e}")

      # Also write a simple CSV to ease use with labeling tools where needed.
      csvOut = storeDir / f"Iteration_{it + 1}_Selected.csv"
      try:
        with open(csvOut, "w", encoding="utf-8") as f:
          f.write("imagePath\n")
          for p in selectedList:
            f.write(f"{p}\n")
        print(f"Iteration {it + 1}: CSV list written to: {csvOut}")
      except Exception as e:
        print(f"ERROR: Failed to write CSV file: {e}")

      # Track the number of selected samples for reporting. These are candidates, not yet labeled.
      labeledCounts.append(len(selectedList))

      # Store selected paths for later analysis and judgment.
      selectedLists.append(selectedList)

      # Remove selected candidates from the unlabeled pool so next iteration picks different samples.
      # If auto-ingest is disabled, remove selected items immediately.
      if (not autoIngest):
        pool = [p for p in pool if str(p) not in selectedList]

      # If auto-ingest is enabled, wait for human-labeled files and ingest them into the loop state.
      if (autoIngest):
        print(
          "Auto-ingest enabled. Waiting for labeled data in: "
          f"{ingestLabeledFolder} or signal: {ingestSignalPath}."
        )
        ingestStart = time.time()
        ingestReceived = False
        ingestLabeledFolder.mkdir(parents=True, exist_ok=True)
        # Wait loop.
        while ((time.time() - ingestStart) < ingestTimeout):
          # Check for signal file or any files in labeled folder.
          if ingestSignalPath.exists():
            ingestReceived = True
            break
          try:
            labeledFiles = list(ingestLabeledFolder.glob("*"))
          except Exception:
            labeledFiles = []
          if labeledFiles:
            ingestReceived = True
            break
          time.sleep(5)

        if (not ingestReceived):
          print(f"Ingest wait timed out after {ingestTimeout} seconds for iteration {it + 1}.")
          # Default policy: stop further iterations and notify human.
          print("Auto-ingest timeout. Please provide labeled data and restart or run without --autoIngest.")
          break

        # If we received labels, attempt to read a CSV "labels.csv" in the ingest folder.
        labelMap = {}
        labelsCsv = ingestLabeledFolder / "labels.csv"
        if (labelsCsv.exists()):
          try:
            with open(labelsCsv, "r", encoding="utf-8") as f:
              # Expect header: imagePath,label
              hdr = f.readline()
              for line in f:
                parts = line.strip().split(",")
                if (len(parts) >= 2):
                  imgPath = parts[0]
                  lbl = parts[1]
                  labelMap[imgPath] = lbl
          except Exception as e:
            print(f"ERROR: Failed to read labels.csv: {e}")

        # Validate that labeled images match selected list.
        matched = [p for p in selectedList if p in labelMap]
        if (len(matched) == 0):
          if (not continueOnPartial):
            print("No matching labeled files found for selected images; aborting ingestion for safety.")
            break
          else:
            print(
              "No exact matches found; continuing with whatever matches are available "
              "due to continueOnPartial=True."
            )

        # Record ingested labels to a file for traceability.
        ingestedOut = storeDir / f"Iteration_{it + 1}_Ingested.json"
        try:
          with open(ingestedOut, "w", encoding="utf-8") as f:
            json.dump({p: labelMap.get(p, None) for p in selectedList}, f, indent=2)
          print(f"Ingested labels written to: {ingestedOut}")
        except Exception as e:
          print(f"ERROR: Failed to write ingested labels: {e}")

        # Remove the ingest signal file to avoid re-processing if present.
        try:
          if ingestSignalPath.exists():
            ingestSignalPath.unlink()
        except Exception:
          pass

        # After successful ingestion, remove selected items from the current pool so they are not re-selected.
        try:
          pool = [p for p in pool if str(p) not in selectedList]
        except Exception:
          pass

      # If not auto-ingest, continue to next iteration and leave labels to be collected by human.
      # End of iteration loop.

    # Build per-iteration structured summary and judgments for the interpretation.
    perIterationSummary = []
    prevPoolSize = totalPool
    for idx, sel in enumerate(selectedLists):
      iterNum = idx + 1
      selCount = len(sel)
      pctOfPool = (selCount / totalPool) * 100 if totalPool > 0 else 0.0
      selectionRate = (selCount / prevPoolSize) if (prevPoolSize > 0) else 0.0

      # Compute cluster coverage on precomputed embeddings when available.
      try:
        clusterCov, clusterK, selectedClusters = ClusterCoverage(sel, allEmbeddings, nClusters=clusterCount)
      except Exception:
        clusterCov, clusterK, selectedClusters = 0.0, 0, 0

      # Human judgements based on simple heuristics.
      judgements = []
      if (selectionRate > 0.2):
        judgements.append(
          "Aggressive selection: may exhaust informative samples; consider smaller batches or more iterations."
        )
      elif (selectionRate < 0.02):
        judgements.append(
          "Very conservative selection: may not provide enough new labels to affect model training."
        )
      else:
        judgements.append("Moderate selection rate.")

      if (clusterCov < 0.1):
        judgements.append(
          "Low diversity among selected samples: consider adding diversity-based "
          "sampling (clustering) to avoid redundant examples."
        )
      elif (clusterCov > 0.5):
        judgements.append("Selected samples cover many clusters, indicating good spread across data sources.")

      # Compute a simple benefit score combining selection rate heuristics and cluster coverage.
      benefitScore = 0.0
      # Reward moderate selection rates.
      if (0.02 <= selectionRate <= 0.2):
        benefitScore += 0.6
      # Use configured weight for cluster contribution.
      clusterWeight = getattr(args, "benefitWeightCluster", 0.4)
      if (clusterCov >= 0.2):
        benefitScore += clusterWeight

      if (benefitScore >= 0.8):
        benefitLabel = "High expected benefit from labeling these samples."
      elif (benefitScore >= 0.4):
        benefitLabel = "Moderate expected benefit from labeling these samples."
      else:
        benefitLabel = "Low expected benefit from labeling these samples."

      # Recommendations.
      rec = []
      if (benefitScore < 0.4):
        rec.append(
          "Consider increasing batch size or iterations, "
          "or use diversity sampling to improve coverage before labeling."
        )
      else:
        rec.append(
          "Proceed to label this batch and validate label quality "
          "on a small held-out set before retraining."
        )
      rec.append(
        "If labels show severe class imbalance post-labeling, "
        "collect additional samples for under-represented classes."
      )

      perIterationSummary.append({
        "iteration"      : iterNum,
        "selectedCount"  : selCount,
        "pctOfPool"      : pctOfPool,
        "selectionRate"  : selectionRate,
        "clustersCovered": int(selectedClusters),
        "clusterK"       : int(clusterK),
        "ClusterCoverage": float(clusterCov),
        "benefitScore"   : benefitScore,
        "benefitLabel"   : benefitLabel,
        "judgements"     : judgements,
        "recommendations": rec
      })

      prevPoolSize = max(prevPoolSize - selCount, 0)

    # Compute an overall run-level judgement based on iteration benefit scores.
    try:
      avgBenefit = (sum(s.get("benefitScore", 0.0) for s in perIterationSummary) / len(perIterationSummary)) if (
        perIterationSummary) else 0.0
    except Exception:
      avgBenefit = 0.0

    if (avgBenefit >= 0.8):
      runJudgement = (
        "High overall expected benefit from labeling these selected samples across iterations. Proceed with labeling."
      )
    elif (avgBenefit >= 0.4):
      runJudgement = (
        "Moderate overall expected benefit. Prioritize high-benefit iterations and ensure label quality checks."
      )
    else:
      runJudgement = (
        "Low overall expected benefit. Consider adjusting selection strategy (larger batches, diversity sampling) before large labeling spend."
      )

    # Write interpretation. Include per-iteration analysis and judgment.
    interpTxt = storeDir / "Interpretation.txt"
    lines = [f"Active Learning run. iterations={args.iterations}, batch={args.batch}"]
    totalPool = len(allImages)
    cumulative = 0
    for i, c in enumerate(labeledCounts):
      cumulative += c
      pct = (cumulative / totalPool) * 100 if totalPool > 0 else 0.0
      lines.append(f"Iteration {i + 1}: labeled {c} samples (cumulative {cumulative}, {pct:.1f}% of pool)")

    # Append per-iteration recommendations to the human-readable file.
    lines.append("")
    lines.append("Per-iteration recommendations:")
    for s in perIterationSummary:
      lines.append(f"- Iteration {s['iteration']}: {s['recommendations'][0]}")

    # Add explicit note that this step works on real data and what that means.
    lines.append("")
    lines.append("Operational notes:")
    lines.append(
      "- This active learning step selects real unlabeled images for manual labeling. "
      "No labels are simulated or generated automatically."
    )
    lines.append(
      "- Selected image lists are written as Iteration_<n>_Selected.json "
      "and Iteration_<n>_Selected.csv for human labeling tools."
    )
    if (diversitySampling):
      lines.append(
        "- Diversity sampling is ENABLED: embedding-based clustering was used "
        "to maximize coverage across the unlabeled pool."
      )
      lines.append(f"  - Cluster count parameter used: {clusterCount}.")
    else:
      lines.append("- Diversity sampling is DISABLED: selection is based on model uncertainty only.")
    if (autoIngest):
      lines.append(
        "- Auto-ingest is ENABLED: Step 8 will wait for labeled files in "
        "the ingest folder or for an ingest signal and then continue automatically."
      )
      lines.append(f"  - Ingest timeout (s): {ingestTimeout}. Continue-on-partial is set to: {continueOnPartial}.")
    else:
      lines.append(
        "- Auto-ingest is DISABLED: selected files must be labeled manually and "
        "placed back into the project before retraining.")

    # Add a clear explanation of benefits and when to act.
    lines.append("")
    lines.append("Why this step matters:")
    lines.append(
      "- Purpose: Efficiently prioritize which unlabeled images to label next "
      "by combining model uncertainty and optional diversity. "
      "This reduces labeling cost while maximizing model improvement per label."
    )
    lines.append(
      "- Benefit: Focuses human labeling effort on the most informative and diverse examples, "
      "accelerating model improvement and reducing wasted labeling on redundant images."
    )
    lines.append("")

    # Per-iteration detailed human-facing guidance and judgement.
    lines.append("Per-iteration guidance and judgement:")
    for s in perIterationSummary:
      iterNum = s["iteration"]
      ben = s.get("benefitScore", 0.0)
      benLabel = s.get("benefitLabel", "Unknown")
      selCount = s.get("selectedCount", 0)
      cov = s.get("ClusterCoverage", 0.0)
      lines.append("")
      lines.append(f"Iteration {iterNum} summary:")
      lines.append(f"- Selected: {selCount} images.")
      lines.append(f"- Estimated benefit: {benLabel} (score={ben:.2f}).")
      lines.append(f"- Estimated diversity coverage: {cov * 100:.1f}%.")
      # Concrete immediate action based on benefit and diversity.
      if (ben >= args.benefitThreshold):
        lines.append(
          "- Immediate action: Proceed to label this batch and run a quick validation "
          "training with these new labels."
        )
        lines.append(
          "  - Suggested validation: retrain for a few epochs and validate on a "
          "held-out small set to confirm improvement."
        )
      else:
        lines.append(
          "- Immediate action: Reconsider selection strategy before labeling at scale."
        )
        lines.append(
          "  - Options: increase batch size, enable diversitySampling, "
          "or increase iterations to accumulate more labels."
        )
      # Additional checks for imbalance and redundancy.
      lines.append("- Quick checks before labeling:")
      lines.append(
        "  - Inspect the top 20 selected images for obvious duplicates or near-duplicates."
      )
      lines.append(
        "  - Check class balance after labeling; if extreme imbalance is found, "
        "plan a targeted selection pass for under-represented classes."
      )

    # Final overall judgement and recommended next steps.
    lines.append("")
    lines.append("Final judgement and next steps:")
    lines.append(f"- Average benefit score across iterations: {avgBenefit:.2f}.")
    lines.append(f"- Overall judgement: {runJudgement}")
    lines.append("- Next steps (practical):")
    lines.append("  1) Label the highest-benefit iterations first (Benefit=High/Moderate).")
    lines.append("  2) Validate label quality on a small held-out set before full retraining.")
    lines.append(
      "  3) If diversityCoverage is low across iterations, "
      "re-run with --diversitySampling to improve coverage."
    )
    lines.append(
      "  4) If using auto-ingest, ensure the ingest folder contains a "
      "properly formatted labels.csv with columns: imagePath,label."
    )

    # --- NEW: Decision guide and ranked prioritization summary ---
    try:
      lines.append("")
      lines.append("Decision guide and ranked prioritization:")
      # Rank iterations by benefitScore then cluster coverage to choose labeling order.
      rankedIters = sorted(
        perIterationSummary,
        key=lambda x: (x.get("benefitScore", 0.0), x.get("ClusterCoverage", 0.0)),
        reverse=True
      )
      lines.append("- Iteration ranking (higher benefitScore and diversity first):")
      for r in rankedIters:
        lines.append(
          f"  - Iter {r['iteration']}: benefit={r['benefitScore']:.2f}, "
          f"coverage={r['ClusterCoverage'] * 100:.1f}%, selected={r['selectedCount']}"
        )
      lines.append("")
      lines.append("- Suggested labeling policy based on ranking:"
                   )
      lines.append(
        "  1) Label and validate top-ranked iterations first; if improvement observed, "
        "progressively include lower-ranked ones."
      )
      lines.append(
        "  2) If labeling budget is tight, pick iterations that maximize benefitScore per "
        "labeled sample (benefitScore / selectedCount)."
      )
      lines.append(
        "  3) If diversity coverage is low across runs, prioritize iterations with higher "
        "ClusterCoverage to reduce redundancy."
      )
    except Exception:
      pass

    # Insert used configuration and human-readable meanings into interpretation.
    usedConfig = {
      "unlabeledPath"       : str(unlabeledPath),
      "modelPath"           : str(modelPath) if (modelPath is not None) else None,
      "projectDir"          : str(projectDir),
      "iterations"          : int(args.iterations),
      "batch"               : int(args.batch),
      "selectBatchSize"     : int(args.selectBatchSize),
      "candidateMultiplier" : int(candidateMultiplier),
      "diversitySampling"   : bool(diversitySampling),
      "clusterCount"        : int(clusterCount),
      "autoIngest"          : bool(autoIngest),
      "ingestSignalPath"    : str(ingestSignalPath),
      "ingestLabeledFolder" : str(ingestLabeledFolder),
      "ingestTimeout"       : int(ingestTimeout),
      "continueOnPartial"   : bool(continueOnPartial),
      "benefitThreshold"    : float(getattr(args, "benefitThreshold", 0.4)),
      "benefitWeightCluster": float(getattr(args, "benefitWeightCluster", 0.4)),
      "numClasses"          : int(getattr(args, "numClasses", 0)),
      "dpi"                 : int(getattr(args, "dpi", 300))
    }

    lines.append("")
    lines.append("Used configuration:")
    # Human-friendly explanations for the common configuration items.
    lines.append(
      f"- unlabeledPath: {usedConfig['unlabeledPath']} — "
      f"Path scanned for unlabeled images to select for labeling."
    )
    lines.append(
      f"- modelPath: {usedConfig['modelPath']} — "
      f"Optional trained model used for uncertainty-based selection; if missing, runs under project are used."
    )
    lines.append(
      f"- projectDir: {usedConfig['projectDir']} — "
      f"Output location for iteration artifacts and interpretations."
    )
    lines.append(
      f"- iterations: {usedConfig['iterations']} — "
      f"Number of active learning iterations to run.")
    lines.append(
      f"- batch: {usedConfig['batch']} — "
      f"Number of images to select for labeling each iteration."
    )
    lines.append(
      f"- selectBatchSize: {usedConfig['selectBatchSize']} — "
      f"Inference batch size used when scoring uncertainty via the model."
    )
    lines.append(
      f"- candidateMultiplier: {usedConfig['candidateMultiplier']} — "
      f"Multiplier to determine candidate pool size before diversity selection (batch * multiplier)."
    )
    lines.append(
      f"- diversitySampling: {usedConfig['diversitySampling']} — "
      f"If True, embedding-based clustering is used to increase diversity among selected samples."
    )
    lines.append(
      f"- clusterCount: {usedConfig['clusterCount']} — "
      f"Target number of clusters for diversity sampling; affects spread and granularity."
    )
    lines.append(
      f"- autoIngest: {usedConfig['autoIngest']} — "
      f"If True, the step waits for labeled files or a signal and "
      f"ingests labels automatically before continuing."
    )
    lines.append(
      f"- ingestSignalPath: {usedConfig['ingestSignalPath']} — "
      f"File path the human operator can create to signal that labeling is complete."
    )
    lines.append(
      f"- ingestLabeledFolder: {usedConfig['ingestLabeledFolder']} — "
      f"Folder where labeled files (labels.csv) are expected for ingestion."
    )
    lines.append(
      f"- ingestTimeout: {usedConfig['ingestTimeout']} — "
      f"Seconds to wait for ingestion before timing out and stopping the auto-ingest flow."
    )
    lines.append(
      f"- continueOnPartial: {usedConfig['continueOnPartial']} — "
      f"If True, ingestion proceeds with partial labels; otherwise it aborts on incomplete matches."
    )
    lines.append(
      f"- benefitThreshold: {usedConfig['benefitThreshold']} — "
      f"Threshold for labeling benefit used to recommend immediate action."
    )
    lines.append(
      f"- benefitWeightCluster: {usedConfig['benefitWeightCluster']} — "
      f"Weight applied to cluster coverage when computing benefitScore."
    )
    lines.append(
      f"- numClasses: {usedConfig['numClasses']} — "
      f"Expected number of classes (used for fallback deterministic labeling)."
    )
    lines.append(f"- dpi: {usedConfig['dpi']} — DPI used when saving interpretation figures.")

    # Write human-readable interpretation to file.
    try:
      with open(interpTxt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
      print(f"Human-readable interpretation written to: {interpTxt}")
    except Exception as e:
      print(f"ERROR: Failed to write interpretation text file: {e}")

    # Add usedConfig to the machine-readable summary as well.
    try:
      interpJson = storeDir / "Interpretation.json"
      summary = {
        "iterations"         : int(args.iterations),
        "batch"              : int(args.batch),
        "totalPool"          : int(totalPool),
        "selectedCounts"     : labeledCounts,
        "perIterationSummary": perIterationSummary,
        "usedConfig"         : usedConfig,
        "notes"              : [
          "Selected files are saved as Iteration_<n>_Selected.json and .csv for manual labeling.",
          "No simulated labels are used."
        ]
      }
      with open(interpJson, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
      print(f"Machine-readable interpretation written to: {interpJson}")
    except Exception:
      pass

    try:
      figPath = storeDir / "Interpretation.png"
      plt.figure(figsize=(6, 3))
      plt.bar([f"it{i + 1}" for i in range(len(labeledCounts))], labeledCounts, color="tab:green")
      plt.title("Labeled samples per iteration")
      plt.tight_layout()
      plt.savefig(figPath, dpi=args.dpi)
      plt.close()
      print(f"Interpretation figure written to: {figPath}")
    except Exception:
      pass

    # Recommendations: simple heuristics based on how fast pool shrinks.
    try:
      recLines = []
      if totalPool == 0:
        recLines.append("No unlabeled samples were found; verify the unlabeled path.")
      else:
        if (cumulative / totalPool) > 0.5:
          recLines.append(
            "Over 50% of the pool was labeled during these iterations. "
            "Consider reducing batch size or increasing model confidence threshold "
            "to prioritize high-uncertainty samples."
          )
        else:
          recLines.append(
            "Less than 50% of the pool was labeled; "
            "consider increasing iterations or batch size if labeling budget allows."
          )
        recLines.append(
          "If using the model for selection, consider mixing uncertainty sampling "
          "with diversity (clustering) to avoid redundant samples."
        )
        recLines.append(
          "Validate newly labeled samples on a small held-out set before retraining at scale."
        )
      # Add per-iteration recommendations to the recommendations file for quick reference.
      if (perIterationSummary):
        recLines.append("")
        recLines.append("Per-iteration recommendations:")
        for s in perIterationSummary:
          recLines.append(f"Iteration {s['iteration']}: {s['recommendations'][0]} (Judgement: {s['benefitLabel']})")

      # --- Append decision-centric quick policy for labeling order ---
      try:
        recLines.append("")
        recLines.append("Labeling prioritization policy:")
        recLines.append(
          "- Use the ranked iteration list in Interpretation.json to "
          "pick which iterations to label first."
        )
        recLines.append(
          "- If labeling budget is limited, pick iterations with highest benefitScore "
          "per sample (benefitScore/selectedCount)."
        )
        recLines.append("- If you need higher diversity, pick iterations with ClusterCoverage >= 0.3 first.")
      except Exception:
        pass

      recOut = storeDir / "Recommendations.txt"
      with open(recOut, "w", encoding="utf-8") as f:
        f.write("\n".join(recLines))
      print(f"Recommendations written to: {recOut}")
    except Exception:
      pass
    print(f"Active learning run for {run} complete.")

  print("All done.")


if __name__ == "__main__":
  main()

  # Usage examples for Step_8_ActiveLearning.py:
  # python Step_8_ActiveLearning.py --project "Test" --unlabeled "All" --iterations 3 --numClasses 3
  # python Step_8_ActiveLearning.py --project "Test" --unlabeled "All" --iterations 3 --batch 50 --numClasses 3
  # python Step_8_ActiveLearning.py --project "Test" --unlabeled "All" --iterations 10 --batch 50 --numClasses 3
  # python Step_8_ActiveLearning.py --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --unlabeled "All" --iterations 4 --batch 10 --numClasses 3 --selectBatchSize 8
  # python Step_8_ActiveLearning.py --project "Test" --model "Test/Step1/Tuning/yolov8m-cls_LightAug" --unlabeled "All" --iterations 2 --batch 20 --numClasses 3
  # python Step_8_ActiveLearning.py --project "Test" --unlabeled "All" --iterations 10 --batch 10 --numClasses 3 --diversitySampling
