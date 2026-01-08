import torch, yaml
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from HMB.Initializations import SeedEverything
from HMB.DatasetsHelper import GenericImagesDatasetHandler
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step1Args
import json

# Silence verbose output from Ultralytics and noisy libs during multi-trial runs.
ConfigureLogger("ERROR")


def main():
  randomNumber = np.random.randint(0, 10000)
  SeedEverything(seed=randomNumber)
  args = Step1Args()

  # If CUDA requested, verify availability.
  if (getattr(args, "cuda", False)):
    EnsureCUDAAvailable()

  # If user requested to list hyperparameters, load hparams file and print names and active flags then exit.
  if (getattr(args, "listHparams", False)):
    PrintHyperParamsList(args.hparamsFile)

  # If user only wants to list models, parse the models file and print them then exit.
  if (args.listModels):
    PrintModelsList(args.modelsFile)

  if (args.clean):
    CleanupProjectDirectory(args.project)
    print("Cleaned existing project directory.", flush=True)

  print(f"\nProject directory: {args.project}", flush=True)

  # Prepare dataset if provided.
  if (args.dataset):
    sourceDir = Path(args.dataset)
    datasetConfig = Path(args.datasetConfig) if (args.datasetConfig) else None
    # Resolve base output directory for prepared dataset.
    if (args.outputDatasetDir is None):
      outputDatasetDir = Path(f"{sourceDir.name}-YOLO")
    else:
      outputDatasetDir = Path(args.outputDatasetDir)
    print(f"\nOutput directory for prepared dataset: {outputDatasetDir}", flush=True)

    # Ensure YOLO project outputs also go into a step-specific subdirectory under the project.
    projectBase = Path(args.project) / "Step1"
    # Redirect args.project so code and helper functions saving under args.project use the step dir.
    args.project = str(projectBase)
    print(f"Preparing dataset from: {sourceDir}", flush=True)
    print(f"\nUsing generic dataset handler for: {sourceDir}", flush=True)
    try:

      handler = GenericImagesDatasetHandler(sourceDir, datasetConfig)
      handler.PrintSummary()

      balance = getattr(args, "balanceDataset", False)
      balanceMethod = getattr(args, "balanceMethod", "duplication")
      balanceTarget = getattr(args, "balanceTarget", "max")
      datasetYaml = handler.Prepare(
        outputDatasetDir,
        valSplit=args.valSplit,
        testSplit=args.testSplit,
        balance=balance,
        balanceMethod=balanceMethod,
        balanceTarget=balanceTarget,
      )
      print("Dataset prepared successfully using `GenericImagesDatasetHandler`!", flush=True)
    except ImportError:
      print("ERROR: `GenericImagesDatasetHandler` not found. Please ensure it exists.", flush=True)
      sys.exit(1)
    except Exception as datasetError:
      print(f"ERROR: Failed to prepare dataset: {datasetError}", flush=True)
      sys.exit(1)
  else:
    print("ERROR: Please provide --dataset argument", flush=True)
    sys.exit(1)

  print(f"\nDataset prepared successfully!", flush=True)
  print(f"Training will use: {datasetYaml}", flush=True)

  # Resolve dataset root directory to pass to YOLO.train. Use the prepared dataset root
  # (the parent folder of the dataset YAML) when available, otherwise fall back to outputDatasetDir.
  try:
    dataRoot = str(Path(datasetYaml).parent) if (datasetYaml is not None) else str(outputDatasetDir)
  except Exception:
    dataRoot = str(outputDatasetDir)

  try:
    if (args.tune):
      print("\nHyperparameter tuning requested.", flush=True)
      print("\nStarting comprehensive model and hyperparameter tuning...", flush=True)
      bestConfig = PerformComprehensiveTuning(
        projectBase,
        dataRoot,
        modelsFilePath=getattr(args, "modelsFile", None),
        externalHparams=LoadValidateHyperParams(args.hparamsFile),
        includeInactive=getattr(args, "includeInactive", False),
        resume=getattr(args, "resumeTuning", False),
        maxExperiments=getattr(args, "maxExperiments", None),
        tuneEpochs=getattr(args, "tuneEpochs", 30),
        imgsz=getattr(args, "imgsz", 224),
        savePredictions=getattr(args, "savePredictions", False),
        defaultModels=[
          "yolo11n-cls.pt",
          "yolo11s-cls.pt",
          "yolo11m-cls.pt",
          "yolo11l-cls.pt",
          "yolo11x-cls.pt",
        ],
      )
      print(f"Tuning finished successfully! Best config: {bestConfig}", flush=True)

    else:
      print("\nStarting training with Ultralytics YOLO...", flush=True)
      model = YOLO(args.model, task="classify", verbose=False)

      model.train(
        # For classification pass the dataset directory (contains train/val/test).
        data=dataRoot,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(projectBase),
        name=args.name,
        verbose=False,
        augment=True,
        optimizer="AdamW",
        lr0=0.01,
        lrf=0.2,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        patience=50,
        cos_lr=True,
        cache="ram",
        workers=8,
        degrees=7.0,
        translate=0.15,
        scale=0.15,
        shear=1.0,
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.4,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.0,
        mixup=0.1,
      )
      print("Training finished successfully!", flush=True)

      # If requested, collect per-image predictions on the validation split and save to CSV.
      if (getattr(args, "savePredictions", False)):
        try:
          print("Collecting predictions on validation split...", flush=True)
          splitDir = Path(dataRoot) / "val"
          if (not splitDir.exists()):
            splitDir = Path(dataRoot) / "test"
          if (not splitDir.exists()):
            print(
              f"Warning: No validation or test split found under {dataRoot}. "
              f"Skipping predictions.",
              flush=True
            )
          else:
            # Build class name list from directories under the split.
            classDirs = sorted([d for d in splitDir.iterdir() if d.is_dir()])
            classNameList = [d.name for d in classDirs]
            classNameToIndex = {name: idx for idx, name in enumerate(classNameList)}

            # Gather all image files under the split recursively.
            allImagePaths = [
              p
              for p in splitDir.rglob("*")
              if (p.is_file() and (p.suffix.lower() in IMAGE_SUFFIXES))
            ]

            predictionsRecords = []
            for imagePath in allImagePaths:
              try:
                predictionResults = model.predict(str(imagePath), verbose=False)
                # Resolve true class by searching ancestors for a matching class directory name.
                trueClassIndex = None
                trueClassName = None
                for ancestor in imagePath.parents:
                  if (ancestor == splitDir.parent):
                    break
                  if (ancestor.name in classNameToIndex):
                    trueClassName = ancestor.name
                    trueClassIndex = classNameToIndex[trueClassName]
                    break

                # Default per-image outputs.
                predictedClassIndex = None
                predictedClassName = None
                predictedConfidence = None
                probsVec = None

                if ((len(predictionResults) > 0)):
                  res = predictionResults[0]

                  # Try a robust set of access patterns to extract a probability vector.
                  try:
                    p = getattr(res, "probs", None)
                    if (p is not None):
                      # Common ultralytics shapes: torch tensor with .data or tensor-like.
                      try:
                        maybe = getattr(p, "data", p)
                        # If it's a tensor, move to cpu and convert to numpy.
                        try:
                          arr = maybe.cpu().numpy()
                        except Exception:
                          try:
                            arr = np.array(maybe)
                          except Exception:
                            arr = None
                        if (arr is not None):
                          probsVec = arr.tolist()
                      except Exception:
                        probsVec = None
                      # If still not parsed, try common Python list interfaces.
                      if (probsVec is None):
                        try:
                          if (hasattr(p, "tolist")):
                            probsVec = p.tolist()
                        except Exception:
                          probsVec = None
                  except Exception:
                    probsVec = None

                  # Fallback: attempt to use top1 when probabilities unavailable.
                  try:
                    if ((probsVec is None) and hasattr(res, "probs") and hasattr(res.probs, "top1")):
                      # top1 may be index in some ultralytics builds.
                      try:
                        predictedClassIndex = int(res.probs.top1)
                      except Exception:
                        try:
                          predictedClassIndex = int(float(res.probs.top1))
                        except Exception:
                          predictedClassIndex = None
                  except Exception:
                    predictedClassIndex = predictedClassIndex

                  # If a probability vector is available, derive predicted index and confidence from it.
                  if (probsVec is not None):
                    try:
                      probsArr = np.array(probsVec, dtype=float)
                      if (probsArr.size > 0):
                        predictedClassIndex = int(np.argmax(probsArr))
                        predictedConfidence = float(probsArr[predictedClassIndex])
                    except Exception:
                      pass

                  # As a final fallback, compute predicted index/confidence from tensor data if still missing.
                  if ((predictedClassIndex is None) or (predictedConfidence is None)):
                    try:
                      p = getattr(res, "probs", None)
                      if (p is not None and hasattr(p, "data")):
                        t = p.data
                        try:
                          arr = t.cpu().numpy()
                        except Exception:
                          try:
                            arr = np.array(t)
                          except Exception:
                            arr = None
                        if (arr is not None):
                          if (predictedClassIndex is None):
                            predictedClassIndex = int(np.argmax(arr))
                          if (predictedConfidence is None) and (predictedClassIndex is not None):
                            predictedConfidence = float(arr[predictedClassIndex])
                    except Exception:
                      pass

                # Map predicted class name when index available.
                if ((predictedClassIndex is not None) and (predictedClassIndex < len(classNameList))):
                  predictedClassName = classNameList[predictedClassIndex]

                # Ensure probabilities are JSON serializable when present.
                probsJson = None
                try:
                  if (probsVec is not None):
                    # Convert numpy types to native Python types for JSON serialization.
                    if (isinstance(probsVec, (list, tuple))):
                      cleanList = [float(x) for x in probsVec]
                    else:
                      cleanList = list(map(float, probsVec))
                    probsJson = json.dumps(cleanList)
                  else:
                    # Fallback: synthesize a probability vector when predictedClassIndex is available.
                    if ((predictedClassIndex is not None) and (len(classNameList) > 0)):
                      try:
                        numCls = len(classNameList)
                        epsSmall = 1e-6
                        vec = np.ones(numCls, dtype=float) * epsSmall
                        if (predictedConfidence is None):
                          vec[predictedClassIndex] = 1.0 - (numCls - 1) * epsSmall
                        else:
                          # Use predicted confidence at predicted index and distribute small mass elsewhere.
                          c = float(predictedConfidence)
                          c = max(0.0, min(1.0, c))
                          vec[predictedClassIndex] = c
                        # Renormalize to sum to 1.
                        vec = SafeNormalize(vec)
                        probsJson = json.dumps([float(x) for x in vec.tolist()])
                      except Exception:
                        probsJson = None
                except Exception:
                  probsJson = None

                # Append record using consistent keys.
                predictionsRecords.append({
                  "image"              : str(imagePath),
                  "trueClassIndex"     : (int(trueClassIndex) if (trueClassIndex is not None) else None),
                  "trueClassName"      : trueClassName,
                  "predictedClassIndex": (int(predictedClassIndex) if (predictedClassIndex is not None) else None),
                  "predictedClassName" : predictedClassName,
                  "predictedConfidence": (float(predictedConfidence) if (predictedConfidence is not None) else None),
                  "probabilities"      : probsJson,
                })
              except Exception as perr:
                predictionsRecords.append({
                  "image": str(imagePath),
                  "error": str(perr),
                })

            # Save predictions CSV if collected.
            if (len(predictionsRecords) > 0):
              try:
                predsCsv = projectBase / "Predictions.csv"
                dfPreds = pd.DataFrame(predictionsRecords)
                dfPreds.to_csv(predsCsv, index=False)
                print(f"Predictions saved to: {predsCsv}", flush=True)
              except Exception as saveErr:
                print(f"Warning: Could not save predictions CSV: {saveErr}", flush=True)
        except Exception as predsError:
          print(f"Warning: Could not collect/save predictions: {predsError}", flush=True)

  except Exception as trainingError:
    print(f"ERROR: {trainingError}", flush=True)
    import traceback

  print("\nAll done!", flush=True)


if __name__ == "__main__":
  main()

  # Usage examples for Step_1_Train.py:
  # python Step_1_Train.py --listHparams
  # python Step_1_Train.py --listModels
  # python Step_1_Train.py --dataset "PH2 Dataset" --outputDatasetDir "PH2-YOLO" --datasetConfig "PH2 Dataset/DatasetConfig.json"
  # python Step_1_Train.py --dataset "PH2 Dataset" --outputDatasetDir "PH2-YOLO" --datasetConfig "PH2 Dataset/DatasetConfig.json" --balanceDataset --balanceMethod "augmentation" --balanceTarget "max"
  # python Step_1_Train.py --dataset "PH2 Dataset" --outputDatasetDir "PH2-YOLO" --datasetConfig "PH2 Dataset/DatasetConfig.json" --balanceDataset --balanceMethod "augmentation" --balanceTarget "max" --model "yolo11n-cls.pt"
  # python Step_1_Train.py --dataset "PH2 Dataset" --outputDatasetDir "PH2-YOLO" --datasetConfig "PH2 Dataset/DatasetConfig.json" --balanceDataset --balanceMethod "augmentation" --balanceTarget "max" --model "yolo11n-cls.pt" --epochs 10
  # python Step_1_Train.py --dataset "PH2 Dataset" --outputDatasetDir "PH2-YOLO" --datasetConfig "PH2 Dataset/DatasetConfig.json" --balanceDataset --balanceMethod "augmentation" --balanceTarget "max" --model "yolo11n-cls.pt" --epochs 10 --batch 16 --project "Test" --name "PH2-Exp"
  # python Step_1_Train.py --dataset "PH2 Dataset" --outputDatasetDir "PH2-YOLO" --datasetConfig "PH2 Dataset/DatasetConfig.json" --balanceDataset --balanceMethod "augmentation" --balanceTarget "max" --model "yolo11n-cls.pt" --epochs 10 --batch 16 --project "Test" --name "PH2-Exp" --cuda --clean
  # python Step_1_Train.py --dataset "PH2 Dataset" --outputDatasetDir "PH2-YOLO" --datasetConfig "PH2 Dataset/DatasetConfig.json" --balanceDataset --balanceMethod "augmentation" --balanceTarget "max" --model "yolo11n-cls.pt" --epochs 10 --batch 16 --project "Test" --name "PH2-Exp" --cuda --clean --valSplit 0.25 --testSplit 0.25
  # python Step_1_Train.py --dataset "PH2 Dataset" --outputDatasetDir "PH2-YOLO" --datasetConfig "PH2 Dataset/DatasetConfig.json" --balanceDataset --balanceMethod "augmentation" --balanceTarget "max" --project "Test" --name "PH2-Exp" --cuda --clean --valSplit 0.25 --testSplit 0.25 --tune --tuneEpochs 3 --hparamsFile "hyperparameters.json" --maxExperiments 2 --savePredictions --modelsFile "ModelsToTest.json" --includeInactive
