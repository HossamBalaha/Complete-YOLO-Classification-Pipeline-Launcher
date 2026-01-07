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
        balanceDataset=getattr(args, "balanceDataset", False),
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
