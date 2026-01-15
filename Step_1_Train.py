import numpy as np
from ultralytics import YOLO
from HMB.Initializations import SeedEverything
from HMB.DatasetsHelper import GenericImagesDatasetHandler
from utils.LoggerConfigurator import ConfigureLogger
from utils.Utils import *
from Args import Step1Args
from HMB.Initializations import EnsureCUDAAvailable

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

  # Prepare dataset if provided.
  if (args.dataset):
    # Resolve base output directory for prepared dataset.
    if (args.outputDatasetDir is None):
      outputDatasetDir = Path(f"{Path(args.dataset).name}-YOLO")
    else:
      outputDatasetDir = Path(args.outputDatasetDir)
    print(f"\nOutput directory for prepared dataset: {outputDatasetDir}")
  else:
    print("ERROR: Please provide --dataset argument")
    sys.exit(1)

  if (args.clean):
    CleanupProjectDirectory(args.project, outputDatasetDir)
    print("Cleaned existing project directory and prepared dataset directory (if provided).")

  # Prepare dataset if provided.
  datasetYaml = None
  if (args.dataset):
    if (not outputDatasetDir.exists()):
      sourceDir = Path(args.dataset)
      datasetConfig = Path(args.datasetConfig) if (args.datasetConfig) else None
      print(f"Preparing dataset from: {sourceDir}")
      print(f"\nUsing generic dataset handler for: {sourceDir}")

      try:
        handler = GenericImagesDatasetHandler(sourceDir, datasetConfig)
        handler.PrintSummary()
        datasetYaml = handler.Prepare(
          outputDatasetDir,
          valSplit=args.valSplit,
          testSplit=args.testSplit,
          balance=getattr(args, "balanceDataset", False),
          balanceMethod=getattr(args, "balanceMethod", "duplication"),
          balanceTarget=getattr(args, "balanceTarget", "max"),
        )
        print("Dataset prepared successfully using `GenericImagesDatasetHandler`!")
      except Exception as ex:
        print(f"ERROR: Failed to prepare dataset: {ex}")
        sys.exit(1)
    else:
      print(f"\nPrepared dataset directory already exists, skipping preparation: {outputDatasetDir}")
      datasetYaml = str(outputDatasetDir / "Dataset.yaml")

  print(f"\nDataset prepared successfully!")
  print(f"Training will use: {datasetYaml}")

  # Ensure YOLO project outputs also go into a step-specific subdirectory under the project.
  projectBase = Path(args.project) / "Step1"
  # Redirect args.project so code and helper functions saving under args.project use the step dir.
  args.project = str(projectBase)
  print(f"\nUsing project base directory: {projectBase}")

  # Resolve dataset root directory to pass to YOLO.train. Use the prepared dataset root
  # (the parent folder of the dataset YAML) when available, otherwise fall back to outputDatasetDir.
  try:
    dataRoot = str(Path(datasetYaml).parent) if (datasetYaml is not None) else str(outputDatasetDir)
  except Exception:
    dataRoot = str(outputDatasetDir)
  print(f"Using dataset root: {dataRoot}")

  try:
    if (args.tune):
      print("\nHyperparameter tuning requested.")
      print("\nStarting comprehensive model and hyperparameter tuning...")
      bestConfig = Step1PerformComprehensiveTuning(
        projectBase,
        dataRoot,
        modelsFilePath=getattr(args, "modelsFile", None),
        externalHparams=LoadValidateHyperParams(args.hparamsFile),
        includeInactive=getattr(args, "includeInactive", False),
        resume=getattr(args, "resume", False),
        maxExperiments=getattr(args, "maxExperiments", None),
        tuneEpochs=getattr(args, "tuneEpochs", 30),
        imgsz=getattr(args, "imgsz", 224),
        savePredictions=getattr(args, "savePredictions", False),
        defaultModels=DEFAULT_YOLO_MODELS_CLASSIFICATION,
      )
      print(f"Tuning finished successfully! Best config: {bestConfig}")

    else:
      print("\nStarting training with Ultralytics YOLO...")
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
        optimizer=DEFAULT_YOLO_HPARAMS["optimizer"],
        lr0=DEFAULT_YOLO_HPARAMS["lr0"],
        lrf=DEFAULT_YOLO_HPARAMS["lrf"],
        momentum=DEFAULT_YOLO_HPARAMS["momentum"],
        weight_decay=DEFAULT_YOLO_HPARAMS["weight_decay"],
        warmup_epochs=DEFAULT_YOLO_HPARAMS["warmup_epochs"],
        patience=20,
        cos_lr=True,
        cache="ram",
        workers=1,
        degrees=DEFAULT_YOLO_HPARAMS.get("degrees", 0.0),
        translate=DEFAULT_YOLO_HPARAMS.get("translate", 0.0),
        scale=DEFAULT_YOLO_HPARAMS.get("scale", 0.0),
        shear=DEFAULT_YOLO_HPARAMS.get("shear", 0.0),
        hsv_h=DEFAULT_YOLO_HPARAMS.get("hsv_h", 0.0),
        hsv_s=DEFAULT_YOLO_HPARAMS.get("hsv_s", 0.0),
        hsv_v=DEFAULT_YOLO_HPARAMS.get("hsv_v", 0.0),
        flipud=DEFAULT_YOLO_HPARAMS.get("flipud", 0.0),
        fliplr=DEFAULT_YOLO_HPARAMS.get("fliplr", 0.0),
        mosaic=DEFAULT_YOLO_HPARAMS.get("mosaic", 0.0),
        mixup=DEFAULT_YOLO_HPARAMS.get("mixup", 0.0),
      )
      print("Training finished successfully!")

      # If requested, collect per-image predictions on the validation split and save to CSV.
      if (getattr(args, "savePredictions", False)):
        storageDir = projectBase / args.name
        EvaluatePredictPlotSubset(dataRoot, model, subset="all", prefix="All", storageDir=storageDir)

  except Exception as trainingError:
    print(f"ERROR: {trainingError}")
    import traceback

  print("\nAll done!")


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
