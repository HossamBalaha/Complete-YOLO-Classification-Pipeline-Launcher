# # Generic Dataset Handler - Works with any image classification dataset.
# # This module provides flexible dataset preparation for YOLO training.
# # Supporting auto-detection of dataset structure and custom configurations.
#
# import hashlib, time, json, shutil
# import numpy as np
# from pathlib import Path
# from sklearn.model_selection import train_test_split
#
#
# class GenericDatasetHandler(object):
#   """
#   Generic handler for image classification datasets.
#   Auto-detects dataset structure or accepts custom configuration.
#   """
#
#   imageExtensions = {
#     ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp",
#     ".JPG", ".JPEG", ".PNG", ".BMP", ".TIFF", ".WEBP"
#   }
#
#   def __init__(self, sourceDir: Path, configPath: Path = None):
#     """Initialize dataset handler."""
#     self.sourceDir = Path(sourceDir)
#     self.configPath = configPath
#     self.config = None
#     self.classMapping = None
#
#     # Validate source directory exists.
#     if (not self.sourceDir.exists()):
#       raise ValueError(f"Dataset directory not found: {self.sourceDir}")
#
#     # Load or auto-detect configuration.
#     self.LoadConfig()
#
#   def LoadConfig(self):
#     """Load configuration from file or auto-detect."""
#     if (self.configPath and Path(self.configPath).exists()):
#       print(f"Loading dataset config from: {self.configPath}", flush=True)
#       with open(self.configPath, "r") as file:
#         self.config = json.load(file)
#       self.classMapping = self.config.get("classMappings", {})
#     else:
#       print("Auto-detecting dataset structure...", flush=True)
#       self.AutoDetectStructure()
#
#   def AutoDetectStructure(self):
#     """Auto-detect dataset structure and class folders dynamically."""
#     print("Scanning dataset directory...", flush=True)
#
#     # Strategy 1: Look for nested class folders (generic).
#     classMapping = self.DetectNestedStructure()
#
#     if (classMapping):
#       print(f"Detected nested structure with {len(classMapping)} classes.", flush=True)
#       self.classMapping = classMapping
#       self.config = {
#         "datasetFormat": "nested",
#         "classes"      : list(set(classMapping.values())),
#         "classMappings": classMapping,
#       }
#       return
#
#     # Strategy 2: Look for flat structure with labels in filename (generic).
#     classMapping = self.DetectFlatStructure()
#
#     if (classMapping):
#       print(f"Detected flat structure with {len(classMapping)} classes.", flush=True)
#       self.classMapping = classMapping
#       self.config = {
#         "datasetFormat": "flat",
#         "classes"      : list(set(classMapping.values())),
#         "classMappings": classMapping,
#       }
#       return
#
#     raise ValueError(
#       f"Could not auto-detect dataset structure in {self.sourceDir}\n"
#       "Expected structure:\n"
#       "  - Nested: dataset/class1/, dataset/class2/, etc.\n"
#       "  - Flat: dataset/class1_image1.jpg, dataset/class2_image1.jpg, etc.\n"
#       "Provide datasetConfig.json for custom structures."
#     )
#
#   def DetectNestedStructure(self) -> dict:
#     """Detect nested class folder structure dynamically."""
#     classMapping = {}
#
#     # Scan top-level directories to identify class folders.
#     for item in self.sourceDir.iterdir():
#       if (not item.is_dir()):
#         continue
#
#       # Skip hidden/special folders.
#       if (item.name.startswith(".")):
#         continue
#
#       # Count images in folder.
#       images = self.GetImages(item)
#
#       if (len(images) > 0):
#         # Use folder name as class name.
#         className = item.name
#         classMapping[className] = className
#         print(f"  Found class '{className}' with {len(images)} images.", flush=True)
#
#     return classMapping if (len(classMapping) >= 2) else {}
#
#   def DetectFlatStructure(self) -> dict:
#     """Detect flat structure with labels in filename (class_imagename.jpg)."""
#     classMapping = {}
#     images = self.GetImages(self.sourceDir)
#
#     if (len(images) == 0):
#       return {}
#
#     # Extract class from filename prefix.
#     for imagePath in images:
#       filename = imagePath.stem
#       if ("_" in filename):
#         className = filename.split("_")[0]
#         if (className not in classMapping):
#           classMapping[className] = className
#
#     print(f"  Found {len(classMapping)} classes in flat structure", flush=True)
#     return classMapping if (len(classMapping) >= 2) else {}
#
#   def GetImages(self, dirPath: Path) -> list:
#     """Get all image files in directory (not recursive)."""
#     images = []
#     for extension in self.imageExtensions:
#       images.extend(dirPath.glob(f"*{extension}"))
#       images.extend(dirPath.glob(f"*{extension.upper()}"))
#     return list(set(images))  # Remove duplicates.
#
#   def BuildManifest(self, outputDir: Path, splitMapping: dict) -> Path:
#     """Build a lightweight manifest with provenance info and file hashes."""
#     manifest = {
#       "built_at"     : time.strftime("%Y-%m-%d %H:%M:%S"),
#       "source"       : str(self.sourceDir),
#       "config"       : self.config,
#       "class_mapping": self.classMapping,
#       "splits"       : {},
#     }
#
#     for splitName, splitPaths in splitMapping.items():
#       entries = []
#       for pathItem in splitPaths:
#         relativePath = str(pathItem.relative_to(outputDir)) if pathItem.is_relative_to(outputDir) else str(pathItem)
#         try:
#           hashValue = hashlib.sha256()
#           with open(pathItem, "rb") as file:
#             hashValue.update(file.read())
#           shaValue = hashValue.hexdigest()
#         except Exception:
#           shaValue = hashlib.sha256(relativePath.encode("utf-8")).hexdigest()
#         entries.append({"file": relativePath, "sha256": shaValue, "class": pathItem.parent.name})
#       manifest["splits"][splitName] = {
#         "count": len(entries),
#         "files": entries,
#       }
#
#     manifestPath = outputDir / "DatasetManifest.json"
#     try:
#       with open(manifestPath, "w", encoding="utf-8") as file:
#         json.dump(manifest, file, indent=2)
#       print(f"Dataset manifest saved: {manifestPath}", flush=True)
#     except Exception as error:
#       print(f"Warning: could not write manifest: {error}", flush=True)
#     return manifestPath
#
#   def Prepare(self, outputDir: Path, valSplit: float = 0.1, testSplit: float = 0.1):
#     """Prepare dataset in YOLO classification format."""
#     if (self.classMapping is None):
#       raise ValueError("Dataset configuration not loaded or detected.")
#
#     print("Preparing dataset in YOLO format...", flush=True)
#     trainSplit = 1.0 - valSplit - testSplit
#
#     # Create output directory structure.
#     outputDir = Path(outputDir)
#     outputDir.mkdir(parents=True, exist_ok=True)
#
#     for splitName in ["train", "val", "test"]:
#       for className in set(self.classMapping.values()):
#         (outputDir / splitName / className).mkdir(parents=True, exist_ok=True)
#
#     # Prepare data based on detected format (nested or flat).
#     # Initialize splitMapping to ensure defined in all code paths.
#     splitMapping = {"train": [], "val": [], "test": []}
#     if (self.config.get("datasetFormat") == "nested"):
#       splitMapping = self.PrepareNested(outputDir, trainSplit, valSplit, testSplit)
#     elif (self.config.get("datasetFormat") == "flat"):
#       splitMapping = self.PrepareFlat(outputDir, trainSplit, valSplit, testSplit)
#
#     # Create dataset.yaml.
#     yamlPath = self.CreateYAML(outputDir)
#     # Build manifest capturing provenance and file hashes.
#     self.BuildManifest(outputDir, splitMapping)
#     print(f"Dataset preparation complete: {outputDir}", flush=True)
#
#     return yamlPath
#
#   def PrepareNested(self, outputDir: Path, trainSplit: float, valSplit: float, testSplit: float):
#     """Prepare dataset from nested class folder structure."""
#     print("Processing nested structure...", flush=True)
#     splitMapping = {"train": [], "val": [], "test": []}
#
#     for folderName, className in self.classMapping.items():
#       sourceClassDir = self.sourceDir / folderName
#       images = self.GetImages(sourceClassDir)
#
#       print(f"Processing class '{className}' ({len(images)} images)...", flush=True)
#
#       # Split data.
#       trainVal, testItems = train_test_split(
#         images,
#         test_size=testSplit if (testSplit > 0) else 0,
#         random_state=42,
#       )
#
#       if (len(trainVal) > 0):
#         trainItems, valItems = train_test_split(
#           trainVal,
#           test_size=valSplit / (valSplit + trainSplit),
#           random_state=42,
#         )
#       else:
#         trainItems, valItems = [], []
#
#       # Copy files to YOLO directories.
#       for imageItem in trainItems:
#         destination = outputDir / "train" / className / imageItem.name
#         shutil.copy2(imageItem, destination)
#         splitMapping["train"].append(destination)
#
#       for imageItem in valItems:
#         destination = outputDir / "val" / className / imageItem.name
#         shutil.copy2(imageItem, destination)
#         splitMapping["val"].append(destination)
#
#       for imageItem in testItems:
#         destination = outputDir / "test" / className / imageItem.name
#         shutil.copy2(imageItem, destination)
#         splitMapping["test"].append(destination)
#
#       print(f"  Train: {len(trainItems)}, Val: {len(valItems)}, Test: {len(testItems)}", flush=True)
#
#     return splitMapping
#
#   def PrepareFlat(self, outputDir: Path, trainSplit: float, valSplit: float, testSplit: float):
#     """Prepare dataset from flat filename structure."""
#     print("Processing flat structure...", flush=True)
#     splitMapping = {"train": [], "val": [], "test": []}
#
#     images = self.GetImages(self.sourceDir)
#     classImages = {}
#
#     # Group images by class (extracted from filename).
#     for imagePath in images:
#       filename = imagePath.stem
#       if ("_" in filename):
#         className = filename.split("_")[0]
#         if (className not in classImages):
#           classImages[className] = []
#         classImages[className].append(imagePath)
#
#     # Split and copy for each class.
#     for className, imageList in classImages.items():
#       mappedClass = self.classMapping.get(className, className)
#       print(f"Processing class '{mappedClass}' ({len(imageList)} images)...", flush=True)
#
#       # Split data.
#       trainVal, testItems = train_test_split(
#         imageList,
#         test_size=testSplit if (testSplit > 0) else 0,
#         random_state=42,
#       )
#
#       if (len(trainVal) > 0):
#         trainItems, valItems = train_test_split(
#           trainVal,
#           test_size=valSplit / (valSplit + trainSplit),
#           random_state=42,
#         )
#       else:
#         trainItems, valItems = [], []
#
#       # Copy files to YOLO directories.
#       for imageItem in trainItems:
#         destination = outputDir / "train" / mappedClass / imageItem.name
#         shutil.copy2(imageItem, destination)
#         splitMapping["train"].append(destination)
#
#       for imageItem in valItems:
#         destination = outputDir / "val" / mappedClass / imageItem.name
#         shutil.copy2(imageItem, destination)
#         splitMapping["val"].append(destination)
#
#       for imageItem in testItems:
#         destination = outputDir / "test" / mappedClass / imageItem.name
#         shutil.copy2(imageItem, destination)
#         splitMapping["test"].append(destination)
#
#       print(f"  Train: {len(trainItems)}, Val: {len(valItems)}, Test: {len(testItems)}", flush=True)
#
#     return splitMapping
#
#   def CreateYAML(self, outputDir: Path) -> Path:
#     """Create dataset YAML file for YOLO training."""
#     classNames = sorted(set(self.classMapping.values()))
#     classNameDict = {index: name for index, name in enumerate(classNames)}
#
#     # Ensure the path is absolute and uses POSIX separators; wrap in quotes so YAML treats it as a single string
#     resolved_path = Path(outputDir).resolve()
#     path_str = resolved_path.as_posix()
#     yamlContent = f"""path: '{path_str}'
# train: train
# val: val
# test: test
# nc: {len(classNames)}
# names: {classNameDict}
# """
#
#     yamlPath = outputDir / "Dataset.yaml"
#     with open(yamlPath, "w") as file:
#       file.write(yamlContent)
#
#     print(f"Created Dataset.yaml: {yamlPath}", flush=True)
#     return yamlPath
#
#   def CreateConfigFile(self, outputPath: Path = None, splits: dict = None, minSamplesPerClass: int = None,
#                        description: str = None) -> Path:
#     """Auto-generate a complete dataset config JSON based on detected mapping and source data."""
#     if (self.classMapping is None):
#       raise ValueError("Class mapping not available. Run auto-detection or load a config first.")
#
#     outPath = Path(outputPath) if outputPath is not None else (self.sourceDir / "DatasetConfig.json")
#
#     # Determine dataset format.
#     datasetFormat = (self.config.get("datasetFormat") if self.config else "nested")
#
#     # Classes and mappings.
#     classes = sorted(set(self.classMapping.values()))
#     classMappings = self.classMapping
#
#     # Splits defaults.
#     defaultSplits = {"train": 0.8, "val": 0.1, "test": 0.1}
#     if (splits):
#       merged = defaultSplits.copy()
#       merged.update(splits)
#       defaultSplits = merged
#
#     # Image extensions (normalized lower-case list).
#     imageExts = sorted({ext.lower() for ext in self.imageExtensions})
#
#     # Compute class distribution and total samples.
#     classDistribution = {}
#     totalSamples = 0
#
#     if (datasetFormat == "nested"):
#       for folderName, mappedClass in self.classMapping.items():
#         folder = self.sourceDir / folderName
#         count = len(self.GetImages(folder)) if folder.exists() else 0
#         classDistribution[mappedClass] = count
#         totalSamples += count
#     else:
#       # Flat structure: count by filename prefix.
#       images = self.GetImages(self.sourceDir)
#       tempCounts = {}
#       for img in images:
#         fname = img.stem
#         if ("_" in fname):
#           key = fname.split("_")[0]
#           mapped = self.classMapping.get(key, key)
#         else:
#           mapped = self.classMapping.get(fname, fname)
#         tempCounts[mapped] = tempCounts.get(mapped, 0) + 1
#         totalSamples += 1
#       classDistribution = tempCounts
#
#     minSamples = minSamplesPerClass if (minSamplesPerClass is not None) else 10
#
#     metadata = {
#       "source"           : str(self.sourceDir),
#       "modality"         : "Image",
#       "totalSamples"     : totalSamples,
#       "classDistribution": classDistribution,
#       "notes"            : "Auto-generated dataset configuration."
#     }
#
#     configObj = {
#       "name"              : description or f"{self.sourceDir.name} Dataset",
#       "description"       : description or "Auto-generated dataset configuration for YOLO training",
#       "datasetFormat"     : datasetFormat,
#       "classes"           : classes,
#       "classMappings"     : classMappings,
#       "splits"            : defaultSplits,
#       "imageExtensions"   : imageExts,
#       "minSamplesPerClass": minSamples,
#       "metadata"          : metadata
#     }
#
#     try:
#       outPath.parent.mkdir(parents=True, exist_ok=True)
#       with open(outPath, "w", encoding="utf-8") as fh:
#         json.dump(configObj, fh, indent=2, ensure_ascii=False)
#       print(f"Dataset config written: {outPath}", flush=True)
#
#       # Update internal state to reflect new config.
#       self.config = configObj
#       self.configPath = outPath
#
#       return outPath
#     except Exception as e:
#       raise RuntimeError(f"Failed to write dataset config to {outPath}: {e}")
#
#   def GetConfig(self) -> dict:
#     """Return detected configuration."""
#     return {
#       "datasetFormat": self.config.get("datasetFormat", "unknown"),
#       "classes"      : list(set(self.classMapping.values())),
#       "classMappings": self.classMapping,
#       "sourceDir"    : str(self.sourceDir),
#     }
#
#   def PrintSummary(self):
#     """Print dataset summary."""
#     print("\n" + "=" * 80, flush=True)
#     print("DATASET SUMMARY", flush=True)
#     print("=" * 80, flush=True)
#     print(f"Source Directory: {self.sourceDir}", flush=True)
#     print(f"Dataset Format: {self.config.get('datasetFormat', 'unknown')}", flush=True)
#     print(f"Classes: {len(set(self.classMapping.values()))}", flush=True)
#
#     for folderName, className in self.classMapping.items():
#       imageCount = len(self.GetImages(self.sourceDir / folderName))
#       print(f"  - {className}: {imageCount} images", flush=True)
#
#     print("=" * 80 + "\n", flush=True)
