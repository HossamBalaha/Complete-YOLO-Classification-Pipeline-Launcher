import json, os, shutil, tempfile, math, pytest
from pathlib import Path
from PIL import Image
from utils.Utils import *


def test_parse_splits_basic():
  s = "train=0.8,val=0.1,test=0.1"
  res = ParseSplits(s)
  assert isinstance(res, dict)
  assert pytest.approx(res["train"]) == 0.8
  assert pytest.approx(res["val"]) == 0.1
  assert pytest.approx(res["test"]) == 0.1


def test_hash_score_deterministic():
  a = HashScore("path/to/file")
  b = HashScore("path/to/file")
  assert a == b
  assert 0.0 <= a <= 1.0


def test_entropy_from_probs():
  h = EntropyFromProbs([0.5, 0.5])
  assert pytest.approx(h, rel=1e-3) == -((0.5 * math.log(0.5)) + (0.5 * math.log(0.5)))


def test_deterministic_base_acc_range():
  v = Step9DeterministicBaseAcc("some/path")
  assert 0.55 <= v <= 0.85


def test_load_models_list_variants(tmp_path):
  # list of strings
  p1 = tmp_path / "models1.json"
  p1.write_text(json.dumps(["a.pt", "b.pt"]))
  assert LoadModelsList(str(p1)) == ["a.pt", "b.pt"]

  # dict with models key
  p2 = tmp_path / "models2.json"
  p2.write_text(json.dumps({"models": ["c.pt", "d.pt"]}))
  assert LoadModelsList(str(p2)) == ["c.pt", "d.pt"]

  # list of dicts with 'model' key
  p3 = tmp_path / "models3.json"
  p3.write_text(json.dumps([{"model": "e.pt"}, {"name": "f.pt"}]))
  res = LoadModelsList(str(p3))
  # should extract strings from dict entries
  assert "e.pt" in res and "f.pt" in res

  # missing file returns None
  assert LoadModelsList(str(tmp_path / "nope.json")) is None


def test_hash_score_for_path(tmp_path):
  d = tmp_path / "classA"
  d.mkdir()
  files = [d / f"img_{i}.jpg" for i in range(3)]
  for f in files:
    f.write_text("x")
  # The shipped deterministic path score is HashScore: same input, same value, stable [0, 1) range.
  first = HashScore(str(files[1]))
  second = HashScore(str(files[1]))
  assert first == second
  assert 0.0 <= first < 1.0


def test_compute_ece_list_simple():
  probs = [0.9, 0.8]
  labels = [1, 1]
  # as reasoned in analysis: expected ece = 0.15
  ece = ComputeECE(probs, labels, nBins=10)
  assert pytest.approx(ece, rel=1e-6) == 0.15


def test_add_gaussian_noise_changes(tmp_path):
  img = Image.new("RGB", (8, 8), color=(128, 128, 128))
  img2 = AddGaussianNoise(img, sigma=5.0, seed=1234)
  assert isinstance(img2, Image.Image)
  # images should not be identical
  assert list(img.getdata()) != list(img2.getdata())


def test_deterministic_group_metrics_defaults():
  # The guarded contract returns None when no predictions path is supplied.
  rep = Step10DeterministicGroupMetrics(None)
  assert rep is None


def test_parse_splits():
  s = "train=0.8,val=0.1,test=0.1"
  d = ParseSplits(s)
  assert isinstance(d, dict)
  assert pytest.approx(d["train"]) == 0.8
  assert pytest.approx(d["val"]) == 0.1
  assert pytest.approx(d["test"]) == 0.1
  assert ParseSplits("") is None


def test_classification_model_catalog():
  # The registry must cover the four classification-capable generations.
  assert set(YOLO_CLASSIFICATION_MODEL_REGISTRY.keys()) == {"YOLO26", "YOLO11", "YOLO12", "YOLOv8"}
  # YOLO12 ships detection weights only, so its classification column must be scratch-only.
  assert YOLO_CLASSIFICATION_MODEL_REGISTRY["YOLO12"]["PretrainedWeights"] == []
  assert len(YOLO_CLASSIFICATION_MODEL_REGISTRY["YOLO12"]["ScratchYamlOnly"]) == 5


def test_resolve_classification_model():
  # Bare stems resolve onto the -cls.pt naming contract.
  assert ResolveClassificationModel("yolo26n") == "yolo26n-cls.pt"
  assert ResolveClassificationModel("yolov8s") == "yolov8s-cls.pt"
  assert ResolveClassificationModel("yolo11x") == "yolo11x-cls.pt"
  # Identifiers carrying an extension (weights, scratch YAML configs, paths) pass through unchanged.
  assert ResolveClassificationModel("yolo12n-cls.yaml") == "yolo12n-cls.yaml"
  assert ResolveClassificationModel("/models/yolo26s-cls.pt") == "/models/yolo26s-cls.pt"
  # Non-YOLO torchvision backbone names pass through unchanged.
  assert ResolveClassificationModel("resnet18") == "resnet18"
  assert ResolveClassificationModel("mobilenet_v3_small") == "mobilenet_v3_small"


def test_validate_classification_model():
  # Registry-listed pretrained weights and scratch configs are accepted.
  assert ValidateClassificationModel("yolo26n-cls.pt") is True
  assert ValidateClassificationModel("yolo11x-cls.pt") is True
  assert ValidateClassificationModel("yolov8m-cls.pt") is True
  assert ValidateClassificationModel("yolo12n-cls.yaml") is True
  assert ValidateClassificationModel("yolo12n") is True
  # Torchvision backbone names without an extension are accepted.
  assert ValidateClassificationModel("resnet18") is True
  assert ValidateClassificationModel("efficientnet_b0") is True
  # Unknown generations and non-classification task suffixes are rejected.
  assert ValidateClassificationModel("yolo13n-cls.pt") is False
  assert ValidateClassificationModel("yolo27n-cls.yaml") is False
  assert ValidateClassificationModel("yolov5n-cls.pt") is False
  assert ValidateClassificationModel("rtdetr-l.pt") is False
  assert ValidateClassificationModel("yolov8s-seg.pt") is False
  assert ValidateClassificationModel("yolo11n-pose.pt") is False


def test_shipped_models_to_test_catalog():
  # Every shipped ModelsToTest.json entry must pass the catalog validation.
  shipped = json.loads(Path("ModelsToTest.json").read_text())
  assert len(shipped) == 20
  assert all(ValidateClassificationModel(m) for m in shipped)


def test_extract_model_size_and_config_name():
  # The precise scale extractor maps -cls names correctly (the HMB substring scan cannot).
  assert ExtractClassificationScale("yolo26n-cls.pt") == "Nano"
  assert ExtractClassificationScale("yolo11m-cls.pt") == "Medium"
  assert ExtractClassificationScale("yolo11l-cls.pt") == "Large"
  assert ExtractClassificationScale("yolo11x-cls.pt") == "XLarge"
  assert ExtractClassificationScale("yolov8s-cls.pt") == "Small"
  assert ExtractClassificationScale("yolo12n-cls.yaml") == "Nano"
  assert ExtractClassificationScale("resnet18") == "resnet18"
  assert ExtractConfigName("model_config") == "config"
  assert ExtractConfigName("single") == "single"


def test_load_models_list_various_formats(tmp_path):
  # List of strings
  a = tmp_path / "a.json"
  a.write_text(json.dumps(["m1.pt", "m2.pt"]))
  res = LoadModelsList(str(a))
  assert res == ["m1.pt", "m2.pt"]

  # Dict with models key
  b = tmp_path / "b.json"
  b.write_text(json.dumps({"models": ["x1.pt", 123, "x2.pt"]}))
  resb = LoadModelsList(str(b))
  assert resb == ["x1.pt", "x2.pt"]

  # List of dicts
  c = tmp_path / "c.json"
  c.write_text(json.dumps([{"model": "z1.pt"}, {"name": "z2.pt"}, {"path": "z3.pt"}]))
  resc = LoadModelsList(str(c))
  assert "z1.pt" in resc and "z2.pt" in resc and "z3.pt" in resc

  # Dict mapping
  d = tmp_path / "d.json"
  d.write_text(json.dumps({"a": {}, "b": {}}))
  resd = LoadModelsList(str(d))
  assert set(resd) == {"a", "b"}


def test_entropy_and_hash_and_base_acc():
  ent = EntropyFromProbs([0.5, 0.5])
  assert ent > 0
  h = HashScore("some/path")
  assert 0.0 <= h <= 1.0
  base = Step9DeterministicBaseAcc("something")
  assert 0.55 <= base <= 0.85

  gm = Step10DeterministicGroupMetrics(None, groups=["A", "B"])  # small smoke test
  assert gm is None


def test_compute_ece_list_version():
  probs = [0.8, 0.6]
  labels = [0, 1]
  ece = ComputeECE(probs, labels, nBins=2)
  # computed manually: both in same bin -> bin acc=0.5 meanConf=0.7 -> ece=0.2
  assert pytest.approx(ece, rel=1e-6) == 0.2


def test_interpret_prediction_none(tmp_path):
  # create class folder with one image, fallback should predict index 0
  cls = tmp_path / "class0"
  cls.mkdir()
  img = cls / "a.png"
  Image.new("RGB", (4, 4)).save(img)
  idx, conf = InterpretPrediction(None, img, ["c0", "c1", "c2"])
  assert isinstance(idx, int)
  assert 0 <= idx < 3


def test_hmb_evaluate_model_on_perturbations_contract(tmp_path):
  # The pipeline delegates robustness evaluation to the HMB helper; verify the imported contract matches the
  # shipped Step_6 call shape (positional model/run/dataset/storeDir, keyword perturbation knobs).
  import inspect
  from HMB.PyTorchHelper import EvaluateModelOnPerturbations as HmbPerturbEvaluate
  parameters = list(inspect.signature(HmbPerturbEvaluate).parameters)
  assert parameters[:6] == ["model", "run", "datasetDir", "storeDir", "perturbations", "levels"]
  assert "maxSamples" in parameters and "subset" in parameters and "dpi" in parameters and "eps" in parameters


def test_interpret_prediction_with_various_prob_shapes():
  class P1:
    def tolist(self):
      return [0.1, 0.9]

  class Entry1:
    probs = P1()

  idx, conf = InterpretPrediction([Entry1()], Path("/tmp/fake.png"), ["a", "b"])
  assert idx == 1 and abs(conf - 0.9) < 1e-6

  # Test a probs object exposing .data.cpu().numpy().tolist()
  class DataWrapper:
    def __init__(self, arr):
      self._arr = arr

    def cpu(self):
      return self

    def numpy(self):
      # Return self so subsequent .tolist() call is available (mimic tensor-like object)
      return self

    def tolist(self):
      return list(self._arr)

  class P2:
    @property
    def data(self):
      return DataWrapper([0.7, 0.3])

  class Entry2:
    probs = P2()

  idx2, conf2 = InterpretPrediction([Entry2()], Path("/tmp/fake2.png"), ["a", "b"])
  assert idx2 == 0 and abs(conf2 - 0.7) < 1e-6


def test_batch_predict_and_fallback(monkeypatch, tmp_path):
  # Create two small images
  img1 = Image.new("RGB", (4, 4), color=(10, 10, 10))
  img2 = Image.new("RGB", (4, 4), color=(20, 20, 20))
  images = [img1, img2]

  class FakeModel:
    def predict(self, inputs, verbose=False):
      # assume inputs is a list of arrays when called from BatchPredict happy path
      return ["ok"] * len(inputs)

  fm = FakeModel()
  out = BatchPredict(fm, images, batchSize=2)
  assert isinstance(out, list)
  assert out == ["ok", "ok"]

  # Force exception to exercise fallback path
  class BadModel:
    def predict(self, x, verbose=False):
      raise RuntimeError("broken")

  bm = BadModel()
  out2 = BatchPredict(bm, images, batchSize=2)
  assert isinstance(out2, list)


def test_select_uncertain_samples_fallback_and_model(monkeypatch, tmp_path):
  pool = ["/a/one.jpg", "/b/two.jpg", "/c/three.jpg"]
  # Fallback path (no ultralytics) should return deterministic top-k via HashScore
  sel1 = Step8SelectUncertainSamples(None, pool, k=2, batchSize=2)
  sel2 = Step8SelectUncertainSamples(None, pool, k=2, batchSize=2)
  assert sel1 == sel2
  assert len(sel1) == 2

  # Now mock ultralytics YOLO path returning different probs per sample to prefer highest entropy
  class FakeProbs:
    def __init__(self, arr):
      self._arr = arr

    def tolist(self):
      return list(self._arr)

  class FakeRes:
    def __init__(self, probs):
      self.probs = probs

  class FakeYOLOModel:
    def __init__(self, path, task=None, verbose=False):
      pass

    def predict(self, batch, verbose=False):
      # map paths to different probability vectors
      out = []
      for p in batch:
        if "one" in p:
          out.append(FakeRes(FakeProbs([0.5, 0.5])))
        else:
          out.append(FakeRes(FakeProbs([0.9, 0.1])))
      return out

  class FakeUltralytics:
    YOLO = FakeYOLOModel

  import importlib
  monkeypatch.setattr(importlib, "import_module", lambda name: FakeUltralytics())
  sel_model = Step8SelectUncertainSamples("m.pt", pool, k=1, batchSize=2)
  # highest entropy sample should be '/a/one.jpg'
  assert sel_model[0].endswith("one.jpg")


def test_load_models_list_yaml(tmp_path):
  y = tmp_path / "models.yaml"
  y.write_text("models:\n  - a.pt\n  - b.pt\n")
  res = LoadModelsList(str(y))
  assert res == ["a.pt", "b.pt"]


def test_discover_run_dirs_and_select_weights(tmp_path):
  # create various run structures
  proj = tmp_path / "Proj"
  proj.mkdir()
  # run at root with weights
  run1 = proj / "RunRoot"
  (run1 / "weights").mkdir(parents=True)
  (run1 / "weights" / "best.pt").write_text("x")
  # run under Step1
  step = proj / "Step1"
  (step / "RunStep").mkdir(parents=True)
  (step / "RunStep" / "weights").mkdir(parents=True)
  (step / "RunStep" / "weights" / "last.pt").write_text("y")
  # Tuning folder
  tuning = proj / "Tuning" / "TuneRun"
  (tuning / "weights").mkdir(parents=True)
  (tuning / "weights" / "other.pt").write_text("z")

  discovered = DiscoverRunDirs(proj, subset="all")
  names = [p.name for p in discovered]
  assert "RunRoot" in names and "RunStep" in names and "TuneRun" in names

  # test SelectWeights priorities
  sel1 = SelectWeights(run1)
  assert sel1.name == "best.pt"
  sel2 = SelectWeights(step / "RunStep")
  assert sel2.name == "last.pt"


def test_evaluate_run_monkeypatched(tmp_path, monkeypatch):
  # Create run dir and dataset with test images
  run = tmp_path / "RunEval"
  w = run / "weights"
  w.mkdir(parents=True)
  (w / "best.pt").write_text("x")
  # dataset
  ds = tmp_path / "dataset"
  for c in ("class0", "class1"):
    d = ds / "test" / c
    d.mkdir(parents=True, exist_ok=True)
    for i in range(2):
      p = d / f"img_{i}.png"
      Image.new("RGB", (6, 6), color=(i * 30, 0, 0)).save(p)

  # monkeypatch LoadArgsYaml to return data path
  monkeypatch.setattr('utils.Utils.LoadArgsYaml', lambda rd: {"data": str(ds)})

  # monkeypatch YOLO to fake model with val and predict
  import importlib
  mod = importlib.import_module('utils.Utils')

  class FakeRes:
    def __init__(self, top1):
      class P:
        top1 = top1

      self.probs = P()

  class FakeModel:
    def __init__(self, path, task=None, verbose=False):
      pass

    def val(self, data=None, split=None, verbose=False, save=False, save_txt=False, save_conf=False):
      class M:
        top1 = 0.5
        top5 = 0.9

      return M()

    def predict(self, path, verbose=False):
      # return a list-like with an object having probs.top1
      return [FakeRes(0)]

  monkeypatch.setattr(mod, 'YOLO', FakeModel)

  res, err = Step2EvaluateRun(run, split='test', figuresDir=None, heavy=False, exportFailures=True, computeEce=False)
  assert res["status"].startswith("success")
  # failure cases CSV should exist when exportFailures True
  if "failure_cases_csv" in res:
    assert Path(res["failure_cases_csv"]).exists()
