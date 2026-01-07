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


def test_simulate_labeling_from_parent(tmp_path):
  # create directory structure with class_1 parent
  parent = tmp_path / "class_1"
  parent.mkdir()
  f = parent / "img.jpg"
  f.write_text("dummy")
  labels = SimulateLabeling([str(f)], numClasses=3)
  assert str(f) in labels
  assert labels[str(f)] == 1


def test_simulate_labeling_hashing(tmp_path):
  f = tmp_path / "somefile.jpg"
  f.write_text("x")
  labels = SimulateLabeling([str(f)], numClasses=4)
  assert str(f) in labels
  v = labels[str(f)]
  assert 0 <= v < 4


def test_hash_score_deterministic():
  a = HashScore("path/to/file")
  b = HashScore("path/to/file")
  assert a == b
  assert 0.0 <= a <= 1.0


def test_entropy_from_probs():
  h = EntropyFromProbs([0.5, 0.5])
  assert pytest.approx(h, rel=1e-3) == -((0.5 * math.log(0.5)) + (0.5 * math.log(0.5)))


def test_deterministic_base_acc_range():
  v = DeterministicBaseAcc("some/path")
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

def test_deterministic_score_for_path(tmp_path):
  d = tmp_path / "classA"
  d.mkdir()
  files = [d / f"img_{i}.jpg" for i in range(3)]
  for f in files:
    f.write_text("x")
  # ensure sorted order
  files_sorted = sorted(files)
  score = DeterministicScoreForPath(files_sorted[1])
  assert pytest.approx(score) == 1.0 / 3.0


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
  rep = DeterministicGroupMetrics(None)
  assert "groups" in rep
  assert "disparity" in rep
  assert isinstance(rep["groups"], dict)
  assert rep["disparity"] >= 0


def test_parse_splits():
  s = "train=0.8,val=0.1,test=0.1"
  d = ParseSplits(s)
  assert isinstance(d, dict)
  assert pytest.approx(d["train"]) == 0.8
  assert pytest.approx(d["val"]) == 0.1
  assert pytest.approx(d["test"]) == 0.1
  assert ParseSplits("") is None




def test_extract_model_size_and_config_name():
  assert ExtractModelSize("yolo11n-cls.pt") == "Nano"
  assert ExtractModelSize("YOLO11X") == "XLarge"
  assert ExtractModelSize("custom-model") == "custom-model"
  assert ExtractConfigName("model_config") == "config"
  assert ExtractConfigName("single") == "single"


def test_ensure_dir_and_copy_or_link(tmp_path):
  src = tmp_path / "srcdir"
  src.mkdir()
  f = src / "file.txt"
  f.write_text("hello", encoding="utf-8")
  dstdir = tmp_path / "out"
  EnsureDir(dstdir)
  assert dstdir.exists()
  dst = dstdir / "file.txt"
  CopyOrLinkFile(f, dst)
  assert dst.exists()
  assert dst.read_text(encoding="utf-8") == "hello"


def test_create_balanced_copy_flat(tmp_path):
  # create source with two classes, class0 has 1 image, class1 has 3 images
  src = tmp_path / "src"
  for c, count in [("class0", 1), ("class1", 3)]:
    d = src / c
    d.mkdir(parents=True)
    for i in range(count):
      p = d / f"img_{i}.jpg"
      Image.new("RGB", (8, 8), color=(i * 10, 0, 0)).save(p)
  dest = tmp_path / "dest"
  out = CreateBalancedCopy(src, dest, seed=123)
  assert out.exists()
  # after balancing both classes should have equal number = max=3
  c0 = list((out / "class0").iterdir())
  c1 = list((out / "class1").iterdir())
  assert len(c0) == len(c1) == 3


def test_create_balanced_copy_with_splits(tmp_path):
  # create src with train/val/test structure and uneven classes in train
  src = tmp_path / "src_splits"
  for split in ("train", "val", "test"):
    for cls, count in (("class0", 1), ("class1", 3)):
      d = src / split / cls
      d.mkdir(parents=True, exist_ok=True)
      # create count images only for train; val/test both get one each
      c = count if split == "train" else 1
      for i in range(c):
        p = d / f"img_{i}.jpg"
        Image.new("RGB", (6, 6), color=(i * 10, 0, 0)).save(p)
  dest = tmp_path / "dest_splits"
  out = CreateBalancedCopy(src, dest, seed=7)
  # train should be balanced to max=3
  train_c0 = list((out / "train" / "class0").iterdir())
  train_c1 = list((out / "train" / "class1").iterdir())
  assert len(train_c0) == len(train_c1) == 3
  # val/test should preserve their counts (1 each)
  assert len(list((out / "val" / "class0").iterdir())) == 1
  assert len(list((out / "test" / "class1").iterdir())) == 1


def test_prepare_balanced_dataset_for_training(tmp_path):
  src = tmp_path / "dataset"
  (src / "class0").mkdir(parents=True)
  (src / "class1").mkdir(parents=True)
  # non-balance returns original Path
  res = PrepareBalancedDatasetForTraining(src, tmp_path, balance=False)
  assert Path(res) == src
  # balance True creates Balanced folder
  res2 = PrepareBalancedDatasetForTraining(src, tmp_path, balance=True)
  assert (tmp_path / "Balanced").exists()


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
  base = DeterministicBaseAcc("something")
  assert 0.55 <= base <= 0.85


def test_simulate_labeling_and_deterministic_group_metrics(tmp_path):
  # parent named class_1 should yield label 1
  p = tmp_path / "class_1"
  p.mkdir()
  f = p / "img.png"
  f.write_text("x")
  labs = SimulateLabeling([str(f)], numClasses=4)
  assert labs[str(f)] == 1

  # other paths deterministic
  x = tmp_path / "other"
  x.mkdir()
  f2 = x / "file.jpg"
  f2.write_text("y")
  labs2 = SimulateLabeling([str(f2)], numClasses=3)
  assert 0 <= labs2[str(f2)] < 3

  gm = DeterministicGroupMetrics(None, groups=["A", "B"])  # small smoke test
  assert "groups" in gm and "disparity" in gm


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


def test_load_test_images_and_evaluate_on_perturbations(tmp_path, monkeypatch):
  # create dataset structure with two classes and tiny images
  dataset = tmp_path / "dataset"
  for c in ("class0", "class1"):
    d = dataset / "test" / c
    d.mkdir(parents=True)
    for i in range(2):
      p = d / f"img_{i}.png"
      Image.new("RGB", (8, 8), color=(i * 20, 10, 5)).save(p)
  # force ultralytics import to fail so code uses model=None
  import importlib
  monkeypatch.setattr(importlib, "import_module", lambda name: (_ for _ in ()).throw(ImportError()))

  out = EvaluateOnPerturbations(
    dataset, modelPath="", projectDir=tmp_path,
    perturbations=["gaussian", "brightness", "jpeg"], levels=[1.0, 1.2, 50], batchSize=1,
    maxSamples=4
  )
  assert out.exists()
  data = json.loads(out.read_text(encoding="utf-8"))
  assert "perturbations" in data


def test_simulate_compression_report(tmp_path):
  fake_model = tmp_path / "m.pt"
  fake_model.write_text("abcdef")
  out = SimulateCompressionReport(str(fake_model), "gzip", 0.3, tmp_path)
  assert out.exists()
  txt = json.loads(out.read_text(encoding="utf-8"))
  assert txt["method"] == "gzip"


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
  sel1 = SelectUncertainSamples(None, pool, k=2, batchSize=2)
  sel2 = SelectUncertainSamples(None, pool, k=2, batchSize=2)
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
  sel_model = SelectUncertainSamples("m.pt", pool, k=1, batchSize=2)
  # highest entropy sample should be '/a/one.jpg'
  assert sel_model[0].endswith("one.jpg")


def test_generate_weighted_metrics_csv_and_export_failures(tmp_path):
  results = [
    {"Weighted Precision"  : 0.8, "Weighted Recall": 0.7, "Weighted F1": 0.75, "Weighted Accuracy": 0.78,
     "Weighted Specificity": 0.8, "Weighted Average": 0.76},
    {"Weighted Precision"  : 0.6, "Weighted Recall": 0.5, "Weighted F1": 0.55, "Weighted Accuracy": 0.58,
     "Weighted Specificity": 0.6, "Weighted Average": 0.56},
  ]
  out = GenerateWeightedMetricsCSV(results, tmp_path)
  assert out.exists()
  txt = out.read_text(encoding="utf-8")
  assert "Precision" in txt

  # ExportFailureCases
  runDir = tmp_path / "run"
  runDir.mkdir()
  failures = [(tmp_path / "img1.png", 0, 1), (tmp_path / "img2.png", 1, 0)]
  classNames = ["c0", "c1"]
  csvp = ExportFailureCases(runDir, "test", failures, classNames)
  assert csvp.exists()
  data = csvp.read_text(encoding="utf-8")
  assert "img1.png" in data and "c0" in data and "c1" in data


def test_deterministic_score_edge_and_add_noise_none_seed(tmp_path):
  d = tmp_path / "single"
  d.mkdir()
  f = d / "only.txt"
  f.write_text("x")
  score = DeterministicScoreForPath(f)
  assert score == 0.0

  img = Image.new("RGB", (4, 4), color=(10, 10, 10))
  img2 = AddGaussianNoise(img, sigma=2.0, seed=None)
  # seed None returns original image per implementation
  assert list(img.getdata()) == list(img2.getdata())


def test_export_failure_cases_empty_returns_none():
  runDir = Path(".")
  assert ExportFailureCases(runDir, "test", [], ["a"]) is None


def test_copy_or_link_file_same_path_no_error(tmp_path):
  d = tmp_path / "d"
  d.mkdir()
  f = d / "f.txt"
  f.write_text("hello")
  # Call CopyOrLinkFile with same src and dst
  CopyOrLinkFile(f, f)
  assert f.exists() and f.read_text() == "hello"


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

  res, err = EvaluateRun(run, split='test', figuresDir=None, heavy=False, exportFailures=True, computeEce=False)
  assert res["status"].startswith("success")
  # failure cases CSV should exist when exportFailures True
  if "failure_cases_csv" in res:
    assert Path(res["failure_cases_csv"]).exists()
