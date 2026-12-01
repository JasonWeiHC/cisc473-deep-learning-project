"""download_bdd100k.py -> prepare_bdd.py, with a fake Hugging Face hub (no network)."""
import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import download_bdd100k as dl  # noqa: E402
import prepare_bdd  # noqa: E402


def sample(name, timeofday, colour, box=(0.5, 0.2, 0.02, 0.1), nested=False):
    detection = {"label": "traffic light", "bounding_box": list(box), "attributes": {}}
    if colour and nested:  # older FiftyOne layout
        detection["attributes"] = {"trafficLightColor": {"value": colour}}
    elif colour:
        detection["trafficLightColor"] = colour
    return {"filepath": f"data/{name}", "metadata": {"width": 1280, "height": 720},
            "timeofday": {"label": timeofday}, "detections": {"detections": [detection]}}


def fake_hub(monkeypatch, tmp_path, samples):
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    for s in samples:
        Image.new("RGB", (1280, 720)).save(repo / s["filepath"])
    (repo / "samples.json").write_text(json.dumps({"samples": samples}))
    fetched = []

    class Api:
        def list_repo_files(self, **kwargs):
            return [s["filepath"] for s in samples] + ["samples.json"]

    def download(repo_id, repo_type, filename):
        fetched.append(filename)
        return str(repo / filename)

    module = types.SimpleNamespace(HfApi=Api, hf_hub_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return fetched


SAMPLES = (
    [sample(f"n{k:02d}.jpg", "night", ["red", "yellow", "green"][k % 3], nested=k % 2 == 0)
     for k in range(20)]
    + [sample(f"d{k}.jpg", "daytime", "red") for k in range(5)]
    + [sample("off.jpg", "night", "none"),
       sample("tiny.jpg", "night", "red", box=(0.5, 0.5, 0.001, 0.003)),
       sample("nocolour.jpg", "night", None)]
)


def test_downloads_only_a_labelled_subset_that_prepare_bdd_accepts(monkeypatch, tmp_path):
    fetched = fake_hub(monkeypatch, tmp_path, SAMPLES)
    out = tmp_path / "subset"
    dl.main(["--num_images", "12", "--num_classifier", "3", "--out", str(out)])

    images = {p.name for p in out.glob("*.jpg")}
    assert len(images) == 15 and len([f for f in fetched if f.endswith(".jpg")]) == 15
    assert not images & {"off.jpg", "tiny.jpg", "nocolour.jpg"}
    records = json.loads((out / "labels.json").read_text())
    assert {r["name"] for r in records} == images
    box = records[0]["labels"][0]["box2d"]
    assert (box["x1"], box["y1"], box["x2"], box["y2"]) == pytest.approx((640, 144, 665.6, 216))

    prepared = tmp_path / "prepared"
    monkeypatch.setattr(sys, "argv", ["prepare_bdd.py", "--labels", str(out / "labels.json"),
                                      "--images", str(out), "--out", str(prepared)])
    prepare_bdd.main()  # no sizes given: all 12 night images, 4:1:1
    sizes = [len(json.loads((prepared / f"{s}.json").read_text())) for s in ("train", "val", "test")]
    assert sizes == [8, 2, 2]
    rest = json.loads((prepared / "classifier_train.json").read_text())
    assert len(rest) == 3 and all(Path(e["file"]).name.startswith("d") for e in rest)


def test_bigger_request_contains_smaller_and_is_capped():
    frames = dl.from_fiftyone({"samples": SAMPLES})
    names = {s["filepath"][5:] for s in SAMPLES}
    small, _ = dl.select(frames, names, 5, 0, seed=0)
    big, other = dl.select(frames, names, 999, 999, seed=0)
    assert big[:5] == small and len(big) == 20 and len(other) == 5


def test_clear_message_without_colours_then_official_labels_work(monkeypatch, tmp_path):
    bare = [sample(f"n{k}.jpg", "night", None) for k in range(3)]
    fake_hub(monkeypatch, tmp_path, bare)
    out = tmp_path / "subset"
    with pytest.raises(SystemExit, match="--labels"):
        dl.main(["--out", str(out)])

    official = tmp_path / "val.json"
    official.write_text(json.dumps([
        {"name": s["filepath"][5:], "attributes": {"timeofday": "night"},
         "labels": [{"category": "traffic light", "attributes": {"trafficLightColor": "G"},
                     "box2d": {"x1": 10, "y1": 10, "x2": 30, "y2": 60}}]} for s in bare]))
    dl.main(["--out", str(out), "--labels", str(official)])
    assert len(json.loads((out / "labels.json").read_text())) == 3


def test_default_sizes():
    assert prepare_bdd.default_sizes(5000) == (2000, 500, 500)
    assert prepare_bdd.default_sizes(100) == (68, 16, 16)
    with pytest.raises(SystemExit):
        prepare_bdd.default_sizes(5)
