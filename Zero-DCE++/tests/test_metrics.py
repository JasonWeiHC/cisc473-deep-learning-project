"""NumPy-only tests: metrics and BDD preparation. Run with: python -m pytest tests"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from skimage.color import hsv2rgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics as m  # noqa: E402
import prepare_bdd  # noqa: E402


def lamp(hue_deg, sat=0.9, val=0.7, size=12):
    """Dark box with a bright 4x4 lamp of the given colour."""
    crop = np.full((size, size, 3), 0.03)
    crop[4:8, 4:8] = hsv2rgb(np.array([[[hue_deg / 360, sat, val]]]))[0, 0]
    return crop


def test_lamp_mask_selects_the_bright_pixels():
    mask = m.lamp_mask(lamp(0))
    assert mask[4:8, 4:8].all() and mask.sum() == 16


def test_pure_brightening_is_not_penalised():
    raw = lamp(5, val=0.5)
    s = m.signal_metrics(raw, raw * 1.6)
    assert s["chroma_shift"] < 1e-4
    assert s["hue_shift"] == pytest.approx(0, abs=1e-6)
    assert s["washed_out"] == 0


def test_hue_difference_wraps_around():
    assert m.signal_metrics(lamp(359), lamp(1))["hue_shift"] == pytest.approx(2, abs=0.01)


def test_greyed_lamp_counts_as_washed_out():
    s = m.signal_metrics(lamp(0), lamp(0, sat=0.0, val=0.99))
    assert s["washed_out"] == 1 and s["clipped"] == 1 and np.isnan(s["hue_shift"])
    assert s["chroma_shift"] > 0.5


@pytest.mark.parametrize("hue,expected", [(2, 0), (355, 0), (45, 1), (130, 2), (175, 2)])
def test_hsv_classifier(hue, expected):
    assert m.hsv_classify(lamp(hue)) == expected


def test_hsv_classifier_unknown_on_grey():
    assert m.hsv_classify(lamp(0, sat=0.0)) == -1


def test_scores_match_sklearn():
    skm = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    true, pred = rng.integers(0, 3, 200), rng.integers(-1, 3, 200)
    matrix = m.confusion_matrix(true, pred)
    assert matrix.sum() == 200
    assert m.accuracy(matrix) == pytest.approx(skm.accuracy_score(true, pred))
    assert m.macro_f1(matrix) == pytest.approx(
        skm.f1_score(true, pred, labels=[0, 1, 2], average="macro"))


def test_scale_box():
    assert m.scale_box([100, 50, 110, 80], 0.4, 512 / 720, 512, 512) == [40, 35, 44, 57]
    assert m.scale_box([10, 10, 10.5, 30], 1, 1, 512, 512, min_side=2) is None
    assert m.scale_box([-5, -5, 20, 20], 1, 1, 16, 16) == [0, 0, 16, 16]


def test_prepare_bdd_end_to_end(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    frames = []
    for k in range(9):
        name = f"img{k}.jpg"
        Image.new("RGB", (1280, 720), (5, 5, 5)).save(images / name)
        colour = ["red", "G", "yellow"][k % 3]
        frames.append({"name": name, "attributes": {"timeofday": "night" if k < 7 else "daytime"},
                       "labels": [
                           {"category": "traffic light", "attributes": {"trafficLightColor": colour},
                            "box2d": {"x1": 600, "y1": 100, "x2": 620, "y2": 150}},
                           {"category": "traffic light", "attributes": {"trafficLightColor": "none"},
                            "box2d": {"x1": 1, "y1": 1, "x2": 30, "y2": 30}},
                           {"category": "car", "box2d": {"x1": 0, "y1": 0, "x2": 50, "y2": 50}}]})
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps(frames))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["prepare_bdd.py", "--labels", str(labels),
                                      "--images", str(images), "--out", str(out),
                                      "--n_train", "3", "--n_val", "2", "--n_test", "2"])
    prepare_bdd.main()

    splits = {s: json.loads((out / f"{s}.json").read_text()) for s in ("train", "val", "test")}
    stems = [Path(e["file"]).stem for entries in splits.values() for e in entries]
    assert len(stems) == len(set(stems)) == 7          # disjoint, night only
    assert all(len(e["boxes"]) == 1 for s in splits.values() for e in s)
    assert splits["train"][0]["boxes"][0][:4] == [240, 71, 248, 107]   # rescaled to 512
    assert splits["val"][0]["boxes"][0][:4] == [600, 100, 620, 150]    # native
    with Image.open(out / splits["train"][0]["file"]) as image:
        assert image.size == (512, 512)
    rest = json.loads((out / "classifier_train.json").read_text())
    assert {Path(e["file"]).stem for e in rest} == {"img7", "img8"}
    assert {b[4] for e in rest for b in e["boxes"]} <= set(m.CLASSES)
