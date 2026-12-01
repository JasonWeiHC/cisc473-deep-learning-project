"""Download a LABELLED subset of BDD100K from the Hugging Face mirror dgural/bdd100k.

    python download_bdd100k.py                      # 100 night images + 100 for the classifier
    python download_bdd100k.py --num_images 1000    # a bigger subset

Only the chosen images are downloaded, plus the mirror's label file (samples.json,
about 71 MB, which describes all of its images). Asking for more images than exist
gives you all of them.

Writes into data/bdd100k_subset/:
    *.jpg        night images with a red/yellow/green light, plus non-night ones
                 used only to train the state classifier
    labels.json  their labels in the BDD100K JSON format, read by prepare_bdd.py

If the mirror's labels turn out to have no traffic-light colours, pass the official
BDD100K validation label file with --labels (only that file, not the full dataset).
"""
import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

from prepare_bdd import COLOURS

REPO_ID = "dgural/bdd100k"
OUTPUT_DIR = Path("data/bdd100k_subset")
NUM_IMAGES = 100       # night images with a coloured signal (train/val/test)
NUM_CLASSIFIER = 100   # non-night images with a coloured signal (classifier training)
MIN_SIDE = 4           # pixels; same as the prepare_bdd.py default
BDD_SIZE = (1280, 720)
LIGHT = ("traffic light", "traffic_light")


def attribute(detection, name):
    """FiftyOne keeps extra attributes on the box itself or, in older exports, under 'attributes'."""
    value = detection.get(name)
    if value is None:
        value = (detection.get("attributes") or {}).get(name)
    if isinstance(value, dict):
        value = value.get("value", value.get("label"))
    return value


def from_fiftyone(document):
    """samples.json -> {image name: {size, attributes, labels}} with pixel boxes."""
    samples = document["samples"] if isinstance(document, dict) else document
    frames = {}
    for sample in samples:
        meta = sample.get("metadata") or {}
        width = meta.get("width") or BDD_SIZE[0]
        height = meta.get("height") or BDD_SIZE[1]
        labels = []
        for detection in (sample.get("detections") or {}).get("detections") or []:
            x, y, w, h = detection["bounding_box"]  # fractions of the image size
            names = ("occluded", "truncated", "trafficLightColor")
            labels.append({
                "category": detection.get("label"),
                "attributes": {n: attribute(detection, n) for n in names
                               if attribute(detection, n) is not None},
                "box2d": {"x1": x * width, "y1": y * height,
                          "x2": (x + w) * width, "y2": (y + h) * height},
            })
        tags = {}
        for key in ("timeofday", "weather", "scene"):
            value = sample.get(key)
            tags[key] = value.get("label") if isinstance(value, dict) else value
        frames[Path(sample["filepath"]).name] = {
            "size": (width, height), "attributes": tags, "labels": labels}
    return frames


def from_official(label_file):
    """Official BDD100K label JSON -> the same structure."""
    return {Path(f["name"]).name: {
        "size": BDD_SIZE,
        "attributes": f.get("attributes") or {},
        "labels": [lab for lab in f.get("labels") or [] if lab.get("box2d")],
    } for f in json.loads(Path(label_file).read_text(encoding="utf-8"))}


def light_colour(label):
    """'red' / 'yellow' / 'green' for a usable traffic light, else None."""
    if label.get("category") not in LIGHT:
        return None
    box = label["box2d"]
    if min(box["x2"] - box["x1"], box["y2"] - box["y1"]) < MIN_SIDE:
        return None
    return COLOURS.get(str((label.get("attributes") or {}).get("trafficLightColor")).lower())


def select(frames, available, num_images, num_classifier, seed):
    """Seeded random choice. A larger request with the same seed contains the smaller one."""
    names = sorted(n for n in frames
                   if n in available and any(light_colour(lab) for lab in frames[n]["labels"]))
    random.Random(seed).shuffle(names)
    night = [n for n in names if frames[n]["attributes"].get("timeofday") == "night"]
    other = [n for n in names if frames[n]["attributes"].get("timeofday") != "night"]
    print(f"Images with a coloured signal in the mirror: night={len(night)}, other={len(other)}")
    return night[:num_images], other[:num_classifier]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num_images", type=int, default=NUM_IMAGES)
    ap.add_argument("--num_classifier", type=int, default=NUM_CLASSIFIER)
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", help="official BDD100K label JSON, instead of the mirror's labels")
    args = ap.parse_args(argv)

    from huggingface_hub import HfApi, hf_hub_download  # here, so tests need no package

    def fetch(filename):
        return hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=filename)

    files = HfApi().list_repo_files(repo_id=REPO_ID, repo_type="dataset")
    in_repo = {Path(f).name: f for f in files
               if f.startswith("data/") and f.lower().endswith((".jpg", ".jpeg"))}

    if args.labels:
        frames = from_official(args.labels)
    else:
        print("Downloading labels (samples.json)...")
        frames = from_fiftyone(json.loads(Path(fetch("samples.json")).read_text(encoding="utf-8")))

    lights = [lab for f in frames.values() for lab in f["labels"] if lab.get("category") in LIGHT]
    if not any(light_colour(lab) for lab in lights):
        seen = sorted({k for lab in lights for k in (lab.get("attributes") or {})})
        raise SystemExit(
            f"No red/yellow/green values found on {len(lights)} traffic-light boxes "
            f"(attributes present: {seen or 'none'}).\n"
            "Download the official BDD100K validation label file and rerun with\n"
            "  --labels path/to/bdd100k_labels_images_val.json")

    night, other = select(frames, in_repo, args.num_images, args.num_classifier, args.seed)
    if not night:
        raise SystemExit("No night images with a coloured signal match the mirror's file names.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = night + other
    records, counts = [], Counter()
    print(f"Downloading {len(night)} night and {len(other)} other images...")
    for i, name in enumerate(chosen, start=1):
        destination = out / name
        if not destination.is_file():
            shutil.copy2(fetch(in_repo[name]), destination)
        frame = frames[name]
        with Image.open(destination) as image:
            sx = image.width / frame["size"][0]
            sy = image.height / frame["size"][1]
        labels = []
        for lab in frame["labels"]:
            box = lab["box2d"]
            labels.append({**lab, "box2d": {"x1": box["x1"] * sx, "y1": box["y1"] * sy,
                                            "x2": box["x2"] * sx, "y2": box["y2"] * sy}})
        records.append({"name": name, "attributes": frame["attributes"], "labels": labels})
        if i <= len(night):
            counts.update(c for c in (light_colour(lab) for lab in labels) if c)
        if i % 25 == 0 or i == len(chosen):
            print(f"[{i}/{len(chosen)}]")

    (out / "labels.json").write_text(json.dumps(records), encoding="utf-8")
    print(f"Saved images and labels.json to {out.resolve()}")
    print("Night signal boxes: " + ", ".join(f"{c}={counts[c]}" for c in ("red", "yellow", "green")))
    print(f"Next: python prepare_bdd.py --labels {out.as_posix()}/labels.json "
          f"--images {out.as_posix()} --out data/bdd_signal")


if __name__ == "__main__":
    main()
