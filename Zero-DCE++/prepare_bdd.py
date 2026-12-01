"""Build the night-time traffic-light splits from BDD100K-format labels.

    python prepare_bdd.py --labels data/bdd100k_subset/labels.json \
        --images data/bdd100k_subset --out data/bdd_signal

The labels come from download_bdd100k.py, or are the official BDD100K label files.
Without --n_train/--n_val/--n_test the split is 2000/500/500 when there are at
least 3000 usable night images, otherwise all of them in the same 4:1:1 ratio.

Writes train.json (images resized to 512x512, boxes rescaled), val.json and
test.json (native resolution), and classifier_train.json (crops source for the
state classifier; never overlaps the three splits).

To reuse an existing selection, pass --splits_from DIR containing train.txt,
val.txt and test.txt with one image file name per line.
"""
import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

from metrics import CLASSES, scale_box

COLOURS = {"red": "red", "r": "red", "yellow": "yellow", "y": "yellow",
           "green": "green", "g": "green"}


def parse_labels(label_files, min_side):
    """Return {image name: {"night": bool, "boxes": [[x1,y1,x2,y2,colour]]}}."""
    frames = {}
    for label_file in label_files:
        for frame in json.loads(Path(label_file).read_text()):
            boxes = []
            for label in frame.get("labels") or []:
                if label.get("category") not in ("traffic light", "traffic_light"):
                    continue
                raw = (label.get("attributes") or {}).get("trafficLightColor")
                colour = COLOURS.get(str(raw).lower())  # "none"/"NA" are skipped
                b = label.get("box2d")
                if not colour or not b:
                    continue
                if min(b["x2"] - b["x1"], b["y2"] - b["y1"]) < min_side:
                    continue
                boxes.append([b["x1"], b["y1"], b["x2"], b["y2"], colour])
            if boxes:
                night = (frame.get("attributes") or {}).get("timeofday") == "night"
                name = Path(frame["name"]).name
                frames[name] = {"night": night, "boxes": boxes}
    return frames


def index_images(folder):
    return {p.name: p.resolve() for p in Path(folder).rglob("*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")}


def default_sizes(available):
    """The report's 2000/500/500, or the same 4:1:1 ratio on a smaller subset."""
    if available >= 3000:
        return 2000, 500, 500
    part = available // 6
    if part == 0:
        raise SystemExit(f"Only {available} night images with labelled signals; need at least 6.")
    return available - 2 * part, part, part


def choose_splits(frames, paths, sizes, seed, splits_from=None):
    night = sorted(n for n, f in frames.items() if f["night"] and n in paths)
    if splits_from:
        splits, available = {}, set(night)
        for split in sizes:
            names = Path(splits_from, f"{split}.txt").read_text().split()
            missing = [n for n in names if n not in available]
            if missing:
                raise SystemExit(f"{split}.txt: {len(missing)} names are not night images with "
                                 f"labelled signals, e.g. {missing[:3]}")
            splits[split] = names
        every = [n for names in splits.values() for n in names]
        if len(every) != len(set(every)):
            raise SystemExit("The supplied splits overlap or contain duplicates.")
        return splits
    need = sum(sizes.values())
    if len(night) < need:
        raise SystemExit(f"Need {need} night images with labelled signals, found {len(night)}.")
    random.Random(seed).shuffle(night)
    splits, start = {}, 0
    for split, size in sizes.items():
        splits[split] = night[start:start + size]
        start += size
    return splits


def write_split(split, names, frames, paths, out, size):
    folder = out / split
    folder.mkdir(parents=True, exist_ok=True)
    entries, counts = [], Counter()
    for name in names:
        boxes = frames[name]["boxes"]
        if split == "train":
            with Image.open(paths[name]) as image:
                image = image.convert("RGB")
                width, height = image.size
                image = image.resize((size, size), Image.Resampling.LANCZOS)
            target = folder / (Path(name).stem + ".png")
            image.save(target)
            scaled = []
            for *box, colour in boxes:
                s = scale_box(box, size / width, size / height, size, size)
                if s:
                    scaled.append(s + [colour])
        else:
            target = folder / name
            shutil.copy2(paths[name], target)
            with Image.open(target) as image:
                width, height = image.size
            scaled = []
            for *box, colour in boxes:
                s = scale_box(box, 1, 1, width, height)
                if s:
                    scaled.append(s + [colour])
        counts.update(b[4] for b in scaled)
        entries.append({"file": f"{split}/{target.name}", "boxes": scaled})
    (out / f"{split}.json").write_text(json.dumps(entries))
    print(f"{split:>5}: {len(entries)} images, " +
          ", ".join(f"{c}={counts[c]}" for c in CLASSES))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="data/bdd_signal")
    ap.add_argument("--n_train", type=int)
    ap.add_argument("--n_val", type=int)
    ap.add_argument("--n_test", type=int)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--splits_from")
    ap.add_argument("--min_side", type=float, default=4, help="native pixels")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--max_classifier_images", type=int, default=15000)
    args = ap.parse_args()
    given = (args.n_train, args.n_val, args.n_test)
    if any(n is None for n in given) and any(n is not None for n in given):
        ap.error("give all of --n_train, --n_val and --n_test, or none of them")

    frames = parse_labels(args.labels, args.min_side)
    if not frames:
        raise SystemExit(
            "No traffic lights with a red/yellow/green 'trafficLightColor' attribute found.\n"
            "Use labels.json from download_bdd100k.py or an official BDD100K label file.")
    paths = index_images(args.images)
    if args.n_train is None:
        given = default_sizes(sum(f["night"] and n in paths for n, f in frames.items()))
    sizes = dict(zip(("train", "val", "test"), given))
    splits = choose_splits(frames, paths, sizes, args.split_seed, args.splits_from)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, names in splits.items():
        write_split(split, names, frames, paths, out, args.size)

    used = {n for names in splits.values() for n in names}
    rest = sorted(n for n in frames if n in paths and n not in used)
    random.Random(args.split_seed).shuffle(rest)
    entries = [{"file": str(paths[n]), "boxes": frames[n]["boxes"]}
               for n in rest[:args.max_classifier_images]]
    (out / "classifier_train.json").write_text(json.dumps(entries))
    print(f"classifier_train: {len(entries)} images (day and night, disjoint from the splits)")


if __name__ == "__main__":
    main()
