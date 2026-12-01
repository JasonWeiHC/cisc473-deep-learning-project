"""Performance evaluation: visibility, signal colour fidelity and state classification.

    python evaluate_extension.py --test data/bdd_signal/test.json \
        --runs runs/runs.json --classifier runs/classifier.pth \
        --lol_dir data/LOLdataset/eval15 --out eval_results

Or name checkpoints directly (one per seed, comma separated):
    --method baseline=a.pth,b.pth,c.pth --method signal=d.pth,e.pth,f.pth

"raw" (no enhancement) is always included.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import model
from classifiers import CNNClassifier, HSVClassifier
from metrics import (CLASSES, SIGNAL_KEYS, TAU, accuracy, confusion_matrix, luminance,
                     macro_f1, signal_metrics)
from signal_data import load_manifest

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def to_pil(array):
    return Image.fromarray((np.clip(array, 0, 1) * 255).round().astype(np.uint8))


def make_enhancer(checkpoint, device):
    """checkpoint None means 'raw'. Inference uses scale_factor=1, like evaluate_snapshots.py."""
    if checkpoint is None:
        return lambda image: image
    net = model.enhance_net_nopool(scale_factor=1).to(device)
    net.load_state_dict(torch.load(checkpoint, map_location=device))
    net.eval()

    def enhance(image):
        tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        with torch.inference_mode():
            enhanced, _ = net(tensor)
        return np.clip(enhanced.squeeze(0).cpu().numpy().transpose(1, 2, 0), 0.0, 1.0)

    return enhance


def evaluate_signals(enhancer, entries, classifiers, tau=TAU, save_dir=None):
    """One row per labelled box and one per image."""
    box_rows, image_rows = [], []
    for entry in entries:
        raw = load_rgb(entry["path"])
        out = enhancer(raw)
        name = Path(entry["path"]).stem
        image_rows.append({"image": name,
                           "input_luminance": float(luminance(raw).mean()),
                           "mean_luminance": float(luminance(out).mean())})
        if save_dir:
            to_pil(out).save(save_dir / f"{name}.png")
        for index, box in enumerate(entry["boxes"]):
            x1, y1, x2, y2, colour = box
            row = {"image": name, "box": index, "colour": colour,
                   **signal_metrics(raw[y1:y2, x1:x2], out[y1:y2, x1:x2], tau)}
            for key, classifier in classifiers.items():
                row[f"pred_{key}"] = classifier(out, box)
            box_rows.append(row)
    return box_rows, image_rows


def nanmean(values):
    values = [v for v in values if not np.isnan(v)]
    return float(np.mean(values)) if values else float("nan")


def summarise(box_rows, image_rows, classifier_names):
    """Flat metric dict plus one confusion matrix per classifier."""
    out = {"mean_luminance": nanmean(r["mean_luminance"] for r in image_rows),
           "luminance_gain": nanmean(r["mean_luminance"] - r["input_luminance"]
                                     for r in image_rows)}
    for scope in ("all",) + CLASSES:
        rows = [r for r in box_rows if scope in ("all", r["colour"])]
        out[f"{scope}/boxes"] = len(rows)
        for key in SIGNAL_KEYS:
            out[f"{scope}/{key}"] = nanmean(r[key] for r in rows)
    matrices = {}
    for name in classifier_names:
        matrix = confusion_matrix([CLASSES.index(r["colour"]) for r in box_rows],
                                  [r[f"pred_{name}"] for r in box_rows])
        matrices[name] = matrix
        out[f"{name}/accuracy"] = accuracy(matrix)
        out[f"{name}/macro_f1"] = macro_f1(matrix)
        for c, colour in enumerate(CLASSES):
            support = matrix[c].sum()
            out[f"{name}/recall_{colour}"] = float(matrix[c, c] / support) if support else float("nan")
    return out, matrices


def full_reference(enhancer, folder):
    """PSNR / SSIM / MAE on paired data (folder/low, folder/high), as in evaluate_snapshots.py."""
    folder = Path(folder)
    high = {p.stem: p for p in (folder / "high").iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
    scores = {"psnr": [], "ssim": [], "mae": []}
    for low in sorted((folder / "low").iterdir()):
        if low.stem not in high:
            continue
        pred, ref = enhancer(load_rgb(low)), load_rgb(high[low.stem])
        scores["psnr"].append(peak_signal_noise_ratio(ref, pred, data_range=1.0))
        scores["ssim"].append(structural_similarity(ref, pred, channel_axis=-1, data_range=1.0))
        scores["mae"].append(np.abs(ref - pred).mean())
    if not scores["psnr"]:
        raise SystemExit(f"No matching low/high pairs under {folder}")
    return {f"pairs/{k}": float(np.mean(v)) for k, v in scores.items()}


def lamp_grid(methods, entries, device, path, count):
    """Enlarged signal crops: one row per box, one column per method (first seed)."""
    picks = []
    for colour in CLASSES:
        found = [(e, b) for e in entries for b in e["boxes"] if b[4] == colour]
        picks += found[:: max(1, len(found) // max(1, count // 3))][:max(1, count // 3)]
    if not picks:
        return
    tile, header = 128, 20
    sheet = Image.new("RGB", (tile * len(methods), header + tile * len(picks)), "white")
    draw = ImageDraw.Draw(sheet)
    for column, (name, checkpoints) in enumerate(methods.items()):
        enhancer = make_enhancer(checkpoints[0], device)
        draw.text((column * tile + 4, 4), name, fill="black")
        for row, (entry, box) in enumerate(picks):
            x1, y1, x2, y2 = box[:4]
            pad = max(x2 - x1, y2 - y1) // 2 + 4
            out = enhancer(load_rgb(entry["path"]))
            crop = to_pil(out[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad])
            scale = tile / max(crop.size)
            crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
                               Image.Resampling.NEAREST)
            sheet.paste(crop, (column * tile, header + row * tile))
    sheet.save(path)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cell(stats, metric, digits=4):
    if metric not in stats:
        return "-"
    mean, std, n = stats[metric]
    if np.isnan(mean):
        return "-"
    return f"{mean:.{digits}f}" + (f" ± {std:.{digits}f}" if n > 1 else "")


def table(title, columns, results, scope=None):
    lines = [f"\n### {title}\n", "| Method | " + " | ".join(label for _, label in columns) + " |",
             "|---" * (len(columns) + 1) + "|"]
    for name, stats in results.items():
        values = [cell(stats, f"{scope}/{key}" if scope else key) for key, _ in columns]
        lines.append(f"| {name} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def report(results, matrices, classifier_names):
    text = ["# Evaluation results", "\nMean ± sample std across seeds. Raw has no seeds."]
    columns = [("mean_luminance", "Mean luminance"), ("luminance_gain", "Gain over input")]
    if any("pairs/psnr" in s for s in results.values()):
        columns += [("pairs/psnr", "PSNR"), ("pairs/ssim", "SSIM"), ("pairs/mae", "MAE")]
    text.append(table("Visibility and image quality", columns, results))
    colour_columns = [("chroma_shift", "Chroma shift"), ("hue_shift", "Hue shift (deg)"),
                      ("washed_out", "Washed out"), ("saturation", "Saturation"),
                      ("clipped", "Clipped rate"), ("lamp_luminance", "Lamp luminance")]
    for scope in ("all",) + CLASSES:
        boxes = next(iter(results.values()))[f"{scope}/boxes"][0]
        text.append(table(f"Signal colour fidelity: {scope} ({boxes:.0f} boxes)",
                          colour_columns, results, scope))
    for name in classifier_names:
        text.append(table(f"State classification: {name} classifier",
                          [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"),
                           ("recall_red", "Recall red"), ("recall_yellow", "Recall yellow"),
                           ("recall_green", "Recall green")], results, name))
        for method in results:
            text.append(f"\n**{method}: confusion matrix (mean count over seeds)**\n")
            text.append("| true \\ predicted | red | yellow | green | unknown |\n|---|---|---|---|---|")
            for c, colour in enumerate(CLASSES):
                row = " | ".join(f"{v:.1f}" for v in matrices[method][name][c])
                text.append(f"| {colour} | {row} |")
    text.append("\nNote: chroma shift is also what the `signal` variant is trained to minimise, "
                "so judge it together with hue shift, washed-out rate and classification. "
                "Raw has zero shift by definition.")
    return "\n".join(text) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True)
    ap.add_argument("--runs", help="runs.json written by run_ablations.py")
    ap.add_argument("--method", action="append", default=[], metavar="NAME=CKPT[,CKPT]")
    ap.add_argument("--classifier", help="CNN weights from train_classifier.py")
    ap.add_argument("--lol_dir", help="folder with low/ and high/ subfolders")
    ap.add_argument("--out", default="eval_results")
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--save_images", action="store_true", help="enhanced test images, for NLIEE")
    ap.add_argument("--grid", type=int, default=12)
    args = ap.parse_args(argv)

    methods = {"raw": [None]}
    if args.runs:
        methods.update(json.loads(Path(args.runs).read_text()))
    for item in args.method:
        name, _, paths = item.partition("=")
        if not paths:
            ap.error(f"--method needs NAME=CHECKPOINT, got {item}")
        methods[name] = paths.split(",")
    for checkpoints in methods.values():
        for checkpoint in checkpoints:
            if checkpoint is not None and not Path(checkpoint).is_file():
                raise SystemExit(f"Checkpoint not found: {checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifiers = {"hsv": HSVClassifier()}
    if args.classifier:
        classifiers["cnn"] = CNNClassifier(args.classifier, device)
    entries = load_manifest(args.test)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results, matrices, per_run, per_box = {}, {}, [], []
    for name, checkpoints in methods.items():
        summaries, run_matrices = [], []
        for run, checkpoint in enumerate(checkpoints):
            print(f"Evaluating {name} run {run + 1}/{len(checkpoints)}", flush=True)
            enhancer = make_enhancer(checkpoint, device)
            save_dir = None
            if args.save_images:
                save_dir = out / "images" / (name if checkpoint is None else f"{name}_run{run + 1}")
                save_dir.mkdir(parents=True, exist_ok=True)
            box_rows, image_rows = evaluate_signals(enhancer, entries, classifiers, args.tau, save_dir)
            summary, confusion = summarise(box_rows, image_rows, classifiers)
            if args.lol_dir:
                summary.update(full_reference(enhancer, args.lol_dir))
            summaries.append(summary)
            run_matrices.append(confusion)
            per_run.append({"method": name, "run": run + 1, "checkpoint": checkpoint, **summary})
            per_box += [{"method": name, "run": run + 1, **row} for row in box_rows]

        stats = {}
        for key in summaries[0]:
            values = [s[key] for s in summaries]
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            stats[key] = (float(np.mean(values)), std, len(values))
        results[name] = stats
        matrices[name] = {c: np.mean([m[c] for m in run_matrices], axis=0) for c in classifiers}

    write_csv(out / "per_box.csv", per_box)
    write_csv(out / "per_run.csv", per_run)
    write_csv(out / "summary.csv", [
        {"method": name, "metric": key, "mean": v[0], "std": v[1], "runs": v[2]}
        for name, stats in results.items() for key, v in stats.items()])
    (out / "summary.md").write_text(report(results, matrices, list(classifiers)), encoding="utf-8")
    lamp_grid(methods, entries, device, out / "lamp_grid.png", args.grid)
    print(f"Wrote {out.resolve()}/summary.md, summary.csv, per_run.csv, per_box.csv, lamp_grid.png")


if __name__ == "__main__":
    main()
