"""Fine-tune a ResNet-18 state classifier on RAW (never enhanced) signal crops.

    python train_classifier.py --train data/bdd_signal/classifier_train.json \
        --val data/bdd_signal/val.json --out runs/classifier.pth

It is trained once, then frozen and applied to every method. Augmentation is a
flip and a uniform brightness gain only: robustness to brightening is wanted,
but gamma or saturation jitter would teach it to ignore the desaturation that
the experiment is trying to measure.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from classifiers import build_net, prepare_crop, to_input
from metrics import CLASSES, accuracy, confusion_matrix, macro_f1
from signal_data import load_manifest
from train_extension import set_seed


def load_crops(manifest):
    from PIL import Image
    crops, labels = [], []
    for entry in load_manifest(manifest):
        with Image.open(entry["path"]) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        height, width = array.shape[:2]
        for x1, y1, x2, y2, colour in entry["boxes"]:
            box = [max(0, int(x1)), max(0, int(y1)),
                   min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))]
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue
            crops.append(prepare_crop(array, box))
            labels.append(CLASSES.index(colour))
    if not crops:
        raise SystemExit(f"No labelled boxes in {manifest}")
    return np.stack(crops), np.array(labels, dtype=np.int64)  # int32 on some Windows setups


def augment(batch, rng):
    out = batch.astype(np.float32)
    flip = rng.random(len(out)) < 0.5
    out[flip] = out[flip][:, :, ::-1]
    gain = rng.uniform(0.6, 1.8, size=(len(out), 1, 1, 1))
    return np.clip(out * gain, 0, 255)


def predict(net, crops, device, batch=256):
    net.eval()
    with torch.inference_mode():
        preds = [net(to_input(crops[i:i + batch], device)).argmax(dim=1).cpu().numpy()
                 for i in range(0, len(crops), batch)]
    return np.concatenate(preds)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="runs/classifier.pth")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_pretrained", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train, y_train = load_crops(args.train)
    x_val, y_val = load_crops(args.val)
    counts = np.bincount(y_train, minlength=3)
    print(f"train crops {dict(zip(CLASSES, counts.tolist()))}, val crops {len(y_val)}")

    net = build_net(pretrained=not args.no_pretrained).to(device)
    weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))  # yellow is rare
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    best = -1.0
    for epoch in range(args.epochs):
        net.train()
        order = rng.permutation(len(y_train))
        for start in range(0, len(order), args.batch_size):
            index = order[start:start + args.batch_size]
            if len(index) < 2:  # batch norm needs at least two samples
                continue
            logits = net(to_input(augment(x_train[index], rng), device))
            loss = criterion(logits, torch.from_numpy(y_train[index]).to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        matrix = confusion_matrix(y_val, predict(net, x_val, device))
        score = macro_f1(matrix)
        print(f"epoch {epoch}: val accuracy={accuracy(matrix):.4f} macro_f1={score:.4f}")
        if score > best:
            best = score
            torch.save(net.state_dict(), args.out)
    print(f"Best raw-val macro-F1 {best:.4f}; saved {args.out}")


if __name__ == "__main__":
    main()
