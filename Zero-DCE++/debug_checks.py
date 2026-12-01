"""Quick checks to run BEFORE spending GPU hours.

    python debug_checks.py --bdd_train data/bdd_signal/train.json

1. Saves overlays showing each box (cyan) and the lamp pixels the loss uses
   (magenta). Look at them: the magenta should sit on the lit bulbs.
2. Prints each loss term and its gradient norm on one batch.
3. Overfits that one batch with and without L_signal. The lamp distance must be
   clearly lower with the loss, while the image still gets brighter.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import model
from metrics import TAU, lamp_mask
from signal_data import SignalDataset, collate, load_manifest
from train_extension import Objective, set_seed


def save_overlays(dataset, out, count):
    for index in range(min(count, len(dataset))):
        tensor, boxes, _ = dataset[index]
        image = tensor.permute(1, 2, 0).numpy().copy()
        for x1, y1, x2, y2 in boxes:
            crop = image[y1:y2, x1:x2]
            crop[lamp_mask(crop, TAU)] = (1.0, 0.0, 1.0)
        picture = Image.fromarray((image * 255).round().astype(np.uint8))
        draw = ImageDraw.Draw(picture)
        for x1, y1, x2, y2 in boxes:
            draw.rectangle([x1 - 1, y1 - 1, x2, y2], outline=(0, 255, 255))
        picture.resize((1024, 1024), Image.Resampling.NEAREST).save(out / f"overlay_{index:02d}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bdd_train", required=True)
    ap.add_argument("--weight", type=float, default=10)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3, help="higher than training, to overfit quickly")
    ap.add_argument("--out", default="debug_out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SignalDataset(load_manifest(args.bdd_train))
    save_overlays(dataset, out, 12)
    print(f"[1] Overlays written to {out.resolve()}")

    images, boxes, _ = collate([dataset[i] for i in range(min(8, len(dataset)))])
    images = images.to(device)

    print("\n[2] One batch at initialisation")
    set_seed(1)
    net = model.enhance_net_nopool(scale_factor=1).to(device)
    objective = Objective("signal", args.weight, TAU)
    for name in ("tv", "spa", "color", "exp", "signal"):
        enhanced, curves = net(images)
        _, terms, _ = objective(images, enhanced, curves, boxes)
        net.zero_grad()
        terms[name].backward()
        norm = sum(float(p.grad.norm()) ** 2 for p in net.parameters() if p.grad is not None) ** 0.5
        print(f"    {name:<7} value={terms[name].item():.5f}  grad_norm={norm:.5f}")

    print(f"\n[3] Overfitting one batch for {args.steps} steps")
    for variant in ("baseline", "signal"):
        set_seed(1)
        net = model.enhance_net_nopool(scale_factor=1).to(device)
        objective = Objective(variant, args.weight, TAU)
        optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
        for step in range(args.steps):
            enhanced, curves = net(images)
            loss, _, distance = objective(images, enhanced, curves, boxes)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{variant}: non-finite loss at step {step}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1)
            optimizer.step()
        print(f"    {variant:<9} lamp_distance={distance.item():.4f}  "
              f"mean intensity: input={images.mean().item():.3f} output={enhanced.mean().item():.3f}")


if __name__ == "__main__":
    main()
