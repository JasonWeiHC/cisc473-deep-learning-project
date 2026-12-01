"""Train one Zero-DCE++ ablation variant.

    python train_extension.py --variant signal --weight 10 --seed 1 \
        --bdd_train data/bdd_signal/train.json --sice_dir data/train_data \
        --out runs/signal_w10_s1

Variants (all share data, initialisation, batch order and the four base losses):
    baseline      Zero-DCE++ losses only
    signal        + weight * L_signal (chromaticity, Eq. 3)
    angular       + weight * DeepUPE-style angular distance on the same pixels
    global_color  colour-constancy weight raised from 5 to --weight
"""
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

import model
import Myloss
from signal_data import SignalDataset, collate, load_manifest, sice_entries
from signal_loss import signal_loss

VARIANTS = {"baseline": None, "signal": "chroma", "angular": "angular", "global_color": None}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Objective:
    """The report's Eq. 4, with the pieces each ablation variant changes."""

    def __init__(self, variant, weight, tau):
        self.distance = VARIANTS[variant]
        self.signal_weight = weight if self.distance else 0.0
        self.color_weight = weight if variant == "global_color" else 5.0
        self.tau = tau
        self.spa = Myloss.L_spa()
        self.exp = Myloss.L_exp(16)
        self.color = Myloss.L_color()
        self.tv = Myloss.L_TV()

    def __call__(self, images, enhanced, curves, boxes):
        terms = {
            "tv": 1600 * self.tv(curves),
            "spa": torch.mean(self.spa(enhanced, images)),
            "color": self.color_weight * torch.mean(self.color(enhanced)),
            "exp": 10 * torch.mean(self.exp(enhanced, 0.6)),
        }
        # Always measured, so the log shows what the baseline does to the lamps too.
        with torch.set_grad_enabled(self.distance is not None and torch.is_grad_enabled()):
            distance = signal_loss(enhanced, images, boxes, self.distance or "chroma", self.tau)
        if self.distance:
            terms["signal"] = self.signal_weight * distance
        return sum(terms.values()), terms, distance


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--weight", type=float, help="required for every variant except baseline")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bdd_train", required=True)
    ap.add_argument("--sice_dir", help="optional SICE training folder, mixed with BDD")
    ap.add_argument("--init", help="optional checkpoint to start from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.variant != "baseline" and args.weight is None:
        ap.error(f"--weight is required for variant {args.variant}")
    return args


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "done.json").unlink(missing_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    bdd = load_manifest(args.bdd_train)
    if not any(e["boxes"] for e in bdd):
        raise SystemExit("The BDD training manifest contains no boxes.")
    entries = bdd + (sice_entries(args.sice_dir) if args.sice_dir else [])
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        SignalDataset(entries), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        collate_fn=collate, generator=generator)

    set_seed(args.seed)  # identical initial weights for every variant
    net = model.enhance_net_nopool(scale_factor=1).to(device)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=device))
    net.train()
    objective = Objective(args.variant, args.weight, args.tau)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"{args.variant} weight={args.weight} seed={args.seed} device={device} "
          f"images={len(entries)} (BDD {len(bdd)})")
    history = []
    for epoch in range(args.epochs):
        start = time.time()
        totals, distance_total, boxed_batches = {}, 0.0, 0
        for images, boxes, paths in loader:
            images = images.to(device, non_blocking=True)
            enhanced, curves = net(images)
            loss, terms, distance = objective(images, enhanced, curves, boxes)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in epoch {epoch}: "
                                   f"{ {k: v.item() for k, v in terms.items()} }; files: {paths}")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            optimizer.step()
            for name, value in terms.items():
                totals[name] = totals.get(name, 0.0) + value.item()
            if any(boxes):
                distance_total += distance.item()
                boxed_batches += 1

        row = {"epoch": epoch,
               **{k: v / len(loader) for k, v in totals.items()},
               "lamp_distance": distance_total / max(boxed_batches, 1),
               "seconds": round(time.time() - start, 1)}
        history.append(row)
        with (out / "train_log.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in row.items()), flush=True)
        torch.save(net.state_dict(), out / "last.tmp")
        os.replace(out / "last.tmp", out / "last.pth")

    (out / "done.json").write_text(json.dumps(vars(args), indent=2))
    print(f"Saved {out / 'last.pth'}")


if __name__ == "__main__":
    main()
