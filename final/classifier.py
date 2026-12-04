# Frozen traffic-light state classifiers (red / yellow / green) trained on crops of RAW night frames.
#   cnn_raw     plain training crops
#   cnn_robust  + random brightness gain and gamma, applied identically to R, G and B, so the model is
#               insensitive to "brighter" but still sensitive to hue/saturation changes. This separates
#               colour damage from the plain domain shift of a brighter image.
# Both are trained once and then applied unchanged to every arm.
import argparse, json, os, random, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
from config import RUNS, COLOURS
from dataset import load_split, read_img

CROP = 40


def crop_light(img, box, size=CROP, jitter=0.0, rng=None):
    """Square crop around the box (1.3x its long side) resized to size x size. Works on HxWx3 float."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(x2 - x1, y2 - y1) * 1.3
    if jitter and rng is not None:
        cx += rng.uniform(-jitter, jitter) * s
        cy += rng.uniform(-jitter, jitter) * s
        s *= rng.uniform(1 - jitter, 1 + jitter)
    xs = np.clip(np.linspace(cx - s / 2, cx + s / 2, size), 0, w - 1).astype(int)
    ys = np.clip(np.linspace(cy - s / 2, cy + s / 2, size), 0, h - 1).astype(int)
    return img[ys][:, xs]          # nearest sampling keeps the actual lamp colours


class LightNet(nn.Module):
    def __init__(self, n=3):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n))

    def forward(self, x):
        return self.head(self.f(x).mean([2, 3]))


def collect(split, rng, jitter, copies):
    xs, ys = [], []
    for it in load_split(split):
        img = read_img(it['name'])
        for l in it['lights']:
            for _ in range(copies):
                xs.append(crop_light(img, l['box'], jitter=jitter, rng=rng))
                ys.append(COLOURS.index(l['colour']))
    return np.stack(xs).astype(np.float32), np.array(ys)


def photometric(x, rng):
    # same gain/gamma on all channels -> brightness changes, chromaticity mostly doesn't
    b = x.shape[0]
    gain = np.exp(rng.uniform(np.log(0.5), np.log(4.0), (b, 1, 1, 1))).astype(np.float32)
    gam = rng.uniform(0.4, 1.4, (b, 1, 1, 1)).astype(np.float32)
    return np.clip((x ** gam) * gain, 0, 1)


def predict(model, crops, bs=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(crops), bs):
            x = torch.from_numpy(np.ascontiguousarray(crops[i:i + bs])).permute(0, 3, 1, 2).float()
            out.append(model(x).argmax(1).numpy())
    return np.concatenate(out) if out else np.zeros(0, int)


def macro_f1(y, p, n=3):
    f = []
    for c in range(n):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def load(kind, seed=1):
    m = LightNet()
    m.load_state_dict(torch.load(os.path.join(RUNS, 'classifiers', f'{kind}_s{seed}.pth'), map_location='cpu'))
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', default='cnn_robust', choices=['cnn_raw', 'cnn_robust'])
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed); random.seed(a.seed)

    out = os.path.join(RUNS, 'classifiers'); os.makedirs(out, exist_ok=True)
    cache = os.path.join(out, 'crops.npz')
    if not os.path.exists(cache):
        # 3 jittered copies per training light; val crops are centred
        xtr, ytr = collect('train', np.random.default_rng(0), 0.15, 3)
        xva, yva = collect('val', None, 0.0, 1)
        np.savez_compressed(cache, xtr=xtr, ytr=ytr, xva=xva, yva=yva)
    d = np.load(cache)
    xtr, ytr, xva, yva = d['xtr'], d['ytr'], d['xva'], d['yva']
    print('train crops', np.bincount(ytr, minlength=3), 'val crops', np.bincount(yva, minlength=3))

    model = LightNet()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epochs * (len(xtr) // 128 + 1))
    # yellow is rare; inverse-frequency weights so it isn't ignored
    cw = torch.tensor(len(ytr) / (3 * np.bincount(ytr, minlength=3)), dtype=torch.float32)
    best, best_state = -1, None
    for ep in range(a.epochs):
        model.train()
        idx = rng.permutation(len(xtr))
        for i in range(0, len(idx), 128):
            j = idx[i:i + 128]
            x = xtr[j]
            if a.kind == 'cnn_robust':
                x = photometric(x, rng)
            if rng.random() < 0.5:
                x = x[:, :, ::-1]
            xt = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2)
            loss = F.cross_entropy(model(xt), torch.from_numpy(ytr[j]), weight=cw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        p = predict(model, xva)
        f1 = macro_f1(yva, p)
        print(f'[{a.kind} s{a.seed}] epoch {ep + 1} val acc {np.mean(p == yva):.3f} macro-F1 {f1:.3f}', flush=True)
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    torch.save(best_state, os.path.join(out, f'{a.kind}_s{a.seed}.pth'))
    json.dump(dict(best_val_macro_f1=best, args=vars(a)), open(os.path.join(out, f'{a.kind}_s{a.seed}.json'), 'w'))
    print('best val macro-F1', round(best, 4))


if __name__ == '__main__':
    main()
