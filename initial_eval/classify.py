import numpy as np
from common import load, crops, mask, LIGHTS

TRUE = ['amber', 'amber', 'red', 'red', 'red']  # read by eye off the raw panel


def hsv(z):
    mx, mn = z.max(-1), z.min(-1)
    d = mx - mn + 1e-9
    r, g, b = z[..., 0], z[..., 1], z[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return h, np.where(mx > 0, d / np.maximum(mx, 1e-9), 0), mx


def label(h, s, smin):
    if s < smin:
        return 'white/unlit'
    if h >= 330 or h < 15:  # red wraps around 0
        return 'red'
    if h < 50:
        return 'amber'
    if 90 <= h < 200:
        return 'green'
    return 'other'


a = load()
for smin in (0.25, 0.35):
    print(f'--- saturation threshold {smin}')
    for (name, (cx, cy)), gt in zip(LIGHTS.items(), TRUE):
        X, Y = crops(a, cx, cy)
        m = mask(X)
        res = []
        for img in (X, Y):
            h, s, _ = hsv(img[m])
            votes = [label(hh, ss, smin) for hh, ss in zip(h, s)]
            keys, cnt = np.unique(votes, return_counts=True)
            # washed-out pixels don't get a vote, otherwise the white core of every bright lamp wins
            col = {k: c for k, c in zip(keys, cnt) if k != 'white/unlit'}
            pred = max(col, key=col.get) if col else 'white/unlit'
            res.append((pred, col.get(gt, 0) / len(votes)))
        (p0, f0), (p1, f1) = res
        verdict = 'OK' if p1 == gt else 'FLIPPED' if p0 == gt else 'wrong both'
        print(f"{name:30s} gt={gt:5s} | raw: {p0:11s} {f0:4.0%} vote {gt} | enh: {p1:11s} {f1:4.0%} vote {gt} | {verdict}")
