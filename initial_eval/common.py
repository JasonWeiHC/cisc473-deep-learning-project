import os
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'data', 'figure_zero_dce_seed1.webp')
OUT = os.path.join(ROOT, 'results', 'part1')

# panel boxes inside the 2000x610 figure; DX comes from align.py
LEFT = (13, 47, 991, 597)
RIGHT = (1010, 47, 1988, 597)
DX = 997

# centres picked by eye off the raw panel
LIGHTS = {
    'Amber signal (left, x~583)': (583, 229),
    'Amber signal (right, x~691)': (691, 232),
    'Red ped. hand (x~878)': (878, 232),
    'Distant red (x~519)': (519, 279),
    'Distant red (x~763)': (763, 263),
}
R = 12
EPS = 1e-6


def load():
    return np.asarray(Image.open(FIG).convert('RGB')).astype(float) / 255


def crops(a, cx, cy, r=R):
    return a[cy - r:cy + r + 1, cx - r:cx + r + 1], a[cy - r:cy + r + 1, cx + DX - r:cx + DX + r + 1]


def mask(X, frac=0.5):
    # built from the raw crop only, so raw and enhanced get compared on the exact same pixels
    v = X.max(-1)
    return v >= frac * v.max()


def chi(z):
    return z / np.maximum(z.sum(-1, keepdims=True), EPS)


def sat(z):
    mx, mn = z.max(-1), z.min(-1)
    return np.where(mx > 0, (mx - mn) / np.maximum(mx, EPS), 0)
