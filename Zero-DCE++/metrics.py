"""NumPy-only metrics shared by data preparation, evaluation and tests (no PyTorch).

Images are float arrays in [0, 1] with shape (H, W, 3). Boxes are integer
[x1, y1, x2, y2] with x2/y2 exclusive.
"""
import math

import numpy as np
from skimage.color import rgb2hsv

CLASSES = ("red", "yellow", "green")
LUMA = np.array([0.299, 0.587, 0.114])  # Rec.601, used for l(.) in Eq. 2
TAU = 0.90          # Eq. 2 percentile: keep the brightest 10% of each box
CHROMA_EPS = 1e-6   # Eq. 1
SAT_MIN = 0.10      # below this saturation, hue is not meaningful
CLIP_LEVEL = 0.98
SIGNAL_KEYS = ("chroma_shift", "hue_shift", "washed_out", "saturation",
               "clipped", "lamp_luminance")


def luminance(rgb):
    return rgb @ LUMA


def lamp_mask(crop, tau=TAU):
    """Eq. 2: pixels whose luminance reaches the tau-quantile of the box."""
    lum = luminance(crop)
    return lum >= np.quantile(lum, tau)


def chromaticity(pixels):
    """Eq. 1 for pixels with RGB on the last axis."""
    return pixels / (pixels.sum(axis=-1, keepdims=True) + CHROMA_EPS)


def scale_box(box, sx, sy, width, height, min_side=2):
    """Scale a box, round outwards and clip. Returns None if it becomes too small."""
    x1 = max(0, math.floor(box[0] * sx))
    y1 = max(0, math.floor(box[1] * sy))
    x2 = min(width, math.ceil(box[2] * sx))
    y2 = min(height, math.ceil(box[3] * sy))
    if x2 - x1 < min_side or y2 - y1 < min_side:
        return None
    return [x1, y1, x2, y2]


def signal_metrics(raw_crop, out_crop, tau=TAU):
    """Colour-fidelity metrics for one box.

    The lamp pixels are always chosen from the RAW crop, so every method is
    scored on exactly the same pixels.
    """
    mask = lamp_mask(raw_crop, tau)
    before = raw_crop[mask].astype(np.float64)
    after = out_crop[mask].astype(np.float64)
    hsv_before = rgb2hsv(before[None])[0]
    hsv_after = rgb2hsv(after[None])[0]

    hue_diff = np.abs(hsv_after[:, 0] - hsv_before[:, 0]) * 360.0
    hue_diff = np.minimum(hue_diff, 360.0 - hue_diff)  # hue is circular
    was_coloured = hsv_before[:, 1] >= SAT_MIN
    is_coloured = hsv_after[:, 1] >= SAT_MIN
    both = was_coloured & is_coloured

    return {
        "chroma_shift": float(np.abs(chromaticity(after) - chromaticity(before)).sum(-1).mean()),
        "hue_shift": float(hue_diff[both].mean()) if both.any() else float("nan"),
        # Coloured pixels that turned grey/white; hue shift alone would hide these.
        "washed_out": float((~is_coloured[was_coloured]).mean()) if was_coloured.any() else float("nan"),
        "saturation": float(hsv_after[:, 1].mean()),
        "clipped": float((after >= CLIP_LEVEL).any(axis=1).mean()),
        "lamp_luminance": float(luminance(after).mean()),
    }


def hsv_classify(crop):
    """Rule-based red/yellow/green state. Returns a class index, or -1 if no colour is left."""
    hsv = rgb2hsv(crop)
    hue, sat, val = hsv[..., 0] * 360.0, hsv[..., 1], hsv[..., 2]
    keep = (val >= np.quantile(val, 0.80)) & (sat >= 0.25)
    if not keep.any():
        return -1
    h, w = hue[keep], (sat * val)[keep]
    votes = [w[(h < 20) | (h >= 330)].sum(),
             w[(h >= 20) & (h < 70)].sum(),
             w[(h >= 70) & (h < 200)].sum()]
    return int(np.argmax(votes)) if max(votes) > 0 else -1


def confusion_matrix(true, pred):
    """3 x 4 counts: rows = true class, columns = red, yellow, green, unknown."""
    matrix = np.zeros((3, 4), dtype=np.int64)
    for t, p in zip(true, pred):
        matrix[t, p if p >= 0 else 3] += 1
    return matrix


def accuracy(matrix):
    total = matrix.sum()
    return float(np.trace(matrix[:, :3]) / total) if total else float("nan")


def macro_f1(matrix):
    """Mean F1 over the classes that actually occur in the ground truth."""
    scores = []
    for c in range(3):
        support = matrix[c].sum()
        if support == 0:
            continue
        tp = matrix[c, c]
        scores.append(2 * tp / (support + matrix[:, c].sum()))
    return float(np.mean(scores)) if scores else float("nan")
