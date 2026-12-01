"""Signal-chromaticity loss (report Eq. 1-3) and the angular-distance ablation."""
import torch

from metrics import CHROMA_EPS, TAU


def luminance(x):
    """x: (3, ...) RGB."""
    return 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]


def chroma_distance(y, i):
    """L1 distance between normalised chromaticities. y, i: (3, N). Returns (N,)."""
    cy = y / (y.sum(dim=0, keepdim=True) + CHROMA_EPS)
    ci = i / (i.sum(dim=0, keepdim=True) + CHROMA_EPS)
    return (cy - ci).abs().sum(dim=0)


def angular_distance(y, i):
    """DeepUPE-style angle (radians) between RGB vectors.

    Uses atan2(|y x i|, y . i). The textbook acos(cosine) has an infinite
    gradient at angle 0, which is exactly where training starts (output close
    to input), and produces NaNs.
    """
    cross = torch.stack([y[1] * i[2] - y[2] * i[1],
                         y[2] * i[0] - y[0] * i[2],
                         y[0] * i[1] - y[1] * i[0]])
    sine = torch.sqrt((cross ** 2).sum(dim=0) + 1e-12)
    cosine = (y * i).sum(dim=0) + 1e-4  # keeps black pixels at ~0 instead of 90 deg
    return torch.atan2(sine, cosine)


DISTANCES = {"chroma": chroma_distance, "angular": angular_distance}


def signal_loss(enhanced, inputs, boxes, distance="chroma", tau=TAU):
    """Mean over all boxes in the batch of the mean distance over each box's lamp pixels.

    enhanced, inputs: (B, 3, H, W). boxes: list (per image) of [x1, y1, x2, y2, ...]
    in the pixel coordinates of these tensors.
    """
    measure = DISTANCES[distance]
    per_box = []
    for n, image_boxes in enumerate(boxes):
        for box in image_boxes:
            x1, y1, x2, y2 = box[:4]
            i = inputs[n, :, y1:y2, x1:x2]
            y = enhanced[n, :, y1:y2, x1:x2]
            lum = luminance(i)
            mask = lum >= torch.quantile(lum.flatten(), tau)  # chosen from the input
            per_box.append(measure(y[:, mask], i[:, mask]).mean())
    if not per_box:
        return enhanced.sum() * 0.0  # zero that still belongs to the graph
    return torch.stack(per_box).mean()
