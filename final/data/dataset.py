import json, os, random
import numpy as np
import torch
from PIL import Image

from config import DATA, TRAIN_DIV

LUM = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def load_split(name):
    items = json.load(open(os.path.join(DATA, f'{name}.json')))
    # skip anything the download couldn't get, rather than crash halfway through an epoch
    return [x for x in items if os.path.exists(os.path.join(DATA, 'images', x['name'] + '.jpg'))]


def read_img(name):
    return np.asarray(Image.open(os.path.join(DATA, 'images', name + '.jpg')).convert('RGB'), dtype=np.float32) / 255


def int_box(b, w, h):
    x1, y1, x2, y2 = b
    return max(0, int(np.floor(x1))), max(0, int(np.floor(y1))), min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))


def lamp_mask(img, box, mode='emissive', tau=80):
    """Omega_b from Eq. (3): pixels in the box whose luminance is >= the tau-th percentile of
    luminance inside the box. mode='box' keeps the whole box (ablation)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int_box(box, w, h)
    m = np.zeros((h, w), bool)
    if x2 <= x1 or y2 <= y1:
        return m
    if mode == 'box':
        m[y1:y2, x1:x2] = True
        return m
    lum = img[y1:y2, x1:x2] @ LUM
    m[y1:y2, x1:x2] = lum >= np.percentile(lum, tau)
    return m


def weight_map(img, lights, mode='emissive', tau=80):
    # 1/(|B| |Omega_b|) on lamp pixels -> sum(w*d) == L_sig of Eq. (4)
    w = np.zeros(img.shape[:2], np.float32)
    masks = [lamp_mask(img, l['box'], mode, tau) for l in lights]
    masks = [m for m in masks if m.any()]
    for m in masks:
        w[m] += 1.0 / (len(masks) * m.sum())
    return w


class NightTrain(torch.utils.data.Dataset):
    def __init__(self, split='train', mode='emissive', tau=80, flip=True, div=TRAIN_DIV):
        self.items = load_split(split)
        self.mode, self.tau, self.flip, self.div = mode, tau, flip, div

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        im = Image.open(os.path.join(DATA, 'images', it['name'] + '.jpg')).convert('RGB')
        lights = it['lights']
        if self.div > 1:
            # box filter = plain averaging, so a lamp's colour survives the downsample
            im = im.resize((im.width // self.div, im.height // self.div), Image.BOX)
            lights = [dict(l, box=[v / self.div for v in l['box']]) for l in lights]
        img = np.asarray(im, dtype=np.float32) / 255
        w = weight_map(img, lights, self.mode, self.tau)
        if self.flip and random.random() < 0.5:
            img, w = img[:, ::-1], w[:, ::-1]
        return torch.from_numpy(img.copy()).permute(2, 0, 1), torch.from_numpy(w.copy())
