"""Training data: BDD100K night images with signal boxes, optionally mixed with SICE."""
import glob
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from metrics import scale_box


def load_manifest(path):
    path = Path(path)
    entries = json.loads(path.read_text())
    for entry in entries:
        entry["path"] = str(path.parent / entry["file"])  # absolute "file" values stay as they are
    return entries


def sice_entries(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.jpg")))
    if not files:
        raise FileNotFoundError(f"No .jpg files in SICE folder: {folder}")
    return [{"path": f, "boxes": []} for f in files]


class SignalDataset(Dataset):
    def __init__(self, entries, size=512):
        self.entries = entries
        self.size = size

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        entry = self.entries[index]
        with Image.open(entry["path"]) as image:
            image = image.convert("RGB")
            width, height = image.size
            if (width, height) != (self.size, self.size):
                image = image.resize((self.size, self.size), Image.Resampling.LANCZOS)
            array = np.asarray(image, dtype=np.float32) / 255.0
        boxes = []
        for box in entry["boxes"]:
            scaled = scale_box(box[:4], self.size / width, self.size / height,
                               self.size, self.size)
            if scaled:
                boxes.append(scaled)
        return torch.from_numpy(array.copy()).permute(2, 0, 1), boxes, entry["path"]


def collate(batch):
    images, boxes, paths = zip(*batch)
    return torch.stack(images), list(boxes), list(paths)
