"""Traffic-light state classifiers. Each is called as classifier(image, box) -> class index."""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from metrics import hsv_classify

CROP_SIZE = 64
MARGIN = 0.10
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class HSVClassifier:
    def __call__(self, image, box):
        x1, y1, x2, y2 = box[:4]
        return hsv_classify(image[y1:y2, x1:x2])


def prepare_crop(image, box):
    """Float (H, W, 3) image -> uint8 square crop with a small margin, as the CNN sees it."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box[:4]
    mx, my = round((x2 - x1) * MARGIN), round((y2 - y1) * MARGIN)
    crop = image[max(0, y1 - my):min(height, y2 + my), max(0, x1 - mx):min(width, x2 + mx)]
    h, w = crop.shape[:2]
    side = max(h, w)
    square = np.zeros((side, side, 3), dtype=np.uint8)  # pad, so the shape is not distorted
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = (np.clip(crop, 0, 1) * 255).round().astype(np.uint8)
    resized = Image.fromarray(square).resize((CROP_SIZE, CROP_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(resized)


def to_input(crops, device):
    """uint8 (N, S, S, 3) -> normalised (N, 3, S, S)."""
    x = torch.from_numpy(np.array(crops, dtype=np.float32) / 255.0).permute(0, 3, 1, 2)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return ((x - mean) / std).to(device)


def build_net(pretrained):
    from torchvision.models import ResNet18_Weights, resnet18
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, 3)
    return net


class CNNClassifier:
    def __init__(self, checkpoint, device):
        self.device = device
        self.net = build_net(pretrained=False).to(device)
        self.net.load_state_dict(torch.load(checkpoint, map_location=device))
        self.net.eval()

    def __call__(self, image, box):
        with torch.inference_mode():
            logits = self.net(to_input([prepare_crop(image, box)], self.device))
        return int(logits.argmax(dim=1).item())
