import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'BDD100K_3Bulb')
OUT = os.path.join(ROOT, 'results', 'part2')
IDS = range(1, 6)
os.makedirs(OUT, exist_ok=True)


def raw_path(i):
    return os.path.join(DATA, 'raw', f'image_{i}_raw.jpg')


def enh_path(i):
    return os.path.join(DATA, 'enhanced', f'image_{i}_enhanced.png')


def out(name):
    return os.path.join(OUT, name)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)
