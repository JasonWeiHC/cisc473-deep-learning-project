# The hand-written HSV state classifier, now with its thresholds tuned on RAW validation lamps only
# (the midterm used fixed thresholds picked by eye). Per-pixel label from hue, low-saturation pixels
# abstain, majority vote among the rest; a lamp with no coloured pixel is called "white" (always wrong).
import itertools, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
from config import RUNS, COLOURS

WHITE = 3
GRID = dict(red_lo=[320, 330, 340], yel_hi=[55, 70, 85], grn_lo=[85, 100], sat_min=[0.15, 0.25, 0.35])
DEFAULT = dict(red_lo=330, yel_hi=70, grn_lo=100, sat_min=0.25)


def classify(px, red_lo, yel_hi, grn_lo, sat_min):
    mx, mn = px.max(-1), px.min(-1)
    d = mx - mn + 1e-9
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    s = np.where(mx > 0, d / np.maximum(mx, 1e-9), 0)
    ok = s >= sat_min
    red = ok & ((h >= red_lo) | (h < 15))
    yel = ok & (h >= 15) & (h < yel_hi)
    grn = ok & (h >= grn_lo) & (h < 210)
    votes = np.array([red.sum(), yel.sum(), grn.sum()])
    return WHITE if votes.sum() == 0 else int(votes.argmax())


def load():
    p = os.path.join(RUNS, 'classifiers', 'hsv_rule.json')
    cfg = json.load(open(p))['best'] if os.path.exists(p) else DEFAULT
    return lambda px: classify(px, **cfg)


if __name__ == '__main__':
    from dataset import load_split, read_img, lamp_mask
    from classifier import macro_f1
    lamps, ys = [], []
    for it in load_split('val'):
        img = read_img(it['name'])
        for l in it['lights']:
            m = lamp_mask(img, l['box'], 'emissive', 80)
            if m.any():
                lamps.append(img[m]); ys.append(COLOURS.index(l['colour']))
    ys = np.array(ys)
    best, res = None, []
    for vals in itertools.product(*GRID.values()):
        cfg = dict(zip(GRID, vals))
        p = np.array([classify(px, **cfg) for px in lamps])
        f1 = macro_f1(ys, p)
        res.append(dict(cfg=cfg, macro_f1=f1, acc=float(np.mean(p == ys))))
        if best is None or f1 > best[1]:
            best = (cfg, f1)
    os.makedirs(os.path.join(RUNS, 'classifiers'), exist_ok=True)
    json.dump(dict(best=best[0], best_val_macro_f1=best[1], grid=res),
              open(os.path.join(RUNS, 'classifiers', 'hsv_rule.json'), 'w'), indent=1)
    print('best', best)
