import json, csv
import numpy as np
from PIL import Image
from scipy.stats import spearmanr, mannwhitneyu
from common import raw_path, enh_path, out, iou

dets = json.load(open(out('bdd_dets.json')))
cands = json.load(open(out('bdd_cands.json')))

# labelled by eye from bdd_sheet.png (ids from 2_candidates.py); anything not listed is a lit red signal
# TODO: swap these for the official BDD100K traffic light colour labels once we run on the bigger split
GREEN = [0, 5, 8, 10, 48, 50, 51]
PED = [7, 12, 15, 23, 36, 38]
DROP = [1, 9, 13, 19, 20, 31]  # unlit, or not actually a signal
EPS = 1e-6


def get_label(idx):
    if idx in DROP:
        return None
    if idx in GREEN:
        return 'green'
    if idx in PED:
        return 'ped'
    return 'red'


def chi(z):
    return z / np.maximum(z.sum(-1, keepdims=True), EPS)


def hsv(z):
    mx, mn = z.max(-1), z.min(-1)
    d = mx - mn + 1e-9
    r, g, b = z[..., 0], z[..., 1], z[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    return h, np.where(mx > 0, d / np.maximum(mx, EPS), 0), mx


def px_label(h, s, smin):
    if s < smin:
        return 'white'
    if h >= 330 or h < 15:  # red wraps around 0
        return 'red'
    if h < 50:
        return 'amber'
    if 90 <= h < 200:
        return 'green'
    return 'other'


def classify(px, smin):
    h, s, _ = hsv(px)
    votes = [px_label(a, b, smin) for a, b in zip(h, s)]
    # white pixels sit out the vote, otherwise the blown-out core of every lamp wins
    col = [v for v in votes if v != 'white']
    if not col:
        return 'white'
    keys, cnt = np.unique(col, return_counts=True)
    return keys[np.argmax(cnt)]


cache = {}
rows = []
for c in cands:
    lab = get_label(c['id'])
    if lab is None:
        continue
    i = c['img']
    if i not in cache:
        cache[i] = (np.asarray(Image.open(raw_path(i)).convert('RGB')).astype(float) / 255,
                    np.asarray(Image.open(enh_path(i)).convert('RGB')).astype(float) / 255)
    raw, enh = cache[i]
    x1, y1, x2, y2 = [int(round(v)) for v in c['box']]
    X = raw[y1:y2 + 1, x1:x2 + 1]
    Y = enh[y1:y2 + 1, x1:x2 + 1]

    # mask from the raw crop only, same pixels get reused on the enhanced one
    v = X.max(-1)
    m = v >= 0.5 * v.max()
    x, y = X[m], Y[m]
    _, sx, _ = hsv(x)
    _, sy, _ = hsv(y)

    row = dict(id=c['id'], img=i, label=lab, npix=int(m.sum()),
               D=np.abs(chi(y) - chi(x)).sum(-1).mean(),
               sat_raw=sx.mean(), sat_enh=sy.mean(),
               # hue of the mean colour, per-pixel hue is too noisy on these small lamps
               hue_raw=hsv(x.mean(0, keepdims=True))[0][0], hue_enh=hsv(y.mean(0, keepdims=True))[0][0],
               any_raw=(x >= .95).any(-1).mean(), any_enh=(y >= .95).any(-1).mean(),
               all_raw=(x >= .95).all(-1).mean(), all_enh=(y >= .95).all(-1).mean())
    for smin in (0.25, 0.35):
        row[f'cls_raw_{smin}'] = classify(x, smin)
        row[f'cls_enh_{smin}'] = classify(y, smin)
    for w in ('yolov8x.pt', 'yolo11x.pt'):
        for kind in ('raw', 'enh'):
            # best overlapping box, 0 if nothing matched even at 0.05
            row[f'conf_{w[:6]}_{kind}'] = max([b[4] for b in dets[f'{w}|{i}|{kind}'] if iou(b, c['box']) >= 0.3], default=0.0)
    rows.append(row)

with open(out('bdd_results.csv'), 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys())
    wr.writeheader()
    for r in rows:
        wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def col(key, sub=rows):
    return np.array([r[key] for r in sub])


print('N lights', len(rows), {l: sum(r['label'] == l for r in rows) for l in ('red', 'green', 'ped')})

print('\n== Colour (mean over lights)')
for grp in ('red', 'green', 'ped', 'all'):
    s = [r for r in rows if grp == 'all' or r['label'] == grp]
    d = col('D', s)
    print(f"{grp:5s} n={len(s):2d} D={d.mean():.3f} (median {np.median(d):.3f}, max {d.max():.3f}) "
          f"sat {col('sat_raw', s).mean():.2f}->{col('sat_enh', s).mean():.2f}  "
          f"any>=.95 {col('any_raw', s).mean():.2f}->{col('any_enh', s).mean():.2f}  "
          f"all>=.95 {col('all_raw', s).mean():.2f}->{col('all_enh', s).mean():.2f}")

veh = [r for r in rows if r['label'] != 'ped']  # COCO has no ped-signal notion, keep them out of det/cls
print('\n== Detection (vehicle signals, n=%d)' % len(veh))
for m in ('yolov8', 'yolo11'):
    a, b = col(f'conf_{m}_raw', veh), col(f'conf_{m}_enh', veh)
    print(f"{m}: recall@0.25 {np.mean(a >= .25):.0%}->{np.mean(b >= .25):.0%}  recall@0.05 {np.mean(a > 0):.0%}->{np.mean(b > 0):.0%}  "
          f"mean conf {a.mean():.3f}->{b.mean():.3f}  conf dropped on {np.mean(b < a):.0%} of lights")
    for grp in ('red', 'green'):
        s = [r for r in veh if r['label'] == grp]
        a, b = col(f'conf_{m}_raw', s), col(f'conf_{m}_enh', s)
        print(f"   {grp}: mean conf {a.mean():.3f}->{b.mean():.3f}, recall@0.25 {np.mean(a >= .25):.0%}->{np.mean(b >= .25):.0%}")

print('\n== Classification (vehicle signals, HSV rule)')
for smin in (0.25, 0.35):
    ok_raw = col(f'cls_raw_{smin}', veh) == col('label', veh)
    ok_enh = col(f'cls_enh_{smin}', veh) == col('label', veh)
    print(f"sat thr {smin}: accuracy {ok_raw.mean():.0%}->{ok_enh.mean():.0%}  "
          f"flipped (right->wrong) {np.sum(ok_raw & ~ok_enh)}  fixed {np.sum(~ok_raw & ok_enh)}")
    for grp in ('red', 'green'):
        s = [r for r in veh if r['label'] == grp]
        a = col(f'cls_raw_{smin}', s) == grp
        b = col(f'cls_enh_{smin}', s) == grp
        wrong = [(r['id'], str(r[f'cls_enh_{smin}'])) for r in s if r[f'cls_enh_{smin}'] != grp]
        print(f"   {grp}: {a.mean():.0%}->{b.mean():.0%}  enhanced errors: {wrong}")

print('\n== Hue shift (mean hue of mask, degrees)')
for grp in ('red', 'green', 'ped'):
    s = [r for r in rows if r['label'] == grp]
    d = ((col('hue_enh', s) - col('hue_raw', s) + 180) % 360) - 180  # wrap so 355 -> 5 counts as +10
    print(f"{grp}: mean shift {d.mean():+.1f}°  range [{d.min():+.0f},{d.max():+.0f}]")

print('\n== Does D predict degradation? (Spearman, vehicle signals)')
dv = col('D', veh)
for m in ('yolov8', 'yolo11'):
    rho, p = spearmanr(dv, col(f'conf_{m}_enh', veh) - col(f'conf_{m}_raw', veh))
    print(f"D vs conf change ({m}): rho={rho:+.2f} p={p:.3f}")
ok = col('cls_enh_0.35', veh) == col('label', veh)
msg = f"D for correctly vs wrongly classified (thr .35): {dv[ok].mean():.3f} vs {dv[~ok].mean():.3f}"
if ok.sum() and (~ok).sum():
    msg += f", Mann-Whitney p={mannwhitneyu(dv[~ok], dv[ok], alternative='greater')[1]:.3f}"
print(msg)
print(f"D vs saturation loss: rho={spearmanr(dv, col('sat_raw', veh) - col('sat_enh', veh))[0]:+.2f}")
