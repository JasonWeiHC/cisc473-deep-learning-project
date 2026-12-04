# Turns results/final/arms/*.json into the tables in results/final/tables/ (markdown + csv + json).
# Trainable arms are reported as mean +- std over seeds; raw / official / lumratio are deterministic.
import glob, json, os, re, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RESULTS, COLOURS

ARMS = os.path.join(RESULTS, 'arms')
TAB = os.path.join(RESULTS, 'tables')
CLS = ['cnn_robust', 'cnn_raw', 'hsv']


def load(split):
    out = {}
    for p in sorted(glob.glob(os.path.join(ARMS, f'*_{split}.json'))):
        arm = os.path.basename(p)[:-len(f'_{split}.json')]
        out[arm] = json.load(open(p))
    return out


def group_of(arm):
    # 'sig_lam10_s2' -> ('sig_lam10', 2); 'raw' -> ('raw', None)
    m = re.match(r'(.*)_s(\d+)$', arm)
    return (m.group(1), int(m.group(2))) if m else (arm, None)


# ---------------- metrics ----------------

def f1s(y, p, n=3):
    out = []
    for c in range(n):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        out.append(2 * tp / max(2 * tp + fp + fn, 1))
    return out


def confusion(y, p, ncol=4):
    m = np.zeros((3, ncol), int)
    for a, b in zip(y, p):
        m[a, min(b, ncol - 1)] += 1
    return m


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def det_ap(images, thr=0.5):
    """AP@0.5 for 'traffic light' with ignore regions (lights with no colour label or < MIN_SIDE px):
    a detection that only matches an ignore box is dropped instead of counted as a false positive."""
    recs, n_gt = [], 0
    for im in images:
        if 'det' not in im:
            continue
        gt, ign = im['gt'], im['ignore']
        n_gt += len(gt)
        used = [False] * len(gt)
        for d in sorted(im['det'], key=lambda d: -d[4]):
            best, bj = 0, -1
            for j, g in enumerate(gt):
                o = iou(d, g)
                if o > best and not used[j]:
                    best, bj = o, j
            if best >= thr:
                used[bj] = True
                recs.append((d[4], 1))
            elif any(iou(d, g) >= thr for g in ign):
                continue
            else:
                recs.append((d[4], 0))
    if n_gt == 0:
        return None
    recs.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in recs]); fp = np.cumsum([1 - r[1] for r in recs])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1)
    # COCO-style 101-point interpolated AP
    ap = np.mean([prec[rec >= t].max() if np.any(rec >= t) else 0 for t in np.linspace(0, 1, 101)])
    at = [r for r in recs if r[0] >= 0.25]
    r25 = sum(r[1] for r in at) / n_gt
    p25 = sum(r[1] for r in at) / max(len(at), 1)
    return dict(ap50=float(ap), recall_at_025=float(r25), precision_at_025=float(p25), n_gt=n_gt)


def _img_recs(im, thr=0.5):
    # per-image greedy matching, same rules as det_ap; returns [(score, tp)], n_gt
    gt, ign = im['gt'], im['ignore']
    used, recs = [False] * len(gt), []
    for d in sorted(im['det'], key=lambda d: -d[4]):
        best, bj = 0, -1
        for j, g in enumerate(gt):
            o = iou(d, g)
            if o > best and not used[j]:
                best, bj = o, j
        if best >= thr:
            used[bj] = True; recs.append((d[4], 1))
        elif not any(iou(d, g) >= thr for g in ign):
            recs.append((d[4], 0))
    return recs, len(gt)


def _ap(recs, n_gt):
    recs = sorted(recs, key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in recs]); fp = np.cumsum([1 - r[1] for r in recs])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1)
    return np.mean([prec[rec >= t].max() if np.any(rec >= t) else 0 for t in np.linspace(0, 1, 101)])


def bootstrap_ap(data, ga, gb, n=1000, seed=0):
    """Paired frame bootstrap of AP@0.5(gb) - AP@0.5(ga) on the detection subset, averaged over seed pairs."""
    A = sorted(a for a in data if group_of(a)[0] == ga and 'det' in data[a]['images'][0])
    B = sorted(b for b in data if group_of(b)[0] == gb and 'det' in data[b]['images'][0])
    pairs = [(a, b) for b in B for a in A if group_of(a)[1] in (None, group_of(b)[1])]
    if not pairs:
        return None
    R = {a: [_img_recs(im) for im in data[a]['images'] if 'det' in im] for pr in pairs for a in pr}
    m = len(next(iter(R.values())))
    def ap(a, idx):
        return _ap([r for j in idx for r in R[a][j][0]], sum(R[a][j][1] for j in idx))
    full = np.arange(m)
    point = np.mean([ap(b, full) - ap(a, full) for a, b in pairs])
    rng = np.random.default_rng(seed)
    diffs = [np.mean([ap(b, idx) - ap(a, idx) for a, b in pairs]) for idx in (rng.integers(0, m, m) for _ in range(n))]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(a=ga, b=gb, key='det_ap50', diff=float(point), lo=float(lo), hi=float(hi),
                p_le0=float(np.mean(np.array(diffs) <= 0)), n_pairs=len(pairs), n=n)


def arm_metrics(d):
    L = d['lights']; I = d['images']
    y = np.array([l['y'] for l in L])
    m = dict(n_lights=len(L), n_images=len(I))
    for k in ('dc', 'dhue', 'clip_enh', 'white_enh', 'sat_enh', 'lum_enh'):
        m[k] = float(np.nanmean([l[k] for l in L]))
    for c, name in enumerate(COLOURS):
        sub = [l for l in L if l['y'] == c]
        m[f'dc_{name}'] = float(np.mean([l['dc'] for l in sub])) if sub else np.nan
        m[f'dhue_{name}'] = float(np.nanmean([l['dhue'] for l in sub])) if sub else np.nan
        m[f'clip_{name}'] = float(np.mean([l['clip_enh'] for l in sub])) if sub else np.nan
    for k in [c for c in CLS if c in L[0]]:
        p = np.array([l[k] for l in L])
        f = f1s(y, p)
        m[f'{k}_acc'] = float(np.mean(p == y))
        m[f'{k}_macro_f1'] = float(np.mean(f))
        for c, name in enumerate(COLOURS):
            m[f'{k}_f1_{name}'] = float(f[c])
            m[f'{k}_recall_{name}'] = float(np.mean(p[y == c] == c)) if np.any(y == c) else np.nan
        m[f'{k}_confusion'] = confusion(y, p).tolist()
    for k in ('mean_lum', 'exp_err', 'colourful', 'psnr_vs_official', 'lum_gain_vs_official'):
        m[k] = float(np.mean([im[k] for im in I]))
    det = det_ap(I)
    if det:
        m.update({f'det_{k}': v for k, v in det.items()})
    return m


def bootstrap_diff(da, db, key='cnn_robust', n=2000, seed=0):
    """Paired cluster bootstrap over images: CI of macro-F1(b) - macro-F1(a) on the same lights."""
    rng = np.random.default_rng(seed)
    by_img = defaultdict(list)
    for i, (la, lb) in enumerate(zip(da['lights'], db['lights'])):
        by_img[la['img']].append((la['y'], la[key], lb[key]))
    groups = list(by_img.values())
    diffs = []
    for _ in range(n):
        pick = [groups[j] for j in rng.integers(0, len(groups), len(groups))]
        flat = [t for g in pick for t in g]
        y = np.array([t[0] for t in flat]); pa = np.array([t[1] for t in flat]); pb = np.array([t[2] for t in flat])
        diffs.append(np.mean(f1s(y, pb)) - np.mean(f1s(y, pa)))
    y = np.array([l['y'] for l in da['lights']])
    point = np.mean(f1s(y, np.array([l[key] for l in db['lights']]))) - np.mean(f1s(y, np.array([l[key] for l in da['lights']])))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(diff=float(point), lo=float(lo), hi=float(hi), p_le0=float(np.mean(np.array(diffs) <= 0)))


def _macro_f1(y, p):
    tp = np.array([np.sum((p == c) & (y == c)) for c in range(3)])
    fp = np.array([np.sum((p == c) & (y != c)) for c in range(3)])
    fn = np.array([np.sum((p != c) & (y == c)) for c in range(3)])
    return np.mean(2 * tp / np.maximum(2 * tp + fp + fn, 1))


def bootstrap_groups(data, ga, gb, key='cnn_robust', n=2000, seed=0):
    """Paired cluster bootstrap over test frames for macro-F1(gb) - macro-F1(ga).
    Seeds are paired (seed s of gb with seed s of ga); a deterministic arm (raw, official) is paired with every
    seed. Each resample draws frames with replacement and the difference is averaged over the seed pairs, so the
    interval covers frame sampling; the seed spread is reported separately as the std in the tables."""
    def arms(g):
        return sorted(a for a in data if group_of(a)[0] == g)
    A, B = arms(ga), arms(gb)
    if not A or not B:
        return None
    pairs = [(a, b) for b in B for a in A if group_of(a)[1] in (None, group_of(b)[1])] or [(a, b) for a in A for b in B]
    ref = data[pairs[0][0]]['lights']
    y = np.array([l['y'] for l in ref])
    img = np.array([l['img'] for l in ref])
    for a, b in pairs:   # every arm is evaluated on the same lights in the same order
        assert [l['img'] for l in data[a]['lights']] == list(img) and [l['img'] for l in data[b]['lights']] == list(img)
    P = {a: np.array([l[key] for l in data[a]['lights']]) for pr in pairs for a in pr}
    _, inv = np.unique(img, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    point = np.mean([_macro_f1(y, P[b]) - _macro_f1(y, P[a]) for a, b in pairs])
    diffs = []
    for _ in range(n):
        idx = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        diffs.append(np.mean([_macro_f1(y[idx], P[b][idx]) - _macro_f1(y[idx], P[a][idx]) for a, b in pairs]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(a=ga, b=gb, key=key, diff=float(point), lo=float(lo), hi=float(hi),
                p_le0=float(np.mean(np.array(diffs) <= 0)), n_pairs=len(pairs), n=n)


def mean_std(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return np.nan, np.nan
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def summarise(split):
    data = load(split)
    per_arm = {a: arm_metrics(d) for a, d in data.items()}
    groups = defaultdict(dict)
    for a, m in per_arm.items():
        g, s = group_of(a)
        groups[g][s] = m
    summary = {}
    for g, seeds in groups.items():
        keys = [k for k, v in next(iter(seeds.values())).items() if isinstance(v, (int, float))]
        keys = sorted({k for m in seeds.values() for k, v in m.items() if isinstance(v, (int, float))})
        summary[g] = {k: mean_std([m.get(k) for m in seeds.values()]) for k in keys}   # det: seed 1 only
        summary[g]['n_seeds'] = len([s for s in seeds if s is not None]) or 1
        for k in [c for c in CLS if f'{c}_confusion' in next(iter(seeds.values()))]:   # mean counts over seeds
            summary[g][f'{k}_confusion'] = np.mean([m[f'{k}_confusion'] for m in seeds.values()], 0).tolist()
    return data, per_arm, summary


def fmt(ms, nd=3, pct=False):
    m, s = ms
    if m is None or np.isnan(m):
        return '–'
    if pct:
        m, s = 100 * m, 100 * s
        nd = 1
    return f'{m:.{nd}f}' if s == 0 or np.isnan(s) else f'{m:.{nd}f} ± {s:.{nd}f}'


if __name__ == '__main__':
    split = sys.argv[1] if len(sys.argv) > 1 else 'test'
    os.makedirs(TAB, exist_ok=True)
    data, per_arm, summary = summarise(split)
    json.dump(dict(per_arm=per_arm, summary=summary), open(os.path.join(TAB, f'summary_{split}.json'), 'w'), indent=1)

    cols = [('dc', 'Δc lamp', 3, False), ('dhue', 'hue shift (°)', 1, False), ('clip_enh', 'clip %', 1, True),
            ('cnn_robust_acc', 'acc (CNN-rob)', 1, True), ('cnn_robust_macro_f1', 'macro-F1 (CNN-rob)', 1, True),
            ('cnn_raw_macro_f1', 'macro-F1 (CNN-raw)', 1, True), ('hsv_macro_f1', 'macro-F1 (HSV)', 1, True),
            ('mean_lum', 'mean lum', 3, False), ('exp_err', 'exp. err', 3, False),
            ('psnr_vs_official', 'PSNR vs Z-DCE++', 1, False), ('det_ap50', 'TL AP@0.5', 1, True)]
    lines = ['| arm | seeds | ' + ' | '.join(c[1] for c in cols) + ' |', '|' + '---|' * (len(cols) + 2)]
    for g in sorted(summary, key=lambda g: (g not in ('raw', 'official', 'lumratio'), g)):
        s = summary[g]
        lines.append(f'| {g} | {s["n_seeds"]} | ' + ' | '.join(fmt(s.get(k, (np.nan, np.nan)), nd, p) for k, _, nd, p in cols) + ' |')
    open(os.path.join(TAB, f'main_{split}.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))

    if split == 'test':
        best = json.load(open(os.path.join(TAB, 'lambda_selection_val.json')))['selected_lambda']
        C = f'sig_lam{best:g}'
        comps = [('none', C), ('official', C), ('raw', C), ('none_E0.45', C), ('raw', 'official'), ('raw', 'none'),
                 ('raw', 'zerodce'), ('zerodce', C), ('official', 'zerodce'), ('lumratio', C), ('raw', 'lumratio'),
                 (C, C.replace('sig_', 'sig_box_')), (C, C.replace('sig_', 'angle_')), (C, C.replace('sig_', 'global_'))]
        boot = []
        for ga, gb in comps:
            for key in ('cnn_robust', 'cnn_raw', 'hsv'):
                r = bootstrap_groups(data, ga, gb, key)
                if r:
                    boot.append(r)
                    print(f"bootstrap {gb} - {ga} [{key}]: {100 * r['diff']:+.2f} pt  95% CI [{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}]")
            r = bootstrap_ap(data, ga, gb)
            if r:
                boot.append(r)
                print(f"bootstrap {gb} - {ga} [AP50]: {100 * r['diff']:+.2f} pt  95% CI [{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}]")
        json.dump(boot, open(os.path.join(TAB, f'bootstrap_{split}.json'), 'w'), indent=1)

    # per class
    pc = ['| arm | ' + ' | '.join(f'{k} {c}' for k in ('Δc', 'recall', 'F1') for c in COLOURS) + ' |', '|' + '---|' * 10]
    for g in sorted(summary):
        s = summary[g]
        row = [fmt(s[f'dc_{c}']) for c in COLOURS] + [fmt(s[f'cnn_robust_recall_{c}'], pct=True) for c in COLOURS] + \
              [fmt(s[f'cnn_robust_f1_{c}'], pct=True) for c in COLOURS]
        pc.append(f'| {g} | ' + ' | '.join(row) + ' |')
    open(os.path.join(TAB, f'per_class_{split}.md'), 'w').write('\n'.join(pc) + '\n')
    print('\n'.join(pc))
