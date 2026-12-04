# Failure analysis on the test set: where do the arms still get the state wrong, and why?
# Writes results/final/tables/failure_test.json.
#   python final/failure.py --best sig_lam10
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RESULTS

ARMS = os.path.join(RESULTS, 'arms')
SIZE = [(8, 12), (12, 16), (16, 24), (24, 10_000)]
LUMB = [(0, .4), (.4, .7), (.7, 1.01)]


def seeds(group):
    if group in ('raw', 'official', 'lumratio', 'zerodce'):
        p = os.path.join(ARMS, f'{group}_test.json')
        return [p] if os.path.exists(p) else []
    return sorted(glob.glob(os.path.join(ARMS, f'{group}_s[0-9]_test.json')))


def stats(L, R):
    """L: lights of one arm; R: the raw arm's lights (same order) for raw-frame properties."""
    y = np.array([l['y'] for l in L]); p = np.array([l['cnn_robust'] for l in L])
    short = np.array([l['short'] for l in R]); sat = np.array([l['sat_raw'] for l in R])
    lum = np.array([l['lum_raw'] for l in R]); dc = np.array([l['dc'] for l in L])
    ok = p == y
    out = {}
    for lo, hi in SIZE:
        m = (short >= lo) & (short < hi)
        out[f'acc_size{lo}'] = ok[m].mean(); out[f'n_size{lo}'] = int(m.sum())
    washed = sat < 0.3            # lamp already near-white in the raw frame
    out['acc_washed'] = ok[washed].mean(); out['acc_coloured'] = ok[~washed].mean()
    out['n_washed'] = int(washed.sum()); out['frac_washed'] = washed.mean()
    for lo, hi in LUMB:
        m = (lum >= lo) & (lum < hi)
        out[f'dc_lum{int(lo * 10)}'] = dc[m].mean(); out[f'n_lum{int(lo * 10)}'] = int(m.sum())
    yl = y == 1
    out['yel_recall'] = (p[yl] == 1).mean(); out['yel_as_red'] = (p[yl] == 0).mean(); out['yel_as_green'] = (p[yl] == 2).mean()
    out['yel_precision'] = ((p == 1) & yl).sum() / max((p == 1).sum(), 1)
    out['red_as_yel'] = (p[y == 0] == 1).mean(); out['n_pred_yel_from_red'] = int(((p == 1) & (y == 0)).sum())
    out['n_err'] = int((~ok).sum())
    # raw-frame hue of the lamps (red wrapped to [-180, 180)): where red and yellow overlap
    hue = np.array([(l['hue_raw'] + 180) % 360 - 180 for l in R])
    out['n_hue_red_p75'] = float(np.nanpercentile(hue[y == 0], 75))
    out['n_hue_yel_med'] = float(np.nanmedian(hue[y == 1]))
    out['n_hue_red_as_yel_med'] = float(np.nanmedian(hue[(y == 0) & (p == 1)]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--best', required=True); a = ap.parse_args()
    R = json.load(open(os.path.join(ARMS, 'raw_test.json')))['lights']
    groups = ['raw', 'zerodce', 'official', 'none', a.best, 'lumratio']
    res = {}
    for g in groups:
        files = seeds(g)
        if not files:
            continue
        per = [stats(json.load(open(f))['lights'], R) for f in files]
        res[g] = {k: float(np.mean([s[k] for s in per])) for k in per[0]}
        res[g]['n_seeds'] = len(files)
    # annotation noise: labelled colour vs the saturated raw hue of the lamp pixels
    def hue_of(l):
        return l['hue_raw'] if l['sat_raw'] > 0.3 else np.nan
    redlike = lambda h: h < 40 or h > 300
    green = [i for i, l in enumerate(R) if l['colour'] == 'green']
    red = [i for i, l in enumerate(R) if l['colour'] == 'red']
    noise = dict(n_green=len(green), n_red=len(red),
                 n_green_redhue=sum(1 for i in green if redlike(hue_of(R[i]))),
                 n_red_greenhue=sum(1 for i in red if 90 < hue_of(R[i]) < 210))
    B = seeds('none')
    if B:
        dcb = [l['dc'] for l in json.load(open(B[0]))['lights']]
        top = sorted(green, key=lambda i: -dcb[i])[:50]
        noise['n_top50_green_redhue'] = sum(1 for i in top if redlike(R[i]['hue_raw']))
    res['noise'] = noise
    json.dump(res, open(os.path.join(RESULTS, 'tables', 'failure_test.json'), 'w'), indent=1)
    for g, m in res.items():
        print(g, {k: round(v, 3) for k, v in m.items()})


if __name__ == '__main__':
    main()
