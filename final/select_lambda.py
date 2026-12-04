# Pick lambda_sig on the VALIDATION split (never on test): highest mean val macro-F1 of the frozen
# CNN-robust classifier over seeds, among the lambdas that still enhance at least as much as the released
# Zero-DCE++ (val mean luminance >= the released model's). Ties (within 0.1 pt) go to the smaller lambda.
# The brightness constraint was added after the sweep showed that a large lambda collapses the curves to the
# identity: the raw frame is trivially colour-perfect, but it is not an enhancement.
# Needs results/final/arms/<run>_val.json for every sweep run (evaluate.py --split val).
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RESULTS, SEEDS
from aggregate import arm_metrics

LAMS = [1, 5, 10, 50]


def main():
    rows = {}
    for lam in [0] + LAMS:
        f1, dc, lum = [], [], []
        for s in SEEDS:
            arm = f'none_s{s}' if lam == 0 else f'sig_lam{lam:g}_s{s}'
            p = os.path.join(RESULTS, 'arms', f'{arm}_val.json')
            if not os.path.exists(p):
                continue
            m = arm_metrics(json.load(open(p)))
            f1.append(m['cnn_robust_macro_f1']); dc.append(m['dc']); lum.append(m['mean_lum'])
        if f1:
            rows[lam] = dict(macro_f1=float(np.mean(f1)), macro_f1_std=float(np.std(f1)), dc=float(np.mean(dc)),
                             mean_lum=float(np.mean(lum)), n=len(f1))
    ref = arm_metrics(json.load(open(os.path.join(RESULTS, 'arms', 'official_val.json'))))['mean_lum']
    for v in rows.values():
        v['enhances'] = bool(v['mean_lum'] >= ref)
    cands = {k: v for k, v in rows.items() if k > 0 and v['enhances']}
    top = max(v['macro_f1'] for v in cands.values())
    best = min(k for k, v in cands.items() if v['macro_f1'] >= top - 0.001)
    out = dict(selected_lambda=best, criterion='max mean val macro-F1 (CNN-robust) s.t. val mean luminance >= released Zero-DCE++; ties -> smaller lambda',
               official_mean_lum=ref, rows=rows)
    os.makedirs(os.path.join(RESULTS, 'tables'), exist_ok=True)
    json.dump(out, open(os.path.join(RESULTS, 'tables', 'lambda_selection_val.json'), 'w'), indent=1)
    for k, v in rows.items():
        print(f"lam={k:<3} val macro-F1 {100 * v['macro_f1']:.2f} ± {100 * v['macro_f1_std']:.2f}  dc {v['dc']:.4f}  lum {v['mean_lum']:.3f}  (n={v['n']}){'' if v['enhances'] else '  [no enhancement: excluded]'}")
    print(f'released model val mean luminance {ref:.3f}; selected lambda: {best}')


if __name__ == '__main__':
    main()
