# Figures -> results/final/figures/*.png
#   python final/figures.py --best sig_lam10
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
from config import RESULTS, COLOURS, SCALE
from dataset import load_split, read_img
import evaluate as ev

FIG = os.path.join(RESULTS, 'figures')
INK, MUTED = '#333333', '#777777'
# arm colours (identity), plus marker shapes so it still reads without colour
ARM_STY = {'raw': dict(c='#6b6b6b', m='o', label='Raw'),
           'official': dict(c='#b07aa1', m='D', label='Zero-DCE++ (released)'),
           'none': dict(c='#e15759', m='s', label='Zero-DCE++ (fine-tuned, λ=0)'),
           'best': dict(c='#4e79a7', m='^', label='+ L_signal (ours)')}
LIGHT_C = {'red': '#c8323c', 'yellow': '#d9a21b', 'green': '#1a8a6e'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})


def summary():
    return json.load(open(os.path.join(RESULTS, 'tables', 'summary_test.json')))['summary']


def arm_json(arm, split='test'):
    return json.load(open(os.path.join(RESULTS, 'arms', f'{arm}_{split}.json')))


def fig_tradeoff(S, lams):
    groups = ['none'] + [f'sig_lam{l:g}' for l in lams]
    xs = [0] + list(lams)
    xpos = np.arange(len(xs))
    panels = [('cnn_robust_macro_f1', 'State macro-F1 (CNN-robust)', 100),
              ('dc', 'Lamp chromaticity shift Δc', 1),
              ('mean_lum', 'Mean luminance of output', 1),
              ('psnr_vs_official', 'PSNR vs released Zero-DCE++\n(non-signal pixels, dB)', 1)]
    fig, axs = plt.subplots(1, 4, figsize=(12, 2.8))
    for ax, (k, title, mul) in zip(axs, panels):
        m = np.array([S[g][k][0] for g in groups]) * mul
        s = np.array([S[g][k][1] for g in groups]) * mul
        ax.errorbar(xpos, m, yerr=s, color=ARM_STY['best']['c'], marker='o', ms=5, lw=2, capsize=3)
        if k in S.get('raw', {}):
            ax.axhline(S['raw'][k][0] * mul, color=ARM_STY['raw']['c'], ls='--', lw=1)
            ax.annotate('raw', (xpos[-1], S['raw'][k][0] * mul), fontsize=7, color=MUTED, ha='right', va='bottom')
        ax.set_xticks(xpos); ax.set_xticklabels([f'{x:g}' for x in xs])
        ax.set_xlabel('λ_signal'); ax.set_title(title, fontsize=9, loc='left', color=INK)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Effect of the L_signal weight (BDD100K night test, mean ± std over 3 seeds)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'tradeoff_lambda.png'), dpi=200); plt.close(fig)


def fig_control(S, lams, best):
    """Is L_signal better than just enhancing less? Every arm placed by its mean output luminance (x) against
    colour shift and state macro-F1 (y). The baseline's own brightness curve comes from lowering its exposure
    target E (lambda=0); if L_signal only darkened the image it would sit on that curve."""
    base = [g for g in ['none', 'none_E0.5', 'none_E0.45'] if g in S]
    sig = ['none'] + [f'sig_lam{l:g}' for l in lams if f'sig_lam{l:g}' in S]
    var = [(g, lab, m) for g, lab, m in [(best.replace('sig_', 'sig_box_'), 'whole-box mask', 'v'),
                                         (best.replace('sig_', 'angle_'), 'angular loss', 'P'),
                                         (best.replace('sig_', 'global_'), 'global chroma loss', 'X'),
                                         ('lumratio', 'post-hoc lum. ratio', '*')] if g in S]
    panels = [('dc', 'Lamp chromaticity shift Δc (lower is better)', 1),
              ('cnn_robust_macro_f1', 'State macro-F1, CNN-robust (%)', 100),
              ('det_ap50', 'Traffic-light AP@0.5, YOLOv8x (%)', 100)]
    panels = [p for p in panels if any(p[0] in S[g] for g in sig)]
    fig, axs = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.3))
    axs = np.atleast_1d(axs)
    for ax, (k, title, mul) in zip(axs, panels):
        def pts(gs):
            gs = [g for g in gs if k in S[g] and not np.isnan(S[g][k][0])]
            return gs, np.array([S[g]['mean_lum'][0] for g in gs]), np.array([S[g][k][0] for g in gs]) * mul, \
                np.array([S[g][k][1] for g in gs]) * mul
        g, x, y, e = pts(sig)
        ax.errorbar(x, y, yerr=e, color=ARM_STY['best']['c'], marker='^', lw=1.8, capsize=2, label='λ_signal sweep (0→50)')
        for gi, xi, yi in zip(g, x, y):
            if gi != 'none':
                ax.annotate(gi.replace('sig_lam', 'λ='), (xi, yi), fontsize=7, color=ARM_STY['best']['c'],
                            xytext=(4, 3), textcoords='offset points')
        g, x, y, e = pts(base)
        if len(g) > 1:
            o = np.argsort(x)
            ax.errorbar(x[o], y[o], yerr=e[o], color=ARM_STY['none']['c'], marker='s', lw=1.8, capsize=2,
                        label='λ=0, exposure target E=0.6/0.5/0.45')
        for gname, st in [('official', ARM_STY['official']), ('raw', ARM_STY['raw'])]:
            if gname in S and k in S[gname]:
                ax.plot(S[gname]['mean_lum'][0], S[gname][k][0] * mul, st['m'], color=st['c'], ms=7, ls='none', label=st['label'])
        for gname, lab, m in var:
            if k in S[gname]:
                ax.plot(S[gname]['mean_lum'][0], S[gname][k][0] * mul, m, color='#59a14f', ms=7, ls='none', label=lab)
        ax.set_xlabel('mean output luminance (brighter →)'); ax.set_title(title, fontsize=9, loc='left')
        ax.grid(alpha=.2)
    h, l = axs[1].get_legend_handles_labels() if len(axs) > 1 else axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc='lower center', ncol=4)
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(os.path.join(FIG, 'brightness_control.png'), dpi=200); plt.close(fig)


def fig_confusion(S, best):
    arms = [('raw', 'Raw'), ('none', 'Zero-DCE++ (λ=0)'), (best, '+ L_signal (ours)')]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (g, title) in zip(axs, arms):
        cm = np.array(S[g]['cnn_robust_confusion'])[:, :3]
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f'{100 * norm[i, j]:.1f}%\n({cm[i, j]:.0f})', ha='center', va='center', fontsize=7.5,
                        color='white' if norm[i, j] > .6 else INK)
        ax.set_xticks(range(3)); ax.set_xticklabels(COLOURS); ax.set_yticks(range(3)); ax.set_yticklabels(COLOURS)
        ax.set_xlabel('predicted'); ax.set_ylabel('true')
        ax.set_title(title, fontsize=9, loc='left')
    fig.suptitle('State confusion, frozen CNN-robust classifier (row-normalised; mean counts over seeds)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'confusion.png'), dpi=200); plt.close(fig)


def fig_hue(best):
    arms = [('none_s1', 'Zero-DCE++ (λ=0)', ARM_STY['none']), (f'{best}_s1', '+ L_signal (ours)', ARM_STY['best'])]
    data = {a: arm_json(a)['lights'] for a, _, _ in arms}
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.8), sharey=False)
    for ax, col in zip(axs, COLOURS):
        for a, lab, st in arms:
            L = [l for l in data[a] if l['colour'] == col and not np.isnan(l['hue_raw']) and not np.isnan(l['hue_enh'])]
            d = np.array([((l['hue_enh'] - l['hue_raw'] + 180) % 360) - 180 for l in L])
            ax.hist(d, bins=np.arange(-60, 61, 3), histtype='step', lw=1.8, color=st['c'], label=lab, density=True)
        ax.axvline(0, color=MUTED, lw=1, ls=':')
        ax.set_title(f'{col} signals', fontsize=9, loc='left', color=LIGHT_C[col])
        ax.set_xlabel('signed hue shift of lamp (°, enhanced − raw)')
    axs[0].set_ylabel('density'); axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'hue_shift.png'), dpi=200); plt.close(fig)


def fig_chroma(best, n=120, seed=0):
    rng = np.random.default_rng(seed)
    arms = [('none_s1', 'Zero-DCE++ (λ=0)'), (f'{best}_s1', '+ L_signal (ours)')]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    for ax, (a, title) in zip(axs, arms):
        L = arm_json(a)['lights']
        idx = rng.permutation(len(L))[:n] if a.startswith('none') else idx_keep
        if a.startswith('none'):
            idx_keep = idx
        items = {it['name']: it for it in load_split('test')}
        net = ev.load_enhancer(a)
        cache = {}
        for i in idx:
            l = L[i]
            if l['img'] not in cache:
                img = read_img(l['img']); cache = {l['img']: (img, ev.enhance(net, a, img))}
            img, y = cache[l['img']]
            box = l['box']
            m = ev.lamp_mask(img, box, 'emissive', 80)
            ci = (img[m] / (img[m].sum(-1, keepdims=True) + 1e-6)).mean(0)
            cy = (y[m] / (y[m].sum(-1, keepdims=True) + 1e-6)).mean(0)
            c = LIGHT_C[l['colour']]
            ax.annotate('', xy=(cy[0], cy[1]), xytext=(ci[0], ci[1]), arrowprops=dict(arrowstyle='->', color=c, lw=.8, alpha=.6))
            ax.plot(ci[0], ci[1], 'o', ms=3, color=c)
        ax.plot(1 / 3, 1 / 3, '+', color=INK, ms=12, mew=1.5)
        ax.set_title(title, fontsize=9, loc='left'); ax.set_xlabel('r = R/(R+G+B)')
        ax.grid(alpha=.15)
    axs[0].set_ylabel('g = G/(R+G+B)')
    fig.suptitle(f'Lamp chromaticity, raw (dot) → enhanced (arrow head), {n} random test lights; + = grey', x=0.01, ha='left', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'chromaticity_drift.png'), dpi=200); plt.close(fig)


def fig_gallery(best, per_class=3):
    arms = [('raw', 'Raw'), ('official', 'Released'), ('none_s1', 'λ=0'), (f'{best}_s1', 'L_signal')]
    nets = {a: ev.load_enhancer(a) for a, _ in arms}
    B = arm_json('none_s1')['lights']
    items = {it['name']: it for it in load_split('test')}
    # most-damaged lights under the baseline, per colour, among reasonably sized ones
    pick = []
    for col in COLOURS:
        L = sorted([(i, l) for i, l in enumerate(B) if l['colour'] == col and l['short'] >= 14], key=lambda t: -t[1]['dc'])
        pick += L[:per_class]
    fig, axs = plt.subplots(len(arms), len(pick), figsize=(1.25 * len(pick), 1.45 * len(arms)))
    for j, (i, l) in enumerate(pick):
        img = read_img(l['img'])
        box = l['box']
        x1, y1, x2, y2 = box; s = max(x2 - x1, y2 - y1) * 1.8; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        sl = (slice(int(max(cy - s / 2, 0)), int(cy + s / 2)), slice(int(max(cx - s / 2, 0)), int(cx + s / 2)))
        for r, (a, lab) in enumerate(arms):
            y = ev.enhance(nets[a], a.split('_s')[0] if a in ('raw', 'official') else a, img)
            ax = axs[r, j]; ax.imshow(y[sl], interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
        axs[0, j].set_title(l['colour'], fontsize=8, color=LIGHT_C[l['colour']])
    fig.suptitle('Test lights most damaged by fine-tuned Zero-DCE++ (λ=0), per colour, and the same lights with L_signal', x=0.01, ha='left', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'gallery.png'), dpi=200); plt.close(fig)


def fig_size(best):
    arms = [('raw', ARM_STY['raw']), ('none_s1', ARM_STY['none']), (f'{best}_s1', ARM_STY['best'])]
    bins = [8, 12, 16, 24, 1000]
    fig, ax = plt.subplots(figsize=(5, 3))
    for a, st in arms:
        L = arm_json(a)['lights']
        accs = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sub = [l for l in L if lo <= l['short'] < hi]
            accs.append(100 * np.mean([l['cnn_robust'] == l['y'] for l in sub]))
        ax.plot(range(len(accs)), accs, marker=st['m'], color=st['c'], label=st['label'], lw=2)
    ax.set_xticks(range(len(bins) - 1)); ax.set_xticklabels(['8–12', '12–16', '16–24', '≥24'])
    ax.set_xlabel('light size (short side, px)'); ax.set_ylabel('state accuracy (%)')
    ax.legend(frameon=False, fontsize=8); ax.grid(axis='y', alpha=.2)
    ax.set_title('Accuracy by light size (seed 1)', fontsize=9, loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'acc_by_size.png'), dpi=200); plt.close(fig)


def fig_frame(best, name=None):
    items = load_split('test')
    it = next(x for x in items if x['name'] == name) if name else max(items, key=lambda x: len(x['lights']))
    img = read_img(it['name'])
    arms = [('raw', 'Raw'), ('none_s1', 'Zero-DCE++ fine-tuned (λ=0)'), (f'{best}_s1', '+ L_signal (ours)')]
    fig, axs = plt.subplots(1, 3, figsize=(13, 2.6))
    for ax, (a, lab) in zip(axs, arms):
        y = ev.enhance(ev.load_enhancer(a), a, img)
        ax.imshow(y); ax.axis('off'); ax.set_title(lab, fontsize=9, loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'frame.png'), dpi=150); plt.close(fig)
    return it['name']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--best', required=True, help='group name of the selected L_signal arm, e.g. sig_lam10')
    ap.add_argument('--lams', default='1,5,10,50')
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    S = summary()
    fig_tradeoff(S, [float(x) for x in a.lams.split(',')])
    fig_control(S, [float(x) for x in a.lams.split(',')], a.best)
    fig_confusion(S, a.best)
    fig_hue(a.best)
    fig_size(a.best)
    fig_gallery(a.best)
    fig_chroma(a.best)
    print('frame:', fig_frame(a.best))
