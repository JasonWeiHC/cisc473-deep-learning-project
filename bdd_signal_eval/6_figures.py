import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # no display on the server
import matplotlib.pyplot as plt
from PIL import Image
from common import IDS, raw_path, enh_path, out

rows = list(csv.DictReader(open(out('bdd_results.csv'))))
cands = {c['id']: c for c in json.load(open(out('bdd_cands.json')))}
# csv gives back strings; convert whatever parses as a number
for r in rows:
    for k, v in r.items():
        try:
            r[k] = float(v)
        except ValueError:
            pass

raw = {i: Image.open(raw_path(i)).convert('RGB') for i in IDS}
enh = {i: Image.open(enh_path(i)).convert('RGB') for i in IDS}

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
INK, MUTED = '#333333', '#777777'
# colours roughly match the lamps; marker shapes too so it still reads for red/green colourblind folks
STY = {'red': dict(c='#c8323c', m='o'), 'green': dict(c='#1a8a6e', m='s'), 'ped': dict(c='#d9822b', m='^')}


def crop(im, box, pad=0.8, size=120):
    x1, y1, x2, y2 = box
    s = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    # nearest so the upscale doesn't blur the actual pixel colours we're talking about
    return im.crop((int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))).resize((size, size), Image.NEAREST)


# --- A: crop gallery, worst reds plus a couple of peds/greens for contrast
by_d = sorted(rows, key=lambda r: -r['D'])
pick = ([r for r in by_d if r['label'] == 'red'][:6] + [r for r in by_d if r['label'] == 'ped'][:2]
        + [r for r in by_d if r['label'] == 'green'][:2])
fig, ax = plt.subplots(2, len(pick), figsize=(1.45 * len(pick), 4.4), gridspec_kw=dict(hspace=0.55))
for j, r in enumerate(pick):
    box = cands[int(r['id'])]['box']
    i = int(r['img'])
    for k, (imgs, tag) in enumerate(((raw, 'raw'), (enh, 'enh'))):
        a = ax[k, j]
        a.imshow(crop(imgs[i], box))
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        pred = r[f'cls_{tag}_0.35'] if r['label'] != 'ped' else '—'
        a.set_xlabel(f"hue {r['hue_' + tag] % 360:.0f}°  S {r['sat_' + tag]:.2f}\nconf {r['conf_yolov8_' + tag]:.2f}  → {pred}",
                     fontsize=7, color=INK)
    ax[0, j].set_title(f"#{int(r['id'])} {r['label']}\nD = {r['D']:.2f}", fontsize=8, color=INK)
ax[0, 0].set_ylabel('Raw', color=INK)
ax[1, 0].set_ylabel('Zero-DCE', color=INK)
fig.suptitle('Signal crops, ranked by chromaticity shift D (fixed raw mask)', fontsize=10, color=INK, x=0.01, ha='left')
# tight_layout clipped the raw-row captions into the enhanced crops, so spacing is set by hand
fig.subplots_adjust(left=.03, right=.99, top=.84, bottom=.1, wspace=.08)
fig.savefig(out('qual_A_gallery.png'), dpi=200)
plt.close()

# --- B: rg-chromaticity drift, one arrow per light
fig, ax = plt.subplots(figsize=(5, 4.6))
for r in rows:
    i = int(r['img'])
    b = [int(round(v)) for v in cands[int(r['id'])]['box']]
    X = np.asarray(raw[i]).astype(float)[b[1]:b[3] + 1, b[0]:b[2] + 1] / 255
    Y = np.asarray(enh[i]).astype(float)[b[1]:b[3] + 1, b[0]:b[2] + 1] / 255
    m = X.max(-1) >= 0.5 * X.max(-1).max()  # same mask rule as 3_analyze.py
    p0 = (X[m] / np.maximum(X[m].sum(-1, keepdims=True), 1e-6)).mean(0)
    p1 = (Y[m] / np.maximum(Y[m].sum(-1, keepdims=True), 1e-6)).mean(0)
    st = STY[r['label']]
    ax.annotate('', xy=(p1[0], p1[1]), xytext=(p0[0], p0[1]),
                arrowprops=dict(arrowstyle='->', color=st['c'], lw=1, alpha=.7))
    ax.plot(p0[0], p0[1], st['m'], ms=6, mfc=st['c'], mec='white', mew=1)
    ax.plot(p1[0], p1[1], st['m'], ms=6, mfc='white', mec=st['c'], mew=1.2)
ax.plot(1 / 3, 1 / 3, '+', color=INK, ms=12, mew=1.5)
ax.annotate('neutral grey\n(R=G=B)', (1 / 3, 1 / 3), (-70, 14), textcoords='offset points', fontsize=8, color=MUTED)
for lab, st in STY.items():
    ax.plot([], [], st['m'], mfc=st['c'], mec='white', ms=7, label='pedestrian hand' if lab == 'ped' else lab + ' signal')
ax.plot([], [], 'o', mfc='#999', mec='white', ms=7, label='raw')
ax.plot([], [], 'o', mfc='white', mec='#999', ms=7, label='enhanced')
ax.legend(frameon=False, fontsize=8, loc='upper right')
ax.set_xlabel('r = R/(R+G+B)', color=INK)
ax.set_ylabel('g = G/(R+G+B)', color=INK)
ax.grid(alpha=.15)
ax.set_title('Chromaticity drift: raw → enhanced, per light', fontsize=10, color=INK, loc='left')
fig.tight_layout()
fig.savefig(out('qual_B_chromaticity.png'), dpi=200)
plt.close()

# --- C: red hue vs where the classifier's red band starts
red = [r for r in rows if r['label'] == 'red']


def wrap(h):  # put 350 next to 10 instead of at the far end of the axis
    return ((h + 180) % 360) - 180


fig, ax = plt.subplots(figsize=(6, 2.6))
for tag, ypos in (('raw', 1), ('enh', 0)):
    h = np.array([wrap(r['hue_' + tag]) for r in red])
    jitter = np.random.default_rng(0).uniform(-.12, .12, len(h))  # fixed seed so the figure doesn't change between runs
    ax.scatter(h, np.full_like(h, ypos) + jitter, s=22, c=STY['red']['c'] if tag == 'raw' else 'white',
               edgecolors=STY['red']['c'], lw=1.2, zorder=3)
    med = np.median(h)
    ax.plot(med, ypos, '|', color=INK, ms=22, mew=2, zorder=4)
    ax.annotate(f'median {med % 360:.0f}°', (med, ypos + .22), ha='center', fontsize=8, color=INK)
ax.axvspan(-30, 15, color='#c8323c', alpha=.07)
ax.axvline(-30, color=MUTED, ls='--', lw=1)
ax.annotate('red band starts at 330°', (-30, 1.45), (4, 0), textcoords='offset points', fontsize=8, color=MUTED)
ax.annotate('magenta ("other")', (-44, -.45), fontsize=8, color=MUTED)
ax.set_yticks([1, 0])
ax.set_yticklabels(['Raw', 'Zero-DCE'])
ax.set_ylim(-.6, 1.6)
ax.set_xticks(range(-50, 51, 10))
ax.set_xticklabels([f'{t % 360}°' for t in range(-50, 51, 10)])
ax.set_xlabel(f'Mean hue of lit lamp ({len(red)} red signals)', color=INK)
ax.grid(axis='x', alpha=.15)
ax.set_title('Red signals rotate ~21° toward magenta, across the classifier boundary', fontsize=10, color=INK, loc='left')
fig.tight_layout()
fig.savefig(out('qual_C_hue.png'), dpi=200)
plt.close()

# --- D: full frame for image 4 (most red signals in one shot)
# TODO: labels pile up at conf>=0.05, redo with only conf>=0.25 boxes or zoomed insets
fig, ax = plt.subplots(2, 1, figsize=(8, 9.2))
for a, f, tag in zip(ax, (out('bdd_det_4_raw.jpg'), out('bdd_det_4_enh.jpg')), ('Raw', 'Zero-DCE')):
    a.imshow(Image.open(f))
    a.axis('off')
    a.set_title(f'{tag}: YOLOv8x traffic-light detections (conf ≥ 0.05)', fontsize=10, color=INK, loc='left')
fig.tight_layout()
fig.savefig(out('qual_D_frame.png'), dpi=150)
plt.close()
print('ok')
