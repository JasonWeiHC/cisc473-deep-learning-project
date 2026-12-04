# Frame-level brightness of the original Zero-DCE on a fixed subset of test frames.
# Full-resolution Zero-DCE is too slow on our CPU for all 2,427 frames, so the main evaluation scores it on
# lamp neighbourhoods only (exact). This script gives its frame-level numbers on every 100th test frame and puts
# the other arms' numbers for the same frames next to them.  python final/zerodce_frames.py
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
from config import RESULTS
from dataset import load_split, read_img, LUM
import evaluate as ev

torch.set_num_threads(int(os.environ.get('THREADS', 2)))
items = load_split('test')
idx = list(range(0, len(items), 100))
net = ev.load_enhancer('zerodce')
out = dict(frames=[items[i]['name'] for i in idx], zerodce=[])
t0 = time.time()
for i in idx:
    img = read_img(items[i]['name'])
    y = ev.enhance(net, 'zerodce', img)
    out['zerodce'].append(dict(mean_lum=float((y @ LUM).mean()), exp_err=ev.exposure_err(y), colourful=ev.colourfulness(y)))
    print(f'{len(out["zerodce"])}/{len(idx)} ({time.time() - t0:.0f}s)', flush=True)
for arm in ['raw', 'official', 'none_s1', 'sig_lam10_s1', 'none_E0.45_s1', 'lumratio']:
    p = os.path.join(RESULTS, 'arms', f'{arm}_test.json')
    if os.path.exists(p):
        im = {r['img']: r for r in json.load(open(p))['images']}
        out[arm] = [dict(mean_lum=im[n]['mean_lum'], exp_err=im[n]['exp_err'], colourful=im[n]['colourful']) for n in out['frames']]
summ = {a: {k: float(np.mean([r[k] for r in v])) for k in ('mean_lum', 'exp_err', 'colourful')} for a, v in out.items() if a != 'frames'}
out['summary'] = summ
json.dump(out, open(os.path.join(RESULTS, 'tables', 'zerodce_frames_test.json'), 'w'), indent=1)
for a, v in summ.items():
    print(a, {k: round(x, 3) for k, x in v.items()})
