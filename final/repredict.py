# Re-apply the frozen classifiers to the saved crops of every evaluated arm (no enhancer re-run).
# Also stores the predictions of classifier seeds 2 and 3 so we can report classifier variance.
import glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
from config import RUNS, RESULTS
import classifier as clf

models = {}
for kind in ('cnn_robust', 'cnn_raw'):
    for s in (1, 2, 3):
        if os.path.exists(os.path.join(RUNS, 'classifiers', f'{kind}_s{s}.pth')):
            models[(kind, s)] = clf.load(kind, s)
print('classifiers:', sorted(models))
for p in sorted(glob.glob(os.path.join(RESULTS, 'arms', '*.json'))):
    arm_split = os.path.basename(p)[:-5]
    cp = os.path.join(RUNS, 'crops', arm_split + '.npz')
    if not os.path.exists(cp):
        continue
    d = json.load(open(p))
    x = np.load(cp)['x'].astype(np.float32) / 255
    assert len(x) == len(d['lights']), arm_split
    for (kind, s), m in models.items():
        key = kind if s == 1 else f'{kind}_s{s}'
        for l, pp in zip(d['lights'], clf.predict(m, x)):
            l[key] = int(pp)
    json.dump(d, open(p, 'w'))
    print('updated', arm_split)
