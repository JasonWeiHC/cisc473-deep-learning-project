import csv
import numpy as np
from common import out

rows = [r for r in csv.DictReader(open(out('bdd_results.csv'))) if r['label'] != 'ped']
red = [r for r in rows if r['label'] == 'red']
hr = np.array([float(r['hue_raw']) for r in red])
he = np.array([float(r['hue_enh']) for r in red])


def wrap(h):  # map to [-180, 180) so reds near 0/360 don't split in two
    return ((h + 180) % 360) - 180


print('red hue raw: median %.0f, range [%.0f,%.0f]' % (np.median(wrap(hr)) % 360, wrap(hr).min(), wrap(hr).max()))
print('red hue enh: median %.0f, range [%.0f,%.0f]' % (np.median(wrap(he)) % 360, wrap(he).min(), wrap(he).max()))

# the 98% -> 32% drop looked suspicious, check how much it depends on where red starts
for lo in (330, 320, 310, 300):
    print(f'red band starting at {lo} deg: raw {np.mean((hr >= lo) | (hr < 15)):.0%}  enh {np.mean((he >= lo) | (he < 15)):.0%}')

# nearest-prototype has no "other" bucket, so it shows the best case for a colour-only rule
protos = {'red': 0, 'amber': 40, 'green': 165}
for kind in ('raw', 'enh'):
    hits = [min(protos, key=lambda k: abs(wrap(float(r['hue_' + kind]) - protos[k]))) == r['label'] for r in rows]
    print(f'nearest-prototype accuracy {kind}: {np.mean(hits):.0%}')
