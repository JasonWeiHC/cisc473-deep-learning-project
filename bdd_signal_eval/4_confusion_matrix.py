import csv
from common import out

rows = [r for r in csv.DictReader(open(out('bdd_results.csv'))) if r['label'] != 'ped']
cols = ['red', 'amber', 'green', 'other', 'white']

for t in ('0.25', '0.35'):
    for kind in ('raw', 'enh'):
        key = f'cls_{kind}_{t}'
        acc = sum(r[key] == r['label'] for r in rows) / len(rows)
        print(f'saturation thr {t}, {kind}: accuracy {acc:.0%}')
        print('   true\\pred ' + ' '.join(f'{c:>6s}' for c in cols))
        for g in ('red', 'green'):  # no amber signals in these 5 images
            print(f'   {g:9s} ' + ' '.join(f"{sum(r['label'] == g and r[key] == c for r in rows):6d}" for c in cols))
