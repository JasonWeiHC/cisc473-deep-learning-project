# Builds the BDD100K night subset used in the final experiments.
#   test       = every official *val* night frame with >=1 red/yellow/green light >= MIN_SIDE px
#   train/val  = a sample of official *train* night frames (official test labels are not public)
# Labels: legacy 2018 BDD100K per-image JSON (timeofday + trafficLightColor), from the Internet
# Archive mirror (the official hosts were offline when we ran this).
import argparse, json, os, random, sys, time, zipfile, io
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA, MIN_SIDE, COLOURS

IA = 'https://archive.org/download/bdd100k'


def lights_of(j):
    out = []
    for o in j['frames'][0]['objects']:
        if o['category'] != 'traffic light' or not o.get('box2d'):
            continue
        col = o['attributes'].get('trafficLightColor')
        if col not in COLOURS:
            continue
        b = o['box2d']
        box = [b['x1'], b['y1'], b['x2'], b['y2']]
        if min(box[2] - box[0], box[3] - box[1]) < MIN_SIDE:
            continue
        out.append(dict(box=[round(v, 1) for v in box], colour=col,
                        occluded=o['attributes'].get('occluded', False),
                        truncated=o['attributes'].get('truncated', False)))
    return out


def ignore_of(j):
    # every other traffic light (no colour label, or too small): detections on these are neither TP nor FP
    out = []
    for o in j['frames'][0]['objects']:
        if o['category'] != 'traffic light' or not o.get('box2d'):
            continue
        b = o['box2d']
        box = [b['x1'], b['y1'], b['x2'], b['y2']]
        if o['attributes'].get('trafficLightColor') in COLOURS and min(box[2] - box[0], box[3] - box[1]) >= MIN_SIDE:
            continue
        out.append([round(v, 1) for v in box])
    return out


def scan(label_dir, split):
    d = os.path.join(label_dir, split)
    keep = []
    for f in sorted(os.listdir(d)):
        j = json.load(open(os.path.join(d, f)))
        if j.get('attributes', {}).get('timeofday') != 'night':
            continue
        ls = lights_of(j)
        if ls:
            keep.append(dict(name=j['name'], split=split, attrs=j['attributes'], lights=ls, ignore=ignore_of(j)))
    return keep


def fetch(item, out_dir, tries=4):
    dst = os.path.join(out_dir, item['name'] + '.jpg')
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        return True
    url = f"{IA}/bdd100k_images.zip/bdd100k/images/100k/{item['split']}/{item['name']}.jpg"
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            if data[:2] != b'\xff\xd8':  # IA sometimes hands back an html error page
                raise IOError('not a jpeg')
            with open(dst + '.part', 'wb') as f:
                f.write(data)
            os.replace(dst + '.part', dst)
            return True
        except Exception as e:
            time.sleep(2 * (k + 1))
    print('failed', item['name'])
    return False


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True, help='.../bdd100k/labels/100k (unzipped bdd100k_labels.zip)')
    ap.add_argument('--n_trainpool', type=int, default=3000)
    ap.add_argument('--val_frac', type=float, default=0.2)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--no_download', action='store_true')
    a = ap.parse_args()

    os.makedirs(os.path.join(DATA, 'images'), exist_ok=True)
    test = scan(a.labels, 'val')
    pool = scan(a.labels, 'train')
    rng = random.Random(0)
    # yellow is ~2% of lights, so keep every train frame that has one, then fill up at random
    yel = [x for x in pool if any(l['colour'] == 'yellow' for l in x['lights'])]
    rest = [x for x in pool if x not in yel]
    rng.shuffle(yel); rng.shuffle(rest)
    picked = yel[:a.n_trainpool // 2] + rest[:a.n_trainpool - min(len(yel), a.n_trainpool // 2)]
    rng.shuffle(picked)
    n_val = int(len(picked) * a.val_frac)
    splits = {'train': picked[n_val:], 'val': picked[:n_val], 'test': test}

    for k, v in splits.items():
        cnt = {c: sum(l['colour'] == c for x in v for l in x['lights']) for c in COLOURS}
        print(f'{k:5s} images={len(v):5d} lights={cnt}')
        json.dump(v, open(os.path.join(DATA, f'{k}.json'), 'w'))

    if not a.no_download:
        todo = [x for v in splits.values() for x in v]
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            ok = list(ex.map(lambda x: fetch(x, os.path.join(DATA, 'images')), todo))
        print(f'downloaded {sum(ok)}/{len(ok)} in {time.time() - t0:.0f}s')
