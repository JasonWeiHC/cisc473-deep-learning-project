import json
from PIL import Image, ImageDraw
from common import IDS, raw_path, enh_path, out, iou

dets = json.load(open(out('bdd_dets.json')))

# no GT boxes in this subset, so the reference set is every box either model was fairly sure about,
# on either version of the image (so we don't only keep lights the raw image favours)
cands = []
for i in IDS:
    boxes = [b for k, v in dets.items() if k.split('|')[1] == str(i) for b in v if b[4] >= 0.25]
    boxes.sort(key=lambda b: -b[4])
    keep = []
    for b in boxes:
        if all(iou(b, k) < 0.3 for k in keep):
            keep.append(b)
    cands += [dict(img=i, box=[round(x, 1) for x in b[:4]]) for b in keep]
for idx, c in enumerate(cands):
    c['id'] = idx
json.dump(cands, open(out('bdd_cands.json'), 'w'), indent=0)
print(len(cands), 'candidates')

# contact sheet (raw | enhanced) for labelling by eye
tiles = []
for c in cands:
    i = c['img']
    x1, y1, x2, y2 = c['box']
    pad = max(x2 - x1, y2 - y1) * 0.6
    bb = (int(x1 - pad), int(y1 - pad), int(x2 + pad), int(y2 + pad))
    r = Image.open(raw_path(i)).crop(bb).resize((90, int(90 * (bb[3] - bb[1]) / (bb[2] - bb[0]))))
    e = Image.open(enh_path(i)).convert('RGB').crop(bb).resize(r.size)
    t = Image.new('RGB', (200, r.size[1] + 16), 'white')
    t.paste(r, (5, 16))
    t.paste(e, (105, 16))
    ImageDraw.Draw(t).text((5, 2), f"#{c['id']} img{i}", fill='black')
    tiles.append(t)

cols = 8
h = max(t.size[1] for t in tiles)
sheet = Image.new('RGB', (cols * 205, ((len(tiles) + cols - 1) // cols) * (h + 5)), 'white')
for k, t in enumerate(tiles):
    sheet.paste(t, ((k % cols) * 205, (k // cols) * (h + 5)))
sheet.save(out('bdd_sheet.png'))
print('contact sheet saved')
