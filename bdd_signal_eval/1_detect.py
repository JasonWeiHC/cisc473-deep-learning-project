import json
from ultralytics import YOLO
from common import IDS, raw_path, enh_path, out

dets = {}
for w in ('yolov8x.pt', 'yolo11x.pt'):
    model = YOLO(w)
    for i in IDS:
        for kind, f in (('raw', raw_path(i)), ('enh', enh_path(i))):
            # keep everything down to 0.05 so later steps can pick their own threshold
            res = model.predict(f, imgsz=1280, conf=0.05, classes=[9], verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy()
            conf = res.boxes.conf.cpu().numpy()
            dets[f'{w}|{i}|{kind}'] = [[*map(float, b), float(c)] for b, c in zip(boxes, conf)]
            if w == 'yolov8x.pt':  # one set of annotated images is enough
                res.save(filename=out(f'bdd_det_{i}_{kind}.jpg'))

json.dump(dets, open(out('bdd_dets.json'), 'w'))
for k, v in dets.items():
    print(k, 'boxes:', len(v), ' conf>=0.25:', sum(c >= .25 for *_, c in v))
