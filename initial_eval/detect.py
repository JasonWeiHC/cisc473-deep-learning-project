# run split_panels.py first; weights download into the cwd on first run
import os, sys
from ultralytics import YOLO
from common import OUT, LIGHTS, LEFT

pts = {n: (x - LEFT[0], y - LEFT[1]) for n, (x, y) in LIGHTS.items()}
models = sys.argv[1:] or ['yolov8x.pt', 'yolo11x.pt']

for w in models:
    model = YOLO(w)
    for sz in (640, 1280):
        print(f'== {w} imgsz={sz}')
        for f in ('panel_raw.png', 'panel_enh.png'):
            # conf=0.05 on purpose, these lights are tiny and barely clear 0.25 even on the raw panel
            res = model.predict(os.path.join(OUT, f), imgsz=sz, conf=0.05, classes=[9], verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy()
            conf = res.boxes.conf.cpu().numpy()
            line = []
            for n, (x, y) in pts.items():
                # 4px slack since the hand-picked centres can sit just outside a tight box
                hits = [c for (x1, y1, x2, y2), c in zip(boxes, conf) if x1 - 4 <= x <= x2 + 4 and y1 - 4 <= y <= y2 + 4]
                short = n.split('(')[0].strip()
                line.append(f'{short}:{max(hits):.2f}' if hits else f'{short}:--')
            print(f"  {f:14s} total={len(conf):2d} (conf>=.25: {(conf >= .25).sum():2d})  " + '  '.join(line))
            res.save(filename=os.path.join(OUT, f"det_{w.split('.')[0]}_{sz}_{f}"))
