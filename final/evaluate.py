# One pass over a split for one "arm" (raw / an enhancer checkpoint / a post-hoc baseline).
# Writes per-light and per-image records to results/final/arms/<arm>_<split>.json; aggregate.py turns
# those into tables. Everything that judges colour uses masks and crops computed from the RAW frame,
# so every arm is scored on exactly the same pixels.
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
from config import ZERO_DCE_PP, RUNS, RESULTS, SCALE, COLOURS, WEIGHTS
from zdce import ZeroDCEpp, ZeroDCE
from dataset import load_split, read_img, lamp_mask, LUM
import classifier as clf
import hsv_rule

EPS = 1e-6


def load_enhancer(arm):
    if arm == 'raw':
        return None
    if arm == 'zerodce':   # original Zero-DCE, released weights (inference-only baseline)
        net = ZeroDCE()
        net.load_state_dict(torch.load(os.path.join(WEIGHTS, 'zero_dce_epoch99.pth'), map_location='cpu'))
        return net.eval()
    path = ZERO_DCE_PP if arm in ('official', 'lumratio') else os.path.join(RUNS, arm, 'final.pth')
    net = ZeroDCEpp(SCALE)
    net.load_state_dict(torch.load(path, map_location='cpu'))
    return net.eval()


def enhance(net, arm, img):
    if net is None:
        return img
    with torch.no_grad():
        x = torch.from_numpy(img).permute(2, 0, 1)[None]
        y = net(x)[0][0].permute(1, 2, 0).numpy()
    if arm == 'lumratio':
        # post-hoc global colour preservation: keep the input's chromaticity everywhere and only take
        # Zero-DCE++'s luminance gain. Needs no labels; fails where the gain clips bright lamps.
        g = (y @ LUM) / (img @ LUM + 1e-4)
        y = img * g[..., None]
    return np.clip(y, 0, 1).astype(np.float32)


RF = 7   # receptive-field radius of the original Zero-DCE (seven 3x3 convs, no downsampling)


def enhance_local(net, img, boxes, pad=4):
    """Exact original-Zero-DCE output in the neighbourhood of every light, raw pixels elsewhere.
    Zero-DCE runs at full resolution with seven 3x3 convs, so an output pixel depends only on input pixels
    within 7 px. Running the net on a patch with a margin > 7 px therefore gives bit-identical values in the
    patch interior (zero padding at the image border is reproduced because the patch stops there too).
    This makes the per-lamp metrics exact at a fraction of the cost of 1280x720 inference on CPU; frame-level
    metrics and detection are not computed for this arm."""
    h, w = img.shape[:2]
    y = img.copy()
    for x1, y1, x2, y2 in boxes:
        s = max(x2 - x1, y2 - y1) * 1.3 / 2 + pad
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        a0, a1 = int(max(min(cy - s, y1) - 1, 0)), int(min(max(cy + s, y2) + 2, h))
        b0, b1 = int(max(min(cx - s, x1) - 1, 0)), int(min(max(cx + s, x2) + 2, w))
        p0, p1, q0, q1 = max(a0 - 2 * RF, 0), min(a1 + 2 * RF, h), max(b0 - 2 * RF, 0), min(b1 + 2 * RF, w)
        with torch.no_grad():
            out = net(torch.from_numpy(np.ascontiguousarray(img[p0:p1, q0:q1])).permute(2, 0, 1)[None])[0][0]
        y[a0:a1, b0:b1] = out.permute(1, 2, 0).numpy()[a0 - p0:a1 - p0, b0 - q0:b1 - q0]
    return np.clip(y, 0, 1).astype(np.float32)


def hue_deg(rgb):
    r, g, b = rgb
    mx, mn = max(rgb), min(rgb)
    if mx - mn < 1e-9:
        return np.nan
    d = mx - mn
    if mx == r:
        h = ((g - b) / d) % 6
    elif mx == g:
        h = (b - r) / d + 2
    else:
        h = (r - g) / d + 4
    return 60 * h


def sat(px):
    mx, mn = px.max(-1), px.min(-1)
    return np.where(mx > 0, (mx - mn) / np.maximum(mx, EPS), 0)


def colourfulness(y):
    # Hasler & Suesstrunk (2003) colourfulness, on a 4x downsampled frame
    y = y[::4, ::4] * 255
    rg = y[..., 0] - y[..., 1]
    yb = 0.5 * (y[..., 0] + y[..., 1]) - y[..., 2]
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def exposure_err(y):
    lum = torch.from_numpy(y @ LUM)[None, None]
    m = F.avg_pool2d(lum, 16)
    return float((m - 0.6).abs().mean())


def down4(y):
    h, w = y.shape[:2]
    return y[:h // 4 * 4, :w // 4 * 4].reshape(h // 4, 4, w // 4, 4, 3).mean((1, 3))


def ref_cache(items, split):
    # released Zero-DCE++ output for every frame, 4x area-downsampled, computed once and reused by all arms
    path = os.path.join(RUNS, f'ref_official_{split}_{len(items)}.npy')
    if os.path.exists(path):
        return np.load(path, mmap_mode='r')
    net = load_enhancer('official')
    h, w = read_img(items[0]['name']).shape[:2]       # frame size taken from the data
    out = np.zeros((len(items), h // 4, w // 4, 3), np.uint8)
    for k, it in enumerate(items):
        out[k] = np.round(down4(enhance(net, 'official', read_img(it['name']))) * 255)
    np.save(path, out)
    return np.load(path, mmap_mode='r')


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse < 1e-10 else 10 * np.log10(1 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, help="raw | official | lumratio | <run name in runs/>")
    ap.add_argument('--split', default='test')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--det', type=int, default=0, help='run YOLO traffic-light detection on the first N frames')
    ap.add_argument('--det_model', default='yolov8x.pt')
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    out_dir = os.path.join(RESULTS, 'arms'); os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{a.arm}_{a.split}.json')

    items = load_split(a.split)
    if a.limit:
        items = items[:a.limit]
    net = load_enhancer(a.arm)
    refs = ref_cache(items, a.split)            # for "how far did the global look move" metrics
    cnns = {k: clf.load(k) for k in ('cnn_raw', 'cnn_robust')
            if os.path.exists(os.path.join(RUNS, 'classifiers', f'{k}_s1.pth'))}
    rule = hsv_rule.load()
    det = None
    if a.det:
        from ultralytics import YOLO
        det = YOLO(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights', a.det_model))

    lights, images, crops = [], [], []
    t0 = time.time()
    # partial results are saved every 200 frames so a killed run resumes where it stopped
    part = os.path.join(RUNS, 'partial', f'{a.arm}_{a.split}_{len(items)}_{a.det}.pkl')
    start = 0
    if os.path.exists(part):
        import pickle
        with open(part, 'rb') as f:
            start, lights, images, crops = pickle.load(f)
        print(f'[{a.arm}] resuming at frame {start}', flush=True)
    for k, it in enumerate(items):
        if k < start:
            continue
        img = read_img(it['name'])
        local = a.arm == 'zerodce'
        y = enhance_local(net, img, [l['box'] for l in it['lights']]) if local else enhance(net, a.arm, img)
        ref = refs[k].astype(np.float32) / 255
        nonsig = np.ones(img.shape[:2], bool)
        for l in it['lights']:
            x1, y1, x2, y2 = [int(v) for v in l['box']]
            nonsig[max(0, y1):y2 + 1, max(0, x1):x2 + 1] = False
            m = lamp_mask(img, l['box'], 'emissive', 80)
            if not m.any():
                continue
            pi, py = img[m], y[m]
            ci = pi / (pi.sum(-1, keepdims=True) + EPS)
            cy = py / (py.sum(-1, keepdims=True) + EPS)
            hi, hy = hue_deg(pi.mean(0)), hue_deg(py.mean(0))
            dh = np.nan if np.isnan(hi) or np.isnan(hy) else abs((hy - hi + 180) % 360 - 180)
            lights.append(dict(img=it['name'], box=l['box'], colour=l['colour'], occluded=l.get('occluded', False), y=COLOURS.index(l['colour']),
                               short=float(min(x2 - x1, y2 - y1)), npix=int(m.sum()),
                               dc=float(np.abs(cy - ci).sum(-1).mean()), dhue=float(dh),
                               hue_raw=float(hi), hue_enh=float(hy),
                               sat_raw=float(sat(pi).mean()), sat_enh=float(sat(py).mean()),
                               clip_raw=float((pi >= 0.98).any(-1).mean()), clip_enh=float((py >= 0.98).any(-1).mean()),
                               white_enh=float((py >= 0.98).all(-1).mean()),
                               lum_raw=float((pi @ LUM).mean()), lum_enh=float((py @ LUM).mean()),
                               hsv=rule(py)))
            crops.append(clf.crop_light(y, l['box']))
        y4 = np.round(down4(y) * 255) / 255   # same quantisation as the cached reference
        H4, W4 = img.shape[0] // 4, img.shape[1] // 4
        ns4 = nonsig[:H4 * 4, :W4 * 4].reshape(H4, 4, W4, 4).all((1, 3))
        rec = dict(img=it['name'], mean_lum=float((y @ LUM).mean()), exp_err=exposure_err(y),
                   colourful=colourfulness(y),
                   psnr_vs_official=psnr(y4[ns4], ref[ns4]),
                   lum_gain_vs_official=float((y4 @ LUM).mean() / max((ref @ LUM).mean(), EPS)))
        if local:   # only lamp neighbourhoods were enhanced, so frame-level numbers would be meaningless
            rec.update({key: float('nan') for key in ('mean_lum', 'exp_err', 'colourful', 'psnr_vs_official', 'lum_gain_vs_official')})
        if det is not None and k < a.det and not local:
            r = det.predict((y * 255).astype(np.uint8)[..., ::-1], imgsz=1280, conf=0.01, classes=[9], verbose=False)[0]
            rec['det'] = [[*map(float, b), float(c)] for b, c in zip(r.boxes.xyxy.numpy(), r.boxes.conf.numpy())]
            rec['gt'] = [l['box'] for l in it['lights']]
            rec['ignore'] = it.get('ignore', [])
        images.append(rec)
        if (k + 1) % 200 == 0:
            print(f'[{a.arm}] {k + 1}/{len(items)} ({time.time() - t0:.0f}s)', flush=True)
            import pickle
            os.makedirs(os.path.dirname(part), exist_ok=True)
            with open(part + '.tmp', 'wb') as f:
                pickle.dump((k + 1, lights, images, crops), f)
            os.replace(part + '.tmp', part)

    crops = np.stack(crops)
    # keep the crops so classifiers can be (re)applied later without re-running the enhancer
    os.makedirs(os.path.join(RUNS, 'crops'), exist_ok=True)
    np.savez_compressed(os.path.join(RUNS, 'crops', f'{a.arm}_{a.split}.npz'), x=np.round(crops * 255).astype(np.uint8))
    crops = crops.astype(np.float32)
    for name, m in cnns.items():
        p = clf.predict(m, crops)
        for l, pp in zip(lights, p):
            l[name] = int(pp)
    json.dump(dict(arm=a.arm, split=a.split, n_images=len(items), lights=lights, images=images,
                   seconds=time.time() - t0), open(out_path, 'w'))
    if os.path.exists(part):
        os.remove(part)
    acc = {n: round(float(np.mean([l[n] == l['y'] for l in lights])), 3) for n in list(cnns) + ['hsv']}
    print(f'[{a.arm}] done: {len(lights)} lights, dc={np.mean([l["dc"] for l in lights]):.4f}, acc={acc}, '
          f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
