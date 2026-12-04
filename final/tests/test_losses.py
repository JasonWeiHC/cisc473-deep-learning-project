# quick sanity checks for the port and for L_sig; run: python final/tests/test_losses.py
import os, sys, importlib.util
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'data'))
from config import ZERO_DCE_PP
from zdce import ZeroDCEpp, chroma, signal_loss, global_chroma_loss, angle
from dataset import weight_map, lamp_mask

torch.manual_seed(0)


def test_scale_invariance():
    x = torch.rand(2, 3, 16, 16) * 0.5 + 0.05
    assert torch.allclose(chroma(x), chroma(3.7 * x), atol=1e-5)
    w = torch.zeros(2, 16, 16); w[:, 4:8, 4:8] = 1 / 16
    assert signal_loss(x, 1.9 * x, w).item() < 1e-5            # brighter, same colour -> ~0
    assert signal_loss(x, 1.9 * x, w, 'angle').item() < 1e-3


def test_saturated_lamp_is_penalised():
    red = torch.zeros(1, 3, 8, 8); red[:, 0] = 0.8; red[:, 1] = 0.1; red[:, 2] = 0.1
    white = torch.ones_like(red)                                # every channel clipped
    w = torch.full((1, 8, 8), 1 / 64)
    l = signal_loss(red, white, w).item()
    # c(red) = (.8,.1,.1), c(white) = (1/3,1/3,1/3) -> L1 = 2*(0.8-1/3) = 0.933
    assert abs(l - 2 * (0.8 - 1 / 3)) < 1e-3, l


def test_no_signal_gives_zero():
    x = torch.rand(2, 3, 8, 8)
    assert signal_loss(x, torch.rand(2, 3, 8, 8), torch.zeros(2, 8, 8)).item() == 0


def test_weight_map_matches_eq4():
    img = np.random.rand(40, 60, 3).astype(np.float32) * 0.2
    img[10:20, 10:14] = [0.9, 0.2, 0.1]
    lights = [dict(box=[8, 8, 16, 22]), dict(box=[30, 5, 40, 30])]
    w = weight_map(img, lights)
    assert abs(w.sum() - 1) < 1e-5                              # each box contributes 1/|B|
    m = lamp_mask(img, lights[0]['box'])
    assert m[10:20, 10:14].all()                                # bright lamp pixels are in Omega
    # brute-force Eq. (4) vs the weight-map version
    y = np.clip(img * np.random.uniform(0.5, 3, img.shape), 0, 1).astype(np.float32)
    ci = img / (img.sum(-1, keepdims=True) + 1e-6); cy = y / (y.sum(-1, keepdims=True) + 1e-6)
    d = np.abs(cy - ci).sum(-1)
    ref = np.mean([d[lamp_mask(img, l['box'])].mean() for l in lights])
    got = signal_loss(torch.from_numpy(img).permute(2, 0, 1)[None], torch.from_numpy(y).permute(2, 0, 1)[None],
                      torch.from_numpy(w)[None]).item()
    assert abs(ref - got) < 1e-4, (ref, got)


def test_port_matches_official():
    off = '/home/user/li-chongyi/zero-dce_extension/Zero-DCE++/model.py'
    if not os.path.exists(off):
        print('  (official repo not cloned, skipping)'); return
    spec = importlib.util.spec_from_file_location('offmodel', off); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = mod.enhance_net_nopool(8); a.load_state_dict(torch.load(ZERO_DCE_PP, map_location='cpu')); a.eval()
    b = ZeroDCEpp(8); b.load_state_dict(torch.load(ZERO_DCE_PP, map_location='cpu')); b.eval()
    x = torch.rand(1, 3, 72, 128) * 0.3
    with torch.no_grad():
        assert torch.allclose(a(x)[0], b(x)[0], atol=1e-5)


def test_inplace_inference_matches_autograd_path():
    n = ZeroDCEpp(8); n.load_state_dict(torch.load(ZERO_DCE_PP, map_location='cpu'))
    x = torch.rand(1, 3, 72, 128) * 0.3
    a = n(x)[0]
    with torch.no_grad():
        b = n(x)[0]
    assert torch.allclose(a, b, atol=1e-6)


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok', k)


def test_zerodce_local_matches_full_frame():
    # per-lamp patches must reproduce full-frame original Zero-DCE exactly (receptive field 7 px)
    import evaluate as ev
    from zdce import ZeroDCE
    torch.manual_seed(0)
    net = ZeroDCE().eval()
    img = torch.rand(96, 160, 3).numpy().astype(np.float32) * 0.3
    boxes = [[10, 20, 18, 40], [140, 0, 159, 30], [60, 50, 70, 60]]
    with torch.no_grad():
        full = net(torch.from_numpy(img).permute(2, 0, 1)[None])[0][0].permute(1, 2, 0).clamp(0, 1).numpy()
    loc = ev.enhance_local(net, img, boxes)
    for x1, y1, x2, y2 in boxes:
        assert np.allclose(loc[y1:y2 + 1, x1:x2 + 1], full[y1:y2 + 1, x1:x2 + 1], atol=1e-5)
