# Zero-DCE++ (Li et al., TPAMI 2022) ported from the official repo (Li-Chongyi/Zero-DCE_extension),
# same layers / curve / losses, just without the hard-coded .cuda() calls so it trains on CPU.
# Our additions are at the bottom: the signal-chromaticity loss L_sig and the comparison losses.
import torch
import torch.nn as nn
import torch.nn.functional as F


class CSDN_Tem(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.depth_conv = nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch)
        self.point_conv = nn.Conv2d(in_ch, out_ch, 1, 1, 0)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class ZeroDCEpp(nn.Module):
    # parameter names match enhance_net_nopool so the released Epoch99.pth loads as-is
    def __init__(self, scale_factor=1):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.scale_factor = scale_factor
        nf = 32
        self.e_conv1 = CSDN_Tem(3, nf)
        self.e_conv2 = CSDN_Tem(nf, nf)
        self.e_conv3 = CSDN_Tem(nf, nf)
        self.e_conv4 = CSDN_Tem(nf, nf)
        self.e_conv5 = CSDN_Tem(nf * 2, nf)
        self.e_conv6 = CSDN_Tem(nf * 2, nf)
        self.e_conv7 = CSDN_Tem(nf * 2, 3)

    @staticmethod
    def enhance(x, a):
        # LE_n = LE_{n-1} + A * (LE_{n-1}^2 - LE_{n-1}), 8 iterations, A shared across iterations
        if not torch.is_grad_enabled():
            # same maths, in place: at 1280x720 the temporaries were most of the inference time
            x = x.clone()
            t = torch.empty_like(x)
            for _ in range(8):
                torch.sub(x, 1, out=t)
                t.mul_(x).mul_(a)
                x.add_(t)
            return x
        for _ in range(8):
            x = x + a * (x * x - x)
        return x

    def forward(self, x):
        s = self.scale_factor
        xd = x if s == 1 else F.interpolate(x, scale_factor=1 / s, mode='bilinear')
        x1 = self.relu(self.e_conv1(xd))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        a = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        if s != 1:
            # official code uses nn.UpsamplingBilinear2d, i.e. align_corners=True
            a = F.interpolate(a, size=x.shape[-2:], mode='bilinear', align_corners=True)
        return self.enhance(x, a), a


class ZeroDCE(nn.Module):
    """Original Zero-DCE (CVPR 2020): full-resolution plain convs and 8 separate curve maps, one per iteration.
    Parameter names match the official enhance_net_nopool, so the released Epoch99.pth loads as-is.
    Used only as an inference baseline."""
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        nf = 32
        self.e_conv1 = nn.Conv2d(3, nf, 3, 1, 1)
        self.e_conv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.e_conv3 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.e_conv4 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.e_conv5 = nn.Conv2d(nf * 2, nf, 3, 1, 1)
        self.e_conv6 = nn.Conv2d(nf * 2, nf, 3, 1, 1)
        self.e_conv7 = nn.Conv2d(nf * 2, 24, 3, 1, 1)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        for a in torch.split(r, 3, dim=1):
            x = x + a * (x * x - x)
        return x, r


# ---------------- official non-reference losses ----------------

def loss_color(x):
    # Gray-World: penalise differences between the image-wide channel means
    m = x.mean([2, 3], keepdim=True)
    mr, mg, mb = m[:, 0:1], m[:, 1:2], m[:, 2:3]
    drg, drb, dgb = (mr - mg) ** 2, (mr - mb) ** 2, (mb - mg) ** 2
    return torch.sqrt(drg ** 2 + drb ** 2 + dgb ** 2)


_K = torch.tensor([[[[0, 0, 0], [-1, 1, 0], [0, 0, 0]]],
                   [[[0, 0, 0], [0, 1, -1], [0, 0, 0]]],
                   [[[0, -1, 0], [0, 1, 0], [0, 0, 0]]],
                   [[[0, 0, 0], [0, 1, 0], [0, -1, 0]]]], dtype=torch.float32)


def loss_spa(org, enh):
    k = _K.to(org.device)
    op = F.avg_pool2d(org.mean(1, keepdim=True), 4)
    ep = F.avg_pool2d(enh.mean(1, keepdim=True), 4)
    d = F.conv2d(op, k, padding=1) - F.conv2d(ep, k, padding=1)
    return (d ** 2).sum(1, keepdim=True)


def loss_exp(x, e=0.6, patch=16):
    m = F.avg_pool2d(x.mean(1, keepdim=True), patch)
    return ((m - e) ** 2).mean()


def loss_tv(a):
    b, _, h, w = a.shape
    h_tv = ((a[:, :, 1:, :] - a[:, :, :-1, :]) ** 2).sum()
    w_tv = ((a[:, :, :, 1:] - a[:, :, :, :-1]) ** 2).sum()
    return 2 * (h_tv / ((h - 1) * w) + w_tv / (h * (w - 1))) / b


def zero_dce_loss(org, enh, a, e=0.6):
    # weights straight from lowlight_train.py (E = 0.6 there)
    parts = dict(tv=1600 * loss_tv(a), spa=loss_spa(org, enh).mean(),
                 col=5 * loss_color(enh).mean(), exp=10 * loss_exp(enh, e))
    return sum(parts.values()), parts


# ---------------- ours ----------------

EPS = 1e-6


def chroma(x):
    # c(x) = x / (R+G+B+eps); c(kx) == c(x) for k > 0, so brightening alone costs nothing
    return x / (x.sum(1, keepdim=True) + EPS)


def chroma_l1(org, enh):
    return (chroma(enh) - chroma(org)).abs().sum(1)                     # B,H,W


def angle(org, enh):
    # DeepUPE-style angular colour error (radians); also scale invariant
    # atan2(|a x b|, a.b) instead of acos: acos has a floor from clamping and huge gradients near 0
    cr = torch.cross(org, enh, dim=1)
    return torch.atan2(torch.sqrt((cr ** 2).sum(1) + 1e-12), (org * enh).sum(1))


def signal_loss(org, enh, w, dist='l1'):
    """w: B,H,W weights that are 1/(|B| |Omega_b|) on lamp pixels and 0 elsewhere, so that
    sum(w * d) is exactly Eq. (4): mean over boxes of the mean distance over lamp pixels.
    Images with no labelled signal have w == 0 and contribute nothing."""
    d = chroma_l1(org, enh) if dist == 'l1' else angle(org, enh)
    per_img = (w * d).flatten(1).sum(1)
    has = (w.flatten(1).sum(1) > 0).float()
    return (per_img * has).sum() / has.sum().clamp(min=1)


def global_chroma_loss(org, enh):
    # the "global colour preservation" comparison: same distance, every pixel, no labels needed
    return chroma_l1(org, enh).mean()
