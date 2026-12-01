"""PyTorch tests for the loss. Skipped when PyTorch is not installed."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import metrics as m  # noqa: E402
from signal_loss import signal_loss  # noqa: E402

BOXES = [[[4, 4, 20, 28]], [[0, 0, 10, 10], [12, 12, 30, 30]]]


def batch():
    torch.manual_seed(0)
    return torch.rand(2, 3, 32, 32) * 0.5 + 0.05


@pytest.mark.parametrize("distance", ["chroma", "angular"])
def test_zero_for_identical_and_finite_gradient(distance):
    x = batch()
    y = x.clone().requires_grad_(True)
    loss = signal_loss(y, x, BOXES, distance)
    loss.backward()
    assert loss.item() < 1e-4
    assert torch.isfinite(y.grad).all()


@pytest.mark.parametrize("distance", ["chroma", "angular"])
def test_finite_on_black_boxes(distance):
    x = torch.zeros(1, 3, 16, 16)
    y = x.clone().requires_grad_(True)
    loss = signal_loss(y, x, [[[2, 2, 10, 10]]], distance)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(y.grad).all()
    assert loss.item() < 0.02


@pytest.mark.parametrize("distance", ["chroma", "angular"])
def test_brightness_invariant_but_not_colour_invariant(distance):
    x = batch()
    assert signal_loss(x * 1.7, x, BOXES, distance).item() < 1e-4
    shifted = x * torch.tensor([1.0, 1.6, 1.0]).view(1, 3, 1, 1)
    assert signal_loss(shifted, x, BOXES, distance).item() > 0.05


def test_matches_numpy_metric():
    x, y = batch(), batch().flip(-1)
    per_box = []
    for n, boxes in enumerate(BOXES):
        for x1, y1, x2, y2 in boxes:
            raw = x[n, :, y1:y2, x1:x2].permute(1, 2, 0).numpy()
            out = y[n, :, y1:y2, x1:x2].permute(1, 2, 0).numpy()
            per_box.append(m.signal_metrics(raw, out)["chroma_shift"])
    assert signal_loss(y, x, BOXES).item() == pytest.approx(np.mean(per_box), rel=1e-4)


def test_no_boxes_gives_zero_with_gradient():
    x = batch()
    y = x.clone().requires_grad_(True)
    loss = signal_loss(y, x, [[], []])
    loss.backward()
    assert loss.item() == 0


def test_baseline_losses_match_original_script():
    """The ablation baseline must be exactly the Zero-DCE++ objective."""
    import Myloss
    import model
    from train_extension import Objective

    x = batch()
    torch.manual_seed(1)
    net = model.enhance_net_nopool(1)
    enhanced, curves = net(x)
    loss, _, _ = Objective("baseline", None, 0.9)(x, enhanced, curves, BOXES)
    original = (1600 * Myloss.L_TV()(curves)
                + torch.mean(Myloss.L_spa()(enhanced, x))
                + 5 * torch.mean(Myloss.L_color()(enhanced))
                + 10 * torch.mean(Myloss.L_exp(16)(enhanced, 0.6)))
    assert loss.item() == pytest.approx(original.item(), rel=1e-6)
