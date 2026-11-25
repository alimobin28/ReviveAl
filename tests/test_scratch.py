import numpy as np
import torch
import torch.nn.functional as F

from src.eval.metrics import seg_metrics
from src.models.unet_scratch import ScratchUNet
from src.train.losses import focal_loss


def test_unet_shape():
    out = ScratchUNet(base=8)(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 1, 64, 64)


def test_focal_reduces_to_bce_when_gamma0_alpha_half():
    logits, t = torch.randn(4, 1, 8, 8), (torch.rand(4, 1, 8, 8) > 0.5).float()
    ref = F.binary_cross_entropy_with_logits(logits, t) * 0.5
    assert torch.allclose(focal_loss(logits, t, alpha=0.5, gamma=0.0), ref, atol=1e-6)


def test_focal_downweights_easy_examples():
    t = torch.ones(1, 1, 4, 4)
    easy, hard = torch.full_like(t, 5.0), torch.full_like(t, -1.0)
    assert focal_loss(easy, t) < 0.01 * focal_loss(hard, t)


def test_seg_metrics_known_values():
    g = np.array([1, 1, 0, 0])
    p = np.array([1, 0, 1, 0])
    m = seg_metrics(p, g)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5 and abs(m["iou"] - 1 / 3) < 1e-9
    assert seg_metrics(np.zeros(4), np.zeros(4))["iou"] == 0.0


def test_detector_overfits_line_mask():
    torch.manual_seed(0)
    net = ScratchUNet(base=8)
    x = torch.rand(4, 3, 64, 64) * 2 - 1
    m = torch.zeros(4, 1, 64, 64)
    m[:, :, 30:33, :] = 1
    x[:, :, 30:33, :] = 1.0  # bright scratch
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(80):
        opt.zero_grad()
        focal_loss(net(x), m).backward()
        opt.step()
    net.eval()
    assert seg_metrics((torch.sigmoid(net(x)) > 0.5).numpy(), m.numpy())["iou"] > 0.6
