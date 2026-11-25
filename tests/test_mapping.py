import torch
import torch.nn.functional as F

from src.models.mapping import MappingNetwork
from src.models.pnl import PartialNonLocal


def _mask(b=2, h=16, w=16):
    m = torch.zeros(b, 1, h, w)
    m[:, :, 4:9, 5:11] = 1
    return m


def test_pnl_unmasked_equals_standard_attention():
    torch.manual_seed(0)
    p = PartialNonLocal(16).eval()
    f = torch.randn(2, 16, 8, 8)
    out = p(f, torch.zeros(2, 1, 8, 8))
    q = p.theta(f).flatten(2).transpose(1, 2)
    k = p.phi(f).flatten(2).transpose(1, 2)
    v = p.mu(f).flatten(2).transpose(1, 2)
    ref = (torch.softmax(q @ k.transpose(1, 2), -1) @ v).transpose(1, 2).reshape(out.shape)
    assert torch.allclose(out, ref, atol=1e-5)


def test_pnl_ignores_masked_features():
    """Changing features at defect positions must not change the output at intact positions."""
    torch.manual_seed(0)
    p = PartialNonLocal(16).eval()
    m = _mask(2, 16, 16)
    f = torch.randn(2, 16, 16, 16)
    f2 = f + m * torch.randn_like(f) * 10
    a, b = p(f, m), p(f2, m)
    intact = (m == 0).expand_as(a)
    assert torch.allclose(a[intact], b[intact], atol=1e-5)
    assert not torch.allclose(a[~intact], b[~intact], atol=1e-3)  # hole positions do change (own query)


def test_pnl_matches_paper_formula():
    """Direct evaluation of eq. 7-9 with explicit loops over a tiny map."""
    torch.manual_seed(1)
    p = PartialNonLocal(8, embed=4).eval()
    f = torch.randn(1, 8, 3, 3)
    m = torch.zeros(1, 1, 3, 3)
    m[0, 0, 1, 1] = 1
    th, ph, mu = (x(f).flatten(2)[0] for x in (p.theta, p.phi, p.mu))  # [E,9],[E,9],[C,9]
    ref = torch.zeros(8, 9)
    keep = 1 - m.flatten()
    for i in range(9):
        fij = torch.exp(th[:, i] @ ph)                 # [9]
        s = keep * fij / (keep * fij).sum()
        ref[:, i] = (mu * s).sum(1)
    assert torch.allclose(p(f, m)[0].flatten(1), ref, atol=1e-5)


def test_pnl_all_masked_is_finite():
    out = PartialNonLocal(8).eval()(torch.randn(1, 8, 4, 4), torch.ones(1, 1, 4, 4))
    assert torch.isfinite(out).all() and out.abs().max() == 0


def test_mapping_shapes_and_modes():
    z, m = torch.randn(2, 64, 16, 16), _mask()
    for net in (MappingNetwork(), MappingNetwork(use_global=True), MappingNetwork(use_global=True, fusion="sum")):
        assert net(z).shape == z.shape and net(z, m).shape == z.shape


def test_fusion_keeps_intact_regions_local():
    """Mask fusion: at intact positions the global branch must not matter."""
    torch.manual_seed(0)
    net = MappingNetwork(use_global=True, n_res=1).eval()
    z, m = torch.randn(1, 64, 16, 16), _mask(1)
    out = net(z, m)
    for p in net.glob.parameters():
        p.data.add_(torch.randn_like(p) * 0.5)
    out2 = net(z, m)
    # the final 3x3 output conv mixes neighbours, so compare only positions >= 1 px away from the hole
    intact = (F.max_pool2d(m, 3, 1, 1) == 0).expand_as(out)
    assert torch.allclose(out[intact], out2[intact], atol=1e-5)
    hole = (m == 1).expand_as(out)
    assert not torch.allclose(out[hole], out2[hole], atol=1e-3)


def test_local_only_ignores_mask():
    net = MappingNetwork(use_global=False).eval()
    z = torch.randn(1, 64, 16, 16)
    assert torch.equal(net(z), net(z, _mask(1)))
