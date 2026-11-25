import torch

from src.models.pix2pix import PatchDiscriminator, UNetGenerator


def test_generator_shape():
    g = UNetGenerator().eval()
    out = g(torch.randn(2, 3, 256, 256))
    assert out.shape == (2, 3, 256, 256) and out.abs().max() <= 1


def test_discriminator_shape():
    d = PatchDiscriminator()
    out, feats = d(torch.randn(2, 6, 256, 256), return_feats=True)
    assert out.shape[1] == 1 and out.shape[-1] > 1 and len(feats) == 4


def test_overfit_one_batch():
    torch.manual_seed(0)
    g = UNetGenerator(num_downs=6)
    x = torch.rand(2, 3, 64, 64) * 2 - 1
    opt = torch.optim.Adam(g.parameters(), 2e-3)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = (g(x) - x).abs().mean()
        loss.backward()
        opt.step()
        first = first or loss.item()
    assert loss.item() < first * 0.5
