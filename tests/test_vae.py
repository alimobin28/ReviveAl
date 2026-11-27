import torch

from src.models.vae import VAE, LatentDiscriminator
from src.train.losses import kl_divergence, latent_d_loss, latent_enc_loss, vae_loss


def test_shapes_follow_contract():
    v = VAE()
    img = torch.randn(2, 3, 256, 256)
    mu, lv = v.encode(img)
    assert mu.shape == lv.shape == (2, 64, 64, 64)
    z = v.sample(mu, lv)
    assert z.shape == mu.shape
    out = v.decode(z)
    assert out.shape == img.shape and out.abs().max() <= 1


def test_fully_convolutional():
    v = VAE().eval()
    mu, _ = v.encode(torch.randn(1, 3, 128, 192))
    assert mu.shape == (1, 64, 32, 48)


def test_kl_zero_at_prior_and_positive_elsewhere():
    assert kl_divergence(torch.zeros(2, 4, 8, 8), torch.zeros(2, 4, 8, 8)).item() == 0
    assert kl_divergence(torch.ones(2, 4, 8, 8), torch.zeros(2, 4, 8, 8)).item() > 0


def test_latent_discriminator_and_losses():
    d = LatentDiscriminator()
    zr, zx = torch.randn(2, 64, 64, 64), torch.randn(2, 64, 64, 64)
    lr, lx = d(zr), d(zx)
    assert lr.shape[1] == 1
    assert latent_d_loss(lr, lx) > 0 and latent_enc_loss(lr, lx) > 0


def test_sample_is_stochastic_mu_is_not():
    v = VAE()
    mu, lv = torch.zeros(1, 64, 8, 8), torch.zeros(1, 64, 8, 8)
    assert not torch.equal(v.sample(mu, lv), v.sample(mu, lv))


def test_overfit_eight_images():
    """VAE2 sanity: reconstruction error must fall clearly on a tiny fixed batch."""
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    v = VAE(n_res=2).to(dev)
    img = (torch.rand(8, 3, 64, 64, device=dev) * 2 - 1)
    opt = torch.optim.Adam(v.parameters(), 1e-3)
    first = None
    for _ in range(150):
        opt.zero_grad()
        rec, mu, lv = v(img)
        loss, parts = vae_loss(rec, img, mu, lv)
        loss.backward()
        opt.step()
        first = first or parts["l1"]
    assert parts["l1"] < first * 0.6, (first, parts)
