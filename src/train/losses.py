"""Loss terms from the paper (eq. 2-6)."""
import torch
import torch.nn.functional as F

from src.train.common import lsgan_d, lsgan_g


def kl_divergence(mu, logvar):
    """KL(N(mu, sigma^2) || N(0, I)), averaged over all latent elements."""
    return (0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar)).mean()


def vae_loss(recon, target, mu, logvar, alpha=10.0, kl_weight=0.01):
    """KL + alpha * l1 (the GAN term is added by the caller). Returns (total, parts).
    The paper gives no KL weight; kl_weight is our choice (configs/base.yaml)."""
    kl = kl_divergence(mu, logvar)
    l1 = F.l1_loss(recon, target)
    return kl_weight * kl + alpha * l1, {"kl": kl.item(), "l1": l1.item()}


def latent_d_loss(d_logits_r, d_logits_x):
    """Eq. 3: D outputs 1 for real-photo latents and 0 for synthetic latents (LSGAN)."""
    return (d_logits_x ** 2).mean() + ((1 - d_logits_r) ** 2).mean()


def latent_enc_loss(d_logits_r, d_logits_x):
    """Encoder tries to fool D: labels flipped so R and X latents become indistinguishable."""
    return 0.5 * ((d_logits_x - 1) ** 2).mean() + 0.5 * (d_logits_r ** 2).mean()


def focal_loss(logits, target, alpha=0.25, gamma=2.0):
    """Binary focal loss (Lin et al.), mean over pixels. target in {0,1}, same shape as logits."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * target + (1 - p) * (1 - target)
    a = alpha * target + (1 - alpha) * (1 - target)
    return (a * (1 - pt) ** gamma * bce).mean()


__all__ = ["kl_divergence", "vae_loss", "latent_d_loss", "latent_enc_loss", "focal_loss", "lsgan_d", "lsgan_g"]
