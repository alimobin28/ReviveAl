import torch
import torch.nn.functional as F

from src.train.common import lsgan_d, lsgan_g


# This function measures how far the latent distribution is from a standard normal one.
# It uses the latent mean and log variance.
# It applies the KL formula to every latent value.
# It returns the average of all values.
def kl_divergence(mu, logvar):
    return (0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar)).mean()


# This function calculates the main loss of an autoencoder.
# It finds the KL loss and the L1 difference between the output and target images.
# It multiplies each by its weight and adds them, while the caller adds the GAN loss.
# It returns the total and the separate raw values for logging.
def vae_loss(recon, target, mu, logvar, alpha=10.0, kl_weight=0.01):
    kl = kl_divergence(mu, logvar)
    l1 = F.l1_loss(recon, target)
    return kl_weight * kl + alpha * l1, {"kl": kl.item(), "l1": l1.item()}


# This function calculates the loss of the latent discriminator.
# It teaches the discriminator to score real photo latents as one.
# It teaches it to score synthetic latents as zero.
# It adds the two mean squared errors.
def latent_d_loss(d_logits_r, d_logits_x):
    return (d_logits_x ** 2).mean() + ((1 - d_logits_r) ** 2).mean()


# This function calculates the encoder's loss for fooling the latent discriminator.
# It uses the opposite targets from the discriminator.
# It pushes synthetic scores toward one and real scores toward zero.
# This helps the two kinds of latents become more alike.
def latent_enc_loss(d_logits_r, d_logits_x):
    return 0.5 * ((d_logits_x - 1) ** 2).mean() + 0.5 * (d_logits_r ** 2).mean()


# This function calculates focal loss for damage detection.
# It starts with binary cross entropy for every pixel.
# It gives less importance to easy pixels and also uses a class balance weight.
# It returns the average, which helps when damaged pixels are rare.
def focal_loss(logits, target, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * target + (1 - p) * (1 - target)
    a = alpha * target + (1 - alpha) * (1 - target)
    return (a * (1 - pt) ** gamma * bce).mean()


__all__ = ["kl_divergence", "vae_loss", "latent_d_loss", "latent_enc_loss", "focal_loss", "lsgan_d", "lsgan_g"]
