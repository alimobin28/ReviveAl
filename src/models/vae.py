"""VAE1 / VAE2 and the latent discriminator (CONTRACT.md: image [B,3,256,256] -> latent [B,64,64,64]).

VAE1 (shared by real r and synthetic x) and VAE2 (clean y) use the same architecture,
only the training data differs.
"""
import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.m = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3), nn.InstanceNorm2d(ch), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3), nn.InstanceNorm2d(ch))

    def forward(self, x):
        return x + self.m(x)


class VAEEncoder(nn.Module):
    def __init__(self, latent_ch=64, base=64, n_res=4):
        super().__init__()
        self.body = nn.Sequential(
            nn.ReflectionPad2d(3), nn.Conv2d(3, base, 7), nn.InstanceNorm2d(base), nn.ReLU(True),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.InstanceNorm2d(base * 2), nn.ReLU(True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.InstanceNorm2d(base * 4), nn.ReLU(True),
            *[ResBlock(base * 4) for _ in range(n_res)])
        self.mu = nn.Conv2d(base * 4, latent_ch, 3, 1, 1)
        self.logvar = nn.Conv2d(base * 4, latent_ch, 3, 1, 1)

    def forward(self, x):
        h = self.body(x)
        return self.mu(h), self.logvar(h).clamp(-20, 10)


class VAEGenerator(nn.Module):
    def __init__(self, latent_ch=64, base=64, n_res=4):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(latent_ch, base * 4, 3, 1, 1), nn.InstanceNorm2d(base * 4), nn.ReLU(True),
            *[ResBlock(base * 4) for _ in range(n_res)],
            nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1), nn.InstanceNorm2d(base * 2), nn.ReLU(True),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1), nn.InstanceNorm2d(base), nn.ReLU(True),
            nn.ReflectionPad2d(3), nn.Conv2d(base, 3, 7), nn.Tanh())

    def forward(self, z):
        return self.body(z)


class VAE(nn.Module):
    def __init__(self, latent_ch=64, base=64, n_res=4):
        super().__init__()
        logger.debug("Building VAE latent_ch=%d base=%d n_res=%d", latent_ch, base, n_res)
        self.enc = VAEEncoder(latent_ch, base, n_res)
        self.gen = VAEGenerator(latent_ch, base, n_res)

    def encode(self, img):
        return self.enc(img)

    @staticmethod
    def sample(mu, logvar):
        """Reparameterization trick."""
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z):
        return self.gen(z)

    def forward(self, img):
        mu, logvar = self.encode(img)
        return self.decode(self.sample(mu, logvar)), mu, logvar


class LatentDiscriminator(nn.Module):
    """D_R,X: patch discriminator over latent maps [B,C,h,w] -> logits."""

    def __init__(self, latent_ch=64, base=128):
        super().__init__()
        self.m = nn.Sequential(
            nn.Conv2d(latent_ch, base, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.InstanceNorm2d(base * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 2, base * 2, 3, 1, 1), nn.InstanceNorm2d(base * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 2, 1, 3, 1, 1))

    def forward(self, z):
        return self.m(z)
