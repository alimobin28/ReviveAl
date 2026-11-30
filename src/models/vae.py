import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class ResBlock(nn.Module):
    # This method builds one residual block.
    # It creates two convolutions with reflection padding.
    # Each convolution is followed by instance normalization.
    # There is a ReLU between the two convolutions.
    def __init__(self, ch):
        super().__init__()
        self.m = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3), nn.InstanceNorm2d(ch), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3), nn.InstanceNorm2d(ch))

    # This method runs the residual block.
    # It passes the input through the block layers.
    # It adds the original input back to the result.
    # This helps information and gradients move through deep networks.
    def forward(self, x):
        return x + self.m(x)


class VAEEncoder(nn.Module):
    # This method builds the VAE encoder.
    # It creates a first convolution and two downsampling convolutions.
    # It then adds several residual blocks.
    # It creates separate output layers for the latent mean and log variance.
    def __init__(self, latent_ch=64, base=64, n_res=4):
        super().__init__()
        self.body = nn.Sequential(
            nn.ReflectionPad2d(3), nn.Conv2d(3, base, 7), nn.InstanceNorm2d(base), nn.ReLU(True),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.InstanceNorm2d(base * 2), nn.ReLU(True),
            nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.InstanceNorm2d(base * 4), nn.ReLU(True),
            *[ResBlock(base * 4) for _ in range(n_res)])
        self.mu = nn.Conv2d(base * 4, latent_ch, 3, 1, 1)
        self.logvar = nn.Conv2d(base * 4, latent_ch, 3, 1, 1)

    # This method converts an image into latent values.
    # It first extracts features with the main encoder body.
    # It then calculates the mean and log variance.
    # It limits the log variance between -20 and 10 for stability.
    def forward(self, x):
        h = self.body(x)
        return self.mu(h), self.logvar(h).clamp(-20, 10)


class VAEGenerator(nn.Module):
    # This method builds the VAE generator.
    # It creates an input convolution and several residual blocks.
    # It adds two transposed convolutions to make the size bigger.
    # It ends with a seven by seven convolution and Tanh for the image output.
    def __init__(self, latent_ch=64, base=64, n_res=4):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(latent_ch, base * 4, 3, 1, 1), nn.InstanceNorm2d(base * 4), nn.ReLU(True),
            *[ResBlock(base * 4) for _ in range(n_res)],
            nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1), nn.InstanceNorm2d(base * 2), nn.ReLU(True),
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1), nn.InstanceNorm2d(base), nn.ReLU(True),
            nn.ReflectionPad2d(3), nn.Conv2d(base, 3, 7), nn.Tanh())

    # This method converts a latent representation into an image.
    # It receives the latent features.
    # It passes them through all generator layers.
    # It returns an image with values between -1 and 1.
    def forward(self, z):
        return self.body(z)


class VAE(nn.Module):
    # This method creates the full variational autoencoder.
    # It builds one encoder and one generator.
    # Both use the same latent size, base width and block count.
    # They are stored with the names `enc` and `gen`.
    def __init__(self, latent_ch=64, base=64, n_res=4):
        super().__init__()
        logger.debug("Building VAE latent_ch=%d base=%d n_res=%d", latent_ch, base, n_res)
        self.enc = VAEEncoder(latent_ch, base, n_res)
        self.gen = VAEGenerator(latent_ch, base, n_res)

    # This method encodes an image.
    # It sends the image to the encoder.
    # The encoder processes it into latent statistics.
    # It returns the latent mean and log variance.
    def encode(self, img):
        return self.enc(img)

    # This method picks a latent value using the reparameterization trick.
    # It calculates the standard deviation from the log variance.
    # It multiplies it by random noise and adds the mean.
    # This allows gradients to pass through random sampling during training.
    @staticmethod
    def sample(mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    # This method decodes a latent representation.
    # It takes the latent tensor as input.
    # It sends it to the generator.
    # It returns the generated image.
    def decode(self, z):
        return self.gen(z)

    # This method runs a full autoencoder pass.
    # It encodes the image into a mean and log variance.
    # It samples a latent value and decodes it.
    # It returns the reconstructed image, mean and log variance.
    def forward(self, img):
        mu, logvar = self.encode(img)
        return self.decode(self.sample(mu, logvar)), mu, logvar


class LatentDiscriminator(nn.Module):
    # This method builds the discriminator that checks latent features.
    # It creates four convolution layers.
    # It uses LeakyReLU, with instance normalization in the middle layers.
    # The final layer gives a map of single channel scores.
    def __init__(self, latent_ch=64, base=128):
        super().__init__()
        self.m = nn.Sequential(
            nn.Conv2d(latent_ch, base, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.InstanceNorm2d(base * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 2, base * 2, 3, 1, 1), nn.InstanceNorm2d(base * 2), nn.LeakyReLU(0.2, True),
            nn.Conv2d(base * 2, 1, 3, 1, 1))

    # This method judges where a latent representation comes from.
    # It passes the latent features through the discriminator layers.
    # In training, it learns to separate real photo latents from synthetic ones.
    # It returns a score map, not just one value.
    def forward(self, z):
        return self.m(z)
