import logging

import torch
import torch.nn as nn

from src.models.pnl import PartialNonLocal
from src.models.vae import ResBlock

logger = logging.getLogger(__name__)


class MappingNetwork(nn.Module):
    # This method builds the network that maps damaged latents to clean ones.
    # It creates an input convolution, local residual blocks and an output convolution.
    # If the global option is on, it also adds a partial nonlocal block and more residual blocks.
    # It checks that the fusion method is either `mask` or `sum`.
    def __init__(self, latent_ch=64, ch=128, n_res=3, use_global=False, fusion="mask"):
        super().__init__()
        assert fusion in ("mask", "sum")
        logger.debug("Building MappingNetwork latent_ch=%d ch=%d n_res=%d use_global=%s fusion=%s", latent_ch, ch, n_res, use_global, fusion)
        self.use_global, self.fusion = use_global, fusion
        self.inp = nn.Sequential(nn.Conv2d(latent_ch, ch, 3, 1, 1), nn.ReLU(True))
        self.local = nn.Sequential(*[ResBlock(ch) for _ in range(n_res)])
        if use_global:
            self.pnl = PartialNonLocal(ch)
            self.glob = nn.Sequential(*[ResBlock(ch) for _ in range(n_res)])
        self.out = nn.Conv2d(ch, latent_ch, 3, 1, 1)

    # This method turns a damaged latent into a predicted clean latent.
    # It always runs the local branch, and runs the global branch only when enabled and a mask is given.
    # It combines the two branches using the mask or a simple average.
    # It adds the result to the input, so the network learns only the needed change.
    def forward(self, z, mask=None):
        f = self.inp(z)
        loc = self.local(f)
        if self.use_global and mask is not None:
            glob = self.glob(self.pnl(f, mask))
            fused = (1 - mask) * loc + mask * glob if self.fusion == "mask" else 0.5 * (loc + glob)
        else:
            fused = loc
        return z + self.out(fused)  # residual on the latent code
