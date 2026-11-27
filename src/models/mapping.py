"""Latent mapping network T: Z_X -> Z_Y (CONTRACT.md: T(z, mask=None) -> z_y).

Local branch: residual blocks over the latent map (unstructured defects).
Global branch (use_global=True): partial nonlocal block + residual blocks (structured defects).
Fusion with the latent-size defect mask m (eq. 10):
    F_fuse = (1 - m) * rho_local(F) + m * rho_global(O)
With mask=None only the local branch is used. fusion="sum" is ablation variant D
(branches averaged, no mask guidance).
"""
import logging

import torch
import torch.nn as nn

from src.models.pnl import PartialNonLocal
from src.models.vae import ResBlock

logger = logging.getLogger(__name__)


class MappingNetwork(nn.Module):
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

    def forward(self, z, mask=None):
        f = self.inp(z)
        loc = self.local(f)
        if self.use_global and mask is not None:
            glob = self.glob(self.pnl(f, mask))
            fused = (1 - mask) * loc + mask * glob if self.fusion == "mask" else 0.5 * (loc + glob)
        else:
            fused = loc
        return z + self.out(fused)  # residual on the latent code
