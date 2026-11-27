"""Pix2Pix baseline (ablation variant A): U-Net generator + conditional PatchGAN."""
import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class _Down(nn.Module):
    def __init__(self, cin, cout, norm=True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not norm)]
        if norm:
            layers.append(nn.BatchNorm2d(cout))
        layers.append(nn.LeakyReLU(0.2, True))
        self.m = nn.Sequential(*layers)

    def forward(self, x):
        return self.m(x)


class _Up(nn.Module):
    def __init__(self, cin, cout, dropout=False):
        super().__init__()
        layers = [nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False), nn.BatchNorm2d(cout)]
        if dropout:
            layers.append(nn.Dropout(0.5))
        layers.append(nn.ReLU(True))
        self.m = nn.Sequential(*layers)

    def forward(self, x, skip):
        return torch.cat([self.m(x), skip], 1)


class UNetGenerator(nn.Module):
    """num_downs=8 for 256x256 input (bottleneck 1x1). Input must be divisible by 2**num_downs."""

    def __init__(self, in_ch=3, out_ch=3, base=64, num_downs=8):
        super().__init__()
        logger.debug("Building UNetGenerator base=%d num_downs=%d", base, num_downs)
        ch = [min(base * 2 ** i, 512) for i in range(num_downs)]
        self.downs = nn.ModuleList([_Down(in_ch, ch[0], norm=False)] +
                                   [_Down(ch[i - 1], ch[i], norm=(i != num_downs - 1)) for i in range(1, num_downs)])
        ups = []
        for i in range(num_downs - 1, 0, -1):
            cin = ch[i] if i == num_downs - 1 else ch[i] * 2
            ups.append(_Up(cin, ch[i - 1], dropout=(num_downs - 1 - i) < 3))
        self.ups = nn.ModuleList(ups)
        self.out = nn.Sequential(nn.ConvTranspose2d(ch[0] * 2, out_ch, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
        skips.pop()  # bottleneck feeds the first up block directly
        for u in self.ups:
            x = u(x, skips.pop())
        return self.out(x)


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN. forward(x, return_feats=True) also returns the intermediate feature maps
    (used for feature matching in the mapping stage)."""

    def __init__(self, in_ch=6, base=64, n_layers=3):
        super().__init__()
        blocks = [nn.Sequential(nn.Conv2d(in_ch, base, 4, 2, 1), nn.LeakyReLU(0.2, True))]
        c = base
        for _ in range(1, n_layers):
            blocks.append(nn.Sequential(nn.Conv2d(c, min(c * 2, 512), 4, 2, 1, bias=False),
                                        nn.BatchNorm2d(min(c * 2, 512)), nn.LeakyReLU(0.2, True)))
            c = min(c * 2, 512)
        blocks.append(nn.Sequential(nn.Conv2d(c, min(c * 2, 512), 4, 1, 1, bias=False),
                                    nn.BatchNorm2d(min(c * 2, 512)), nn.LeakyReLU(0.2, True)))
        blocks.append(nn.Conv2d(min(c * 2, 512), 1, 4, 1, 1))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, return_feats=False):
        feats = []
        for b in self.blocks:
            x = b(x)
            feats.append(x)
        return (x, feats[:-1]) if return_feats else x


def init_weights(net: nn.Module, std=0.02):
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, std)
            nn.init.zeros_(m.bias)
    return net
