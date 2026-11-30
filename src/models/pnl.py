import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class PartialNonLocal(nn.Module):
    # This method creates the layers of the partial nonlocal block.
    # It makes one by one convolutions for queries, keys and values.
    # Queries and keys use half the input channels by default.
    # Values keep the same number of channels as the input.
    def __init__(self, channels, embed=None):
        super().__init__()
        embed = embed or channels // 2
        logger.debug("Building PartialNonLocal channels=%d embed=%d", channels, embed)
        self.theta = nn.Conv2d(channels, embed, 1)
        self.phi = nn.Conv2d(channels, embed, 1)
        self.mu = nn.Conv2d(channels, channels, 1)

    # This method gathers information from undamaged parts of an image.
    # It creates queries, keys and values from the features.
    # It applies attention that does not take information from damaged positions.
    # If every position is damaged, it replaces invalid results with zero.
    def forward(self, f, mask):
        b, c, h, w = f.shape
        q = self.theta(f).flatten(2).transpose(1, 2)           # [B,HW,E]
        k = self.phi(f).flatten(2).transpose(1, 2)             # [B,HW,E]
        v = self.mu(f).flatten(2).transpose(1, 2)              # [B,HW,C]
        valid = (mask.flatten(2) < 0.5)                        # [B,1,HW]: True = usable context
        # scale=1.0: the paper's affinity has no 1/sqrt(d) factor
        out = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None],
                                             attn_mask=valid[:, None], scale=1.0)[:, 0]
        out = torch.nan_to_num(out, nan=0.0)                   # all-masked samples -> 0
        return out.transpose(1, 2).reshape(b, c, h, w)
