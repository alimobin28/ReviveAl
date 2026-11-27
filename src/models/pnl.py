"""Partial nonlocal block (paper eq. 7-9).

Affinity between positions i and j is modulated by the mask so defect positions
(m_j = 1) never act as keys/values:
    s_ij = (1 - m_j) f_ij / sum_k (1 - m_k) f_ik,   f_ij = exp(theta(F_i)^T phi(F_j))
    O_i  = sum_j s_ij mu(F_j)
theta, phi, mu are 1x1 convs. This is a softmax over the non-defect positions only.
A sample whose positions are all defective has no valid context and gets O = 0.
"""
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class PartialNonLocal(nn.Module):
    def __init__(self, channels, embed=None):
        super().__init__()
        embed = embed or channels // 2
        logger.debug("Building PartialNonLocal channels=%d embed=%d", channels, embed)
        self.theta = nn.Conv2d(channels, embed, 1)
        self.phi = nn.Conv2d(channels, embed, 1)
        self.mu = nn.Conv2d(channels, channels, 1)

    def forward(self, f, mask):
        """f: [B,C,H,W]; mask: [B,1,H,W] in {0,1}, 1 = defect. Returns O: [B,C,H,W]."""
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
