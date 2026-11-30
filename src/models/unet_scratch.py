import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# This helper builds a basic block for the scratch detector.
# It uses two three by three convolutions.
# Each is followed by batch normalization and ReLU.
# This changes the channel number but keeps the spatial size.
def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, 1, 1), nn.BatchNorm2d(cout), nn.ReLU(True),
                         nn.Conv2d(cout, cout, 3, 1, 1), nn.BatchNorm2d(cout), nn.ReLU(True))


class ScratchUNet(nn.Module):
    # This method builds the U-Net that finds damage.
    # It creates encoder blocks with a growing number of channels.
    # It creates upsampling layers and matching decoder blocks.
    # It adds max pooling and a final layer with one output channel.
    def __init__(self, base=32, depth=4):
        super().__init__()
        logger.debug("Building ScratchUNet base=%d depth=%d", base, depth)
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([_block(3, ch[0])] + [_block(ch[i - 1], ch[i]) for i in range(1, depth + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, 2) for i in range(depth, 0, -1)])
        self.dec = nn.ModuleList([_block(ch[i - 1] * 2, ch[i - 1]) for i in range(depth, 0, -1)])
        self.pool = nn.MaxPool2d(2)
        self.out = nn.Conv2d(ch[0], 1, 1)

    # This method predicts damage scores for each pixel.
    # The encoder reduces the image size while saving features.
    # The decoder increases the size and joins the saved features.
    # It returns raw scores, which need a sigmoid to become probabilities.
    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else self.pool(x))
            skips.append(x)
        skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.out(x)
