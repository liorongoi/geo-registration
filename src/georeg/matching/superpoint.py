"""SuperPoint keypoints and descriptors (DeTone, Malisiewicz and Rabinovich, CVPRW 2018).

The network as the paper describes it: a VGG-style encoder to 1/8 resolution, a detector
head of 65 channels (an 8 x 8 cell and a "no keypoint" bin) and a 256-D descriptor head.
The layer names follow the released weights (``conv1a`` ... ``convDb``).

The released weights are for academic or non-profit non-commercial research only: they
are not in the default weights bundle (see ``weights-noncommercial.toml``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812 (the usual torch alias)
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class Features:
    """One image's keypoints, (N, 2) x, y pixels, and their (N, D) unit descriptors."""

    keypoints: Tensor
    descriptors: Tensor


class SuperPoint(nn.Module):
    """SuperPoint on (B, 1, H, W) images in [0, 1]; H and W need not be multiples of 8."""

    def __init__(
        self,
        max_keypoints: int = 2048,
        threshold: float = 0.005,
        nms_radius: int = 4,
        border_px: int = 4,
    ) -> None:
        super().__init__()
        self.max_keypoints, self.threshold = max_keypoints, threshold
        self.nms_radius, self.border_px = nms_radius, border_px
        widths = ((1, 64), (64, 64), (64, 64), (64, 64), (64, 128), (128, 128), (128, 128),
                  (128, 128))  # fmt: skip
        names = ("conv1a", "conv1b", "conv2a", "conv2b", "conv3a", "conv3b", "conv4a", "conv4b")
        for name, (cin, cout) in zip(names, widths, strict=True):
            self.add_module(name, nn.Conv2d(cin, cout, 3, padding=1))
        self.convPa = nn.Conv2d(128, 256, 3, padding=1)  # the released layer names
        self.convPb = nn.Conv2d(256, 65, 1)
        self.convDa = nn.Conv2d(128, 256, 3, padding=1)
        self.convDb = nn.Conv2d(256, 256, 1)
        self._names = names

    def forward(self, image: Tensor) -> list[Features]:
        b, _, h, w = image.shape
        x = image
        for i, name in enumerate(self._names):
            x = F.relu(getattr(self, name)(x))
            if i in (1, 3, 5):
                x = F.max_pool2d(x, 2, ceil_mode=True)
        logits = self.convPb(F.relu(self.convPa(x))).float()  # NMS ties in half precision
        prob = F.pixel_shuffle(logits.softmax(1)[:, :64], 8)[:, 0, :h, :w]  # (B, H, W)
        desc = F.normalize(self.convDb(F.relu(self.convDa(x))).float(), dim=1)
        # Non-maximum suppression: keep the scores that are their neighbourhood's maximum.
        r = self.nms_radius
        peak = prob == F.max_pool2d(prob[:, None], 2 * r + 1, stride=1, padding=r)[:, 0]
        e = self.border_px
        inside = torch.zeros_like(peak)
        inside[:, e : h - e, e : w - e] = True
        score = torch.where(peak & inside & (prob > self.threshold), prob, 0.0)
        out = []
        dh, dw = desc.shape[-2:]
        # Where LightGlue's SuperPoint (whose matcher weights these are) samples the 1/8
        # descriptor map: pixel x at (x - 3.5) / (8 dw - 4.5) in [-1, 1], corners aligned.
        span = desc.new_tensor([8 * dw - 4.5, 8 * dh - 4.5])
        for i in range(b):  # a batch of two tiles: the EO and the orthophoto
            k = min(self.max_keypoints, int((score[i] > 0).sum()))
            top = score[i].flatten().topk(k).indices  # strongest first
            xy = torch.stack([top % w, torch.div(top, w, rounding_mode="floor")], 1).float()
            # Equal neighbours (half-precision logits) all pass the max test: keep the
            # first of any pair closer than the NMS radius.
            near = torch.cdist(xy, xy) <= r
            xy = xy[~near.tril(-1).any(1)]
            grid = (xy - 3.5) / span * 2 - 1
            d = F.grid_sample(desc[i : i + 1], grid[None, None], align_corners=True)
            out.append(Features(xy, F.normalize(d[0, :, 0].T, dim=1)))
        return out
