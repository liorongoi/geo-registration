"""CFOG template matching: dense, edge-based, for cross-sensor and multi-year pairs.

CFOG (channel features of orientated gradients; Ye et al., IEEE TGRS 2019) describes each
pixel by its gradient strength in ``n_orient`` directions over half a turn. Taking the
absolute value makes a dark-to-light edge and a light-to-dark edge the same, so the
descriptor follows where the edges are and not which side is brighter: the 2010
panchromatic image and a recent colour orthophoto agree there even when their grey
values do not. Each channel is smoothed in space, then across neighbouring orientations,
and each pixel is normalised across channels.

Matching is dense template matching: templates of ``template_px`` on a grid every
``spacing_px`` in the EO tile, each searched within ``search_px`` around the prior offset
in the orthophoto tile. The score is the zero-normalised cross-correlation over the whole
template, all channels together, so a flat template (no edges) scores nothing. A match
needs a clear peak (``min_score``), away from the search border, and unique: no other
local maximum more than ``unique_px`` away may reach ``ratio`` of it. Sub-pixel positions come
from a parabola through the peak. MAGSAC++ then fits a local affine per tile and keeps
its inliers, as for SIFT.

Everything runs as batched tensors on the job's device: the descriptor as convolutions,
the correlations of all templates of a tile as one batched FFT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812 (the usual torch alias)
from torch import Tensor

from georeg.geometry._kernels import F32, F64
from georeg.matching.classical import TileMatches

_MIN_FIT = 3  # an affine needs three point pairs


@dataclass(frozen=True, slots=True)
class CfogParams:
    """Settings for CFOG matching. Defaults are provisional, to be tuned on the benchmark."""

    #: Gradient directions over half a turn.
    n_orient: int = 9
    #: Spatial smoothing of each orientation channel (Gaussian sigma, pixels).
    sigma: float = 0.8
    #: Template side, pixels.
    template_px: int = 64
    #: Distance between template centres, pixels.
    spacing_px: int = 48
    #: Search radius around a trusted prior offset (from pre-alignment), pixels.
    search_px: int = 12
    #: Search radius without one: the RPC's own error plus margin, as SIFT's
    #: ``max_shift_px``.
    blind_search_px: int = 32
    #: Lowest ZNCC accepted at the peak; it is also the tie point's weight, so it must be
    #: positive.
    min_score: float = 0.5
    #: Any other local maximum further than ``unique_px`` from the best must stay below
    #: ``ratio`` times the best score.
    ratio: float = 0.9
    unique_px: int = 3
    #: Pixels whose validity weight is below this are no-data.
    min_weight: float = 0.5
    #: Templates whose EO or orthophoto window has less valid area than this are skipped.
    min_valid: float = 0.9
    #: MAGSAC++ residual threshold for a local affine, in pixels.
    ransac_px: float = 1.5
    #: Fewest MAGSAC++ inliers for a tile's affine to count.
    min_inliers: int = 8

    def __post_init__(self) -> None:
        if self.n_orient < 2:
            raise ValueError("n_orient must be >= 2")
        if self.sigma < 0:
            raise ValueError("sigma must be >= 0")
        if self.template_px < 8 or self.spacing_px < 1:
            raise ValueError("template_px must be >= 8 and spacing_px >= 1")
        if not 1 <= self.search_px <= self.blind_search_px:
            raise ValueError("search radii must satisfy 1 <= search_px <= blind_search_px")
        # The score is the tie point's weight in the bias fit, so it must stay positive.
        if not 0.0 < self.min_score <= 1.0 or not 0.0 < self.ratio <= 1.0:
            raise ValueError("min_score must be in (0, 1] and ratio in (0, 1]")
        if self.unique_px < 1 or not 0.0 <= self.min_valid <= 1.0:
            raise ValueError("unique_px must be >= 1 and min_valid in [0, 1]")
        if not 0.0 <= self.min_weight <= 1.0:
            raise ValueError("min_weight must be in [0, 1]")
        if self.ransac_px <= 0 or self.min_inliers < _MIN_FIT:
            raise ValueError(f"ransac_px must be > 0 and min_inliers >= {_MIN_FIT}")


def _empty() -> TileMatches:
    z = np.zeros((0, 2))
    return TileMatches(z, z.copy(), np.zeros(0), None)


def _gauss(sigma: float, device: torch.device) -> Tensor:
    r = max(1, math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def descriptor(tile: Tensor, valid: Tensor, params: CfogParams) -> Tensor:
    """(n_orient, H, W) CFOG channels of a (H, W) tile; invalid pixels are zero.

    ``valid`` is a boolean (H, W) mask. The no-data edge makes no gradient: a gradient
    whose 3 x 3 support reaches an invalid pixel is zero, and the blur is normalised by
    the valid weight it covers, so the zeros beyond the edge do not fade the channels.
    """
    dev = tile.device
    img = torch.where(valid, tile, 0.0)[None, None]
    vf = valid.to(tile.dtype)[None, None]
    # Valid where the whole Sobel support is valid (a 3 x 3 erosion; the tile's own border
    # is not no-data, so it is padded as valid).
    gvalid = -F.max_pool2d(-F.pad(vf, (1, 1, 1, 1), value=1.0), 3, stride=1)[0, 0]
    whole = bool(valid.all())
    sob = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev) / 8
    k = torch.stack([sob, sob.T])[:, None]  # (2, 1, 3, 3): d/dx, d/dy
    g = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), k)[0]  # (2, H, W)
    theta = torch.arange(params.n_orient, device=dev, dtype=torch.float32) * (
        math.pi / params.n_orient
    )
    ch = (torch.cos(theta)[:, None, None] * g[0] + torch.sin(theta)[:, None, None] * g[1]).abs()
    if not whole:
        ch = torch.cat([ch * gvalid, gvalid[None]])
    if params.sigma > 0:
        # Separable blur as grouped convolutions (4x faster than a batch of 9 images).
        # With no-data, the valid weight is blurred alongside as one more channel and
        # divides the rest (a normalised convolution).
        gk = _gauss(params.sigma, dev)
        r, n = gk.numel() // 2, ch.shape[0]
        c = F.pad(ch[None], (r, r, r, r), mode="replicate")
        c = F.conv2d(c, gk.view(1, 1, 1, -1).expand(n, 1, 1, -1), groups=n)
        ch = F.conv2d(c, gk.view(1, 1, -1, 1).expand(n, 1, -1, 1), groups=n)[0]
    if not whole:
        ch = ch[:-1] / ch[-1:].clamp(min=1e-6)
    # Neighbouring orientations: [1, 2, 1] / 4, wrapping round the half turn.
    ch = (torch.roll(ch, 1, 0) + 2 * ch + torch.roll(ch, -1, 0)) / 4
    # sqrt of a sum, not linalg.vector_norm: that reduction is 10x slower over dim 0.
    ch = ch / (torch.sqrt((ch * ch).sum(0, keepdim=True)) + 1e-6)
    return ch * valid


def _box(x: Tensor, size: int) -> Tensor:
    """Sums of every ``size`` x ``size`` window of (B, H, W): (B, H - size + 1, W - size + 1)."""
    s = F.pad(x.cumsum(1).cumsum(2), (1, 0, 1, 0))
    return s[:, size:, size:] - s[:, :-size, size:] - s[:, size:, :-size] + s[:, :-size, :-size]


def _zncc(templates: Tensor, windows: Tensor) -> Tensor:
    """ZNCC of each (C, T, T) template at every position in its (C, W, W) window.

    Returns (B, W - T + 1, W - T + 1), computed as one batched FFT correlation.
    """
    _, c, t, _ = templates.shape
    w = windows.shape[-1]
    n = c * t * t
    ft = torch.fft.rfft2(templates, s=(w, w))
    fw = torch.fft.rfft2(windows)
    cross = torch.fft.irfft2((fw * ft.conj()).sum(1), s=(w, w))[:, : w - t + 1, : w - t + 1]
    st = templates.sum((1, 2, 3))
    vt = (templates**2).sum((1, 2, 3)) - st**2 / n
    sw = _box(windows.sum(1), t)
    vw = _box((windows**2).sum(1), t) - sw**2 / n
    num = cross - st[:, None, None] * sw / n
    den = torch.sqrt(torch.clamp(vt[:, None, None] * vw, min=0.0))
    return torch.where(den > 1e-9, num / den.clamp(min=1e-9), torch.zeros_like(num))


def _parabola(left: Tensor, mid: Tensor, right: Tensor) -> Tensor:
    d = left - 2 * mid + right
    return torch.where(d < 0, 0.5 * (left - right) / d.clamp(max=-1e-12), torch.zeros_like(d))


def _peaks(score: Tensor, params: CfogParams) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Best peak per template: (ok, dy, dx, score), offsets from the window origin."""
    b, s, _ = score.shape
    flat = score.reshape(b, -1)
    best, idx = flat.max(1)
    py, px = idx // s, idx % s
    inside = (py > 0) & (py < s - 1) & (px > 0) & (px < s - 1)
    yy = torch.arange(s, device=score.device)
    near = ((yy[None, :, None] - py[:, None, None]).abs() <= params.unique_px) & (
        (yy[None, None, :] - px[:, None, None]).abs() <= params.unique_px
    )
    # The runner-up is the best other local maximum: the shoulder of a broad true peak
    # (blurred imagery) is not a rival.
    local = score >= F.max_pool2d(score[:, None], 3, stride=1, padding=1)[:, 0]
    rival = local & ~near
    second = torch.where(rival, score, torch.full_like(score, -2.0)).reshape(b, -1).max(1).values
    ok = inside & (best >= params.min_score) & (second < params.ratio * best)
    ar = torch.arange(b, device=score.device)
    cy, cx = py.clamp(1, s - 2), px.clamp(1, s - 2)
    fy = _parabola(score[ar, cy - 1, cx], score[ar, cy, cx], score[ar, cy + 1, cx])
    fx = _parabola(score[ar, cy, cx - 1], score[ar, cy, cx], score[ar, cy, cx + 1])
    return ok, py.to(score.dtype) + fy, px.to(score.dtype) + fx, best


def _as_tensor(a: F32, device: torch.device) -> Tensor:
    return torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=device)


def cfog_match(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    *,
    params: CfogParams = CfogParams(),
    prior: tuple[float, float] | None = None,
    device: torch.device | str = "cpu",
) -> TileMatches:
    """Match an EO tile to its orthophoto tile with CFOG templates; keep MAGSAC++ inliers.

    ``eo`` and ``ref`` are 2-D tiles of the same shape (NaN for no-data); the weights, if
    given, are their validity rasters in [0, 1] (valid at ``min_weight`` and above). ``prior`` is
    a trusted (dx, dy) offset from EO to orthophoto: the search spans ``search_px``
    around it. Without one, it spans ``blind_search_px`` around zero.
    """
    if np.shape(eo) != np.shape(ref):
        raise ValueError("eo and ref tiles must have the same shape")
    h, w = np.shape(eo)
    t = params.template_px
    r = params.blind_search_px if prior is None else params.search_px
    ox, oy = (0, 0) if prior is None else (round(prior[0]), round(prior[1]))
    # Template origins whose search window, shifted by the prior, stays inside the tile.
    x0 = np.arange(max(0, r - ox), min(w - t, w - t - r - ox) + 1, params.spacing_px)
    y0 = np.arange(max(0, r - oy), min(h - t, h - t - r - oy) + 1, params.spacing_px)
    if x0.size == 0 or y0.size == 0:
        return _empty()
    dev = torch.device(device)
    tiles, masks = [], []
    for img, wt in ((eo, eo_weight), (ref, ref_weight)):
        v = np.isfinite(img) if wt is None else np.isfinite(img) & (wt >= params.min_weight)
        m = _as_tensor(v.astype(np.float32), dev) > 0
        tiles.append(descriptor(_as_tensor(np.nan_to_num(img), dev), m, params))
        masks.append(m.to(torch.float32))
    gy, gx = (g.ravel() for g in np.meshgrid(y0, x0, indexing="ij"))
    # Valid share of each template and each search window, from box sums.
    ve = _box(masks[0][None], t)[0][gy, gx] / (t * t)
    vr = _box(masks[1][None], t + 2 * r)[0][gy + oy - r, gx + ox - r] / (t + 2 * r) ** 2
    keep = ((ve >= params.min_valid) & (vr >= params.min_valid)).cpu().numpy()
    if not keep.any():
        return _empty()
    gy, gx = gy[keep], gx[keep]
    iy, ix = torch.as_tensor(gy, device=dev), torch.as_tensor(gx, device=dev)
    ar_t = torch.arange(t, device=dev)
    ar_w = torch.arange(t + 2 * r, device=dev)
    ty, tx = iy[:, None] + ar_t, ix[:, None] + ar_t
    templates = tiles[0][:, ty[:, :, None], tx[:, None, :]].permute(1, 0, 2, 3)
    wy, wx = iy[:, None] + (oy - r) + ar_w, ix[:, None] + (ox - r) + ar_w
    windows = tiles[1][:, wy[:, :, None], wx[:, None, :]].permute(1, 0, 2, 3)
    ok, dy, dx, best = _peaks(_zncc(templates, windows), params)
    sel = ok.cpu().numpy()
    if sel.sum() < params.min_inliers:
        return _empty()
    half = (t - 1) / 2
    cx, cy = gx[sel] + half, gy[sel] + half
    pa = np.stack([cx, cy], axis=1).astype(np.float64)
    pb = np.stack(
        [
            cx + ox - r + dx.cpu().numpy()[sel].astype(np.float64),
            cy + oy - r + dy.cpu().numpy()[sel].astype(np.float64),
        ],
        axis=1,
    )
    score = best.cpu().numpy()[sel].astype(np.float64)
    fit, inl = cv2.estimateAffine2D(
        pa, pb, method=cv2.USAC_MAGSAC, ransacReprojThreshold=params.ransac_px
    )
    affine = cast("F64 | None", fit)
    if affine is None:
        return _empty()
    k = inl.ravel().astype(bool)
    if k.sum() < params.min_inliers:
        return _empty()
    return TileMatches(pa[k], pb[k], score[k], affine)
