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

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812 (the usual torch alias)
from torch import Tensor

from georeg.geometry._kernels import F32
from georeg.matching.classical import MIN_FIT, TileMatches, fit_local_affine, no_matches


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
        if self.ransac_px <= 0 or self.min_inliers < MIN_FIT:
            raise ValueError(f"ransac_px must be > 0 and min_inliers >= {MIN_FIT}")


def _gauss(sigma: float, device: torch.device) -> Tensor:
    r = max(1, math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur(ch: Tensor, sigma: float, *, opencv: bool | None = None) -> Tensor:
    """Gaussian blur of each (C, H, W) channel, edges replicated.

    On the CPU, OpenCV's separable filter is 4x faster than torch's convolutions; on a
    GPU, grouped convolutions (4x faster than a batch of single-channel images) keep the
    data on the device. Both use the same kernel, radius ceil(3 sigma); ``opencv``
    overrides the choice (default: OpenCV for CPU tensors).
    """
    gk = _gauss(sigma, ch.device)
    r, n = gk.numel() // 2, ch.shape[0]
    if ch.device.type == "cpu" if opencv is None else opencv:
        k = gk.numpy()
        out = [cv2.sepFilter2D(c, -1, k, k, borderType=cv2.BORDER_REPLICATE) for c in ch.numpy()]
        return torch.from_numpy(np.stack(out))
    c = F.pad(ch[None], (r, r, r, r), mode="replicate")
    c = F.conv2d(c, gk.view(1, 1, 1, -1).expand(n, 1, 1, -1), groups=n)
    return F.conv2d(c, gk.view(1, 1, -1, 1).expand(n, 1, -1, 1), groups=n)[0]


def descriptor(
    tile: Tensor, valid: Tensor, params: CfogParams, *, whole: bool | None = None
) -> Tensor:
    """(n_orient, H, W) CFOG channels of a (H, W) tile; invalid pixels are zero.

    ``valid`` is a boolean (H, W) mask; ``whole`` says whether it is all True, when the
    caller knows without asking the device. The no-data edge makes no gradient: a gradient
    whose 3 x 3 support reaches an invalid pixel is zero, and the blur is normalised by
    the valid weight it covers, so the zeros beyond the edge do not fade the channels.
    """
    dev = tile.device
    whole = bool(valid.all()) if whole is None else whole
    img = (tile if whole else torch.where(valid, tile, 0.0))[None, None]
    sob = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev) / 8
    k = torch.stack([sob, sob.T])[:, None]  # (2, 1, 3, 3): d/dx, d/dy
    g = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), k)[0]  # (2, H, W)
    theta = torch.arange(params.n_orient, device=dev, dtype=torch.float32) * (
        math.pi / params.n_orient
    )
    ch = (torch.cos(theta)[:, None, None] * g[0] + torch.sin(theta)[:, None, None] * g[1]).abs()
    if not whole:
        # Valid where the whole Sobel support is valid (a 3 x 3 erosion; the tile's own
        # border is not no-data, so it is padded as valid).
        vf = F.pad(valid.to(tile.dtype)[None, None], (1, 1, 1, 1), value=1.0)
        gvalid = -F.max_pool2d(-vf, 3, stride=1)[0, 0]
        ch = torch.cat([ch * gvalid, gvalid[None]])
    if params.sigma > 0:
        # With no-data, the valid weight is blurred alongside as one more channel and
        # divides the rest (a normalised convolution).
        ch = _blur(ch, params.sigma)
    if not whole:
        ch = ch[:-1] / ch[-1:].clamp(min=1e-6)
    # Neighbouring orientations: [1, 2, 1] / 4, wrapping round the half turn, as one
    # small matrix product (5x faster than two rolled copies).
    n = params.n_orient
    eye = torch.eye(n, device=dev, dtype=ch.dtype)
    mix = (eye.roll(1, 0) + 2 * eye + eye.roll(-1, 0)) / 4
    ch = (mix @ ch.reshape(n, -1)).reshape(ch.shape)
    # rsqrt of a sum, not linalg.vector_norm: that reduction is 10x slower over dim 0.
    ch = ch * torch.rsqrt((ch * ch).sum(0, keepdim=True) + 1e-12)
    return ch if whole else ch * valid


def _box(x: Tensor, size: int) -> Tensor:
    """Sums of every ``size`` x ``size`` window of (B, H, W): (B, H - size + 1, W - size + 1)."""
    s = F.pad(x.cumsum(1).cumsum(2), (1, 0, 1, 0))
    return s[:, size:, size:] - s[:, :-size, size:] - s[:, size:, :-size] + s[:, :-size, :-size]


def _zncc(templates: Tensor, windows: Tensor, s1: Tensor, s2: Tensor) -> Tensor:
    """ZNCC of each (C, T, T) template at every position in its (C, W, W) window.

    ``s1`` and ``s2`` are the windows' sums and sums of squares over every T x T position,
    (B, W - T + 1, W - T + 1). Returns the scores in that shape, from one batched FFT.
    """
    _, c, t, _ = templates.shape
    w = windows.shape[-1]
    n = c * t * t
    ft = torch.fft.rfft2(templates, s=(w, w))
    fw = torch.fft.rfft2(windows)
    prod = torch.einsum("bcij,bcij->bij", fw, ft.conj())  # no B x C x W x W temporary
    cross = torch.fft.irfft2(prod, s=(w, w))[:, : w - t + 1, : w - t + 1]
    st = templates.sum((1, 2, 3))
    vt = (templates**2).sum((1, 2, 3)) - st**2 / n
    vw = s2 - s1**2 / n
    num = cross - st[:, None, None] * s1 / n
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


def _crops(
    x: Tensor, origin: tuple[int, int], size: int, step: int, grid: tuple[int, int]
) -> Tensor:
    """(ny * nx, ..., size, size) crops of (..., H, W) every ``step`` from ``origin`` (y, x)
    on a ``grid`` of (ny, nx): strided views, not a gather."""
    (y0, x0), (ny, nx) = origin, grid
    c = x[..., y0:, x0:].unfold(-2, size, step).unfold(-2, size, step)[..., :ny, :nx, :, :]
    c = c.reshape(*x.shape[:-2], ny * nx, size, size)
    return c.movedim(-3, 0)


@dataclass(frozen=True, slots=True, eq=False)
class CfogTiles:
    """An EO and an orthophoto tile described once, to search around any prior."""

    params: CfogParams
    #: (C, H, W) descriptors.
    eo: Tensor
    ref: Tensor
    #: (H, W) validity, 0 or 1.
    eo_valid: Tensor
    ref_valid: Tensor


def describe(
    eo: F32,
    ref: F32,
    eo_weight: F32 | None = None,
    ref_weight: F32 | None = None,
    *,
    params: CfogParams = CfogParams(),
    device: torch.device | str = "cpu",
) -> CfogTiles:
    """Describe both tiles on ``device``; NaN and weights below ``min_weight`` are no-data."""
    if np.shape(eo) != np.shape(ref):
        raise ValueError("eo and ref tiles must have the same shape")
    dev = torch.device(device)
    out: list[Tensor] = []
    for img, wt in ((eo, eo_weight), (ref, ref_weight)):
        v = np.isfinite(img) if wt is None else np.isfinite(img) & (wt >= params.min_weight)
        valid = torch.as_tensor(v, device=dev)
        tile = torch.as_tensor(np.nan_to_num(img).astype(np.float32, copy=False), device=dev)
        out += [descriptor(tile, valid, params, whole=bool(v.all())), valid.to(torch.float32)]
    return CfogTiles(params, out[0], out[2], out[1], out[3])


def search(tiles: CfogTiles, prior: tuple[float, float] | None = None) -> TileMatches:
    """Match described tiles; keep MAGSAC++ inliers. ``prior`` is a trusted (dx, dy)
    offset from EO to orthophoto: the search spans ``search_px`` around it. Without one,
    it spans ``blind_search_px`` around zero."""
    p = tiles.params
    h, w = tiles.eo.shape[-2:]
    t, step = p.template_px, p.spacing_px
    r = p.blind_search_px if prior is None else p.search_px
    ox, oy = (0, 0) if prior is None else (round(prior[0]), round(prior[1]))
    # Template origins whose search window, shifted by the prior, stays inside the tile.
    x0 = np.arange(max(0, r - ox), min(w - t, w - t - r - ox) + 1, step)
    y0 = np.arange(max(0, r - oy), min(h - t, h - t - r - oy) + 1, step)
    if x0.size == 0 or y0.size == 0:
        return no_matches()
    ny, nx, ws = y0.size, x0.size, t + 2 * r
    wy0, wx0 = int(y0[0]) + oy - r, int(x0[0]) + ox - r
    # Valid share of each template and window, from box sums on the grid.
    ve = _box(tiles.eo_valid[None], t)[0, y0[0] :: step, x0[0] :: step][:ny, :nx]
    vr = _box(tiles.ref_valid[None], ws)[0, wy0::step, wx0::step][:ny, :nx]
    keep_t = ((ve >= p.min_valid * t * t) & (vr >= p.min_valid * ws * ws)).reshape(-1)
    keep = keep_t.cpu().numpy()
    if not keep.any():
        return no_matches()
    grid = (ny, nx)

    def kept(x: Tensor) -> Tensor:
        return x if keep.all() else x[keep_t]  # boolean indexing copies; skip it if it can

    templates = kept(_crops(tiles.eo, (int(y0[0]), int(x0[0])), t, step, grid))
    windows = kept(_crops(tiles.ref, (wy0, wx0), ws, step, grid))
    # Each window's sums over every template-sized position, from one integral image of
    # the whole orthophoto tile.
    sums = _box(torch.stack([tiles.ref.sum(0), (tiles.ref * tiles.ref).sum(0)]), t)
    s12 = kept(_crops(sums, (wy0, wx0), 2 * r + 1, step, grid))
    ok, dy, dx, best = _peaks(_zncc(templates, windows, s12[:, 0], s12[:, 1]), p)
    fetched = torch.stack([ok.to(dy.dtype), dy, dx, best]).cpu().numpy().astype(np.float64)
    sel = fetched[0] > 0
    gy, gx = (g.ravel()[keep][sel] for g in np.meshgrid(y0, x0, indexing="ij"))
    half = (t - 1) / 2
    pa = np.stack([gx + half, gy + half], axis=1)
    pb = pa + np.stack([ox - r + fetched[2, sel], oy - r + fetched[1, sel]], axis=1)
    return fit_local_affine(
        pa, pb, fetched[3, sel], ransac_px=p.ransac_px, min_inliers=p.min_inliers
    )


def refine(
    tiles: CfogTiles, pa: Tensor, pb: Tensor, *, template_px: int = 32, radius: int = 3
) -> tuple[Tensor, Tensor, Tensor]:
    """Refine matches to sub-pixel by CFOG ZNCC: a ``template_px`` template round each
    EO point ``pa``, searched ``radius`` pixels round its orthophoto point ``pb`` ((N, 2)
    x, y tensors on the tiles' device). Returns ``(pa, pb, score)`` of the matches that
    pass the tiles' ``min_score``, ``ratio`` and ``min_valid``, with ``pa`` moved to its
    template's centre (within half a pixel) and ``pb`` to the ZNCC peak. A peak on the
    search's edge (the match is off by more than ``radius``) is dropped."""
    p = tiles.params
    t, r = template_px, radius
    ws, c = t + 2 * r, (t - 1) / 2
    h, w = tiles.eo.shape[-2:]
    a0 = torch.round(pa - c).long()
    b0 = torch.round(pb - c).long() - r
    inside = ((a0 >= 0) & (a0[:, :1] <= w - t) & (a0[:, 1:] <= h - t)).all(1)
    inside &= ((b0 >= 0) & (b0[:, :1] <= w - ws) & (b0[:, 1:] <= h - ws)).all(1)
    a0, b0 = a0[inside], b0[inside]
    empty = pa.new_zeros((0, 2))
    if a0.shape[0] == 0:
        return empty, empty, pa.new_zeros(0)

    def crop(x: Tensor, origin: Tensor, size: int) -> Tensor:
        ar = torch.arange(size, device=x.device)
        ys, xs = origin[:, 1:] + ar, origin[:, :1] + ar  # (N, size)
        return x[..., ys[:, :, None], xs[:, None, :]]  # (..., N, size, size)

    templates, windows = crop(tiles.eo, a0, t).movedim(1, 0), crop(tiles.ref, b0, ws).movedim(1, 0)
    valid = (crop(tiles.eo_valid, a0, t).mean((1, 2)) >= p.min_valid) & (
        crop(tiles.ref_valid, b0, ws).mean((1, 2)) >= p.min_valid
    )
    s1, s2 = _box(windows.sum(1), t), _box((windows * windows).sum(1), t)
    ok, dy, dx, best = _peaks(_zncc(templates, windows, s1, s2), p)
    keep = ok & valid
    pa_out = a0[keep].to(pa.dtype) + c
    pb_out = b0[keep].to(pa.dtype) + c + torch.stack([dx[keep], dy[keep]], 1).to(pa.dtype)
    return pa_out, pb_out, best[keep].clamp(max=1.0).to(pa.dtype)  # ZNCC, rounding aside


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
    """Match an EO tile to its orthophoto tile with CFOG templates: :func:`describe`, then
    :func:`search` around ``prior``.

    ``eo`` and ``ref`` are 2-D tiles of the same shape (NaN for no-data); the weights, if
    given, are their validity rasters in [0, 1].
    """
    tiles = describe(eo, ref, eo_weight, ref_weight, params=params, device=device)
    return search(tiles, prior)
