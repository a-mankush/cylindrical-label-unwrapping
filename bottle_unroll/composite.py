"""Composite: blend the 4 views, already unrolled onto the label grid, into one unrolled label.

    composite(unrolled_views, geometry, method) -> Composite

`method` is the one real seam, with two adapters:

  - Method.CHOSEN. In linear light (sRGB decoded on input, re-encoded at the end):
      1. corridor    per consecutive pair a -> b (4->1 too on a closed loop), the middle half of the measured
                     overlap: |theta_a| - |theta_b| within half its span, centred on the equal-angle line.
      2. gains       per channel, g (4 x 3) by log-domain least squares over the pairs,
                         min  sum_ab N_ab * (ln g_a - ln g_b - ln(I_b / I_a))^2   subject to  mean ln g = 0,
                     I_a, I_b the linear means over the corridor (pixels clipped in either view excluded), N_ab
                     the number of pixels. No prior constants. The loop product of the corridor ratios
                     prod_ab I_b / I_a is what no per-view gain can fix: off by more than 10% in a channel warns.
      3. seam        DP minimum-error vertical cut (Efros & Freeman) through the corridor, cost ||g_a A - g_b B||^2
                     per pixel (colour only), one column per row moving at most 1 column per row.
      4. blend       Laplacian-pyramid multi-band (Burt & Adelson) of the gained views on the hard masks the seams
                     give, N = floor(log2 w_overlap) - 1 levels from the narrowest measured overlap, the canvas
                     wrap-padded in theta (a closed loop has no ends), so text switches over a pixel or two
                     while a brightness mismatch is mixed over the whole overlap.
      5. white       Shades-of-Gray, p = 6 (Finlayson & Trezzi): e_c = (mean I_c^6)^(1/6) over the label's unclipped
         balance     pixels, one von Kries gain per channel ~ 1/e_c, scaled to keep the mean luminance (A17: a
                     presentation estimate, not the label's true colour).

  - Method.BASELINE: soft nearest-centre feather. Each label sample is taken mostly from the view that sees
    it most head-on: w_k = exp(-(|theta_k| - min_j |theta_j|) / tau), tau = 0.7 deg, zero where view k is
    outside its usable +-60 deg, with simple gains (log least squares over the whole overlaps' means,
    in the 8-bit sRGB values). Its seam, for the metrics, is the equal-angle line.

The gain solve, the seam, the blend and the white balance are internal: only Composite comes back.
"""
from dataclasses import dataclass, field
from enum import StrEnum
import math

import cv2
import numpy as np

from . import config
from .colour import ciede2000, linear_to_srgb8, linear_to_lab, srgb8_to_linear
from .errors import PipelineError, Warning
from .geometry import Geometry, Topology

STAGE = "composite"


class Method(StrEnum):
    CHOSEN = "chosen"
    BASELINE = "baseline"


@dataclass
class Seam:
    """Where content from view a hands over to view b: one label column per label row."""

    a: int                                  # 0-based views; `left` owns the columns before the seam
    b: int
    left: int
    columns: np.ndarray                     # per row, the first column of the right view
    overlap: tuple[int, int]                # [first, last] label column of the pair's overlap (may wrap)
    corridor: tuple[int, int]               # [first, last] label column of the corridor (may wrap)

    @property
    def name(self) -> str:
        return f"{self.a + 1}->{self.b + 1}"


@dataclass
class Composite:
    label: np.ndarray                       # BGR uint8, rows = label h, columns = label angle
    method: Method
    seams: list[Seam] = field(default_factory=list)
    gains: np.ndarray | None = None         # 4 x 3, BGR per view
    loop_product: np.ndarray | None = None  # BGR; None on an open strip (no 4->1 corridor)
    delta_e: list[dict] = field(default_factory=list)   # per seam: corridor mean dE00 before / after the gains
    wb_gains: np.ndarray | None = None      # BGR
    owner: np.ndarray | None = None         # per label sample, the view the hard masks give it to
    hard_cut: np.ndarray | None = None      # the label on the hard masks, before blending (BGR uint8)
    warnings: list[Warning] = field(default_factory=list)


def view_distances(geometry: Geometry) -> np.ndarray:
    """|theta| of every label sample in each view's own frame; inf where the view can't be used."""
    out = []
    for k in range(len(geometry.poses)):
        theta, _ = geometry.view_coords(k)
        out.append(np.where(np.abs(theta) < config.USABLE_THETA, np.abs(theta), np.inf))
    return np.array(out)


def composite(unrolled_views: list[np.ndarray], geometry: Geometry, method: Method = Method.CHOSEN) -> Composite:
    dist = view_distances(geometry)
    pairs = _pairs(geometry, dist)
    if method == Method.BASELINE:
        return _baseline(unrolled_views, dist, pairs)
    if method == Method.CHOSEN:
        return _chosen(unrolled_views, dist, pairs, geometry.topology is Topology.CLOSED_LOOP)
    raise PipelineError(STAGE, None, method, "unknown composite method (chosen or baseline)")


# ---------------------------------------------------------------- overlaps and corridors
@dataclass
class _Pair:
    a: int
    b: int
    overlap: np.ndarray                     # label samples both views can use
    corridor: np.ndarray                    # the middle half of the overlap, around the equal-angle line
    overlap_cols: np.ndarray                # their columns, in label order (wrap-aware)
    corridor_cols: np.ndarray
    left: int                               # the view on the left of the equal-angle line


def _pairs(geometry: Geometry, dist: np.ndarray) -> list[_Pair]:
    out = []
    for a, b in geometry.seam_pairs():
        overlap = np.isfinite(dist[a]) & np.isfinite(dist[b])
        if not overlap.any():
            continue
        diff = np.zeros(overlap.shape)
        diff[overlap] = dist[a][overlap] - dist[b][overlap]     # 0 on the equal-angle line
        span = np.abs(diff[overlap]).max()
        corridor = overlap & (np.abs(diff) <= span / 2)
        overlap_cols = _ordered_columns(overlap.any(axis=0))
        corridor_cols = _ordered_columns(corridor.any(axis=0))
        first = corridor_cols[0]
        left = a if diff[:, first][overlap[:, first]].mean() < 0 else b
        out.append(_Pair(a, b, overlap, corridor, overlap_cols, corridor_cols, left))
    return out


def _ordered_columns(mask: np.ndarray) -> np.ndarray:
    """The True columns of a contiguous (possibly wrapping) run, in left-to-right order across the wrap."""
    cols = np.flatnonzero(mask)
    if mask[0] and mask[-1] and not mask.all():
        start = np.flatnonzero(~mask)[-1] + 1
        cols = np.r_[np.arange(start, len(mask)), np.arange(0, np.flatnonzero(~mask)[0])]
    return cols


def _column_range(cols: np.ndarray) -> tuple[int, int]:
    return int(cols[0]), int(cols[-1])


# ---------------------------------------------------------------- the chosen adapter
def _chosen(layers: list[np.ndarray], dist: np.ndarray, pairs: list[_Pair], closed: bool) -> Composite:
    linear = [srgb8_to_linear(v) for v in layers]
    clipped = [((v >= config.CLIP_HIGH) | (v <= config.CLIP_LOW)).any(axis=2) for v in layers]

    means, counts = [], []
    for p in pairs:
        use = p.corridor & ~clipped[p.a] & ~clipped[p.b]
        means.append((linear[p.a][use].mean(axis=0), linear[p.b][use].mean(axis=0)))
        counts.append(int(use.sum()))
    gains = _solve_gains(pairs, means, counts, len(layers))
    gained = [v * g for v, g in zip(linear, gains)]

    warnings = []
    loop = None
    if closed and len(pairs) == len(layers):
        loop = np.prod([mb / ma for ma, mb in means], axis=0)
        if np.abs(np.log(loop)).max() > math.log(1 + config.MAX_GAIN_LOOP_ERROR):
            warnings.append(Warning(
                STAGE, "gain loop does not close: the product of the corridor ratios around the loop is off by "
                       f"more than {config.MAX_GAIN_LOOP_ERROR:.0%} in a channel, so illumination likely varies around the bottle (A16); the "
                       "per-view gains are a least-squares compromise (worst channel's product)",
                float(loop[np.argmax(np.abs(np.log(loop)))])))

    delta_e = []
    for p in pairs:
        use = p.corridor & ~clipped[p.a] & ~clipped[p.b]
        before = ciede2000(linear_to_lab(linear[p.a][use]), linear_to_lab(linear[p.b][use])).mean()
        after = ciede2000(linear_to_lab(gained[p.a][use]), linear_to_lab(gained[p.b][use])).mean()
        delta_e.append(dict(seam=f"{p.a + 1}->{p.b + 1}", before=float(before), after=float(after)))

    owner = np.argmin(dist, axis=0)
    seams = []
    for p in pairs:
        columns = _dp_seam(gained[p.a], gained[p.b], p.corridor_cols)
        right = p.b if p.left == p.a else p.a
        owner[:, p.corridor_cols] = np.where(np.arange(len(p.corridor_cols))[None, :] < columns[:, None],
                                             p.left, right)
        seams.append(Seam(p.a, p.b, p.left, p.corridor_cols[columns],
                          _column_range(p.overlap_cols), _column_range(p.corridor_cols)))

    masks = [(owner == k).astype(np.float32) for k in range(len(layers))]
    hard = sum(m[..., None] * g for m, g in zip(masks, gained))
    w_overlap = min(len(p.overlap_cols) for p in pairs) if pairs else 1
    levels = max(int(math.floor(math.log2(max(w_overlap, 2)))) - 1, 0)
    blended = _multiband(gained, masks, levels, closed)

    wb = _shades_of_gray(blended)
    return Composite(label=linear_to_srgb8(blended * wb), method=Method.CHOSEN, seams=seams, gains=gains,
                     loop_product=loop, delta_e=delta_e, wb_gains=wb, owner=owner,
                     hard_cut=linear_to_srgb8(hard * wb), warnings=warnings)


def _solve_gains(pairs: list[_Pair], means, counts, n: int) -> np.ndarray:
    """Per channel: min sum N_ab (ln g_a - ln g_b - ln(I_b/I_a))^2 with mean ln g = 0. The difference rows span
    everything but the all-ones direction, so the extra row of ones fixes the mean exactly."""
    if not pairs:
        return np.ones((n, 3))
    total = max(sum(counts), 1)
    rows, rhs = [], []
    for p, (ma, mb), count in zip(pairs, means, counts):
        w = math.sqrt(count / total)
        r = np.zeros(n)
        r[p.a], r[p.b] = w, -w
        rows.append(r)
        rhs.append(w * np.log(np.maximum(mb, 1e-9) / np.maximum(ma, 1e-9)))
    rows.append(np.ones(n))
    rhs.append(np.zeros(3))
    log_g = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    return np.exp(log_g)


def _dp_seam(a: np.ndarray, b: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Minimum-error vertical cut through the corridor's columns: per row, the index (within cols) of the first
    column taken from the right-hand view. Moves at most one column from row to row."""
    cost = ((a[:, cols] - b[:, cols]) ** 2).sum(axis=2)
    rows, width = cost.shape
    acc = cost.copy()
    back = np.zeros((rows, width), np.int8)
    for r in range(1, rows):
        prev = acc[r - 1]
        left = np.r_[np.inf, prev[:-1]]
        right = np.r_[prev[1:], np.inf]
        choice = np.argmin(np.stack([left, prev, right]), axis=0)
        acc[r] += np.choose(choice, [left, prev, right])
        back[r] = choice - 1
    path = np.empty(rows, int)
    path[-1] = int(np.argmin(acc[-1]))
    for r in range(rows - 1, 0, -1):
        path[r - 1] = path[r] + back[r, path[r]]
    return path


def _multiband(images: list[np.ndarray], masks: list[np.ndarray], levels: int, wrap: bool) -> np.ndarray:
    """Laplacian-pyramid blend on hard masks; the canvas is padded in theta, wrapped on a closed loop."""
    pad = 2 ** (levels + 2) if levels else 0
    pad = min(pad, images[0].shape[1])
    border = cv2.BORDER_WRAP if wrap else cv2.BORDER_REFLECT
    out = None
    for img, mask in zip(images, masks):
        if not mask.any():
            continue
        img = cv2.copyMakeBorder(img.astype(np.float32), 0, 0, pad, pad, border)
        mask = cv2.copyMakeBorder(mask, 0, 0, pad, pad, border)
        lap = _laplacian_pyramid(img, levels)
        gauss = [mask]
        for _ in range(levels):
            gauss.append(cv2.pyrDown(gauss[-1]))
        bands = [l * g[..., None] for l, g in zip(lap, gauss)]
        out = bands if out is None else [o + band for o, band in zip(out, bands)]
    result = out[-1]
    for band in reversed(out[:-1]):
        result = cv2.pyrUp(result, dstsize=(band.shape[1], band.shape[0])) + band
    return np.maximum(result[:, pad:result.shape[1] - pad], 0)


def _laplacian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    gauss = [img]
    for _ in range(levels):
        gauss.append(cv2.pyrDown(gauss[-1]))
    lap = [g - cv2.pyrUp(gn, dstsize=(g.shape[1], g.shape[0])) for g, gn in zip(gauss[:-1], gauss[1:])]
    return lap + [gauss[-1]]


def _shades_of_gray(linear: np.ndarray) -> np.ndarray:
    """Shades-of-Gray (Minkowski p = 6) illuminant over the unclipped pixels; von Kries gains keeping luminance."""
    use = (linear < config.CLIP_HIGH_LINEAR).all(axis=2) & (linear > 0).any(axis=2)
    pixels = linear[use] if use.any() else linear.reshape(-1, 3)
    e = np.mean(pixels ** config.SHADES_OF_GRAY_P, axis=0) ** (1 / config.SHADES_OF_GRAY_P)
    wb = e.mean() / np.maximum(e, 1e-9)
    mean = pixels.mean(axis=0)
    luma = np.array(config.LUMA_BGR)
    return wb * (luma @ mean) / max(luma @ (mean * wb), 1e-9)


# ---------------------------------------------------------------- the baseline adapter
def _baseline(layers: list[np.ndarray], dist: np.ndarray, pairs: list[_Pair]) -> Composite:
    """Baseline: per-channel gains from the whole overlaps' 8-bit means, then the soft nearest-centre feather."""
    means = [(layers[p.a][p.overlap].astype(float).mean(axis=0), layers[p.b][p.overlap].astype(float).mean(axis=0))
             for p in pairs]
    gains = _solve_gains(pairs, means, [1] * len(pairs), len(layers))
    nearest = dist.min(axis=0)
    w = np.exp(-(dist - np.where(np.isfinite(nearest), nearest, 0)) / config.FEATHER_TAU)   # inf -> weight 0
    w /= w.sum(axis=0) + 1e-12
    out = sum(w[k][..., None] * layers[k].astype(np.float32) * gains[k] for k in range(len(layers)))
    owner = np.argmin(dist, axis=0)
    seams = []
    for p in pairs:
        right = p.b if p.left == p.a else p.a
        sub = owner[:, p.corridor_cols]
        columns = np.argmax(sub == right, axis=1)                  # the equal-angle line
        seams.append(Seam(p.a, p.b, p.left, p.corridor_cols[columns], _column_range(p.overlap_cols),
                          _column_range(p.corridor_cols)))
    return Composite(label=np.clip(out + 0.5, 0, 255).astype(np.uint8), method=Method.BASELINE, seams=seams,
                     gains=gains, owner=owner)
