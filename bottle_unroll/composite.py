"""Composite: blend the 4 views, already unrolled onto the label grid, into one unrolled label.

    composite(unrolled_views, geometry, method) -> Composite

`method` is the one real seam, with two adapters:
  - "baseline": soft nearest-centre feather. Each label sample is taken mostly from the view
    that sees it most head-on: w_k = exp(-(|theta_k| - min_j |theta_j|) / tau), tau = 0.7 deg,
    zero where view k is outside its usable +-60 deg.
  - "chosen": linear-light gains, DP seam, multi-band blend, white balance.
    Not built yet; it lands in a later commit.
"""
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .errors import Warning
from .geometry import Geometry

BASELINE, CHOSEN = "baseline", "chosen"


@dataclass
class Composite:
    label: np.ndarray                       # BGR uint8, rows = label h, columns = label angle
    method: str
    warnings: list[Warning] = field(default_factory=list)


def view_distances(geometry: Geometry) -> np.ndarray:
    """|theta| of every label sample in each view's own frame; inf where the view can't be used."""
    out = []
    for k in range(len(geometry.poses)):
        theta, _ = geometry.view_coords(k)
        out.append(np.where(np.abs(theta) < C.USABLE_THETA, np.abs(theta), np.inf))
    return np.array(out)


def composite(unrolled_views: list[np.ndarray], geometry: Geometry, method: str = BASELINE) -> Composite:
    if method == BASELINE:
        return Composite(label=_feather(unrolled_views, view_distances(geometry)), method=BASELINE)
    raise NotImplementedError(f"composite method {method!r} is not built yet")


def _feather(layers: list[np.ndarray], dist: np.ndarray) -> np.ndarray:
    nearest = dist.min(axis=0)
    w = np.exp(-(dist - np.where(np.isfinite(nearest), nearest, 0)) / C.FEATHER_TAU)   # inf -> weight 0
    w /= w.sum(axis=0) + 1e-12
    out = sum(w[k][..., None] * layers[k].astype(np.float32) for k in range(len(layers)))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
