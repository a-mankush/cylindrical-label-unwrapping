"""Score: seam-quality metrics, measured rather than eyeballed.

    score(composite, unrolled_views, geometry) -> Metrics

Current (tracer) version: per seam, including 4->1, the normalised cross-correlation of the two
views' luminance over their overlap (1 = they agree exactly). A later commit replaces it with the
fixed list: corridor SSIM, seam step ratio, HFI-SSIM and sharpness retention.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .composite import Composite, view_distances
from .geometry import Geometry


@dataclass
class Metrics:
    seams: list[dict] = field(default_factory=list)


def score(composite: Composite, unrolled_views: list[np.ndarray], geometry: Geometry) -> Metrics:
    dist = view_distances(geometry)
    seams = []
    n = len(unrolled_views)
    for a in range(n):
        b = (a + 1) % n
        overlap = np.isfinite(dist[a]) & np.isfinite(dist[b])
        ga = cv2.cvtColor(unrolled_views[a], cv2.COLOR_BGR2GRAY)[overlap].astype(float)
        gb = cv2.cvtColor(unrolled_views[b], cv2.COLOR_BGR2GRAY)[overlap].astype(float)
        ncc = float("nan")
        if ga.size > 1 and ga.std() > 0 and gb.std() > 0:
            ncc = float(((ga - ga.mean()) * (gb - gb.mean())).mean() / (ga.std() * gb.std()))
        seams.append(dict(seam=f"{a + 1}->{b + 1}", overlap_ncc=ncc))
    return Metrics(seams=seams)
