"""Solve geometry: everything coupled through the focal length and the tilt correction.

    solve_geometry(located) -> Geometry

Current (tracer) version:
  - f = 1.2 * max(W, H), the fallback, with a warning; no tilt correction
  - each view unrolled about its own axis over +-60 deg and its silhouette band
  - per consecutive pair, including 4->1, (dtheta, dh, s) by SIFT + 2-point RANSAC in unrolled space,
    model theta_b = theta_a - dtheta, h_b = s * h_a + dh
  - placement chained from view 1: Theta_1 = 0, Theta_{k+1} = Theta_k + dtheta_k; global height
    h_G = alpha_k * h + beta_k; the label is a closed loop cut at view 1's centre

Later commits deepen this module (direction detection, joint f/tilt solve from loop closure,
label rows by overlap agreement, least-squares loop placement, open-strip fallback) without
changing its interface.
"""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from . import config as C
from .camera import CylinderPose, pixel_to_cylinder, pose_from_silhouette
from .errors import PipelineError, Warning
from .locate import Located
from .unroll import unroll

STAGE = "solve_geometry"
CLOSED_LOOP, OPEN_STRIP = "closed loop", "open strip"


@dataclass(frozen=True)
class PairAlignment:
    """View b relative to view a: theta_b = theta_a - dtheta, h_b = s * h_a + dh (radians, radii)."""

    a: int                  # 0-based view indices
    b: int
    dtheta: float
    dh: float
    s: float
    inliers: int
    matches: int
    residual_theta_px: float
    residual_h_px: float


@dataclass
class Geometry:
    f: float
    tilt_correction: float                 # radians, shared by all views
    poses: list[CylinderPose]
    pairs: list[PairAlignment]
    placements: list[float]                # Theta_k: view k's centre in label angle (radians)
    height_maps: list[tuple[float, float]]  # (alpha_k, beta_k): label h = alpha_k * h_view + beta_k
    h_range: tuple[float, float]           # label rows, in label h (radii)
    px_per_radian: float                   # output sampling: px per radian in theta and per radius in h
    topology: str = CLOSED_LOOP
    warnings: list[Warning] = field(default_factory=list)

    def label_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Label angle (columns, [0, 2*pi) from view 1's centre) and label height (rows)."""
        step = 1.0 / self.px_per_radian
        return np.arange(0, 2 * np.pi, step), np.arange(self.h_range[0], self.h_range[1], step)

    def view_coords(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """View k's own (theta, h) at every label sample, theta wrapped to [-pi, pi)."""
        phi, h = self.label_grid()
        theta = (phi[None, :] - self.placements[k] + np.pi) % (2 * np.pi) - np.pi
        alpha, beta = self.height_maps[k]
        return np.broadcast_to(theta, (len(h), len(phi))), np.broadcast_to(((h - beta) / alpha)[:, None], (len(h), len(phi)))


def solve_geometry(located: Located) -> Geometry:
    views, sils = located.views, located.silhouettes
    height, width = views[0].shape[:2]
    warnings = []
    f = C.FALLBACK_F_FRAC * max(width, height)
    warnings.append(Warning(STAGE, "focal length not solved from loop closure; using the fallback 1.2 * max(W, H) px, "
                                   "no tilt correction", f))
    poses = [pose_from_silhouette(s.left, s.right, s.mid_row, f, width, height) for s in sils]
    px_per_radian = C.UNROLL_OVERSAMPLE * float(np.median([s.half_width for s in sils]))
    step = 1.0 / px_per_radian

    # each view unrolled over its usable theta and its silhouette band
    theta = np.arange(-C.USABLE_THETA, C.USABLE_THETA, step)
    bands = [_band_heights(p, s) for p, s in zip(poses, sils)]
    unrolled = []
    for view, pose, (h0, h1) in zip(views, poses, bands):
        h = np.arange(h0, h1, step)
        unrolled.append((unroll(view, pose, theta[None, :], h[:, None]), theta[0], h[0]))

    pairs = []
    for k in range(4):
        pair = _align_pair(unrolled, k, (k + 1) % 4, px_per_radian)
        wrap = k == 3
        if pair.inliers < C.MIN_INLIERS and not wrap:
            raise PipelineError(STAGE, k + 1, pair.inliers,
                                f"fewer than {C.MIN_INLIERS} RANSAC inliers between views {k + 1} and {k + 2}")
        if pair.inliers < C.MIN_INLIERS and wrap:
            warnings.append(Warning(STAGE, "few RANSAC inliers on the last-to-first pair", pair.inliers))
        pairs.append(pair)

    placements, height_maps = [0.0], [(1.0, 0.0)]
    for pair in pairs[:3]:
        alpha, beta = height_maps[-1]
        placements.append(placements[-1] + pair.dtheta)
        height_maps.append((alpha / pair.s, beta - alpha * pair.dh / pair.s))

    tops = [alpha * h0 + beta for (alpha, beta), (h0, _) in zip(height_maps, bands)]
    bottoms = [alpha * h1 + beta for (alpha, beta), (_, h1) in zip(height_maps, bands)]
    h_range = (max(tops), min(bottoms))
    if h_range[1] <= h_range[0]:
        warnings.append(Warning(STAGE, "silhouette bands share no rows; using view 1's band", h_range[1] - h_range[0]))
        h_range = bands[0]
    return Geometry(f=f, tilt_correction=0.0, poses=poses, pairs=pairs, placements=placements,
                    height_maps=height_maps, h_range=h_range, px_per_radian=px_per_radian,
                    topology=CLOSED_LOOP, warnings=warnings)


def _band_heights(pose: CylinderPose, sil) -> tuple[float, float]:
    """h of the silhouette band's first and last rows, read on the bottle's image axis."""
    rows = np.array(sil.band, float)
    xs = (sil.left.x(rows) + sil.right.x(rows)) / 2
    _, h = pixel_to_cylinder(pose, xs, rows)
    return float(h[0]), float(h[1])


def _align_pair(unrolled, a: int, b: int, px_per_radian: float) -> PairAlignment:
    """SIFT matches between two unrolled views, then 2-point RANSAC on (dtheta, s, dh)."""
    (img_a, theta0_a, h0_a), (img_b, theta0_b, h0_b) = unrolled[a], unrolled[b]
    sift = cv2.SIFT_create()
    kp_a, des_a = sift.detectAndCompute(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), None)
    kp_b, des_b = sift.detectAndCompute(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY), None)
    if des_a is None or des_b is None or len(kp_a) < 2 or len(kp_b) < 2:
        return PairAlignment(a, b, math.nan, math.nan, math.nan, 0, 0, math.nan, math.nan)
    knn = cv2.BFMatcher().knnMatch(des_a, des_b, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < C.RATIO_TEST * m[1].distance]
    pa = np.float64([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 2)
    pb = np.float64([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 2)
    if len(pa) < 2:
        return PairAlignment(a, b, math.nan, math.nan, math.nan, len(pa), len(pa), math.nan, math.nan)

    tol = C.RANSAC_TOL_RADII * px_per_radian
    min_dh = C.RANSAC_MIN_DH_RADII * px_per_radian
    rng = np.random.default_rng(C.RANSAC_SEED)
    best = np.zeros(len(pa), bool)
    for _ in range(C.RANSAC_ITERATIONS):
        i, j = rng.choice(len(pa), 2, replace=False)
        if abs(pa[i, 1] - pa[j, 1]) < min_dh:
            continue
        s = (pb[i, 1] - pb[j, 1]) / (pa[i, 1] - pa[j, 1])
        t = pb[i, 1] - s * pa[i, 1]
        shift = (pb[i, 0] - pa[i, 0] + pb[j, 0] - pa[j, 0]) / 2
        inliers = np.hypot(pb[:, 0] - pa[:, 0] - shift, pb[:, 1] - (s * pa[:, 1] + t)) < tol
        if inliers.sum() > best.sum():
            best = inliers
    n = int(best.sum())
    if n < 2:
        return PairAlignment(a, b, math.nan, math.nan, math.nan, n, len(pa), math.nan, math.nan)

    # refit on the inliers, in (theta, h)
    ta = theta0_a + pa[best, 0] / px_per_radian
    tb = theta0_b + pb[best, 0] / px_per_radian
    ha = h0_a + pa[best, 1] / px_per_radian
    hb = h0_b + pb[best, 1] / px_per_radian
    dtheta = float(np.median(ta - tb))
    s, dh = np.polyfit(ha, hb, 1)
    res_theta = ((ta - tb) - dtheta).std() * px_per_radian
    res_h = (hb - (s * ha + dh)).std() * px_per_radian
    return PairAlignment(a, b, dtheta, float(dh), float(s), n, len(pa), float(res_theta), float(res_h))
